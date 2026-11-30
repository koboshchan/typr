import { ObjectId } from "mongodb";
import { getCollections, type TypingMode } from "@/lib/mongo";
import {
  EditorState,
  estimateOpDurationMs,
  parseV2,
  type V2Op,
} from "@/lib/codec-v2";
import {
  batchUpdateGoogleDoc,
  GoogleDocsError,
  type DocsBatchRequest,
} from "@/lib/google-docs";

interface ActiveJobHandle {
  cancelled: boolean;
  promise: Promise<void>;
}

declare global {
  var __typrActiveJobs: Map<string, ActiveJobHandle> | undefined;
}

function getActiveJobs(): Map<string, ActiveJobHandle> {
  if (!globalThis.__typrActiveJobs) {
    globalThis.__typrActiveJobs = new Map();
  }
  return globalThis.__typrActiveJobs;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, Math.max(0, ms)));
}

async function cancellableSleep(
  ms: number,
  handle: ActiveJobHandle
): Promise<void> {
  let left = Math.max(0, ms);
  while (left > 0 && !handle.cancelled) {
    const chunk = Math.min(300, left);
    await sleep(chunk);
    left -= chunk;
  }
}

/**
 * Rolling token-bucket rate limiter staying safely under Google Docs API's documented
 * 60 writes/minute/user quota (~50 writes/min sustained, burst capacity 7 rapid calls
 * so short words and typos animate at natural 140-260ms cadence).
 */
class DocsQuotaBucket {
  private tokens: number;
  private lastRefillMs: number;
  private readonly capacity: number;
  private readonly refillPerMs: number;

  constructor(writesPerMinute = 50, burstCapacity = 7) {
    this.capacity = burstCapacity;
    this.tokens = burstCapacity;
    this.refillPerMs = writesPerMinute / 60_000;
    this.lastRefillMs = Date.now();
  }

  private refill() {
    const now = Date.now();
    const dt = Math.max(0, now - this.lastRefillMs);
    this.tokens = Math.min(this.capacity, this.tokens + dt * this.refillPerMs);
    this.lastRefillMs = now;
  }

  async acquire(handle: ActiveJobHandle): Promise<void> {
    while (!handle.cancelled) {
      this.refill();
      if (this.tokens >= 1) {
        this.tokens -= 1;
        return;
      }
      const needMs = Math.ceil((1 - this.tokens) / this.refillPerMs) + 40;
      await cancellableSleep(needMs, handle);
    }
  }
}

/**
 * Send one Google Docs batchUpdate with fresh-token lookup from MongoDB and automatic
 * 401 (wait for 30-min Apps Script refresh) + 429 (exponential backoff) handling.
 */
async function sendWithFreshToken(
  jobId: ObjectId,
  clerkUserId: string,
  docId: string,
  requests: DocsBatchRequest[],
  handle: ActiveJobHandle,
  bucket: DocsQuotaBucket
): Promise<void> {
  if (requests.length === 0 || handle.cancelled) return;

  await bucket.acquire(handle);
  if (handle.cancelled) return;

  const { googleTokens, jobs } = await getCollections();
  let rateLimitAttempts = 0;
  let waitingForRefreshSince: number | null = null;

  while (!handle.cancelled) {
    const tokenDoc = await googleTokens.findOne({ clerkUserId });
    const accessToken = tokenDoc?.accessToken;

    if (!accessToken) {
      if (waitingForRefreshSince === null) {
        waitingForRefreshSince = Date.now();
        await jobs.updateOne(
          { _id: jobId },
          { $set: { "progress.waitingForToken": true, updatedAt: new Date() } }
        );
      }
      if (Date.now() - waitingForRefreshSince > 35 * 60 * 1000) {
        throw new Error(
          "No Google OAuth token received for over 35 minutes. Check your Apps Script trigger."
        );
      }
      await cancellableSleep(10_000, handle);
      continue;
    }

    try {
      await batchUpdateGoogleDoc(docId, accessToken, requests);
      if (waitingForRefreshSince !== null) {
        await jobs.updateOne(
          { _id: jobId },
          { $set: { "progress.waitingForToken": false, updatedAt: new Date() } }
        );
      }
      return;
    } catch (err) {
      if (err instanceof GoogleDocsError && err.code === "RATE_LIMITED") {
        rateLimitAttempts += 1;
        if (rateLimitAttempts > 8) throw err;
        await cancellableSleep(
          Math.min(25_000, 2000 * 2 ** (rateLimitAttempts - 1)),
          handle
        );
        continue;
      }
      if (err instanceof GoogleDocsError && err.code === "UNAUTHORIZED") {
        if (waitingForRefreshSince === null) {
          waitingForRefreshSince = Date.now();
          await jobs.updateOne(
            { _id: jobId },
            { $set: { "progress.waitingForToken": true, updatedAt: new Date() } }
          );
        }
        if (Date.now() - waitingForRefreshSince > 35 * 60 * 1000) {
          throw err;
        }
        await cancellableSleep(15_000, handle);
        continue;
      }
      throw err;
    }
  }
}

/**
 * Split a TEXT string into natural micro-chunks:
 *   - per_letter: 1 single Unicode codepoint per chunk
 *   - micro: 2-5 codepoints per chunk (preferring short word/space seams, never 16-char dumps)
 */
function splitTextForMode(text: string, mode: TypingMode): string[] {
  const chars = Array.from(text);
  if (mode === "per_letter") {
    return chars;
  }
  const chunks: string[] = [];
  let i = 0;
  while (i < chars.length) {
    // Deterministic-feel jitter between 2 and 5 chars (average ~3.3 chars)
    const targetSize = 2 + Math.floor(Math.random() * 4);
    let end = Math.min(chars.length, i + targetSize);
    // Prefer ending right after a space or punctuation if within window
    for (let j = i + 1; j < end; j++) {
      if (chars[j] === " " || chars[j] === "\n" || chars[j] === "." || chars[j] === ",") {
        end = j + 1;
        break;
      }
    }
    chunks.push(chars.slice(i, end).join(""));
    i = end;
  }
  return chunks;
}

/**
 * Execute a job against the official Google Docs REST API (`:batchUpdate`), guaranteeing:
 *   1. Typos and revisions are NEVER collapsed atomically into a single batchUpdate:
 *      every DEL / FDEL / SEL runs in its own separate batchUpdate AFTER a natural reaction pause.
 *   2. Either true per-letter (1 char/call) or natural micro-bursts (2-5 chars/call), paced by
 *      a rolling ~50 writes/min token bucket safely inside Google's 60 writes/min quota.
 */
async function runTypingJob(
  jobId: ObjectId,
  handle: ActiveJobHandle
): Promise<void> {
  const { jobs } = await getCollections();
  const job = await jobs.findOne({ _id: jobId });
  if (!job || !job.eventsV2) return;

  const mode: TypingMode = job.typingMode === "per_letter" ? "per_letter" : "micro";
  const ops: V2Op[] = parseV2(job.eventsV2);
  const startOpIdx = Math.max(0, job.progress?.currentOpIndex ?? 0);

  // Precompute mode-aware remaining duration from every op index
  const opEstMs = ops.map((op) => {
    const natural = estimateOpDurationMs(op);
    let writes = 0;
    if (op.op === "TEXT") {
      const n = Array.from(op.arg).length;
      writes = mode === "per_letter" ? n : Math.max(1, Math.ceil(n / 3.4));
    } else if (op.op === "DEL" || op.op === "FDEL") {
      const d = Number.parseInt(op.arg, 10) || 1;
      writes = mode === "per_letter" ? Math.max(1, Math.ceil(d / 1.5)) : Math.max(1, Math.ceil(d / 4));
    } else if (op.op === "SEL") {
      writes = 1;
    }
    return Math.max(natural, (writes / 50) * 60_000);
  });

  const suffixMs = new Array<number>(ops.length + 1).fill(0);
  for (let i = ops.length - 1; i >= 0; i--) {
    suffixMs[i] = suffixMs[i + 1] + opEstMs[i];
  }

  // Rebuild shadow EditorState up to startOpIdx
  const state = new EditorState();
  let charsTyped = 0;
  for (let i = 0; i < startOpIdx && i < ops.length; i++) {
    state.apply(ops[i]);
    if (ops[i].op === "TEXT") {
      charsTyped += Array.from(ops[i].arg).length;
    }
  }

  const startedAt = job.eta?.startedAt ?? new Date();
  const totalRemSec = Math.round(suffixMs[startOpIdx] / 1000);
  await jobs.updateOne(
    { _id: jobId },
    {
      $set: {
        status: "typing",
        typingMode: mode,
        error: undefined,
        "eta.startedAt": startedAt,
        "eta.remainingSec": totalRemSec,
        "eta.estimatedFinishAt": new Date(Date.now() + suffixMs[startOpIdx]),
        "progress.totalOps": ops.length,
        "progress.waitingForToken": false,
        updatedAt: new Date(),
      },
    }
  );

  const bucket = new DocsQuotaBucket(50, 7);
  let lastDbSyncMs = Date.now();

  const syncProgress = async (nextOpIndex: number, force = false) => {
    const now = Date.now();
    if (!force && now - lastDbSyncMs < 1500) return;
    lastDbSyncMs = now;
    const remMs = suffixMs[nextOpIndex] ?? 0;
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          "progress.currentOpIndex": nextOpIndex,
          "progress.charsTyped": charsTyped,
          "progress.lastSyncedAt": new Date(),
          "eta.remainingSec": Math.max(0, Math.round(remMs / 1000)),
          "eta.estimatedFinishAt": new Date(now + remMs),
          updatedAt: new Date(),
        },
      }
    );
  };

  try {
    for (let i = startOpIdx; i < ops.length; i++) {
      if (handle.cancelled) break;
      const op = ops[i];

      if (op.op === "TEXT") {
        const chunks = splitTextForMode(op.arg, mode);
        for (const chunk of chunks) {
          if (handle.cancelled) break;
          const nChars = Array.from(chunk).length;
          // Natural human finger cadence before emitting this letter / syllable chunk
          const cadenceMs =
            mode === "per_letter"
              ? 135 + Math.floor(Math.random() * 115)
              : nChars * (75 + Math.floor(Math.random() * 35));
          await cancellableSleep(cadenceMs, handle);
          if (handle.cancelled) break;

          const res = state.apply({ op: "TEXT", arg: chunk });
          charsTyped += nChars;
          if (res.kind === "insert" && res.insertedText && res.utf16Start !== undefined) {
            await sendWithFreshToken(
              jobId,
              job.clerkUserId,
              job.toDocId,
              [
                {
                  insertText: {
                    location: { index: res.utf16Start + 1 },
                    text: res.insertedText,
                  },
                },
              ],
              handle,
              bucket
            );
          }
          await syncProgress(i);
        }
        await syncProgress(i + 1);
      } else if (op.op === "DEL") {
        // Pause realistically to notice the typo/phrase BEFORE backspacing in separate batchUpdates
        const totalDel = Number.parseInt(op.arg, 10) || 1;
        await cancellableSleep(260 + Math.floor(Math.random() * 220), handle);
        let remaining = totalDel;
        const maxStep = mode === "per_letter" ? 2 : 4;
        while (remaining > 0 && !handle.cancelled) {
          const step = Math.min(remaining, maxStep);
          const res = state.apply({ op: "DEL", arg: String(step) });
          remaining -= step;
          if (
            res.kind === "delete" &&
            res.utf16Start !== undefined &&
            res.utf16End !== undefined &&
            res.utf16End > res.utf16Start
          ) {
            await sendWithFreshToken(
              jobId,
              job.clerkUserId,
              job.toDocId,
              [
                {
                  deleteContentRange: {
                    range: {
                      startIndex: res.utf16Start + 1,
                      endIndex: res.utf16End + 1,
                    },
                  },
                },
              ],
              handle,
              bucket
            );
          }
          if (remaining > 0) {
            await cancellableSleep(110 + Math.floor(Math.random() * 90), handle);
          }
        }
        await cancellableSleep(150 + Math.floor(Math.random() * 120), handle);
        await syncProgress(i + 1);
      } else if (op.op === "FDEL" || op.op === "SEL") {
        await cancellableSleep(260 + Math.floor(Math.random() * 200), handle);
        const res = state.apply(op);
        if (
          res.kind === "delete" &&
          res.utf16Start !== undefined &&
          res.utf16End !== undefined &&
          res.utf16End > res.utf16Start
        ) {
          await sendWithFreshToken(
            jobId,
            job.clerkUserId,
            job.toDocId,
            [
              {
                deleteContentRange: {
                  range: {
                    startIndex: res.utf16Start + 1,
                    endIndex: res.utf16End + 1,
                  },
                },
              },
            ],
            handle,
            bucket
          );
        }
        await cancellableSleep(160 + Math.floor(Math.random() * 120), handle);
        await syncProgress(i + 1);
      } else {
        // Wait or cursor navigation op
        const res = state.apply(op);
        const waitMs =
          res.kind === "wait"
            ? estimateOpDurationMs(op)
            : res.kind === "move"
              ? estimateOpDurationMs(op)
              : 0;
        if (waitMs > 0) {
          await cancellableSleep(waitMs, handle);
        }
        await syncProgress(i + 1);
      }
    }

    if (handle.cancelled) {
      await jobs.updateOne(
        { _id: jobId },
        {
          $set: {
            status: "cancelled",
            "eta.remainingSec": 0,
            updatedAt: new Date(),
          },
        }
      );
      return;
    }

    await syncProgress(ops.length, true);
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          status: "completed",
          "progress.currentOpIndex": ops.length,
          "progress.charsTyped": charsTyped,
          "progress.lastSyncedAt": new Date(),
          "progress.waitingForToken": false,
          "eta.remainingSec": 0,
          "eta.estimatedFinishAt": new Date(),
          updatedAt: new Date(),
        },
      }
    );
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          status: "failed",
          error: message,
          "progress.waitingForToken": false,
          updatedAt: new Date(),
        },
      }
    );
  } finally {
    getActiveJobs().delete(jobId.toHexString());
  }
}

export function startBackgroundTyping(jobId: ObjectId): boolean {
  const key = jobId.toHexString();
  const active = getActiveJobs();
  if (active.has(key)) {
    return false;
  }
  const handle: ActiveJobHandle = {
    cancelled: false,
    promise: Promise.resolve(),
  };
  handle.promise = runTypingJob(jobId, handle);
  active.set(key, handle);
  return true;
}

export function cancelBackgroundTyping(jobIdHex: string): boolean {
  const active = getActiveJobs();
  const handle = active.get(jobIdHex);
  if (!handle) return false;
  handle.cancelled = true;
  return true;
}
