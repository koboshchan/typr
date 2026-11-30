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
 * Execute a job against the official Google Docs REST API (`:batchUpdate`), supporting:
 *   - "micro" (default — Batched 1-Letter Ops):
 *       Every single letter in TEXT and every single backspace in DEL/FDEL is emitted as its own
 *       individual 1-character sub-request (`insertText` len=1 / `deleteContentRange` len=1) inside
 *       `:batchUpdate`. Sub-requests are packed into bursts (flushed on every pause/jump or every
 *       ~18-24 sub-ops after sleeping realistic keystroke time) so Google Docs records 1-letter
 *       granularity for every edit and typo while staying far below the 60 writes/min quota.
 *   - "per_letter" (Live 1-Letter / Request):
 *       Sends each 1-character insert/delete as its own HTTP `:batchUpdate` call paced by the
 *       rolling 50 writes/min token bucket.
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
    if (mode === "micro") {
      // Batched 1-letter ops run at natural human timing (rarely quota-bound)
      let subOps = 0;
      if (op.op === "TEXT") subOps = Array.from(op.arg).length;
      else if (op.op === "DEL" || op.op === "FDEL") subOps = Number.parseInt(op.arg, 10) || 1;
      else if (op.op === "SEL") subOps = 1;
      const quotaMs = ((subOps / 20) / 50) * 60_000;
      return Math.max(natural, quotaMs);
    }
    let writes = 0;
    if (op.op === "TEXT") {
      writes = Array.from(op.arg).length;
    } else if (op.op === "DEL" || op.op === "FDEL") {
      writes = Number.parseInt(op.arg, 10) || 1;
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

  // Pending 1-letter sub-requests buffer for "micro" (Batched 1-Letter Ops) mode
  let pendingReqs: DocsBatchRequest[] = [];
  let pendingKeystrokeMs = 0;

  const flushPendingBatch = async (nextOpIndex: number, forceSync = false) => {
    if (pendingReqs.length === 0 || handle.cancelled) return;
    if (pendingKeystrokeMs > 0) {
      await cancellableSleep(pendingKeystrokeMs, handle);
      pendingKeystrokeMs = 0;
    }
    if (handle.cancelled) return;
    const batch = pendingReqs;
    pendingReqs = [];
    await sendWithFreshToken(
      jobId,
      job.clerkUserId,
      job.toDocId,
      batch,
      handle,
      bucket
    );
    await syncProgress(nextOpIndex, forceSync);
  };

  try {
    for (let i = startOpIdx; i < ops.length; i++) {
      if (handle.cancelled) break;
      const op = ops[i];

      if (mode === "micro") {
        // Batched 1-Letter Ops: expand EVERY letter and EVERY backspace into its own
        // 1-character Docs API sub-request, packed into natural pause/burst batches.
        if (op.op === "TEXT") {
          const chars = Array.from(op.arg);
          for (const ch of chars) {
            const res = state.apply({ op: "TEXT", arg: ch });
            charsTyped += 1;
            if (res.kind === "insert" && res.insertedText && res.utf16Start !== undefined) {
              pendingReqs.push({
                insertText: {
                  location: { index: res.utf16Start + 1 },
                  text: res.insertedText,
                },
              });
              pendingKeystrokeMs +=
                ch === "\n"
                  ? 135
                  : ch === " "
                    ? 90 + Math.floor(Math.random() * 40)
                    : 70 + Math.floor(Math.random() * 45);
            }
          }
          if (pendingReqs.length >= 22) {
            await flushPendingBatch(i + 1);
          }
        } else if (op.op === "DEL" || op.op === "FDEL") {
          const totalDel = Number.parseInt(op.arg, 10) || 1;
          pendingKeystrokeMs += 180 + Math.floor(Math.random() * 140);
          for (let k = 0; k < totalDel; k++) {
            const res = state.apply({ op: op.op, arg: "1" });
            if (
              res.kind === "delete" &&
              res.utf16Start !== undefined &&
              res.utf16End !== undefined &&
              res.utf16End > res.utf16Start
            ) {
              pendingReqs.push({
                deleteContentRange: {
                  range: {
                    startIndex: res.utf16Start + 1,
                    endIndex: res.utf16End + 1,
                  },
                },
              });
              pendingKeystrokeMs += 55 + Math.floor(Math.random() * 35);
            }
          }
          if (pendingReqs.length >= 22) {
            await flushPendingBatch(i + 1);
          }
        } else if (op.op === "SEL") {
          const res = state.apply(op);
          if (
            res.kind === "delete" &&
            res.utf16Start !== undefined &&
            res.utf16End !== undefined &&
            res.utf16End > res.utf16Start
          ) {
            pendingReqs.push({
              deleteContentRange: {
                range: {
                  startIndex: res.utf16Start + 1,
                  endIndex: res.utf16End + 1,
                },
              },
            });
            pendingKeystrokeMs += 260 + Math.floor(Math.random() * 160);
          }
          if (pendingReqs.length >= 22) {
            await flushPendingBatch(i + 1);
          }
        } else {
          // Pause or cursor jump: flush the accumulated 1-letter batch FIRST so timestamps separate cleanly
          await flushPendingBatch(i);
          if (handle.cancelled) break;
          const res = state.apply(op);
          const waitMs =
            res.kind === "wait" || res.kind === "move"
              ? estimateOpDurationMs(op)
              : 0;
          if (waitMs > 0) {
            await cancellableSleep(waitMs, handle);
          }
          await syncProgress(i + 1);
        }
        continue;
      }

      // "per_letter" mode: 1 separate HTTP :batchUpdate request per letter / backspace
      if (op.op === "TEXT") {
        const chars = Array.from(op.arg);
        for (const ch of chars) {
          if (handle.cancelled) break;
          const cadenceMs = 135 + Math.floor(Math.random() * 115);
          await cancellableSleep(cadenceMs, handle);
          if (handle.cancelled) break;

          const res = state.apply({ op: "TEXT", arg: ch });
          charsTyped += 1;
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
      } else if (op.op === "DEL" || op.op === "FDEL") {
        const totalDel = Number.parseInt(op.arg, 10) || 1;
        await cancellableSleep(260 + Math.floor(Math.random() * 220), handle);
        for (let k = 0; k < totalDel && !handle.cancelled; k++) {
          const res = state.apply({ op: op.op, arg: "1" });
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
          if (k + 1 < totalDel) {
            await cancellableSleep(110 + Math.floor(Math.random() * 90), handle);
          }
        }
        await cancellableSleep(150 + Math.floor(Math.random() * 120), handle);
        await syncProgress(i + 1);
      } else if (op.op === "SEL") {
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
        const res = state.apply(op);
        const waitMs =
          res.kind === "wait" || res.kind === "move"
            ? estimateOpDurationMs(op)
            : 0;
        if (waitMs > 0) {
          await cancellableSleep(waitMs, handle);
        }
        await syncProgress(i + 1);
      }
    }

    if (!handle.cancelled) {
      await flushPendingBatch(ops.length, true);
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
