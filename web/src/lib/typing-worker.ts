import { ObjectId } from "mongodb";
import { getCollections } from "@/lib/mongo";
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

/**
 * Flush queued Google Docs batchUpdate requests with automatic fresh-token lookup
 * and resilient 401/429 handling so multi-hour essays survive Apps Script 30-min token rotation.
 */
async function flushWithFreshToken(
  jobId: ObjectId,
  clerkUserId: string,
  docId: string,
  requests: DocsBatchRequest[],
  handle: ActiveJobHandle
): Promise<void> {
  if (requests.length === 0) return;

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
          {
            $set: {
              "progress.waitingForToken": true,
              updatedAt: new Date(),
            },
          }
        );
      }
      if (Date.now() - waitingForRefreshSince > 35 * 60 * 1000) {
        throw new Error(
          "No Google OAuth token received for over 35 minutes. Check your Apps Script trigger."
        );
      }
      await sleep(10_000);
      continue;
    }

    try {
      await batchUpdateGoogleDoc(docId, accessToken, requests);
      if (waitingForRefreshSince !== null) {
        await jobs.updateOne(
          { _id: jobId },
          {
            $set: {
              "progress.waitingForToken": false,
              updatedAt: new Date(),
            },
          }
        );
      }
      return;
    } catch (err) {
      if (err instanceof GoogleDocsError && err.code === "RATE_LIMITED") {
        rateLimitAttempts += 1;
        if (rateLimitAttempts > 8) throw err;
        await sleep(Math.min(20_000, 1500 * 2 ** (rateLimitAttempts - 1)));
        continue;
      }
      if (err instanceof GoogleDocsError && err.code === "UNAUTHORIZED") {
        // Token just expired — wait for Apps Script 30-min trigger (or manual push) to send a new one
        if (waitingForRefreshSince === null) {
          waitingForRefreshSince = Date.now();
          await jobs.updateOne(
            { _id: jobId },
            {
              $set: {
                "progress.waitingForToken": true,
                updatedAt: new Date(),
              },
            }
          );
        }
        if (Date.now() - waitingForRefreshSince > 35 * 60 * 1000) {
          throw err;
        }
        await sleep(15_000);
        continue;
      }
      throw err;
    }
  }
}

/**
 * Expand a Codec v2 stream into micro-batched steps that stay safely under Google Docs API's
 * 60 writes/minute/user quota (~30-38 requests/min) while preserving authentic real-time pacing,
 * pauses, typos, backspaces, and mid-doc revisions in Google Docs Version History.
 */
async function runTypingJob(
  jobId: ObjectId,
  handle: ActiveJobHandle
): Promise<void> {
  const { jobs } = await getCollections();
  const job = await jobs.findOne({ _id: jobId });
  if (!job || !job.eventsV2) return;

  const ops: V2Op[] = parseV2(job.eventsV2);
  const startOpIdx = Math.max(0, job.progress?.currentOpIndex ?? 0);

  // Precompute remaining wall-clock duration from every op index
  const opDurations = ops.map((op) => estimateOpDurationMs(op));
  const suffixMs = new Array<number>(ops.length + 1).fill(0);
  for (let i = ops.length - 1; i >= 0; i--) {
    suffixMs[i] = suffixMs[i + 1] + opDurations[i];
  }

  // Rebuild shadow EditorState up to startOpIdx (supports clean resume if needed)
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

  // Google Docs allows 60 writes/min -> keep >= 1.55s between batchUpdate calls (~38/min max)
  const MIN_FLUSH_INTERVAL_MS = 1550;
  let pendingRequests: DocsBatchRequest[] = [];
  let pendingDelayMs = 0;
  let lastFlushWallTs = Date.now();

  const flushBatch = async (nextOpIndex: number) => {
    if (handle.cancelled) return;

    // Wait the human-paced duration accumulated for this burst before committing to Google Docs
    const elapsedSinceFlush = Date.now() - lastFlushWallTs;
    const targetWait = Math.max(pendingDelayMs, pendingRequests.length > 0 ? MIN_FLUSH_INTERVAL_MS : 0);
    const sleepMs = targetWait - elapsedSinceFlush;
    if (sleepMs > 0) {
      // Sleep in 500ms slices so Cancel responds immediately
      let left = sleepMs;
      while (left > 0 && !handle.cancelled) {
        const chunk = Math.min(500, left);
        await sleep(chunk);
        left -= chunk;
      }
    }
    if (handle.cancelled) return;

    if (pendingRequests.length > 0) {
      await flushWithFreshToken(
        jobId,
        job.clerkUserId,
        job.toDocId,
        pendingRequests,
        handle
      );
      pendingRequests = [];
    }
    pendingDelayMs = 0;
    lastFlushWallTs = Date.now();

    const remMs = suffixMs[nextOpIndex] ?? 0;
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          "progress.currentOpIndex": nextOpIndex,
          "progress.charsTyped": charsTyped,
          "progress.lastSyncedAt": new Date(),
          "eta.remainingSec": Math.max(0, Math.round(remMs / 1000)),
          "eta.estimatedFinishAt": new Date(Date.now() + remMs),
          updatedAt: new Date(),
        },
      }
    );
  };

  try {
    for (let i = startOpIdx; i < ops.length; i++) {
      if (handle.cancelled) break;

      const op = ops[i];
      const durMs = opDurations[i];

      // Split long TEXT ops into natural ~12-18 char chunks so long bursts stream progressively into Google Docs
      if (op.op === "TEXT" && Array.from(op.arg).length > 18) {
        const cpChars = Array.from(op.arg);
        const chunkSize = 16;
        for (let off = 0; off < cpChars.length; off += chunkSize) {
          if (handle.cancelled) break;
          const sliceStr = cpChars.slice(off, off + chunkSize).join("");
          const res = state.apply({ op: "TEXT", arg: sliceStr });
          charsTyped += cpChars.slice(off, off + chunkSize).length;
          if (res.kind === "insert" && res.insertedText && res.utf16Start !== undefined) {
            pendingRequests.push({
              insertText: {
                location: { index: res.utf16Start + 1 },
                text: res.insertedText,
              },
            });
          }
          pendingDelayMs += Math.round((sliceStr.length / cpChars.length) * durMs);
          if (pendingDelayMs >= MIN_FLUSH_INTERVAL_MS) {
            await flushBatch(i);
          }
        }
        continue;
      }

      const res = state.apply(op);
      if (op.op === "TEXT") {
        charsTyped += Array.from(op.arg).length;
      }
      pendingDelayMs += durMs;

      if (res.kind === "insert" && res.insertedText && res.utf16Start !== undefined) {
        pendingRequests.push({
          insertText: {
            location: { index: res.utf16Start + 1 },
            text: res.insertedText,
          },
        });
      } else if (
        res.kind === "delete" &&
        res.utf16Start !== undefined &&
        res.utf16End !== undefined &&
        res.utf16End > res.utf16Start
      ) {
        pendingRequests.push({
          deleteContentRange: {
            range: {
              startIndex: res.utf16Start + 1,
              endIndex: res.utf16End + 1,
            },
          },
        });
      }

      // Flush on meaningful pauses (>= 1s), deletions, or once our burst window reaches ~1.6s
      const shouldFlush =
        (res.kind === "wait" && (res.waitMs ?? 0) >= 1000 && pendingRequests.length > 0) ||
        pendingDelayMs >= MIN_FLUSH_INTERVAL_MS ||
        pendingRequests.length >= 8;

      if (shouldFlush) {
        await flushBatch(i + 1);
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

    // Final flush
    await flushBatch(ops.length);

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
