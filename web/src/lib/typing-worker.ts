import { ObjectId } from "mongodb";
import { getCollections } from "@/lib/mongo";
import {
  EditorState,
  estimateOpDurationMs,
  parseV2,
  type V2Op,
} from "@/lib/codec-v2";
import {
  countPlanOpsAndDuration,
  executeDocFillPlan,
  type PlanProgressState,
} from "@/lib/doc-executor";
import {
  batchUpdateGoogleDoc,
  fetchGoogleDocRaw,
  GoogleDocsError,
  type DocsBatchRequest,
  type GoogleDocResponse,
} from "@/lib/google-docs";

interface ActiveJobHandle {
  cancelled: boolean;
  stopReason: "none" | "paused" | "cancelled";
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
 * 60 writes/minute/user quota (~50 writes/min sustained, burst capacity 7 rapid calls).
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
 * Helper to execute an authenticated Google Docs API call with fresh-token lookup
 * from MongoDB + automatic 401 (wait for 30-min Apps Script refresh) + 429 backoff.
 */
async function callDocsWithFreshToken<T>(
  jobId: ObjectId,
  clerkUserId: string,
  handle: ActiveJobHandle,
  fn: (accessToken: string) => Promise<T>
): Promise<{ ok: true; value: T } | { ok: false }> {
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
      const value = await fn(accessToken);
      if (waitingForRefreshSince !== null) {
        await jobs.updateOne(
          { _id: jobId },
          { $set: { "progress.waitingForToken": false, updatedAt: new Date() } }
        );
      }
      return { ok: true, value };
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
  return { ok: false };
}

async function sendWithFreshToken(
  jobId: ObjectId,
  clerkUserId: string,
  docId: string,
  requests: DocsBatchRequest[],
  handle: ActiveJobHandle,
  bucket: DocsQuotaBucket
): Promise<boolean> {
  if (requests.length === 0 || handle.cancelled) return false;
  await bucket.acquire(handle);
  if (handle.cancelled) return false;
  const res = await callDocsWithFreshToken(jobId, clerkUserId, handle, (tok) =>
    batchUpdateGoogleDoc(docId, tok, requests)
  );
  return res.ok;
}

async function fetchRawWithFreshToken(
  jobId: ObjectId,
  clerkUserId: string,
  docId: string,
  handle: ActiveJobHandle
): Promise<GoogleDocResponse> {
  const res = await callDocsWithFreshToken(jobId, clerkUserId, handle, (tok) =>
    fetchGoogleDocRaw(docId, tok)
  );
  if (!res.ok) {
    throw new Error("Cancelled while fetching target document structure.");
  }
  return res.value;
}

/**
 * Execute a job against the official Google Docs REST API (`:batchUpdate`) using Batched 1-Letter Ops.
 * Supports both:
 *   - Multi-slot `fillPlan` jobs (Template Diff, Formatting, Colors, Lists, Tables & New Rows)
 *   - Legacy single-stream `eventsV2` jobs
 */
async function runTypingJob(
  jobId: ObjectId,
  handle: ActiveJobHandle,
  prevPromise?: Promise<void>
): Promise<void> {
  if (prevPromise) {
    await prevPromise.catch(() => undefined);
  }
  if (handle.cancelled) {
    const active = getActiveJobs();
    if (active.get(jobId.toHexString()) === handle) {
      active.delete(jobId.toHexString());
    }
    return;
  }

  const { jobs } = await getCollections();
  const job = await jobs.findOne({ _id: jobId });
  if (!job || (!job.fillPlan && !job.eventsV2)) return;

  const bucket = new DocsQuotaBucket(50, 7);

  // -------------------------------------------------------------------------
  // Path A: Modern Structural Fill Plan (Template Diff + Formatting + Tables)
  // -------------------------------------------------------------------------
  if (job.fillPlan) {
    const plan = job.fillPlan;
    const planStats = countPlanOpsAndDuration(plan);
    const totalDurationMs = planStats.totalDurationSec * 1000;
    const startedAt = job.eta?.startedAt ?? new Date();

    const initProgress: Partial<PlanProgressState> = {
      currentStepIndex: job.progress?.currentStepIndex ?? 0,
      slotOpIndex: job.progress?.slotOpIndex ?? 0,
      slotBaseIndex:
        typeof job.progress?.slotBaseIndex === "number" &&
        Number.isFinite(job.progress.slotBaseIndex) &&
        job.progress.slotBaseIndex >= 1
          ? job.progress.slotBaseIndex
          : undefined,
      cumulativeDelta: job.progress?.cumulativeDelta ?? 0,
      globalOpIndex: job.progress?.currentOpIndex ?? 0,
      charsTyped: job.progress?.charsTyped ?? 0,
    };

    const estimateRemainingMs = (globalOp: number): number => {
      const frac = Math.max(
        0,
        Math.min(1, 1 - globalOp / Math.max(1, planStats.totalOps))
      );
      return Math.round(totalDurationMs * frac);
    };

    const initRemMs = estimateRemainingMs(initProgress.globalOpIndex ?? 0);
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          status: "typing",
          error: undefined,
          "eta.startedAt": startedAt,
          "eta.totalDurationSec": planStats.totalDurationSec,
          "eta.remainingSec": Math.max(0, Math.round(initRemMs / 1000)),
          "eta.estimatedFinishAt": new Date(Date.now() + initRemMs),
          "progress.totalOps": planStats.totalOps,
          "progress.waitingForToken": false,
          updatedAt: new Date(),
        },
      }
    );

    let lastDbSyncMs = Date.now();
    try {
      const result = await executeDocFillPlan(plan, initProgress, {
        isCancelled: () => handle.cancelled,
        sleep: (ms) => cancellableSleep(ms, handle),
        sendBatch: (reqs) =>
          sendWithFreshToken(
            jobId,
            job.clerkUserId,
            job.toDocId,
            reqs,
            handle,
            bucket
          ),
        fetchRawDoc: () =>
          fetchRawWithFreshToken(jobId, job.clerkUserId, job.toDocId, handle),
        onProgress: async (st, force = false) => {
          const now = Date.now();
          if (!force && now - lastDbSyncMs < 1500) return;
          lastDbSyncMs = now;
          const remMs = estimateRemainingMs(st.globalOpIndex);
          const setFields: Record<string, unknown> = {
            "progress.currentOpIndex": st.globalOpIndex,
            "progress.currentStepIndex": st.currentStepIndex,
            "progress.slotOpIndex": st.slotOpIndex,
            "progress.cumulativeDelta": st.cumulativeDelta,
            "progress.charsTyped": st.charsTyped,
            "progress.lastSyncedAt": new Date(),
            "eta.remainingSec": Math.max(0, Math.round(remMs / 1000)),
            "eta.estimatedFinishAt": new Date(now + remMs),
            updatedAt: new Date(),
          };
          const updateDoc: Record<string, unknown> = { $set: setFields };
          if (
            typeof st.slotBaseIndex === "number" &&
            Number.isFinite(st.slotBaseIndex) &&
            st.slotBaseIndex >= 1
          ) {
            setFields["progress.slotBaseIndex"] = st.slotBaseIndex;
          } else {
            updateDoc.$unset = { "progress.slotBaseIndex": "" };
          }
          await jobs.updateOne({ _id: jobId }, updateDoc);
        },
      });

      if (!result.completed || handle.cancelled) {
        if (handle.stopReason === "paused") {
          const remMs = estimateRemainingMs(result.state.globalOpIndex);
          const pausedSet: Record<string, unknown> = {
            status: "paused",
            "progress.currentOpIndex": result.state.globalOpIndex,
            "progress.currentStepIndex": result.state.currentStepIndex,
            "progress.slotOpIndex": result.state.slotOpIndex,
            "progress.cumulativeDelta": result.state.cumulativeDelta,
            "progress.charsTyped": result.state.charsTyped,
            "progress.lastSyncedAt": new Date(),
            "progress.waitingForToken": false,
            "eta.remainingSec": Math.max(0, Math.round(remMs / 1000)),
            updatedAt: new Date(),
          };
          const pausedUpdate: Record<string, unknown> = { $set: pausedSet };
          if (
            typeof result.state.slotBaseIndex === "number" &&
            Number.isFinite(result.state.slotBaseIndex) &&
            result.state.slotBaseIndex >= 1
          ) {
            pausedSet["progress.slotBaseIndex"] = result.state.slotBaseIndex;
          } else {
            pausedUpdate.$unset = { "progress.slotBaseIndex": "" };
          }
          await jobs.updateOne({ _id: jobId }, pausedUpdate);
        } else {
          await jobs.updateOne(
            { _id: jobId },
            {
              $set: {
                status: "cancelled",
                "progress.currentOpIndex": 0,
                "progress.currentSubOffset": 0,
                "progress.currentStepIndex": 0,
                "progress.slotOpIndex": 0,
                "progress.cumulativeDelta": 0,
                "progress.charsTyped": 0,
                "progress.waitingForToken": false,
                "eta.remainingSec": 0,
                updatedAt: new Date(),
              },
              $unset: {
                "progress.slotBaseIndex": "",
              },
            }
          );
        }
        return;
      }

      await jobs.updateOne(
        { _id: jobId },
        {
          $set: {
            status: "completed",
            "progress.currentOpIndex": planStats.totalOps,
            "progress.currentStepIndex": plan.steps.length,
            "progress.slotOpIndex": 0,
            "progress.charsTyped": result.state.charsTyped,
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
      const active = getActiveJobs();
      if (active.get(jobId.toHexString()) === handle) {
        active.delete(jobId.toHexString());
      }
    }
    return;
  }

  // -------------------------------------------------------------------------
  // Path B: Legacy single-stream jobs (backwards-compatible)
  // -------------------------------------------------------------------------
  const ops: V2Op[] = parseV2(job.eventsV2!);
  const startOpIdx = Math.max(0, job.progress?.currentOpIndex ?? 0);
  const startSubOffset = Math.max(0, job.progress?.currentSubOffset ?? 0);

  const opEstMs = ops.map((op) => {
    const natural = estimateOpDurationMs(op);
    let subOps = 0;
    if (op.op === "TEXT") subOps = Array.from(op.arg).length;
    else if (op.op === "DEL" || op.op === "FDEL")
      subOps = Number.parseInt(op.arg, 10) || 1;
    else if (op.op === "SEL") subOps = 1;
    const quotaMs = ((subOps / 22) / 50) * 60_000;
    return Math.max(natural, quotaMs);
  });

  const suffixMs = new Array<number>(ops.length + 1).fill(0);
  for (let i = ops.length - 1; i >= 0; i--) {
    suffixMs[i] = suffixMs[i + 1] + opEstMs[i];
  }

  const state = new EditorState();
  let charsTyped = 0;
  for (let i = 0; i < startOpIdx && i < ops.length; i++) {
    state.apply(ops[i]);
    if (ops[i].op === "TEXT") {
      charsTyped += Array.from(ops[i].arg).length;
    }
  }
  if (startSubOffset > 0 && startOpIdx < ops.length) {
    const partialOp = ops[startOpIdx];
    if (partialOp.op === "TEXT") {
      const partialChars = Array.from(partialOp.arg).slice(0, startSubOffset);
      for (const ch of partialChars) {
        state.apply({ op: "TEXT", arg: ch });
        charsTyped += 1;
      }
    } else if (partialOp.op === "DEL" || partialOp.op === "FDEL") {
      const nDel = Math.min(
        startSubOffset,
        Number.parseInt(partialOp.arg, 10) || 1
      );
      for (let k = 0; k < nDel; k++) {
        state.apply({ op: partialOp.op, arg: "1" });
      }
    }
  }

  let committedOpIndex = startOpIdx;
  let committedSubOffset = startSubOffset;
  let committedCharsTyped = charsTyped;

  const startedAt = job.eta?.startedAt ?? new Date();
  const totalRemSec = Math.round((suffixMs[startOpIdx] ?? 0) / 1000);
  await jobs.updateOne(
    { _id: jobId },
    {
      $set: {
        status: "typing",
        error: undefined,
        "eta.startedAt": startedAt,
        "eta.remainingSec": totalRemSec,
        "eta.estimatedFinishAt": new Date(
          Date.now() + (suffixMs[startOpIdx] ?? 0)
        ),
        "progress.currentOpIndex": committedOpIndex,
        "progress.currentSubOffset": committedSubOffset,
        "progress.charsTyped": committedCharsTyped,
        "progress.totalOps": ops.length,
        "progress.waitingForToken": false,
        updatedAt: new Date(),
      },
    }
  );

  let lastDbSyncMs = Date.now();
  const syncProgress = async (
    nextOpIndex: number,
    nextSubOffset = 0,
    force = false
  ) => {
    committedOpIndex = nextOpIndex;
    committedSubOffset = nextSubOffset;
    const now = Date.now();
    if (!force && now - lastDbSyncMs < 1500) return;
    lastDbSyncMs = now;
    const remMs = suffixMs[nextOpIndex] ?? 0;
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          "progress.currentOpIndex": committedOpIndex,
          "progress.currentSubOffset": committedSubOffset,
          "progress.charsTyped": committedCharsTyped,
          "progress.lastSyncedAt": new Date(),
          "eta.remainingSec": Math.max(0, Math.round(remMs / 1000)),
          "eta.estimatedFinishAt": new Date(now + remMs),
          updatedAt: new Date(),
        },
      }
    );
  };

  let pendingReqs: DocsBatchRequest[] = [];
  let pendingKeystrokeMs = 0;
  let pendingCharsDelta = 0;

  const flushPendingBatch = async (nextOpIndex: number, forceSync = false) => {
    if (pendingReqs.length === 0 || handle.cancelled) return;
    if (pendingKeystrokeMs > 0) {
      await cancellableSleep(pendingKeystrokeMs, handle);
      pendingKeystrokeMs = 0;
    }
    if (handle.cancelled) return;
    const batch = pendingReqs;
    const charsDelta = pendingCharsDelta;
    pendingReqs = [];
    pendingCharsDelta = 0;
    const sent = await sendWithFreshToken(
      jobId,
      job.clerkUserId,
      job.toDocId,
      batch,
      handle,
      bucket
    );
    if (sent) {
      committedCharsTyped += charsDelta;
      await syncProgress(nextOpIndex, 0, forceSync);
    }
  };

  try {
    for (let i = startOpIdx; i < ops.length; i++) {
      if (handle.cancelled) break;
      const op = ops[i];
      const subStart = i === startOpIdx ? startSubOffset : 0;

      if (op.op === "TEXT") {
        const chars = Array.from(op.arg).slice(subStart);
        for (const ch of chars) {
          const res = state.apply({ op: "TEXT", arg: ch });
          charsTyped += 1;
          pendingCharsDelta += 1;
          if (
            res.kind === "insert" &&
            res.insertedText &&
            res.utf16Start !== undefined
          ) {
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
        for (let k = subStart; k < totalDel; k++) {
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
        if (!handle.cancelled) {
          await syncProgress(i + 1, 0);
        }
      }
    }

    if (!handle.cancelled) {
      await flushPendingBatch(ops.length, true);
    }

    if (handle.cancelled) {
      if (handle.stopReason === "paused") {
        const remMs = suffixMs[committedOpIndex] ?? 0;
        await jobs.updateOne(
          { _id: jobId },
          {
            $set: {
              status: "paused",
              "progress.currentOpIndex": committedOpIndex,
              "progress.currentSubOffset": committedSubOffset,
              "progress.charsTyped": committedCharsTyped,
              "progress.lastSyncedAt": new Date(),
              "progress.waitingForToken": false,
              "eta.remainingSec": Math.max(0, Math.round(remMs / 1000)),
              updatedAt: new Date(),
            },
          }
        );
      } else {
        await jobs.updateOne(
          { _id: jobId },
          {
            $set: {
              status: "cancelled",
              "progress.currentOpIndex": 0,
              "progress.currentSubOffset": 0,
              "progress.charsTyped": 0,
              "progress.waitingForToken": false,
              "eta.remainingSec": 0,
              updatedAt: new Date(),
            },
          }
        );
      }
      return;
    }

    await syncProgress(ops.length, 0, true);
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          status: "completed",
          "progress.currentOpIndex": ops.length,
          "progress.currentSubOffset": 0,
          "progress.charsTyped": committedCharsTyped,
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
    const active = getActiveJobs();
    if (active.get(jobId.toHexString()) === handle) {
      active.delete(jobId.toHexString());
    }
  }
}

export function startBackgroundTyping(jobId: ObjectId): boolean {
  const key = jobId.toHexString();
  const active = getActiveJobs();
  const existing = active.get(key);
  if (existing && !existing.cancelled) {
    return false;
  }
  const handle: ActiveJobHandle = {
    cancelled: false,
    stopReason: "none",
    promise: Promise.resolve(),
  };
  handle.promise = runTypingJob(jobId, handle, existing?.promise);
  active.set(key, handle);
  return true;
}

export function pauseBackgroundTyping(jobIdHex: string): boolean {
  const active = getActiveJobs();
  const handle = active.get(jobIdHex);
  if (!handle) return false;
  handle.stopReason = "paused";
  handle.cancelled = true;
  return true;
}

export function stopBackgroundTyping(jobIdHex: string): boolean {
  const active = getActiveJobs();
  const handle = active.get(jobIdHex);
  if (!handle) return false;
  handle.stopReason = "cancelled";
  handle.cancelled = true;
  return true;
}

export function cancelBackgroundTyping(jobIdHex: string): boolean {
  return stopBackgroundTyping(jobIdHex);
}
