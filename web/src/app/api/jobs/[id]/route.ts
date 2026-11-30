import { auth } from "@clerk/nextjs/server";
import { ObjectId } from "mongodb";
import { NextResponse } from "next/server";
import { getCollections } from "@/lib/mongo";
import { stopBackgroundTyping } from "@/lib/typing-worker";

const ML_SERVER_URL = (
  process.env.ML_SERVER_URL || "http://typr-ml:8000"
).replace(/\/+$/, "");

async function fetchGenProgress(jobId: string) {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 1500);
    const res = await fetch(
      `${ML_SERVER_URL}/progress/${encodeURIComponent(jobId)}`,
      { cache: "no-store", signal: controller.signal }
    );
    clearTimeout(timer);
    if (!res.ok) return null;
    const data = (await res.json()) as {
      found?: boolean;
      phase?: string;
      message?: string;
      percent?: number;
      candidate_index?: number;
      candidate_total?: number;
      elapsed_sec?: number;
      eta_sec?: number | null;
    };
    if (!data.found) return null;
    return {
      phase: data.phase ?? "generating",
      message: data.message ?? "Generating typing history…",
      percent: data.percent ?? 0,
      candidateIndex: data.candidate_index ?? 0,
      candidateTotal: data.candidate_total ?? 1,
      elapsedSec: data.elapsed_sec ?? 0,
      etaSec: data.eta_sec ?? null,
    };
  } catch {
    return null;
  }
}

export async function GET(
  _req: Request,
  context: { params: Promise<{ id: string }> }
) {
  const { userId } = await auth();
  if (!userId) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { id } = await context.params;
  if (!ObjectId.isValid(id)) {
    return NextResponse.json({ error: "Invalid job ID." }, { status: 400 });
  }

  const { jobs } = await getCollections();
  const job = await jobs.findOne({
    _id: new ObjectId(id),
    clerkUserId: userId,
  });
  if (!job) {
    return NextResponse.json({ error: "Job not found." }, { status: 404 });
  }

  const genProgress =
    job.status === "generating" ? await fetchGenProgress(id) : null;

  return NextResponse.json({
    id: job._id?.toHexString(),
    fromDocUrl: job.fromDocUrl,
    fromDocId: job.fromDocId,
    fromDocTitle: job.fromDocTitle,
    templateDocUrl: job.templateDocUrl ?? null,
    templateDocTitle: job.templateDocTitle ?? null,
    fillPlanSummary: job.fillPlan?.summary ?? null,
    toDocUrl: job.toDocUrl,
    toDocId: job.toDocId,
    toDocTitle: job.toDocTitle,
    status: job.status,
    eventsV2: job.eventsV2 ?? null,
    metrics: job.metrics ?? null,
    eta: job.eta,
    progress: job.progress,
    genProgress,
    error: job.error ?? null,
    createdAt: job.createdAt.toISOString(),
    updatedAt: job.updatedAt.toISOString(),
  });
}

export async function DELETE(
  _req: Request,
  context: { params: Promise<{ id: string }> }
) {
  const { userId } = await auth();
  if (!userId) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { id } = await context.params;
  if (!ObjectId.isValid(id)) {
    return NextResponse.json({ error: "Invalid job ID." }, { status: 400 });
  }

  const { jobs } = await getCollections();
  const job = await jobs.findOne({
    _id: new ObjectId(id),
    clerkUserId: userId,
  });
  if (!job) {
    return NextResponse.json({ error: "Job not found." }, { status: 404 });
  }

  if (job.status === "typing") {
    stopBackgroundTyping(id);
    await jobs.updateOne(
      { _id: job._id },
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
    return NextResponse.json({ ok: true, status: "cancelled" });
  }

  await jobs.deleteOne({ _id: job._id });
  return NextResponse.json({ ok: true, deleted: true });
}
