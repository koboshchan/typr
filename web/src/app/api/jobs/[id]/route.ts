import { auth } from "@clerk/nextjs/server";
import { ObjectId } from "mongodb";
import { NextResponse } from "next/server";
import { getCollections } from "@/lib/mongo";
import { cancelBackgroundTyping } from "@/lib/typing-worker";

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

  return NextResponse.json({
    id: job._id?.toHexString(),
    fromDocUrl: job.fromDocUrl,
    fromDocId: job.fromDocId,
    fromDocTitle: job.fromDocTitle,
    toDocUrl: job.toDocUrl,
    toDocId: job.toDocId,
    toDocTitle: job.toDocTitle,
    status: job.status,
    eventsV2: job.eventsV2 ?? null,
    metrics: job.metrics ?? null,
    eta: job.eta,
    progress: job.progress,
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
    cancelBackgroundTyping(id);
    await jobs.updateOne(
      { _id: job._id },
      {
        $set: {
          status: "cancelled",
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
