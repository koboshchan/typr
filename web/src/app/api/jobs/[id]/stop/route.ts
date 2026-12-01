import { auth } from "@clerk/nextjs/server";
import { ObjectId } from "mongodb";
import { NextResponse } from "next/server";
import { getCollections } from "@/lib/mongo";
import { stopBackgroundTyping } from "@/lib/typing-worker";

export async function POST(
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
  const jobId = new ObjectId(id);
  const job = await jobs.findOne({ _id: jobId, clerkUserId: userId });
  if (!job) {
    return NextResponse.json({ error: "Job not found." }, { status: 404 });
  }

  if (job.status === "cancelled") {
    return NextResponse.json({ ok: true, status: "cancelled" });
  }
  if (job.status !== "typing" && job.status !== "paused") {
    return NextResponse.json(
      { error: "Only a typing or paused job can be stopped." },
      { status: 409 }
    );
  }

  stopBackgroundTyping(id);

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

  return NextResponse.json({ ok: true, status: "cancelled" });
}
