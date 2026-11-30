import { auth } from "@clerk/nextjs/server";
import { ObjectId } from "mongodb";
import { NextResponse } from "next/server";
import { getCollections } from "@/lib/mongo";
import { pauseBackgroundTyping } from "@/lib/typing-worker";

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

  if (job.status === "paused") {
    return NextResponse.json({ ok: true, status: "paused" });
  }
  if (job.status !== "typing") {
    return NextResponse.json(
      { error: "Only an actively typing job can be paused." },
      { status: 409 }
    );
  }

  const hadWorker = pauseBackgroundTyping(id);
  if (!hadWorker) {
    // Worker wasn't in memory (e.g. after a server restart); update DB directly
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          status: "paused",
          "progress.waitingForToken": false,
          updatedAt: new Date(),
        },
      }
    );
  } else {
    // Optimistically mark paused immediately; worker will also persist its exact committed op offset on exit
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          status: "paused",
          "progress.waitingForToken": false,
          updatedAt: new Date(),
        },
      }
    );
  }

  return NextResponse.json({ ok: true, status: "paused" });
}
