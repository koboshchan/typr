import { auth } from "@clerk/nextjs/server";
import { ObjectId } from "mongodb";
import { NextResponse } from "next/server";
import { getCollections } from "@/lib/mongo";
import { startBackgroundTyping } from "@/lib/typing-worker";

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

  const { jobs, googleTokens } = await getCollections();
  const jobId = new ObjectId(id);
  const job = await jobs.findOne({ _id: jobId, clerkUserId: userId });
  if (!job) {
    return NextResponse.json({ error: "Job not found." }, { status: 404 });
  }

  if (job.status === "typing") {
    return NextResponse.json({ ok: true, status: "typing", alreadyRunning: true });
  }
  if (job.status !== "paused") {
    return NextResponse.json(
      { error: "Only a paused job can be resumed." },
      { status: 409 }
    );
  }
  if (!job.eventsV2 || !job.toDocId) {
    return NextResponse.json(
      { error: "Missing typing history or target Google Doc." },
      { status: 409 }
    );
  }

  const tokenDoc = await googleTokens.findOne({ clerkUserId: userId });
  if (!tokenDoc?.accessToken) {
    return NextResponse.json(
      {
        error:
          "No active Google OAuth token found. Run pushAccessToken in Apps Script first.",
      },
      { status: 412 }
    );
  }

  await jobs.updateOne(
    { _id: jobId },
    {
      $set: {
        status: "typing",
        error: undefined,
        "progress.waitingForToken": false,
        updatedAt: new Date(),
      },
    }
  );

  startBackgroundTyping(jobId);

  return NextResponse.json({ ok: true, status: "typing" });
}
