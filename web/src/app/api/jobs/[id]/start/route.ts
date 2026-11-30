import { auth } from "@clerk/nextjs/server";
import { ObjectId } from "mongodb";
import { NextResponse } from "next/server";
import { estimateStreamDurationSec } from "@/lib/codec-v2";
import {
  fetchGoogleDoc,
  GoogleDocsError,
  parseGoogleDocId,
} from "@/lib/google-docs";
import { getCollections, type TypingMode } from "@/lib/mongo";
import { startBackgroundTyping } from "@/lib/typing-worker";

export async function POST(
  req: Request,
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

  let body: {
    toDocUrl?: unknown;
    allowNonEmptyTarget?: unknown;
    typingMode?: unknown;
  } = {};
  try {
    const raw = await req.text();
    if (raw.trim()) {
      body = JSON.parse(raw) as typeof body;
    }
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const { jobs, googleTokens } = await getCollections();
  const jobId = new ObjectId(id);
  const job = await jobs.findOne({ _id: jobId, clerkUserId: userId });

  if (!job) {
    return NextResponse.json({ error: "Job not found." }, { status: 404 });
  }
  if (!job.eventsV2) {
    return NextResponse.json(
      { error: "Typing history is not generated yet." },
      { status: 409 }
    );
  }
  if (job.status === "typing") {
    return NextResponse.json({
      ok: true,
      status: "typing",
      eta: job.eta,
      alreadyRunning: true,
    });
  }
  if (job.status === "completed") {
    return NextResponse.json(
      { error: "This job has already finished typing into the target doc." },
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

  const suppliedUrl =
    typeof body.toDocUrl === "string" ? body.toDocUrl.trim() : "";
  const effectiveToUrl = suppliedUrl || job.toDocUrl;
  const toDocId = parseGoogleDocId(effectiveToUrl);

  if (!toDocId) {
    return NextResponse.json(
      { error: "Enter a valid Google Docs link for the target document." },
      { status: 400 }
    );
  }
  if (toDocId === job.fromDocId) {
    return NextResponse.json(
      { error: "Target Google Doc must be different from the source document." },
      { status: 400 }
    );
  }

  let toDoc: Awaited<ReturnType<typeof fetchGoogleDoc>>;
  try {
    toDoc = await fetchGoogleDoc(toDocId, tokenDoc.accessToken);
  } catch (err) {
    if (err instanceof GoogleDocsError) {
      return NextResponse.json(
        { error: err.message, code: err.code },
        { status: err.status === 401 ? 401 : 400 }
      );
    }
    throw err;
  }

  if (!toDoc.isEmpty && body.allowNonEmptyTarget !== true) {
    return NextResponse.json(
      {
        error: `Target doc "${toDoc.title}" already contains text. Clear it first or pick an empty Google Doc.`,
        targetNotEmpty: true,
      },
      { status: 409 }
    );
  }

  const typingMode: TypingMode =
    body.typingMode === "per_letter" ? "per_letter" : "micro";
  const modeEta = estimateStreamDurationSec(job.eventsV2, typingMode);

  await jobs.updateOne(
    { _id: jobId },
    {
      $set: {
        toDocUrl: effectiveToUrl,
        toDocId,
        toDocTitle: toDoc.title,
        typingMode,
        "eta.totalDurationSec": modeEta.totalDurationSec,
        "eta.remainingSec": modeEta.totalDurationSec,
        updatedAt: new Date(),
      },
    }
  );

  startBackgroundTyping(jobId);

  const estimatedFinishAt = new Date(
    Date.now() + modeEta.totalDurationSec * 1000
  );

  return NextResponse.json({
    ok: true,
    status: "typing",
    typingMode,
    toDocTitle: toDoc.title,
    eta: {
      totalDurationSec: modeEta.totalDurationSec,
      remainingSec: modeEta.totalDurationSec,
      estimatedFinishAt: estimatedFinishAt.toISOString(),
    },
  });
}
