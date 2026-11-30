import { auth } from "@clerk/nextjs/server";
import { NextResponse } from "next/server";
import { getCollections } from "@/lib/mongo";

export async function GET() {
  const { userId } = await auth();
  if (!userId) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { jobs } = await getCollections();
  const list = await jobs
    .find(
      { clerkUserId: userId },
      {
        projection: {
          eventsV2: 0,
          sourceText: 0,
          "fillPlan.steps": 0,
          templateSnapshot: 0,
        },
      }
    )
    .sort({ createdAt: -1 })
    .limit(20)
    .toArray();

  return NextResponse.json({
    jobs: list.map((j) => ({
      id: j._id?.toHexString(),
      fromDocUrl: j.fromDocUrl,
      fromDocId: j.fromDocId,
      fromDocTitle: j.fromDocTitle,
      templateDocUrl: j.templateDocUrl ?? null,
      templateDocTitle: j.templateDocTitle ?? null,
      fillPlanSummary: j.fillPlan?.summary ?? null,
      toDocUrl: j.toDocUrl,
      toDocId: j.toDocId,
      toDocTitle: j.toDocTitle,
      status: j.status,
      metrics: j.metrics ?? null,
      eta: j.eta,
      progress: j.progress,
      error: j.error ?? null,
      createdAt: j.createdAt.toISOString(),
      updatedAt: j.updatedAt.toISOString(),
    })),
  });
}
