import { auth } from "@clerk/nextjs/server";
import { NextResponse } from "next/server";
import {
  ensureUserTyprToken,
  getPublicUrl,
  rotateUserTyprToken,
} from "@/lib/clerk-token";
import { getCollections } from "@/lib/mongo";

export async function GET() {
  const { userId } = await auth();
  if (!userId) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const [typrToken, collections] = await Promise.all([
    ensureUserTyprToken(userId),
    getCollections(),
  ]);

  const tokenDoc = await collections.googleTokens.findOne({
    clerkUserId: userId,
  });

  const now = Date.now();
  const expiresAt = tokenDoc?.expiresAt ?? null;
  const isFresh = Boolean(expiresAt && expiresAt.getTime() > now + 30_000);

  return NextResponse.json({
    connected: Boolean(tokenDoc),
    isFresh,
    expiresAt: expiresAt ? expiresAt.toISOString() : null,
    updatedAt: tokenDoc?.updatedAt ? tokenDoc.updatedAt.toISOString() : null,
    publicUrl: getPublicUrl(),
    typrToken,
  });
}

export async function POST() {
  const { userId } = await auth();
  if (!userId) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const typrToken = await rotateUserTyprToken(userId);
  return NextResponse.json({ typrToken, publicUrl: getPublicUrl() });
}
