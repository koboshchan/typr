import { NextResponse } from "next/server";
import { verifyTyprBearerToken } from "@/lib/clerk-token";
import { getCollections } from "@/lib/mongo";

/**
 * POST /api/token
 * Called by the user's Google Apps Script (`pushAccessToken`) every 30 minutes.
 * Authenticates via `Authorization: Bearer <typrToken>` stored in Clerk privateMetadata.
 */
export async function POST(req: Request) {
  const authHeader = req.headers.get("authorization") || "";
  const match = authHeader.match(/^Bearer\s+(.+)$/i);
  if (!match) {
    return NextResponse.json(
      { error: "Missing Authorization: Bearer <typrToken> header." },
      { status: 401 }
    );
  }

  const clerkUserId = await verifyTyprBearerToken(match[1]);
  if (!clerkUserId) {
    return NextResponse.json(
      { error: "Invalid Typr bearer token." },
      { status: 401 }
    );
  }

  let body: { access_token?: unknown; expires_in?: unknown };
  try {
    body = (await req.json()) as { access_token?: unknown; expires_in?: unknown };
  } catch {
    return NextResponse.json({ error: "Invalid JSON payload." }, { status: 400 });
  }

  if (typeof body.access_token !== "string" || body.access_token.trim().length < 20) {
    return NextResponse.json(
      { error: "access_token must be a valid Google OAuth token string." },
      { status: 400 }
    );
  }

  const expiresInSec =
    typeof body.expires_in === "number" && Number.isFinite(body.expires_in)
      ? Math.max(60, Math.min(86400, body.expires_in))
      : 3600;

  const now = new Date();
  const expiresAt = new Date(now.getTime() + expiresInSec * 1000);

  const { googleTokens, users } = await getCollections();
  await Promise.all([
    googleTokens.updateOne(
      { clerkUserId },
      {
        $set: {
          clerkUserId,
          accessToken: body.access_token.trim(),
          expiresAt,
          updatedAt: now,
        },
      },
      { upsert: true }
    ),
    users.updateOne(
      { clerkUserId },
      {
        $set: {
          onboardingCompletedAt: now,
          updatedAt: now,
        },
      }
    ),
  ]);

  return NextResponse.json({
    ok: true,
    expires_at: expiresAt.toISOString(),
  });
}
