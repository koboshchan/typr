import crypto from "crypto";
import { clerkClient } from "@clerk/nextjs/server";
import { getCollections } from "@/lib/mongo";

export function hashTyprToken(token: string): string {
  return crypto.createHash("sha256").update(token, "utf8").digest("hex");
}

function timingSafeEqualStr(a: string, b: string): boolean {
  const bufA = Buffer.from(a, "utf8");
  const bufB = Buffer.from(b, "utf8");
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

/**
 * Retrieve (or lazily mint) the user's personal Typr bearer token stored in Clerk privateMetadata,
 * and keep its SHA-256 lookup index synced in MongoDB so POST /api/token resolves in O(1).
 */
export async function ensureUserTyprToken(clerkUserId: string): Promise<string> {
  const client = await clerkClient();
  const user = await client.users.getUser(clerkUserId);
  const existing = (user.privateMetadata as { typrToken?: unknown } | null)
    ?.typrToken;

  let token: string;
  if (typeof existing === "string" && existing.length >= 24) {
    token = existing;
  } else {
    token = `typr_${crypto.randomBytes(32).toString("hex")}`;
    await client.users.updateUserMetadata(clerkUserId, {
      privateMetadata: {
        ...user.privateMetadata,
        typrToken: token,
      },
    });
  }

  const tokenHash = hashTyprToken(token);
  const { users } = await getCollections();
  const now = new Date();
  await users.updateOne(
    { clerkUserId },
    {
      $set: { tokenHash, updatedAt: now },
      $setOnInsert: { clerkUserId, createdAt: now },
    },
    { upsert: true }
  );

  return token;
}

/**
 * Rotate a user's personal Typr bearer token (updates Clerk privateMetadata + MongoDB hash).
 */
export async function rotateUserTyprToken(clerkUserId: string): Promise<string> {
  const client = await clerkClient();
  const user = await client.users.getUser(clerkUserId);
  const token = `typr_${crypto.randomBytes(32).toString("hex")}`;
  await client.users.updateUserMetadata(clerkUserId, {
    privateMetadata: {
      ...user.privateMetadata,
      typrToken: token,
    },
  });

  const tokenHash = hashTyprToken(token);
  const { users } = await getCollections();
  const now = new Date();
  await users.updateOne(
    { clerkUserId },
    {
      $set: { tokenHash, updatedAt: now },
      $setOnInsert: { clerkUserId, createdAt: now },
    },
    { upsert: true }
  );
  return token;
}

/**
 * Authenticate an incoming Apps Script request carrying `Authorization: Bearer <typrToken>`.
 * Resolves user via MongoDB hash index and verifies against Clerk privateMetadata.
 */
export async function verifyTyprBearerToken(
  bearerToken: string
): Promise<string | null> {
  const trimmed = bearerToken.trim();
  if (!trimmed || trimmed.length < 16) return null;

  const tokenHash = hashTyprToken(trimmed);
  const { users } = await getCollections();
  const userDoc = await users.findOne({ tokenHash });
  if (!userDoc) return null;

  // Cross-verify against Clerk privateMetadata as source of truth
  const client = await clerkClient();
  try {
    const clerkUser = await client.users.getUser(userDoc.clerkUserId);
    const metaToken = (
      clerkUser.privateMetadata as { typrToken?: unknown } | null
    )?.typrToken;
    if (
      typeof metaToken !== "string" ||
      !timingSafeEqualStr(metaToken, trimmed)
    ) {
      return null;
    }
    return userDoc.clerkUserId;
  } catch {
    return null;
  }
}

export function getPublicUrl(): string {
  const raw =
    process.env.PUBLIC_URL ||
    process.env.NEXT_PUBLIC_APP_URL ||
    "https://typr.kjt.lol";
  return raw.replace(/\/+$/, "");
}
