import { Suspense } from "react";
import { redirect } from "next/navigation";
import { auth } from "@clerk/nextjs/server";
import { StudioClient } from "@/components/StudioClient";
import { ensureUserTyprToken } from "@/lib/clerk-token";
import { getCollections } from "@/lib/mongo";

async function DashboardContent() {
  const { userId } = await auth();
  if (!userId) {
    redirect("/");
  }

  const [, collections] = await Promise.all([
    ensureUserTyprToken(userId),
    getCollections(),
  ]);

  const tokenDoc = await collections.googleTokens.findOne({
    clerkUserId: userId,
  });

  const isFresh = Boolean(
    tokenDoc?.expiresAt && tokenDoc.expiresAt.getTime() > Date.now() + 30_000
  );

  return (
    <StudioClient
      initialConnected={Boolean(tokenDoc)}
      initialIsFresh={isFresh}
      initialUpdatedAt={tokenDoc?.updatedAt?.toISOString() ?? null}
    />
  );
}

export default function DashboardPage() {
  return (
    <Suspense
      fallback={
        <div className="mx-auto max-w-4xl px-4 py-16 text-sm text-muted-foreground">
          Loading Typr Studio…
        </div>
      }
    >
      <DashboardContent />
    </Suspense>
  );
}
