import { Suspense } from "react";
import { redirect } from "next/navigation";
import { auth } from "@clerk/nextjs/server";
import { OnboardingWizard } from "@/components/OnboardingWizard";
import { ensureUserTyprToken, getPublicUrl } from "@/lib/clerk-token";
import { getCollections } from "@/lib/mongo";

async function OnboardingContent() {
  const { userId } = await auth();
  if (!userId) {
    redirect("/");
  }

  const [typrToken, collections] = await Promise.all([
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
    <OnboardingWizard
      initialPublicUrl={getPublicUrl()}
      initialTyprToken={typrToken}
      initialConnected={Boolean(tokenDoc)}
      initialIsFresh={isFresh}
      initialUpdatedAt={tokenDoc?.updatedAt?.toISOString() ?? null}
    />
  );
}

export default function OnboardingPage() {
  return (
    <Suspense
      fallback={
        <div className="mx-auto max-w-3xl px-4 py-16 text-sm text-muted-foreground">
          Preparing your Google Apps Script setup…
        </div>
      }
    >
      <OnboardingContent />
    </Suspense>
  );
}
