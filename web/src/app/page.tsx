import { Suspense } from "react";
import { redirect } from "next/navigation";
import { auth } from "@clerk/nextjs/server";
import { SignInButton, SignUpButton } from "@clerk/nextjs";
import { ArrowRight, Clock, FileText, ShieldCheck } from "lucide-react";
import { Button } from "@/components/ui/button";
import { getCollections } from "@/lib/mongo";

async function HomeAuthGate() {
  const { userId } = await auth();
  if (userId) {
    try {
      const { googleTokens } = await getCollections();
      const tokenDoc = await googleTokens.findOne({ clerkUserId: userId });
      redirect(tokenDoc ? "/dashboard" : "/onboarding");
    } catch {
      redirect("/onboarding");
    }
  }

  return (
    <div className="mx-auto flex max-w-3xl flex-col items-center px-4 py-20 text-center sm:px-6 sm:py-28">
      <div className="inline-flex items-center gap-2 rounded-full border border-border bg-card px-3 py-1 text-xs font-medium text-muted-foreground">
        <span className="size-1.5 rounded-full bg-primary" />
        <span>RevTypr v4 · 100% Exact Replay</span>
      </div>

      <h1 className="mt-6 text-4xl font-semibold tracking-tight text-foreground sm:text-5xl">
        Natural human typing,
        <br />
        streamed straight to Google Docs.
      </h1>

      <p className="mt-5 max-w-xl text-base leading-relaxed text-muted-foreground">
        Connect your Google account via Apps Script, point Typr at a finished
        draft and an empty Google Doc, preview the generated keystroke history,
        and let it type in the background with a live ETA.
      </p>

      <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
        <SignUpButton mode="modal">
          <Button size="lg" className="gap-2 px-6">
            <span>Get Started</span>
            <ArrowRight className="size-4" />
          </Button>
        </SignUpButton>
        <SignInButton mode="modal">
          <Button variant="outline" size="lg" className="px-6">
            Sign In
          </Button>
        </SignInButton>
      </div>

      <div className="mt-16 grid w-full gap-4 text-left sm:grid-cols-3">
        <div className="rounded-2xl border border-border bg-card p-5">
          <ShieldCheck className="size-4 text-primary" />
          <h2 className="mt-3 text-sm font-semibold text-foreground">
            Your own Apps Script
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
            Refreshes your Google Docs OAuth token every 30 minutes under your
            own account.
          </p>
        </div>

        <div className="rounded-2xl border border-border bg-card p-5">
          <FileText className="size-4 text-primary" />
          <h2 className="mt-3 text-sm font-semibold text-foreground">
            Preview before typing
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
            Scrub through pauses, false starts, and mid-doc revisions at 1×–25×
            before committing.
          </p>
        </div>

        <div className="rounded-2xl border border-border bg-card p-5">
          <Clock className="size-4 text-primary" />
          <h2 className="mt-3 text-sm font-semibold text-foreground">
            Background typing + ETA
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
            Streams human bursts safely within Google Docs API limits while
            tracking live finish times.
          </p>
        </div>
      </div>
    </div>
  );
}

export default function HomePage() {
  return (
    <Suspense
      fallback={
        <div className="mx-auto max-w-3xl px-4 py-24 text-center text-sm text-muted-foreground">
          Loading Typr…
        </div>
      }
    >
      <HomeAuthGate />
    </Suspense>
  );
}
