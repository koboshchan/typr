"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  ArrowRight,
  Check,
  CheckCircle2,
  Clock,
  ExternalLink,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/reui/alert";
import { Badge } from "@/components/reui/badge";
import {
  Stepper,
  StepperContent,
  StepperIndicator,
  StepperItem,
  StepperNav,
  StepperPanel,
  StepperSeparator,
  StepperTitle,
  StepperTrigger,
} from "@/components/reui/stepper";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { CopyCodeBlock } from "@/components/CopyCodeBlock";

interface OnboardingWizardProps {
  initialPublicUrl: string;
  initialTyprToken: string;
  initialConnected: boolean;
  initialIsFresh: boolean;
  initialUpdatedAt: string | null;
}

const APPS_SCRIPT_MANIFEST = `{
  "timeZone": "America/Vancouver",
  "dependencies": {
    "enabledAdvancedServices": [
      {
        "userSymbol": "Docs",
        "version": "v1",
        "serviceId": "docs"
      }
    ]
  },
  "exceptionLogging": "STACKDRIVER",
  "runtimeVersion": "V8",
  "oauthScopes": [
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/script.external_request"
  ]
}`;

const STEPS = [
  { step: 1, title: "Manifest" },
  { step: 2, title: "Script" },
  { step: 3, title: "Authorize" },
  { step: 4, title: "30m Trigger" },
];

export function OnboardingWizard({
  initialPublicUrl,
  initialTyprToken,
  initialConnected,
  initialIsFresh,
  initialUpdatedAt,
}: OnboardingWizardProps) {
  const [activeStep, setActiveStep] = useState(1);
  const [isMac, setIsMac] = useState(false);
  const [publicUrl] = useState(initialPublicUrl);
  const [typrToken, setTyprToken] = useState(initialTyprToken);
  const [connected, setConnected] = useState(initialConnected);
  const [isFresh, setIsFresh] = useState(initialIsFresh);
  const [updatedAt, setUpdatedAt] = useState<string | null>(initialUpdatedAt);
  const [rotating, setRotating] = useState(false);

  useEffect(() => {
    const platform =
      (
        navigator as Navigator & {
          userAgentData?: { platform?: string };
        }
      ).userAgentData?.platform ||
      navigator.platform ||
      navigator.userAgent ||
      "";
    setIsMac(/mac|iphone|ipad|ipod/i.test(platform));
  }, []);

  // Poll token connection status so step 3 lights up immediately once user runs pushAccessToken()
  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const res = await fetch("/api/token/status", { cache: "no-store" });
        if (!res.ok || !alive) return;
        const data = (await res.json()) as {
          connected: boolean;
          isFresh: boolean;
          updatedAt: string | null;
        };
        setConnected(data.connected);
        setIsFresh(data.isFresh);
        setUpdatedAt(data.updatedAt);
      } catch {
        // Ignore transient poll error
      }
    };
    const timer = setInterval(poll, 3000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);

  async function handleRotateToken() {
    setRotating(true);
    try {
      const res = await fetch("/api/token/status", { method: "POST" });
      if (res.ok) {
        const data = (await res.json()) as { typrToken: string };
        setTyprToken(data.typrToken);
      }
    } finally {
      setRotating(false);
    }
  }

  const codeGs = `function pushAccessToken() {
  const token = ScriptApp.getOAuthToken();

  UrlFetchApp.fetch('${publicUrl}/api/token', {
    method: 'post',
    contentType: 'application/json',
    headers: {
      Authorization: 'Bearer ${typrToken}'
    },
    payload: JSON.stringify({
      access_token: token,
      expires_in: 3600
    })
  });
}`;

  const saveShortcut = isMac ? "⌘ + S" : "Ctrl + S";

  return (
    <div className="mx-auto max-w-3xl px-4 py-10 sm:px-6">
      <div className="mb-8 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
            Google Docs Access
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-foreground sm:text-3xl">
            Connect Google Apps Script
          </h1>
          <p className="mt-1.5 text-sm text-muted-foreground">
            Give Typr read &amp; write access to your Google Docs via a small
            script in your own Google account.
          </p>
        </div>

        <Badge
          variant={connected && isFresh ? "success-light" : "warning-light"}
          size="lg"
          radius="full"
          className="self-start sm:self-auto"
        >
          {connected && isFresh ? (
            <>
              <CheckCircle2 className="size-3.5" />
              <span>Token Connected</span>
            </>
          ) : connected ? (
            <>
              <Clock className="size-3.5" />
              <span>Token Expired — Run Again</span>
            </>
          ) : (
            <>
              <Clock className="size-3.5" />
              <span>Waiting for First Push</span>
            </>
          )}
        </Badge>
      </div>

      <Card className="border-border/80 shadow-xs">
        <CardContent className="pt-6">
          <Stepper
            value={activeStep}
            onValueChange={setActiveStep}
            indicators={{
              completed: <Check className="size-3.5" />,
            }}
            className="space-y-6"
          >
            <StepperNav className="gap-2">
              {STEPS.map((item, idx) => (
                <StepperItem
                  key={item.step}
                  step={item.step}
                  completed={item.step < activeStep || (item.step === 3 && connected && isFresh)}
                  className="flex-1"
                >
                  <StepperTrigger className="flex items-center gap-2 text-left">
                    <StepperIndicator>{item.step}</StepperIndicator>
                    <StepperTitle className="hidden text-xs font-medium sm:inline">
                      {item.title}
                    </StepperTitle>
                  </StepperTrigger>
                  {idx < STEPS.length - 1 ? <StepperSeparator /> : null}
                </StepperItem>
              ))}
            </StepperNav>

            <StepperPanel>
              {/* Step 1: Manifest */}
              <StepperContent value={1} className="space-y-5">
                <CardHeader className="p-0">
                  <CardTitle className="text-lg">
                    1. Enable &amp; configure <code className="font-mono text-base">appsscript.json</code>
                  </CardTitle>
                  <CardDescription>
                    Open Google Apps Script, create a new project, go to{" "}
                    <strong className="font-medium text-foreground">
                      Project Settings
                    </strong>
                    , and enable{" "}
                    <strong className="font-medium text-foreground">
                      Show &ldquo;appsscript.json&rdquo; manifest file in editor
                    </strong>
                    .
                  </CardDescription>
                </CardHeader>

                <div>
                  <a
                    href="https://script.google.com/home/projects/create"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 text-sm font-medium text-primary hover:underline"
                  >
                    <span>Open script.google.com</span>
                    <ExternalLink className="size-3.5" />
                  </a>
                </div>

                <CopyCodeBlock
                  filename="appsscript.json"
                  language="JSON"
                  code={APPS_SCRIPT_MANIFEST}
                />

                <div className="flex justify-end pt-2">
                  <Button onClick={() => setActiveStep(2)} className="gap-1.5">
                    <span>Next: Paste Code.gs</span>
                    <ArrowRight className="size-4" />
                  </Button>
                </div>
              </StepperContent>

              {/* Step 2: Code.gs */}
              <StepperContent value={2} className="space-y-5">
                <CardHeader className="p-0">
                  <CardTitle className="text-lg">
                    2. Add <code className="font-mono text-base">pushAccessToken()</code> in{" "}
                    <code className="font-mono text-base">Code.gs</code>
                  </CardTitle>
                  <CardDescription>
                    Your personal Typr token (stored in Clerk private metadata)
                    and server URL (<span className="font-mono">{publicUrl}</span>
                    ) are pre-filled below.
                  </CardDescription>
                </CardHeader>

                <CopyCodeBlock
                  filename="Code.gs"
                  language="Apps Script"
                  code={codeGs}
                />

                <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={handleRotateToken}
                    disabled={rotating}
                    className="gap-1.5 text-xs text-muted-foreground"
                  >
                    <RefreshCw
                      className={`size-3.5 ${rotating ? "animate-spin" : ""}`}
                    />
                    <span>Rotate personal token</span>
                  </Button>

                  <div className="flex items-center gap-2">
                    <Button
                      variant="outline"
                      onClick={() => setActiveStep(1)}
                    >
                      Back
                    </Button>
                    <Button onClick={() => setActiveStep(3)} className="gap-1.5">
                      <span>Next: Save &amp; Authorize</span>
                      <ArrowRight className="size-4" />
                    </Button>
                  </div>
                </div>
              </StepperContent>

              {/* Step 3: Save & Run Once */}
              <StepperContent value={3} className="space-y-5">
                <CardHeader className="p-0">
                  <CardTitle className="text-lg">
                    3. Save both files &amp; run once
                  </CardTitle>
                  <CardDescription>
                    Save both{" "}
                    <code className="font-mono text-foreground">appsscript.json</code>{" "}
                    and{" "}
                    <code className="font-mono text-foreground">Code.gs</code>{" "}
                    by pressing{" "}
                    <kbd className="rounded-md border border-border bg-muted px-1.5 py-0.5 font-mono text-xs font-medium text-foreground">
                      {saveShortcut}
                    </kbd>
                    , then click{" "}
                    <strong className="font-medium text-foreground">Run</strong>{" "}
                    on{" "}
                    <code className="font-mono text-foreground">
                      pushAccessToken
                    </code>{" "}
                    and approve the Google authorization prompt.
                  </CardDescription>
                </CardHeader>

                {connected && isFresh ? (
                  <Alert variant="success">
                    <ShieldCheck className="size-4" />
                    <AlertTitle>Google OAuth token received</AlertTitle>
                    <AlertDescription>
                      Last synced{" "}
                      {updatedAt
                        ? new Date(updatedAt).toLocaleTimeString()
                        : "just now"}
                      . Proceed to the final step to keep it refreshed
                      automatically every 30 minutes.
                    </AlertDescription>
                  </Alert>
                ) : (
                  <Alert variant="info">
                    <Clock className="size-4" />
                    <AlertTitle>Listening for your script</AlertTitle>
                    <AlertDescription>
                      This status updates automatically as soon as{" "}
                      <code className="font-mono">pushAccessToken()</code>{" "}
                      contacts <span className="font-mono">{publicUrl}/api/token</span>.
                    </AlertDescription>
                  </Alert>
                )}

                <div className="flex items-center justify-between pt-2">
                  <Button variant="outline" onClick={() => setActiveStep(2)}>
                    Back
                  </Button>
                  <Button onClick={() => setActiveStep(4)} className="gap-1.5">
                    <span>Next: Add 30-Minute Trigger</span>
                    <ArrowRight className="size-4" />
                  </Button>
                </div>
              </StepperContent>

              {/* Step 4: Trigger */}
              <StepperContent value={4} className="space-y-5">
                <CardHeader className="p-0">
                  <CardTitle className="text-lg">
                    4. Schedule the 30-minute refresh trigger
                  </CardTitle>
                  <CardDescription>
                    Google OAuth tokens expire after 60 minutes. Adding a
                    30-minute time-driven trigger lets long background typing
                    sessions run uninterrupted.
                  </CardDescription>
                </CardHeader>

                <div className="rounded-xl border border-border bg-muted/30 p-4">
                  <ol className="space-y-2.5 text-sm text-foreground">
                    <li className="flex items-baseline justify-between gap-4 border-b border-border/60 pb-2">
                      <span className="text-muted-foreground">Sidebar</span>
                      <span className="font-medium">
                        Triggers (clock icon) → Add Trigger
                      </span>
                    </li>
                    <li className="flex items-baseline justify-between gap-4 border-b border-border/60 pb-2">
                      <span className="text-muted-foreground">
                        Choose which function to run
                      </span>
                      <span className="font-mono text-xs font-medium">
                        pushAccessToken
                      </span>
                    </li>
                    <li className="flex items-baseline justify-between gap-4 border-b border-border/60 pb-2">
                      <span className="text-muted-foreground">
                        Choose which deployment should run
                      </span>
                      <span className="font-medium">Head</span>
                    </li>
                    <li className="flex items-baseline justify-between gap-4 border-b border-border/60 pb-2">
                      <span className="text-muted-foreground">
                        Select event source
                      </span>
                      <span className="font-medium">Time-driven</span>
                    </li>
                    <li className="flex items-baseline justify-between gap-4 border-b border-border/60 pb-2">
                      <span className="text-muted-foreground">
                        Select type of time based trigger
                      </span>
                      <span className="font-medium">Minutes timer</span>
                    </li>
                    <li className="flex items-baseline justify-between gap-4">
                      <span className="text-muted-foreground">
                        Select minute interval
                      </span>
                      <span className="font-medium">Every 30 minutes</span>
                    </li>
                  </ol>
                  <p className="mt-3 text-xs text-muted-foreground">
                    Click <strong className="text-foreground">Save</strong> in
                    Apps Script once all fields match.
                  </p>
                </div>

                <div className="flex items-center justify-between pt-2">
                  <Button variant="outline" onClick={() => setActiveStep(3)}>
                    Back
                  </Button>
                  <Button render={<Link href="/dashboard" />} className="gap-1.5">
                    <span>Open Typr Studio</span>
                    <ArrowRight className="size-4" />
                  </Button>
                </div>
              </StepperContent>
            </StepperPanel>
          </Stepper>
        </CardContent>
      </Card>
    </div>
  );
}
