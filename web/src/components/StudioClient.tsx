"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  ExternalLink,
  FileText,
  Loader2,
  Pause,
  Play,
  Sparkles,
  Square,
  Trash2,
} from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/reui/alert";
import { Badge } from "@/components/reui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { HistoryPreview } from "@/components/HistoryPreview";
import { formatDuration } from "@/lib/codec-v2";
import type { JobMetrics, JobStatus } from "@/lib/mongo";

interface GenProgress {
  phase: string;
  message: string;
  percent: number;
  candidateIndex: number;
  candidateTotal: number;
  elapsedSec: number;
  etaSec: number | null;
}

interface FillPlanSummary {
  textSlots: number;
  tableCellSlots: number;
  newTables: number;
  addedTableRows: number;
  styleOnlyUpdates: number;
  totalCharsToType: number;
}

interface JobSummary {
  id: string;
  fromDocUrl: string;
  fromDocId: string;
  fromDocTitle: string;
  templateDocUrl?: string | null;
  templateDocTitle?: string | null;
  fillPlanSummary?: FillPlanSummary | null;
  toDocUrl: string;
  toDocId: string;
  toDocTitle: string;
  status: JobStatus;
  eventsV2?: string | null;
  metrics?: JobMetrics | null;
  eta: {
    totalDurationSec: number;
    startedAt?: string;
    estimatedFinishAt?: string;
    remainingSec?: number;
  };
  progress: {
    currentOpIndex: number;
    totalOps: number;
    charsTyped: number;
    totalChars: number;
    lastSyncedAt?: string;
    waitingForToken?: boolean;
  };
  genProgress?: GenProgress | null;
  error?: string | null;
  createdAt: string;
  updatedAt: string;
}

interface StudioClientProps {
  initialConnected: boolean;
  initialIsFresh: boolean;
  initialUpdatedAt: string | null;
}

function statusBadgeVariant(status: JobStatus) {
  switch (status) {
    case "completed":
      return "success-light" as const;
    case "typing":
      return "info-light" as const;
    case "paused":
      return "warning-light" as const;
    case "ready":
      return "primary-light" as const;
    case "generating":
      return "warning-light" as const;
    case "failed":
      return "destructive-light" as const;
    default:
      return "secondary" as const;
  }
}

function statusLabel(status: JobStatus): string {
  switch (status) {
    case "generating":
      return "Generating history…";
    case "ready":
      return "Ready to preview";
    case "typing":
      return "Typing in background";
    case "paused":
      return "Paused";
    case "completed":
      return "Finished";
    case "cancelled":
      return "Stopped";
    case "failed":
      return "Failed";
  }
}

export function StudioClient({
  initialConnected,
  initialIsFresh,
  initialUpdatedAt,
}: StudioClientProps) {
  const [fromDocUrl, setFromDocUrl] = useState("");
  const [templateDocUrl, setTemplateDocUrl] = useState("");
  const [connected, setConnected] = useState(initialConnected);
  const [isFresh, setIsFresh] = useState(initialIsFresh);
  const [tokenUpdatedAt, setTokenUpdatedAt] = useState<string | null>(
    initialUpdatedAt
  );

  const [submitting, setSubmitting] = useState(false);
  const [genError, setGenError] = useState<string | null>(null);

  // Target doc prompt is only shown AFTER user clicks "Start Typr in Background" on a ready history
  const [showTargetPrompt, setShowTargetPrompt] = useState(false);
  const [toDocUrl, setToDocUrl] = useState("");
  const [startingBg, setStartingBg] = useState(false);
  const [typingActionBusy, setTypingActionBusy] = useState(false);
  const [typingActionError, setTypingActionError] = useState<string | null>(null);
  const [startError, setStartError] = useState<string | null>(null);
  const [targetNotEmpty, setTargetNotEmpty] = useState(false);
  const [templateMismatch, setTemplateMismatch] = useState(false);

  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [activeJob, setActiveJob] = useState<JobSummary | null>(null);

  const fetchJobList = useCallback(async () => {
    const res = await fetch("/api/jobs", { cache: "no-store" });
    if (!res.ok) return;
    const data = (await res.json()) as { jobs: JobSummary[] };
    setJobs(data.jobs);
  }, []);

  const fetchJobDetail = useCallback(async (id: string) => {
    const res = await fetch(`/api/jobs/${id}`, { cache: "no-store" });
    if (!res.ok) return null;
    const job = (await res.json()) as JobSummary;
    setActiveJob(job);
    return job;
  }, []);

  // Initial load of recent jobs + refresh token status
  useEffect(() => {
    void (async () => {
      await fetchJobList();
      const tRes = await fetch("/api/token/status", { cache: "no-store" });
      if (tRes.ok) {
        const td = (await tRes.json()) as {
          connected: boolean;
          isFresh: boolean;
          updatedAt: string | null;
        };
        setConnected(td.connected);
        setIsFresh(td.isFresh);
        setTokenUpdatedAt(td.updatedAt);
      }
    })();
  }, [fetchJobList]);

  // Poll active job while generating or typing in background
  useEffect(() => {
    if (
      !activeJob ||
      (activeJob.status !== "generating" && activeJob.status !== "typing")
    ) {
      return;
    }
    const timer = setInterval(() => {
      void fetchJobDetail(activeJob.id);
      void fetchJobList();
    }, 1500);
    return () => clearInterval(timer);
  }, [activeJob, fetchJobDetail, fetchJobList]);

  function selectJob(jobId: string) {
    setShowTargetPrompt(false);
    setStartError(null);
    setTypingActionError(null);
    setTargetNotEmpty(false);
    void fetchJobDetail(jobId).then((detail) => {
      if (detail) setToDocUrl(detail.toDocUrl || "");
    });
  }

  async function handleGenerate() {
    setGenError(null);
    setShowTargetPrompt(false);
    setStartError(null);
    setTargetNotEmpty(false);
    setSubmitting(true);
    try {
      const res = await fetch("/api/jobs/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fromDocUrl,
          templateDocUrl: templateDocUrl.trim() || undefined,
          bestOf: 4,
        }),
      });
      const data = (await res.json()) as {
        id?: string;
        error?: string;
      };
      if (!res.ok) {
        setGenError(data.error || "Could not start generation.");
        return;
      }
      if (data.id) {
        setToDocUrl("");
        await fetchJobDetail(data.id);
        await fetchJobList();
      }
    } catch {
      setGenError("Network error while contacting Typr server.");
    } finally {
      setSubmitting(false);
    }
  }

  function handleOpenTargetPrompt() {
    if (!activeJob) return;
    setToDocUrl(activeJob.toDocUrl || "");
    setStartError(null);
    setTargetNotEmpty(false);
    setTemplateMismatch(false);
    setShowTargetPrompt(true);
  }

  async function handleStartBackground(allowNonEmptyTarget = false) {
    if (!activeJob) return;
    setStartError(null);
    setTargetNotEmpty(false);
    setTemplateMismatch(false);
    setStartingBg(true);
    try {
      const res = await fetch(`/api/jobs/${activeJob.id}/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          toDocUrl,
          allowNonEmptyTarget,
        }),
      });
      const data = (await res.json()) as {
        error?: string;
        targetNotEmpty?: boolean;
        templateMismatch?: boolean;
      };
      if (!res.ok) {
        if (data.targetNotEmpty) setTargetNotEmpty(true);
        if (data.templateMismatch) setTemplateMismatch(true);
        setStartError(data.error || "Failed to start background typing.");
        return;
      }
      setShowTargetPrompt(false);
      await fetchJobDetail(activeJob.id);
      await fetchJobList();
    } catch {
      setStartError("Network error while starting background typing.");
    } finally {
      setStartingBg(false);
    }
  }

  async function handlePauseTyping(jobId: string) {
    setTypingActionError(null);
    setTypingActionBusy(true);
    try {
      const res = await fetch(`/api/jobs/${jobId}/pause`, { method: "POST" });
      if (res.ok) {
        await fetchJobDetail(jobId);
        await fetchJobList();
      } else {
        const data = (await res.json().catch(() => ({}))) as { error?: string };
        setTypingActionError(data.error || "Could not pause typing.");
      }
    } finally {
      setTypingActionBusy(false);
    }
  }

  async function handleResumeTyping(jobId: string) {
    setTypingActionError(null);
    setTypingActionBusy(true);
    try {
      const res = await fetch(`/api/jobs/${jobId}/resume`, { method: "POST" });
      if (res.ok) {
        await fetchJobDetail(jobId);
        await fetchJobList();
      } else {
        const data = (await res.json().catch(() => ({}))) as { error?: string };
        setTypingActionError(data.error || "Could not resume typing.");
      }
    } finally {
      setTypingActionBusy(false);
    }
  }

  async function handleStopTyping(jobId: string) {
    setTypingActionError(null);
    setTypingActionBusy(true);
    try {
      const res = await fetch(`/api/jobs/${jobId}/stop`, { method: "POST" });
      if (res.ok) {
        await fetchJobDetail(jobId);
        await fetchJobList();
      } else {
        const data = (await res.json().catch(() => ({}))) as { error?: string };
        setTypingActionError(data.error || "Could not stop typing.");
      }
    } finally {
      setTypingActionBusy(false);
    }
  }

  async function handleCancelOrDelete(jobId: string) {
    const res = await fetch(`/api/jobs/${jobId}`, { method: "DELETE" });
    if (res.ok) {
      if (activeJob?.id === jobId) {
        const data = (await res.json()) as { deleted?: boolean };
        if (data.deleted) {
          setActiveJob(null);
          setShowTargetPrompt(false);
        } else {
          await fetchJobDetail(jobId);
        }
      }
      await fetchJobList();
    }
  }

  const typingProgressPct =
    activeJob && activeJob.progress.totalOps > 0
      ? Math.min(
          100,
          Math.round(
            (activeJob.progress.currentOpIndex / activeJob.progress.totalOps) *
              100
          )
        )
      : 0;

  const genProgress = activeJob?.genProgress ?? null;
  const genPct = Math.round(genProgress?.percent ?? 2);

  return (
    <div className="mx-auto max-w-4xl space-y-8 px-4 py-8 sm:px-6 sm:py-10">
      {/* Header + Google Token Health */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-foreground sm:text-[28px]">
            Typr Studio
          </h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Generate a human writing process from a finished Google Doc, preview
            it, then choose a target doc to type into in the background.
          </p>
        </div>

        <Link
          href="/onboarding"
          className="inline-flex items-center gap-2 self-start rounded-full border border-border bg-card px-3 py-1.5 text-xs font-medium text-foreground transition-colors hover:bg-muted sm:self-auto"
        >
          <span
            className={`size-2 rounded-full ${
              connected && isFresh
                ? "bg-success"
                : connected
                  ? "bg-warning"
                  : "bg-destructive"
            }`}
          />
          <span>
            {connected && isFresh
              ? "Google Docs Connected"
              : connected
                ? "Token Expiring — Check Script"
                : "Connect Apps Script"}
          </span>
        </Link>
      </div>

      {!connected ? (
        <Alert variant="warning">
          <AlertCircle className="size-4" />
          <AlertTitle>Google Apps Script not connected yet</AlertTitle>
          <AlertDescription>
            Complete the 2-minute{" "}
            <Link
              href="/onboarding"
              className="font-medium text-foreground underline underline-offset-4"
            >
              Apps Script setup
            </Link>{" "}
            so Typr can read your source document and type into your target
            document.
          </AlertDescription>
        </Alert>
      ) : null}

      {/* Step 1: Source & Optional Template Document Input */}
      <Card className="border-border/80 shadow-xs">
        <CardHeader className="pb-4">
          <CardTitle className="text-base">Source Documents</CardTitle>
          <CardDescription>
            Paste your filled Google Doc. Optionally add a blank Template Doc to
            diff &amp; generate only the missing sections (including inside
            tables), preserving all text styles, colors, lists, and tables.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="from-doc">From Doc (filled document)</Label>
            <Input
              id="from-doc"
              type="url"
              placeholder="https://docs.google.com/document/d/.../edit"
              value={fromDocUrl}
              onChange={(e) => setFromDocUrl(e.target.value)}
              disabled={submitting}
            />
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="template-doc">
              Template Doc{" "}
              <span className="font-normal text-muted-foreground">
                (optional — empty/starter version)
              </span>
            </Label>
            <Input
              id="template-doc"
              type="url"
              placeholder="https://docs.google.com/document/d/.../edit (leave blank for full doc)"
              value={templateDocUrl}
              onChange={(e) => setTemplateDocUrl(e.target.value)}
              disabled={submitting}
            />
            <p className="text-xs text-muted-foreground">
              If set, Typr only generates what&apos;s missing compared to the
              Template Doc. The target doc you type into must match the Template
              Doc exactly.
            </p>
          </div>

          {genError ? (
            <Alert variant="destructive">
              <AlertCircle className="size-4" />
              <AlertTitle>Action needed</AlertTitle>
              <AlertDescription>{genError}</AlertDescription>
            </Alert>
          ) : null}

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <p className="text-xs text-muted-foreground">
              {tokenUpdatedAt
                ? `Last OAuth sync: ${new Date(tokenUpdatedAt).toLocaleTimeString()}`
                : "Uses your personal Apps Script OAuth token."}
            </p>
            <Button
              type="button"
              onClick={handleGenerate}
              disabled={submitting || !fromDocUrl.trim()}
              className="gap-2"
            >
              {submitting ? (
                <>
                  <Loader2 className="size-4 animate-spin" />
                  <span>Starting…</span>
                </>
              ) : (
                <>
                  <Sparkles className="size-4" />
                  <span>Generate Typr History</span>
                </>
              )}
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* Active Job: Live Generation Progress / Preview / Deferred Target Doc / Background Typing */}
      {activeJob ? (
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2.5">
              <h2 className="text-lg font-semibold tracking-tight text-foreground">
                {activeJob.toDocTitle
                  ? `${activeJob.fromDocTitle} → ${activeJob.toDocTitle}`
                  : activeJob.fromDocTitle}
              </h2>
              <Badge
                variant={statusBadgeVariant(activeJob.status)}
                radius="full"
              >
                {statusLabel(activeJob.status)}
              </Badge>
            </div>

            {activeJob.toDocUrl ? (
              <a
                href={activeJob.toDocUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline"
              >
                <span>Open Target Doc</span>
                <ExternalLink className="size-3.5" />
              </a>
            ) : null}
          </div>

          {/* Live Generation Progress Bar + ETA */}
          {activeJob.status === "generating" ? (
            <Card className="border-border/80 shadow-xs">
              <CardContent className="space-y-4 py-6">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <Loader2 className="size-4 shrink-0 animate-spin text-primary" />
                    <span className="text-sm font-medium text-foreground">
                      {genProgress?.message ||
                        "Starting Typr model worker…"}
                    </span>
                  </div>
                  <div className="flex items-center gap-3 font-mono text-xs tabular-nums text-muted-foreground">
                    {genProgress?.etaSec !== null &&
                    genProgress?.etaSec !== undefined ? (
                      <span>
                        ETA ~{formatDuration(genProgress.etaSec)} remaining
                      </span>
                    ) : (
                      <span>Estimating ETA…</span>
                    )}
                    <span className="font-medium text-foreground">
                      {genPct}%
                    </span>
                  </div>
                </div>

                <Progress value={genPct} />

                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
                  <span>
                    {activeJob.progress.totalChars.toLocaleString()} source
                    characters
                    {genProgress?.candidateTotal
                      ? ` · evaluating ${genProgress.candidateTotal} human drafts`
                      : ""}
                  </span>
                  {genProgress?.elapsedSec ? (
                    <span className="font-mono tabular-nums">
                      Elapsed {formatDuration(genProgress.elapsedSec)}
                    </span>
                  ) : null}
                </div>
              </CardContent>
            </Card>
          ) : null}

          {activeJob.status === "failed" && activeJob.error ? (
            <Alert variant="destructive">
              <AlertCircle className="size-4" />
              <AlertTitle>Job failed</AlertTitle>
              <AlertDescription>{activeJob.error}</AlertDescription>
            </Alert>
          ) : null}

          {/* Background Typing Progress & Live ETA */}
          {activeJob.status === "typing" ||
          activeJob.status === "paused" ||
          activeJob.status === "completed" ? (
            <Card className="border-border/80 shadow-xs">
              <CardContent className="space-y-4 pt-6">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    {activeJob.status === "completed" ? (
                      <CheckCircle2 className="size-4 text-success" />
                    ) : activeJob.status === "paused" ? (
                      <Pause className="size-4 text-warning" />
                    ) : (
                      <Clock className="size-4 text-primary" />
                    )}
                    <span className="text-sm font-medium text-foreground">
                      {activeJob.status === "completed"
                        ? "Completed writing into Google Docs"
                        : activeJob.status === "paused"
                          ? `Paused — ${formatDuration(activeJob.eta.remainingSec ?? 0)} remaining`
                          : activeJob.progress.waitingForToken
                            ? "Paused — waiting for Apps Script OAuth refresh…"
                            : `ETA: ${formatDuration(activeJob.eta.remainingSec ?? 0)} remaining`}
                    </span>
                  </div>
                  <div className="flex items-center gap-3 font-mono text-xs tabular-nums text-muted-foreground">
                    {activeJob.status === "typing" &&
                    activeJob.eta.estimatedFinishAt ? (
                      <span>
                        Est. finish{" "}
                        {new Date(
                          activeJob.eta.estimatedFinishAt
                        ).toLocaleTimeString([], {
                          hour: "numeric",
                          minute: "2-digit",
                        })}
                      </span>
                    ) : null}
                    <span>{typingProgressPct}%</span>
                  </div>
                </div>

                <Progress
                  value={
                    activeJob.status === "completed" ? 100 : typingProgressPct
                  }
                />

                <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-muted-foreground">
                  <span className="font-mono tabular-nums">
                    {activeJob.progress.charsTyped.toLocaleString()} /{" "}
                    {activeJob.progress.totalChars.toLocaleString()} chars typed
                    ({activeJob.progress.currentOpIndex.toLocaleString()} /{" "}
                    {activeJob.progress.totalOps.toLocaleString()} ops)
                  </span>

                  {activeJob.status === "typing" ? (
                    <div className="flex items-center gap-2">
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        disabled={typingActionBusy}
                        onClick={() => void handlePauseTyping(activeJob.id)}
                        className="h-7 gap-1.5 text-xs"
                      >
                        <Pause className="size-3" />
                        <span>Pause Typing</span>
                      </Button>
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        disabled={typingActionBusy}
                        onClick={() => void handleStopTyping(activeJob.id)}
                        className="h-7 gap-1.5 text-xs text-destructive hover:text-destructive"
                      >
                        <Square className="size-3" />
                        <span>Stop Typing</span>
                      </Button>
                    </div>
                  ) : activeJob.status === "paused" ? (
                    <div className="flex items-center gap-2">
                      <Button
                        type="button"
                        size="sm"
                        disabled={typingActionBusy}
                        onClick={() => void handleResumeTyping(activeJob.id)}
                        className="h-7 gap-1.5 text-xs"
                      >
                        <Play className="size-3" />
                        <span>Resume Typing</span>
                      </Button>
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        disabled={typingActionBusy}
                        onClick={() => void handleStopTyping(activeJob.id)}
                        className="h-7 gap-1.5 text-xs text-destructive hover:text-destructive"
                      >
                        <Square className="size-3" />
                        <span>Stop Typing</span>
                      </Button>
                    </div>
                  ) : null}
                </div>

                {typingActionError ? (
                  <Alert variant="destructive">
                    <AlertCircle className="size-4" />
                    <AlertDescription>{typingActionError}</AlertDescription>
                  </Alert>
                ) : null}
              </CardContent>
            </Card>
          ) : null}

          {/* Ready Action Bar: Deferred Target Doc Prompt on Click */}
          {activeJob.status === "ready" || activeJob.status === "cancelled" ? (
            <Card className="border-primary/25 bg-accent/35 shadow-xs">
              <CardContent className="space-y-4 py-4">
                <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
                  <div className="space-y-0.5">
                    <div className="flex items-center gap-2 text-sm font-medium text-foreground">
                      <Clock className="size-4 text-primary" />
                      <span>
                        Estimated background typing ETA:{" "}
                        <span className="font-mono tabular-nums">
                          {formatDuration(activeJob.eta.totalDurationSec)}
                        </span>
                      </span>
                    </div>
                    <p className="text-xs text-muted-foreground">
                      {activeJob.templateDocTitle ? (
                        <>
                          Template diff from{" "}
                          <span className="font-medium text-foreground">
                            {activeJob.templateDocTitle}
                          </span>
                          {activeJob.fillPlanSummary ? (
                            <>
                              {" · "}
                              {activeJob.fillPlanSummary.textSlots} missing{" "}
                              {activeJob.fillPlanSummary.textSlots === 1
                                ? "section"
                                : "sections"}
                              {activeJob.fillPlanSummary.tableCellSlots > 0
                                ? ` (${activeJob.fillPlanSummary.tableCellSlots} table ${activeJob.fillPlanSummary.tableCellSlots === 1 ? "cell" : "cells"})`
                                : ""}
                              {activeJob.fillPlanSummary.newTables > 0
                                ? ` + ${activeJob.fillPlanSummary.newTables} new ${activeJob.fillPlanSummary.newTables === 1 ? "table" : "tables"}`
                                : ""}
                            </>
                          ) : null}
                          . Target doc must match the Template Doc exactly.
                        </>
                      ) : (
                        <>
                          Preview the writing history below. When ready, click
                          to choose an empty Google Doc and start typing in the
                          background (formatting &amp; tables preserved).
                        </>
                      )}
                    </p>
                  </div>

                  {!showTargetPrompt ? (
                    <Button
                      type="button"
                      onClick={handleOpenTargetPrompt}
                      className="shrink-0 gap-2"
                    >
                      <Play className="size-4" />
                      <span>Start Typr in Background</span>
                    </Button>
                  ) : null}
                </div>

                {showTargetPrompt ? (
                  <div className="space-y-3 rounded-xl border border-border bg-card p-4">
                    <div className="space-y-2">
                      <Label htmlFor="to-doc">
                        {activeJob.templateDocTitle
                          ? `Target Google Doc (must match "${activeJob.templateDocTitle}" exactly)`
                          : "Target Google Doc (empty document to type into)"}
                      </Label>
                      <Input
                        id="to-doc"
                        type="url"
                        placeholder="https://docs.google.com/document/d/.../edit"
                        value={toDocUrl}
                        onChange={(e) => setToDocUrl(e.target.value)}
                        disabled={startingBg}
                        autoFocus
                      />
                      {activeJob.templateDocTitle ? (
                        <p className="text-xs text-muted-foreground">
                          Can be a separate copy of your Template Doc (e.g. File
                          → Make a copy), as long as its text and tables match
                          the template identically.
                        </p>
                      ) : null}
                    </div>

                    {startError ? (
                      <Alert
                        variant={targetNotEmpty ? "warning" : "destructive"}
                      >
                        <AlertCircle className="size-4" />
                        <AlertTitle>
                          {templateMismatch
                            ? "Target document does not match Template Doc"
                            : targetNotEmpty
                              ? "Target document is not empty"
                              : "Could not start typing"}
                        </AlertTitle>
                        <AlertDescription className="space-y-2">
                          <p>{startError}</p>
                          {targetNotEmpty && !templateMismatch ? (
                            <Button
                              type="button"
                              size="sm"
                              variant="outline"
                              onClick={() => handleStartBackground(true)}
                              disabled={startingBg}
                            >
                              Type anyway
                            </Button>
                          ) : null}
                        </AlertDescription>
                      </Alert>
                    ) : null}

                    <div className="flex items-center justify-end gap-2">
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={() => {
                          setShowTargetPrompt(false);
                          setStartError(null);
                          setTargetNotEmpty(false);
                        }}
                        disabled={startingBg}
                      >
                        Cancel
                      </Button>
                      <Button
                        type="button"
                        size="sm"
                        onClick={() => handleStartBackground(false)}
                        disabled={startingBg || !toDocUrl.trim()}
                        className="gap-1.5"
                      >
                        {startingBg ? (
                          <>
                            <Loader2 className="size-3.5 animate-spin" />
                            <span>Starting…</span>
                          </>
                        ) : (
                          <>
                            <Play className="size-3.5" />
                            <span>Begin Typing in Background</span>
                          </>
                        )}
                      </Button>
                    </div>
                  </div>
                ) : null}
              </CardContent>
            </Card>
          ) : null}

          {/* Signature Live Manuscript Preview */}
          {activeJob.eventsV2 ? (
            <HistoryPreview
              eventsV2={activeJob.eventsV2}
              metrics={activeJob.metrics}
              totalDurationSec={activeJob.eta.totalDurationSec}
              title={activeJob.fromDocTitle}
            />
          ) : null}
        </section>
      ) : null}

      {/* Recent Jobs */}
      {jobs.length > 0 ? (
        <section className="space-y-3">
          <h2 className="text-sm font-medium text-muted-foreground">
            Recent Sessions
          </h2>
          <div className="divide-y divide-border overflow-hidden rounded-xl border border-border bg-card">
            {jobs.map((job) => (
              <div
                key={job.id}
                className={`flex items-center justify-between gap-3 px-4 py-3 transition-colors ${
                  activeJob?.id === job.id ? "bg-accent/30" : "hover:bg-muted/40"
                }`}
              >
                <button
                  type="button"
                  onClick={() => selectJob(job.id)}
                  className="flex min-w-0 flex-1 items-center gap-3 text-left"
                >
                  <FileText className="size-4 shrink-0 text-muted-foreground" />
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm font-medium text-foreground">
                      {job.toDocTitle
                        ? `${job.fromDocTitle} → ${job.toDocTitle}`
                        : job.fromDocTitle}
                    </p>
                    <p className="mt-0.5 font-mono text-xs tabular-nums text-muted-foreground">
                      {job.eta.totalDurationSec > 0
                        ? `ETA ${formatDuration(
                            job.status === "typing" || job.status === "paused"
                              ? (job.eta.remainingSec ??
                                  job.eta.totalDurationSec)
                              : job.eta.totalDurationSec
                          )}`
                        : "Generating…"}
                      {" · "}
                      {new Date(job.createdAt).toLocaleString([], {
                        month: "short",
                        day: "numeric",
                        hour: "numeric",
                        minute: "2-digit",
                      })}
                    </p>
                  </div>
                </button>

                <div className="flex items-center gap-2">
                  <Badge variant={statusBadgeVariant(job.status)} radius="full">
                    {statusLabel(job.status)}
                  </Badge>
                  {job.status !== "typing" ? (
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      aria-label="Delete session"
                      onClick={() => void handleCancelOrDelete(job.id)}
                      className="h-7 w-7 p-0 text-muted-foreground hover:text-destructive"
                    >
                      <Trash2 className="size-3.5" />
                    </Button>
                  ) : null}
                </div>
              </div>
            ))}
          </div>
        </section>
      ) : null}
    </div>
  );
}
