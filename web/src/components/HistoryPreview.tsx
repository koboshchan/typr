"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import { Badge } from "@/components/reui/badge";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import {
  EditorState,
  expandForPreview,
  formatDuration,
} from "@/lib/codec-v2";
import type { JobMetrics } from "@/lib/mongo";

interface HistoryPreviewProps {
  eventsV2: string;
  metrics?: JobMetrics | null;
  totalDurationSec: number;
  title?: string;
}

const SPEEDS = [1, 2, 5, 10, 25];

export function HistoryPreview({
  eventsV2,
  metrics,
  totalDurationSec,
  title,
}: HistoryPreviewProps) {
  const { steps, totalMs } = useMemo(() => expandForPreview(eventsV2), [eventsV2]);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(10);
  const [playheadMs, setPlayheadMs] = useState(0);
  const rafRef = useRef<number | null>(null);
  const lastFrameRef = useRef<number | null>(null);

  // Reset playhead when a new job's stream is selected
  useEffect(() => {
    setPlaying(false);
    setPlayheadMs(0);
  }, [eventsV2]);

  useEffect(() => {
    if (!playing) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      lastFrameRef.current = null;
      return;
    }

    const tick = (now: number) => {
      if (lastFrameRef.current === null) {
        lastFrameRef.current = now;
      }
      const dt = (now - lastFrameRef.current) * speed;
      lastFrameRef.current = now;

      setPlayheadMs((prev) => {
        const next = prev + dt;
        if (next >= totalMs) {
          setPlaying(false);
          return totalMs;
        }
        return next;
      });
      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      lastFrameRef.current = null;
    };
  }, [playing, speed, totalMs]);

  // Reconstruct document buffer and cursor position at playheadMs
  const { beforeCursor, afterCursor, stepCount } = useMemo(() => {
    const state = new EditorState();
    let applied = 0;
    for (let i = 0; i < steps.length; i++) {
      if (steps[i].atMs > playheadMs) break;
      state.apply(steps[i].op);
      applied = i + 1;
    }
    const before = state.chars.slice(0, state.cursor).join("");
    const after = state.chars.slice(state.cursor).join("");
    return {
      beforeCursor: before,
      afterCursor: after,
      stepCount: applied,
    };
  }, [steps, playheadMs]);

  const pct = totalMs > 0 ? Math.min(100, (playheadMs / totalMs) * 100) : 0;

  return (
    <div className="overflow-hidden rounded-2xl border border-border bg-card shadow-xs">
      {/* Studio toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border/80 bg-muted/35 px-4 py-3">
        <div className="flex items-center gap-2.5">
          <Button
            type="button"
            size="sm"
            variant={playing ? "secondary" : "default"}
            onClick={() => {
              if (playheadMs >= totalMs) setPlayheadMs(0);
              setPlaying((p) => !p);
            }}
            className="h-8 gap-1.5 px-3"
          >
            {playing ? (
              <>
                <Pause className="size-3.5" />
                <span>Pause</span>
              </>
            ) : (
              <>
                <Play className="size-3.5" />
                <span>{playheadMs >= totalMs ? "Replay" : "Preview"}</span>
              </>
            )}
          </Button>
          <Button
            type="button"
            size="sm"
            variant="ghost"
            aria-label="Reset preview to beginning"
            onClick={() => {
              setPlaying(false);
              setPlayheadMs(0);
            }}
            className="h-8 w-8 p-0"
          >
            <RotateCcw className="size-3.5" />
          </Button>
          {title ? (
            <span className="hidden max-w-[200px] truncate text-xs font-medium text-muted-foreground sm:inline">
              {title}
            </span>
          ) : null}
        </div>

        {/* Speed segmented control */}
        <div
          className="inline-flex items-center rounded-lg border border-border bg-background p-0.5"
          role="group"
          aria-label="Playback speed"
        >
          {SPEEDS.map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => setSpeed(s)}
              className={`rounded-md px-2 py-1 font-mono text-xs tabular-nums transition-colors ${
                speed === s
                  ? "bg-primary text-primary-foreground font-medium"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              {s}×
            </button>
          ))}
        </div>
      </div>

      {/* Manuscript Stage (Signature Element) */}
      <div className="max-h-[420px] min-h-[260px] overflow-y-auto px-6 py-7 sm:px-10 sm:py-9">
        <div className="mx-auto max-w-[66ch] whitespace-pre-wrap break-words text-[15.5px] leading-[1.72] text-foreground">
          {beforeCursor.length === 0 && afterCursor.length === 0 ? (
            <span className="text-muted-foreground/70">
              Press Preview to watch the generated writing session unfold...
            </span>
          ) : (
            <>
              <span>{beforeCursor}</span>
              <span
                aria-hidden="true"
                className="typr-caret inline-block h-[1.15em] w-[2px] translate-y-[2px] rounded-full bg-primary align-baseline"
              />
              <span>{afterCursor}</span>
            </>
          )}
        </div>
      </div>

      {/* Scrubber & metrics footer */}
      <div className="space-y-3 border-t border-border/80 bg-muted/25 px-4 py-3.5">
        <div className="flex items-center gap-3">
          <span className="min-w-14 shrink-0 whitespace-nowrap font-mono text-xs tabular-nums text-muted-foreground">
            {formatDuration(playheadMs / 1000)}
          </span>
          <Slider
            value={[pct]}
            min={0}
            max={100}
            step={0.1}
            aria-label="Preview timeline"
            onValueChange={(val) => {
              const nextPct = Array.isArray(val) ? val[0] : val;
              setPlaying(false);
              setPlayheadMs((nextPct / 100) * totalMs);
            }}
            className="flex-1"
          />
          <span className="min-w-16 shrink-0 whitespace-nowrap text-right font-mono text-xs tabular-nums text-muted-foreground">
            {formatDuration(totalDurationSec)}
          </span>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
          <div className="flex flex-wrap items-center gap-1.5">
            {metrics?.exactMatch ? (
              <Badge variant="success-light" radius="full">
                100% Exact Replay
              </Badge>
            ) : null}
            {metrics ? (
              <>
                <Badge
                  variant={
                    metrics.humanScore >= 0.8
                      ? "success-light"
                      : metrics.humanScore >= 0.55
                        ? "warning-light"
                        : "destructive-light"
                  }
                  radius="full"
                  className="font-mono tabular-nums"
                >
                  {(metrics.humanScore * 100).toFixed(1)}% Human
                </Badge>
                <Badge variant="outline" radius="full" className="font-mono tabular-nums">
                  {metrics.pausesPer100c} pauses/100c
                </Badge>
                <Badge variant="outline" radius="full" className="font-mono tabular-nums">
                  {metrics.burstLenMean}c bursts
                </Badge>
                <Badge variant="outline" radius="full" className="font-mono tabular-nums">
                  {metrics.editsPer100c} edits/100c
                </Badge>
              </>
            ) : null}
          </div>
          <span className="font-mono tabular-nums">
            {stepCount.toLocaleString()} / {steps.length.toLocaleString()} events
          </span>
        </div>
      </div>
    </div>
  );
}
