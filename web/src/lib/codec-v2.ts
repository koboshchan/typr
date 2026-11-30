export type V2OpName =
  | "TEXT"
  | "DEL"
  | "FDEL"
  | "SEL"
  | "MOVE_+"
  | "MOVE_-"
  | "JUMP_START"
  | "JUMP_END"
  | "AT"
  | "BEFORE"
  | "PASTE"
  | "END"
  | "W_50"
  | "W_100"
  | "W_250"
  | "W_500"
  | "W_1s"
  | "W_2s"
  | "W_5s"
  | "W_10s"
  | "W_30s"
  | "W_60s";

export interface V2Op {
  op: V2OpName;
  arg: string;
}

export const WAIT_MS: Record<string, number> = {
  W_50: 50,
  W_100: 100,
  W_250: 250,
  W_500: 500,
  W_1s: 1000,
  W_2s: 2000,
  W_5s: 5000,
  W_10s: 10000,
  W_30s: 30000,
  W_60s: 60000,
};

const PAYLOAD_TAGS = new Set([
  "DEL",
  "FDEL",
  "SEL",
  "MOVE_+",
  "MOVE_-",
  "AT",
  "BEFORE",
]);
const NUMERIC_TAGS = new Set(["DEL", "FDEL", "SEL", "MOVE_+", "MOVE_-"]);
const SINGLE_TAGS = new Set([
  ...Object.keys(WAIT_MS),
  "DEL_1",
  "DEL_2",
  "DEL_3",
  "DEL_4",
  "DEL_5",
  "DEL_6",
  "DEL_7",
  "DEL_8",
  "FDEL_1",
  "MOVE_+1",
  "MOVE_-1",
  "JUMP_START",
  "JUMP_END",
  "PASTE",
  "END",
]);

function readEscapedUntilArgEnd(
  stream: string,
  start: number
): [string, number] {
  let i = start;
  const n = stream.length;
  let out = "";
  while (i < n) {
    const ch = stream[i];
    if (ch === "\\") {
      if (i + 1 >= n || (stream[i + 1] !== "\\" && stream[i + 1] !== "<")) {
        throw new Error(`Invalid escape inside payload at ${i}`);
      }
      out += stream[i + 1];
      i += 2;
    } else if (ch === "<") {
      if (stream.slice(i, i + 3) === "</>") {
        return [out, i + 3];
      }
      throw new Error(`Unexpected '<' inside payload at ${i}`);
    } else {
      out += ch;
      i += 1;
    }
  }
  throw new Error(`Unterminated payload starting at ${start}`);
}

/**
 * Parse a Codec v2 event stream into canonical (op, arg) tuples,
 * matching Python's `typr.codec.parse_v2` exactly.
 */
export function parseV2(stream: string): V2Op[] {
  const ops: V2Op[] = [];
  let i = 0;
  const n = stream.length;
  let buf = "";

  while (i < n) {
    const ch = stream[i];
    if (ch === "\\") {
      if (i + 1 >= n || (stream[i + 1] !== "\\" && stream[i + 1] !== "<")) {
        throw new Error(`Invalid escape at ${i}`);
      }
      buf += stream[i + 1];
      i += 2;
    } else if (ch === "<") {
      if (buf.length > 0) {
        ops.push({ op: "TEXT", arg: buf });
        buf = "";
      }
      const j = stream.indexOf(">", i + 1);
      if (j < 0) throw new Error(`Unterminated tag at ${i}`);
      const tag = stream.slice(i + 1, j);
      i = j + 1;

      if (PAYLOAD_TAGS.has(tag)) {
        const [payload, nextIdx] = readEscapedUntilArgEnd(stream, i);
        i = nextIdx;
        if (NUMERIC_TAGS.has(tag) && !/^[1-9]\d*$/.test(payload)) {
          throw new Error(`Invalid numeric payload for <${tag}>: ${payload}`);
        }
        ops.push({ op: tag as V2OpName, arg: payload });
      } else if (SINGLE_TAGS.has(tag)) {
        if (tag.startsWith("DEL_")) {
          ops.push({ op: "DEL", arg: tag.slice(4) });
        } else if (tag === "FDEL_1") {
          ops.push({ op: "FDEL", arg: "1" });
        } else if (tag === "MOVE_+1") {
          ops.push({ op: "MOVE_+", arg: "1" });
        } else if (tag === "MOVE_-1") {
          ops.push({ op: "MOVE_-", arg: "1" });
        } else {
          ops.push({ op: tag as V2OpName, arg: "" });
        }
      } else {
        throw new Error(`Unknown Codec v2 tag <${tag}>`);
      }
    } else {
      buf += ch;
      i += 1;
    }
  }
  if (buf.length > 0) {
    ops.push({ op: "TEXT", arg: buf });
  }
  return ops;
}

/**
 * Deterministic Codec v2 EditorState using Unicode codepoint arrays (identical to Python `str`),
 * plus UTF-16 index mapping for Google Docs API `insertText` / `deleteContentRange`.
 */
export class EditorState {
  chars: string[] = [];
  cursor = 0;
  inPaste = false;
  elapsedMs = 0;

  get text(): string {
    return this.chars.join("");
  }

  /** Convert a Python-compatible codepoint index into a UTF-16 offset (JS/Google Docs index - 1). */
  utf16Offset(cpIndex: number): number {
    const clamped = Math.max(0, Math.min(cpIndex, this.chars.length));
    let u = 0;
    for (let i = 0; i < clamped; i++) {
      u += this.chars[i].length;
    }
    return u;
  }

  private resolveAnchor(anchor: string, after: boolean): number {
    const text = this.text;
    const anchorChars = Array.from(anchor);
    const first = text.indexOf(anchor);
    if (first < 0) return this.cursor;

    const toCpIndex = (utf16Pos: number): number => {
      let acc = 0;
      for (let i = 0; i < this.chars.length; i++) {
        if (acc >= utf16Pos) return i;
        acc += this.chars[i].length;
      }
      return this.chars.length;
    };

    const second = text.indexOf(anchor, first + 1);
    if (second < 0) {
      const cp = toCpIndex(first);
      return after ? cp + anchorChars.length : cp;
    }

    // Soft anchor: pick occurrence closest to current cursor
    let best = this.cursor;
    let bestDist = Number.POSITIVE_INFINITY;
    let idx = first;
    while (idx >= 0) {
      const cp = toCpIndex(idx);
      const target = after ? cp + anchorChars.length : cp;
      const dist = Math.abs(target - this.cursor);
      if (dist < bestDist) {
        bestDist = dist;
        best = target;
      }
      idx = text.indexOf(anchor, idx + 1);
    }
    return best;
  }

  apply(op: V2Op): {
    kind: "insert" | "delete" | "move" | "wait" | "noop";
    utf16Start?: number;
    utf16End?: number;
    insertedText?: string;
    waitMs?: number;
  } {
    switch (op.op) {
      case "TEXT": {
        const added = Array.from(op.arg);
        const uStart = this.utf16Offset(this.cursor);
        this.chars.splice(this.cursor, 0, ...added);
        this.cursor += added.length;
        return { kind: "insert", utf16Start: uStart, insertedText: op.arg };
      }
      case "PASTE":
        this.inPaste = true;
        return { kind: "noop" };
      case "END":
        this.inPaste = false;
        return { kind: "noop" };
      case "JUMP_START":
        this.cursor = 0;
        return { kind: "move" };
      case "JUMP_END":
        this.cursor = this.chars.length;
        return { kind: "move" };
      case "MOVE_+": {
        const d = Number.parseInt(op.arg, 10) || 0;
        this.cursor = Math.min(this.chars.length, this.cursor + d);
        return { kind: "move" };
      }
      case "MOVE_-": {
        const d = Number.parseInt(op.arg, 10) || 0;
        this.cursor = Math.max(0, this.cursor - d);
        return { kind: "move" };
      }
      case "AT":
        this.cursor = this.resolveAnchor(op.arg, true);
        return { kind: "move" };
      case "BEFORE":
        this.cursor = this.resolveAnchor(op.arg, false);
        return { kind: "move" };
      case "DEL": {
        const d = Math.min(this.cursor, Number.parseInt(op.arg, 10) || 0);
        if (d <= 0) return { kind: "noop" };
        const startCp = this.cursor - d;
        const uStart = this.utf16Offset(startCp);
        const uEnd = this.utf16Offset(this.cursor);
        this.chars.splice(startCp, d);
        this.cursor = startCp;
        return { kind: "delete", utf16Start: uStart, utf16End: uEnd };
      }
      case "FDEL":
      case "SEL": {
        const d = Math.min(
          this.chars.length - this.cursor,
          Number.parseInt(op.arg, 10) || 0
        );
        if (d <= 0) return { kind: "noop" };
        const uStart = this.utf16Offset(this.cursor);
        const uEnd = this.utf16Offset(this.cursor + d);
        this.chars.splice(this.cursor, d);
        return { kind: "delete", utf16Start: uStart, utf16End: uEnd };
      }
      default: {
        if (op.op in WAIT_MS) {
          const ms = WAIT_MS[op.op];
          this.elapsedMs += ms;
          return { kind: "wait", waitMs: ms };
        }
        return { kind: "noop" };
      }
    }
  }
}

/**
 * Compute realistic human duration (ms) for a single op, matching `typr/replay.py`.
 */
export function estimateOpDurationMs(
  op: V2Op,
  charDelayMs = 82,
  maxPauseMs = 12000
): number {
  if (op.op === "TEXT") {
    return Array.from(op.arg).length * charDelayMs;
  }
  if (op.op === "DEL" || op.op === "FDEL") {
    const d = Number.parseInt(op.arg, 10) || 1;
    return d * 55;
  }
  if (op.op === "SEL") {
    return 240;
  }
  if (op.op in WAIT_MS) {
    if (op.op === "W_500") return 360;
    return Math.min(maxPauseMs, WAIT_MS[op.op]);
  }
  if (
    op.op === "AT" ||
    op.op === "BEFORE" ||
    op.op === "JUMP_START" ||
    op.op === "JUMP_END"
  ) {
    return 320;
  }
  if (op.op === "MOVE_+" || op.op === "MOVE_-") {
    return 120;
  }
  return 0;
}

/**
 * Estimate total realistic real-time typing duration (seconds) for an entire Codec v2 stream,
 * accounting for Google Docs' 60 writes/min REST quota under either:
 *   - "micro": Batched 1-letter ops (every char & backspace is an individual 1-char request
 *     inside :batchUpdate, flushed on every pause/jump or ~20 sub-ops -> real human WPM!)
 *   - "per_letter": 1 HTTP request per letter, paced at ~50 writes/min rolling average
 */
export function estimateStreamDurationSec(
  eventsV2: string,
  mode: "micro" | "per_letter" = "micro"
): {
  totalDurationSec: number;
  totalOps: number;
  totalCharsTyped: number;
  estimatedWrites: number;
} {
  const ops = parseV2(eventsV2);
  let naturalMs = 0;
  let totalCharsTyped = 0;
  let estimatedWrites = 0;
  let pendingBatchSubOps = 0;

  for (const op of ops) {
    naturalMs += estimateOpDurationMs(op);
    if (op.op === "TEXT") {
      const len = Array.from(op.arg).length;
      totalCharsTyped += len;
      if (mode === "per_letter") {
        estimatedWrites += len;
      } else {
        pendingBatchSubOps += len;
        if (pendingBatchSubOps >= 20) {
          estimatedWrites += Math.ceil(pendingBatchSubOps / 20);
          pendingBatchSubOps = 0;
        }
      }
    } else if (op.op === "DEL" || op.op === "FDEL") {
      const d = Number.parseInt(op.arg, 10) || 1;
      if (mode === "per_letter") {
        estimatedWrites += d;
      } else {
        pendingBatchSubOps += d;
        if (pendingBatchSubOps >= 20) {
          estimatedWrites += Math.ceil(pendingBatchSubOps / 20);
          pendingBatchSubOps = 0;
        }
      }
    } else if (op.op === "SEL") {
      if (mode === "per_letter") {
        estimatedWrites += 1;
      } else {
        pendingBatchSubOps += 1;
      }
    } else if (mode === "micro" && pendingBatchSubOps > 0) {
      // Pauses and cursor jumps flush the current batch of 1-letter ops
      estimatedWrites += 1;
      pendingBatchSubOps = 0;
    }
  }
  if (mode === "micro" && pendingBatchSubOps > 0) {
    estimatedWrites += 1;
  }

  // Rolling token bucket sustains ~50 writes/min safely below Google's 60 writes/min limit
  const quotaFloorMs = (estimatedWrites / 50) * 60_000;
  const totalMs = Math.max(naturalMs, quotaFloorMs);
  return {
    totalDurationSec: Math.max(5, Math.round(totalMs / 1000)),
    totalOps: ops.length,
    totalCharsTyped,
    estimatedWrites,
  };
}

export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const secs = s % 60;
  if (hrs > 0) return `${hrs}h ${mins}m ${secs}s`;
  if (mins > 0) return `${mins}m ${secs.toString().padStart(2, "0")}s`;
  return `${secs}s`;
}

/**
 * Expand Codec v2 ops into atomic steps (1-char TEXT steps for smooth preview scrubbing)
 * along with cumulative wall-clock timestamps.
 */
export interface PreviewStep {
  op: V2Op;
  atMs: number;
  durationMs: number;
}

export function expandForPreview(eventsV2: string): {
  steps: PreviewStep[];
  totalMs: number;
} {
  const rawOps = parseV2(eventsV2);
  const steps: PreviewStep[] = [];
  let t = 0;

  for (const op of rawOps) {
    if (op.op === "TEXT") {
      const chars = Array.from(op.arg);
      for (const ch of chars) {
        const dur = ch === "\n" ? 130 : ch === " " ? 90 : 75;
        steps.push({ op: { op: "TEXT", arg: ch }, atMs: t, durationMs: dur });
        t += dur;
      }
    } else if (op.op === "DEL") {
      const d = Number.parseInt(op.arg, 10) || 1;
      for (let k = 0; k < d; k++) {
        const dur = 55;
        steps.push({ op: { op: "DEL", arg: "1" }, atMs: t, durationMs: dur });
        t += dur;
      }
    } else {
      const dur = estimateOpDurationMs(op);
      steps.push({ op, atMs: t, durationMs: dur });
      t += dur;
    }
  }
  return { steps, totalMs: Math.max(1, t) };
}
