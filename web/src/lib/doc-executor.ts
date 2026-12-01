import {
  EditorState,
  estimateOpDurationMs,
  parseV2,
  type V2Op,
} from "./codec-v2";
import {
  buildSlotStyleRequests,
  parseGoogleDoc,
  type DocFillPlan,
  type DocPlanStep,
  type ParsedDoc,
} from "./doc-diff";
import type { DocsBatchRequest, GoogleDocResponse } from "./google-docs";

export interface PlanProgressState {
  currentStepIndex: number;
  slotOpIndex: number;
  slotBaseIndex?: number;
  cumulativeDelta: number;
  globalOpIndex: number;
  charsTyped: number;
}

export interface DocsExecutionAdapter {
  isCancelled: () => boolean;
  sleep: (ms: number) => Promise<void>;
  sendBatch: (requests: DocsBatchRequest[]) => Promise<boolean>;
  fetchRawDoc: () => Promise<GoogleDocResponse>;
  onProgress: (state: PlanProgressState, force?: boolean) => Promise<void>;
}

function getBodyEndIndex(doc: GoogleDocResponse): number {
  const content = doc.body?.content ?? [];
  if (content.length === 0) return 2;
  const last = content[content.length - 1];
  return last.endIndex ?? 2;
}

/**
 * Count total ops across all steps in a `DocFillPlan` (for smooth progress bars & ETAs).
 */
export function countPlanOpsAndDuration(plan: DocFillPlan): {
  totalOps: number;
  totalCharsTyped: number;
  totalDurationSec: number;
  stepOpCounts: number[];
  stepDurationsMs: number[];
} {
  let totalOps = 0;
  let totalCharsTyped = 0;
  let totalMs = 0;
  const stepOpCounts: number[] = [];
  const stepDurationsMs: number[] = [];

  for (const step of plan.steps) {
    if (step.kind === "text_slot") {
      const ops: V2Op[] = step.eventsV2
        ? parseV2(step.eventsV2)
        : step.text
          ? [{ op: "TEXT", arg: step.text }]
          : [];
      let natMs = 0;
      let subOps = 0;
      for (const op of ops) {
        natMs += estimateOpDurationMs(op);
        if (op.op === "TEXT") {
          const len = Array.from(op.arg).length;
          totalCharsTyped += len;
          subOps += len;
        } else if (op.op === "DEL" || op.op === "FDEL") {
          subOps += Number.parseInt(op.arg, 10) || 1;
        } else if (op.op === "SEL") {
          subOps += 1;
        }
      }
      const quotaMs = ((subOps / 22) / 50) * 60_000;
      const stepMs = Math.max(natMs, quotaMs) + 800;
      const opCount = Math.max(1, ops.length);
      stepOpCounts.push(opCount);
      stepDurationsMs.push(stepMs);
      totalOps += opCount;
      totalMs += stepMs;
    } else {
      stepOpCounts.push(1);
      stepDurationsMs.push(900);
      totalOps += 1;
      totalMs += 900;
    }
  }

  return {
    totalOps: Math.max(1, totalOps),
    totalCharsTyped,
    totalDurationSec: Math.max(5, Math.round(totalMs / 1000)),
    stepOpCounts,
    stepDurationsMs,
  };
}

/**
 * Execute a full `DocFillPlan` (text slots with Batched 1-Letter Ops + formatting +
 * tables + extra table rows + cell styles + style-only updates) against any
 * `DocsExecutionAdapter` (real Google Docs API OR in-memory test simulator).
 */
export async function executeDocFillPlan(
  plan: DocFillPlan,
  initial: Partial<PlanProgressState>,
  adapter: DocsExecutionAdapter
): Promise<{ completed: boolean; state: PlanProgressState }> {
  const startStepIdx = Math.max(0, initial.currentStepIndex ?? 0);
  const startSlotOpIdx = Math.max(0, initial.slotOpIndex ?? 0);
  const initialSlotBase =
    typeof initial.slotBaseIndex === "number" &&
    Number.isFinite(initial.slotBaseIndex) &&
    initial.slotBaseIndex >= 1
      ? initial.slotBaseIndex
      : undefined;
  let cumulativeDelta = initial.cumulativeDelta ?? 0;
  let globalOpIndex = initial.globalOpIndex ?? 0;
  let charsTyped = initial.charsTyped ?? 0;
  let latestLiveDoc: ParsedDoc | null = null;

  const ensureLiveDoc = async (): Promise<ParsedDoc> => {
    if (!latestLiveDoc) {
      const raw = await adapter.fetchRawDoc();
      latestLiveDoc = parseGoogleDoc(raw);
    }
    return latestLiveDoc;
  };

  const refreshLiveDoc = async (): Promise<{ raw: GoogleDocResponse; parsed: ParsedDoc }> => {
    const raw = await adapter.fetchRawDoc();
    const parsed = parseGoogleDoc(raw);
    latestLiveDoc = parsed;
    return { raw, parsed };
  };

  const stateSnapshot = (
    stepIdx: number,
    slotOpIdx: number,
    slotBaseIndex?: number
  ): PlanProgressState => ({
    currentStepIndex: stepIdx,
    slotOpIndex: slotOpIdx,
    slotBaseIndex,
    cumulativeDelta,
    globalOpIndex,
    charsTyped,
  });

  for (let si = startStepIdx; si < plan.steps.length; si++) {
    if (adapter.isCancelled()) {
      return {
        completed: false,
        state: stateSnapshot(si, si === startStepIdx ? startSlotOpIdx : 0),
      };
    }

    const step: DocPlanStep = plan.steps[si];

    if (step.kind === "insert_table") {
      const beforeRaw = await adapter.fetchRawDoc();
      const bodyEndBefore = getBodyEndIndex(beforeRaw);
      const insertLoc = Math.max(
        1,
        Math.min(bodyEndBefore - 1, step.baseUtf16Index + cumulativeDelta)
      );

      const sent = await adapter.sendBatch([
        {
          insertTable: {
            rows: step.rows,
            columns: step.columns,
            location: { index: insertLoc },
          },
        },
      ]);
      if (!sent) {
        return { completed: false, state: stateSnapshot(si, 0) };
      }

      const { raw: afterRaw, parsed: afterParsed } = await refreshLiveDoc();
      const bodyEndAfter = getBodyEndIndex(afterRaw);
      cumulativeDelta += bodyEndAfter - bodyEndBefore;

      // Apply table cell background colors & border styles if present
      const tbl = afterParsed.tables[step.tableIndex];
      if (tbl && step.cellStyles.length > 0) {
        const styleReqs: DocsBatchRequest[] = step.cellStyles.map((cs) => ({
          updateTableCellStyle: {
            tableRange: {
              tableCellLocation: {
                tableStartLocation: { index: tbl.startIndex },
                rowIndex: cs.row,
                columnIndex: cs.col,
              },
              rowSpan: 1,
              columnSpan: 1,
            },
            tableCellStyle: cs.style,
            fields: cs.fields,
          },
        }));
        await adapter.sendBatch(styleReqs);
      }

      globalOpIndex += 1;
      await adapter.onProgress(stateSnapshot(si + 1, 0), true);
      continue;
    }

    if (step.kind === "add_table_rows") {
      const { raw: beforeRaw, parsed: beforeParsed } = await refreshLiveDoc();
      const bodyEndBefore = getBodyEndIndex(beforeRaw);
      const tblBefore = beforeParsed.tables[step.tableIndex];
      if (tblBefore && step.addRows > 0) {
        const rowReqs: DocsBatchRequest[] = [];
        for (let k = 0; k < step.addRows; k++) {
          rowReqs.push({
            insertTableRow: {
              tableCellLocation: {
                tableStartLocation: { index: tblBefore.startIndex },
                rowIndex: step.existingRows - 1,
                columnIndex: 0,
              },
              insertBelow: true,
            },
          });
        }
        const sent = await adapter.sendBatch(rowReqs);
        if (!sent) {
          return { completed: false, state: stateSnapshot(si, 0) };
        }
        const { raw: afterRaw, parsed: afterParsed } = await refreshLiveDoc();
        cumulativeDelta += getBodyEndIndex(afterRaw) - bodyEndBefore;

        const tblAfter = afterParsed.tables[step.tableIndex];
        if (tblAfter && step.cellStyles.length > 0) {
          const styleReqs: DocsBatchRequest[] = step.cellStyles.map((cs) => ({
            updateTableCellStyle: {
              tableRange: {
                tableCellLocation: {
                  tableStartLocation: { index: tblAfter.startIndex },
                  rowIndex: cs.row,
                  columnIndex: cs.col,
                },
                rowSpan: 1,
                columnSpan: 1,
              },
              tableCellStyle: cs.style,
              fields: cs.fields,
            },
          }));
          await adapter.sendBatch(styleReqs);
        }
      }
      globalOpIndex += 1;
      await adapter.onProgress(stateSnapshot(si + 1, 0), true);
      continue;
    }

    if (step.kind === "style_only") {
      if (step.cellStyle && step.tableIndex !== undefined && step.row !== undefined && step.col !== undefined) {
        const live = await ensureLiveDoc();
        const tbl = live.tables[step.tableIndex];
        if (tbl) {
          await adapter.sendBatch([
            {
              updateTableCellStyle: {
                tableRange: {
                  tableCellLocation: {
                    tableStartLocation: { index: tbl.startIndex },
                    rowIndex: step.row,
                    columnIndex: step.col,
                  },
                  rowSpan: 1,
                  columnSpan: 1,
                },
                tableCellStyle: step.cellStyle.style,
                fields: step.cellStyle.fields,
              },
            },
          ]);
        }
      } else {
        const baseIdx = step.baseUtf16Index + cumulativeDelta;
        const reqs = buildSlotStyleRequests(
          baseIdx,
          step.styleRuns,
          step.paragraphFormats
        );
        if (reqs.length > 0) {
          await adapter.sendBatch(reqs);
        }
      }
      globalOpIndex += 1;
      await adapter.onProgress(stateSnapshot(si + 1, 0), true);
      continue;
    }

    // -----------------------------------------------------------------------
    // step.kind === "text_slot": Batched 1-Letter Ops + Full Formatting
    // -----------------------------------------------------------------------
    const resumingThisSlot =
      si === startStepIdx &&
      (startSlotOpIdx > 0 || initialSlotBase !== undefined);
    let slotStartIndex: number;

    if (resumingThisSlot && initialSlotBase !== undefined) {
      slotStartIndex = initialSlotBase;
    } else if (step.anchorType === "table_cell") {
      const live = await refreshLiveDoc();
      const tbl = live.parsed.tables[step.tableIndex ?? 0];
      const cell = tbl?.cells[step.row ?? 0]?.[step.col ?? 0];
      slotStartIndex = cell ? cell.paragraphs[0]?.startIndex ?? cell.startIndex : 1;
    } else if (step.anchorType === "after_table") {
      const live = await refreshLiveDoc();
      const tbl = live.parsed.tables[step.tableIndex ?? 0];
      slotStartIndex = tbl ? tbl.endIndex : getBodyEndIndex(live.raw) - 1;
    } else {
      slotStartIndex = step.baseUtf16Index + cumulativeDelta;
    }
    if (!Number.isFinite(slotStartIndex) || slotStartIndex < 1) {
      slotStartIndex = 1;
    }

    const ops: V2Op[] = step.eventsV2
      ? parseV2(step.eventsV2)
      : step.text
        ? [{ op: "TEXT", arg: step.text }]
        : [];
    const slotStartOp = si === startStepIdx ? startSlotOpIdx : 0;

    // 1. Before op 0: perform optional placeholder delete and leadingLiteral insert
    if (!resumingThisSlot) {
      const preReqs: DocsBatchRequest[] = [];
      if (step.deleteLengthUtf16 > 0) {
        preReqs.push({
          deleteContentRange: {
            range: {
              startIndex: slotStartIndex,
              endIndex: slotStartIndex + step.deleteLengthUtf16,
            },
          },
        });
      }
      if (step.leadingLiteral.length > 0) {
        preReqs.push({
          insertText: {
            location: { index: slotStartIndex },
            text: step.leadingLiteral,
          },
        });
      }
      if (preReqs.length > 0) {
        const sent = await adapter.sendBatch(preReqs);
        if (!sent) {
          return { completed: false, state: stateSnapshot(si, 0) };
        }
        cumulativeDelta += step.leadingLiteral.length - step.deleteLengthUtf16;
        latestLiveDoc = null;
        await adapter.onProgress(stateSnapshot(si, 0, slotStartIndex), true);
      }
    }

    // 2. Rebuild local EditorState up to slotStartOp for character-exact resume
    const localState = new EditorState();
    for (let oi = 0; oi < slotStartOp && oi < ops.length; oi++) {
      localState.apply(ops[oi]);
    }
    const typingBaseIndex = slotStartIndex + step.leadingLiteral.length;

    let committedSlotOp = slotStartOp;
    let committedLocalUtf16Len = localState.text.length;
    let pendingReqs: DocsBatchRequest[] = [];
    let pendingKeystrokeMs = 0;
    let pendingCharsDelta = 0;
    let pendingOpsDelta = 0;

    const flushSlotBatch = async (nextSlotOp: number, forceSync = false) => {
      if (pendingReqs.length === 0 || adapter.isCancelled()) return;
      if (pendingKeystrokeMs > 0) {
        await adapter.sleep(pendingKeystrokeMs);
        pendingKeystrokeMs = 0;
      }
      if (adapter.isCancelled()) return;
      const batch = pendingReqs;
      const cDelta = pendingCharsDelta;
      const oDelta = pendingOpsDelta;
      pendingReqs = [];
      pendingCharsDelta = 0;
      pendingOpsDelta = 0;

      const sent = await adapter.sendBatch(batch);
      if (sent) {
        const newLocalUtf16Len = localState.text.length;
        cumulativeDelta += newLocalUtf16Len - committedLocalUtf16Len;
        committedLocalUtf16Len = newLocalUtf16Len;
        committedSlotOp = nextSlotOp;
        charsTyped += cDelta;
        globalOpIndex += oDelta;
        latestLiveDoc = null;
        await adapter.onProgress(
          stateSnapshot(si, committedSlotOp, slotStartIndex),
          forceSync
        );
      }
    };

    for (let oi = slotStartOp; oi < ops.length; oi++) {
      if (adapter.isCancelled()) {
        return {
          completed: false,
          state: stateSnapshot(si, committedSlotOp, slotStartIndex),
        };
      }
      const op = ops[oi];

      if (op.op === "TEXT") {
        const chars = Array.from(op.arg);
        for (const ch of chars) {
          const res = localState.apply({ op: "TEXT", arg: ch });
          pendingCharsDelta += 1;
          if (res.kind === "insert" && res.insertedText && res.utf16Start !== undefined) {
            pendingReqs.push({
              insertText: {
                location: { index: typingBaseIndex + res.utf16Start },
                text: res.insertedText,
              },
            });
            pendingKeystrokeMs +=
              ch === "\n"
                ? 135
                : ch === " "
                  ? 90 + Math.floor(Math.random() * 40)
                  : 70 + Math.floor(Math.random() * 45);
          }
        }
        pendingOpsDelta += 1;
        if (pendingReqs.length >= 22) {
          await flushSlotBatch(oi + 1);
        }
      } else if (op.op === "DEL" || op.op === "FDEL") {
        const totalDel = Number.parseInt(op.arg, 10) || 1;
        pendingKeystrokeMs += 180 + Math.floor(Math.random() * 140);
        for (let k = 0; k < totalDel; k++) {
          const res = localState.apply({ op: op.op, arg: "1" });
          if (
            res.kind === "delete" &&
            res.utf16Start !== undefined &&
            res.utf16End !== undefined &&
            res.utf16End > res.utf16Start
          ) {
            pendingReqs.push({
              deleteContentRange: {
                range: {
                  startIndex: typingBaseIndex + res.utf16Start,
                  endIndex: typingBaseIndex + res.utf16End,
                },
              },
            });
            pendingKeystrokeMs += 55 + Math.floor(Math.random() * 35);
          }
        }
        pendingOpsDelta += 1;
        if (pendingReqs.length >= 22) {
          await flushSlotBatch(oi + 1);
        }
      } else if (op.op === "SEL") {
        const res = localState.apply(op);
        if (
          res.kind === "delete" &&
          res.utf16Start !== undefined &&
          res.utf16End !== undefined &&
          res.utf16End > res.utf16Start
        ) {
          pendingReqs.push({
            deleteContentRange: {
              range: {
                startIndex: typingBaseIndex + res.utf16Start,
                endIndex: typingBaseIndex + res.utf16End,
              },
            },
          });
          pendingKeystrokeMs += 260 + Math.floor(Math.random() * 160);
        }
        pendingOpsDelta += 1;
        if (pendingReqs.length >= 22) {
          await flushSlotBatch(oi + 1);
        }
      } else {
        // Pause or cursor jump: flush batch first so timestamps separate cleanly
        await flushSlotBatch(oi);
        if (adapter.isCancelled()) {
          return {
            completed: false,
            state: stateSnapshot(si, committedSlotOp, slotStartIndex),
          };
        }
        const res = localState.apply(op);
        const waitMs =
          res.kind === "wait" || res.kind === "move"
            ? estimateOpDurationMs(op)
            : 0;
        if (waitMs > 0) {
          await adapter.sleep(waitMs);
        }
        if (!adapter.isCancelled()) {
          committedSlotOp = oi + 1;
          globalOpIndex += 1;
          await adapter.onProgress(
            stateSnapshot(si, committedSlotOp, slotStartIndex),
            false
          );
        }
      }
    }

    if (adapter.isCancelled()) {
      return {
        completed: false,
        state: stateSnapshot(si, committedSlotOp, slotStartIndex),
      };
    }

    await flushSlotBatch(ops.length, true);
    if (adapter.isCancelled()) {
      return {
        completed: false,
        state: stateSnapshot(si, committedSlotOp, slotStartIndex),
      };
    }

    // 3. Optional trailingLiteral + Apply exact text & paragraph formatting & bullets!
    const postReqs: DocsBatchRequest[] = [];
    if (step.trailingLiteral.length > 0) {
      postReqs.push({
        insertText: {
          location: { index: typingBaseIndex + committedLocalUtf16Len },
          text: step.trailingLiteral,
        },
      });
    }
    postReqs.push(
      ...buildSlotStyleRequests(
        slotStartIndex,
        step.styleRuns,
        step.paragraphFormats
      )
    );
    if (postReqs.length > 0) {
      const sent = await adapter.sendBatch(postReqs);
      if (!sent) {
        return {
          completed: false,
          state: stateSnapshot(si, committedSlotOp, slotStartIndex),
        };
      }
      if (step.trailingLiteral.length > 0) {
        cumulativeDelta += step.trailingLiteral.length;
        latestLiveDoc = null;
      }
    }

    await adapter.onProgress(stateSnapshot(si + 1, 0), true);

    // Brief natural reading pause before moving to the next slot/cell
    if (si + 1 < plan.steps.length && !adapter.isCancelled()) {
      await adapter.sleep(700 + Math.floor(Math.random() * 600));
    }
  }

  return {
    completed: !adapter.isCancelled(),
    state: stateSnapshot(plan.steps.length, 0),
  };
}
