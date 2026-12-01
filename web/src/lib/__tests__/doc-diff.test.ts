import assert from "node:assert/strict";
import test from "node:test";
import {
  compareTemplateMatch,
  computeDocFillPlan,
  createEmptyGoogleDoc,
  parseGoogleDoc,
} from "../doc-diff";
import { countPlanOpsAndDuration, executeDocFillPlan } from "../doc-executor";
import type {
  DocsBatchRequest,
  DocsParagraphStyle,
  DocsStructuralElement,
  DocsTableCellStyle,
  DocsTextStyle,
  GoogleDocResponse,
} from "../google-docs";

// ---------------------------------------------------------------------------
// Realistic In-Memory Google Docs Simulator (Exact UTF-16 Index Engine!)
// ---------------------------------------------------------------------------

interface SimPara {
  kind: "p";
  text: string;
  runs?: Array<{ text: string; style?: DocsTextStyle }>;
  paragraphStyle?: DocsParagraphStyle;
  bullet?: { listId: string; nestingLevel?: number };
}

interface SimTable {
  kind: "t";
  rows: Array<
    Array<{
      paras: SimPara[];
      cellStyle?: DocsTableCellStyle;
    }>
  >;
}

type SimBlock = SimPara | SimTable;

/**
 * Build a spec-accurate `GoogleDocResponse` with exact Google Docs UTF-16 startIndex/endIndex
 * (body starts at 1; every paragraph ends with '\n'; tables/rows/cells advance control indices).
 */
function buildMockGoogleDoc(
  docId: string,
  title: string,
  blocks: SimBlock[],
  lists?: GoogleDocResponse["lists"]
): GoogleDocResponse {
  let idx = 1;
  const content: DocsStructuralElement[] = [];

  const emitPara = (p: SimPara): DocsStructuralElement => {
    const startIndex = idx;
    const elements: NonNullable<DocsStructuralElement["paragraph"]>["elements"] = [];
    if (p.runs && p.runs.length > 0) {
      for (const r of p.runs) {
        const s = idx;
        idx += r.text.length;
        elements.push({
          startIndex: s,
          endIndex: idx,
          textRun: { content: r.text, textStyle: r.style },
        });
      }
      const nlS = idx;
      idx += 1;
      elements.push({
        startIndex: nlS,
        endIndex: idx,
        textRun: { content: "\n" },
      });
    } else {
      const full = `${p.text}\n`;
      idx += full.length;
      elements.push({
        startIndex,
        endIndex: idx,
        textRun: { content: full },
      });
    }
    return {
      startIndex,
      endIndex: idx,
      paragraph: {
        elements,
        paragraphStyle: p.paragraphStyle,
        bullet: p.bullet,
      },
    };
  };

  for (const b of blocks) {
    if (b.kind === "p") {
      content.push(emitPara(b));
    } else {
      const tableStart = idx;
      idx += 1; // table start control char
      const tableRows: NonNullable<NonNullable<DocsStructuralElement["table"]>["tableRows"]> = [];
      let cols = 0;
      for (const row of b.rows) {
        if (row.length > cols) cols = row.length;
        const rowStart = idx;
        idx += 1; // row start control char
        const tableCells: NonNullable<(typeof tableRows)[number]["tableCells"]> = [];
        for (const cell of row) {
          const cellStart = idx;
          idx += 1; // cell start control char
          const cellContent = (cell.paras.length > 0 ? cell.paras : [{ kind: "p" as const, text: "" }]).map(emitPara);
          tableCells.push({
            startIndex: cellStart,
            endIndex: idx,
            content: cellContent,
            tableCellStyle: cell.cellStyle,
          });
        }
        tableRows.push({
          startIndex: rowStart,
          endIndex: idx,
          tableCells,
        });
      }
      content.push({
        startIndex: tableStart,
        endIndex: idx,
        table: {
          rows: b.rows.length,
          columns: cols,
          tableRows,
        },
      });
    }
  }

  return {
    documentId: docId,
    title,
    body: { content },
    lists,
  };
}

/**
 * Mutable in-memory Google Docs engine that executes real `DocsBatchRequest[]`
 * (insertText, deleteContentRange, insertTable, insertTableRow, updateTextStyle,
 * updateParagraphStyle, createParagraphBullets, updateTableCellStyle) and tracks
 * every applied style for verification!
 */
class MockGoogleDocsEngine {
  blocks: SimBlock[];
  lists?: GoogleDocResponse["lists"];
  appliedTextStyles: Array<{ startIndex: number; endIndex: number; text: string; textStyle: DocsTextStyle; fields: string }> = [];
  appliedParaStyles: Array<{ startIndex: number; endIndex: number; paragraphStyle: DocsParagraphStyle; fields: string }> = [];
  appliedBullets: Array<{ startIndex: number; endIndex: number; bulletPreset: string }> = [];
  appliedCellStyles: Array<{ tableStart: number; row: number; col: number; style: DocsTableCellStyle; fields: string }> = [];
  allSentRequests: DocsBatchRequest[] = [];

  constructor(blocks: SimBlock[], lists?: GoogleDocResponse["lists"]) {
    this.blocks = structuredClone(blocks);
    this.lists = lists ? structuredClone(lists) : undefined;
  }

  toResponse(): GoogleDocResponse {
    return buildMockGoogleDoc("mock_target_doc", "Target Copy", this.blocks, this.lists);
  }

  /** Locate which SimPara owns UTF-16 index `idx`, and return its container + offset. */
  private locateIndex(idx: number): {
    container: SimPara[];
    paraIdx: number;
    offsetInPara: number;
    paraStart: number;
  } {
    const raw = this.toResponse();
    let tableCursor = 0;

    const scanBody = raw.body?.content ?? [];
    for (let bi = 0; bi < scanBody.length; bi++) {
      const el = scanBody[bi];
      const simB = this.blocks[bi];
      if (el.paragraph && simB.kind === "p") {
        const s = el.startIndex!;
        const e = el.endIndex!;
        if (idx >= s && idx < e) {
          return {
            container: [simB],
            paraIdx: 0,
            offsetInPara: idx - s,
            paraStart: s,
          };
        }
      } else if (el.table && simB.kind === "t") {
        const rows = el.table.tableRows ?? [];
        for (let r = 0; r < rows.length; r++) {
          const cells = rows[r].tableCells ?? [];
          for (let c = 0; c < cells.length; c++) {
            const cParas = cells[c].content ?? [];
            const simParas = simB.rows[r][c].paras;
            for (let pi = 0; pi < cParas.length; pi++) {
              const pEl = cParas[pi];
              const s = pEl.startIndex!;
              const e = pEl.endIndex!;
              if (idx >= s && idx < e) {
                return {
                  container: simParas,
                  paraIdx: pi,
                  offsetInPara: idx - s,
                  paraStart: s,
                };
              }
            }
          }
        }
        tableCursor++;
      }
    }
    void tableCursor;
    throw new Error(`MockGoogleDocsEngine: index ${idx} out of bounds!`);
  }

  private extractTextAtRange(startIndex: number, endIndex: number): string {
    const raw = this.toResponse();
    let out = "";
    const visit = (els: DocsStructuralElement[] | undefined) => {
      for (const el of els ?? []) {
        if (el.paragraph) {
          for (const pe of el.paragraph.elements ?? []) {
            const content = pe.textRun?.content ?? "";
            const s = pe.startIndex ?? 0;
            const e = pe.endIndex ?? s + content.length;
            const lo = Math.max(s, startIndex);
            const hi = Math.min(e, endIndex);
            if (hi > lo) {
              out += content.slice(lo - s, hi - s);
            }
          }
        } else if (el.table) {
          for (const row of el.table.tableRows ?? []) {
            for (const cell of row.tableCells ?? []) {
              visit(cell.content);
            }
          }
        }
      }
    };
    visit(raw.body?.content);
    return out;
  }

  applyBatch(requests: DocsBatchRequest[]): void {
    for (const req of requests) {
      this.allSentRequests.push(req);

      if ("insertText" in req) {
        const { index } = req.insertText.location;
        const { text } = req.insertText;
        const raw = this.toResponse();
        let handled = false;

        // Check body paragraphs first so inserting '\n' splits into real body SimParas
        const scanBody = raw.body?.content ?? [];
        for (let bi = 0; bi < scanBody.length; bi++) {
          const el = scanBody[bi];
          const simB = this.blocks[bi];
          if (el.paragraph && simB.kind === "p") {
            const s = el.startIndex!;
            const e = el.endIndex!;
            if (index >= s && index < e) {
              const off = index - s;
              const combined = simB.text.slice(0, off) + text + simB.text.slice(off);
              const parts = combined.split("\n");
              simB.text = parts[0];
              simB.runs = undefined;
              if (parts.length > 1) {
                const inserted: SimPara[] = parts.slice(1).map((t) => ({ kind: "p", text: t }));
                this.blocks.splice(bi + 1, 0, ...inserted);
              }
              handled = true;
              break;
            }
          } else if (el.table && simB.kind === "t") {
            const rows = el.table.tableRows ?? [];
            for (let r = 0; r < rows.length && !handled; r++) {
              const cells = rows[r].tableCells ?? [];
              for (let c = 0; c < cells.length && !handled; c++) {
                const cParas = cells[c].content ?? [];
                const simParas = simB.rows[r][c].paras;
                for (let pi = 0; pi < cParas.length; pi++) {
                  const s = cParas[pi].startIndex!;
                  const e = cParas[pi].endIndex!;
                  if (index >= s && index < e) {
                    const off = index - s;
                    const cur = simParas[pi];
                    const combined = cur.text.slice(0, off) + text + cur.text.slice(off);
                    const parts = combined.split("\n");
                    cur.text = parts[0];
                    cur.runs = undefined;
                    if (parts.length > 1) {
                      const inserted: SimPara[] = parts.slice(1).map((t) => ({ kind: "p", text: t }));
                      simParas.splice(pi + 1, 0, ...inserted);
                    }
                    handled = true;
                    break;
                  }
                }
              }
            }
          }
        }
        assert.ok(handled, `insertText index ${index} did not match any paragraph`);
      } else if ("deleteContentRange" in req) {
        const { startIndex, endIndex } = req.deleteContentRange.range;
        const len = endIndex - startIndex;
        assert.ok(len > 0, "deleteContentRange must have endIndex > startIndex");
        const raw = this.toResponse();
        let handled = false;
        const scanBody = raw.body?.content ?? [];
        for (let bi = 0; bi < scanBody.length; bi++) {
          const el = scanBody[bi];
          const simB = this.blocks[bi];
          if (el.paragraph && simB.kind === "p") {
            const s = el.startIndex!;
            const e = el.endIndex!;
            if (startIndex >= s && endIndex < e) {
              const off = startIndex - s;
              simB.text = simB.text.slice(0, off) + simB.text.slice(off + len);
              simB.runs = undefined;
              handled = true;
              break;
            }
            // Cross-paragraph delete merging bi and bi+1
            if (startIndex >= s && startIndex < e && endIndex >= e && bi + 1 < this.blocks.length && this.blocks[bi + 1].kind === "p") {
              const off = startIndex - s;
              const nextP = this.blocks[bi + 1] as SimPara;
              const remInNext = endIndex - e;
              simB.text = simB.text.slice(0, off) + nextP.text.slice(remInNext);
              simB.runs = undefined;
              this.blocks.splice(bi + 1, 1);
              handled = true;
              break;
            }
          } else if (el.table && simB.kind === "t") {
            const rows = el.table.tableRows ?? [];
            for (let r = 0; r < rows.length && !handled; r++) {
              const cells = rows[r].tableCells ?? [];
              for (let c = 0; c < cells.length && !handled; c++) {
                const cParas = cells[c].content ?? [];
                const simParas = simB.rows[r][c].paras;
                for (let pi = 0; pi < cParas.length; pi++) {
                  const s = cParas[pi].startIndex!;
                  const e = cParas[pi].endIndex!;
                  if (startIndex >= s && endIndex < e) {
                    const off = startIndex - s;
                    simParas[pi].text = simParas[pi].text.slice(0, off) + simParas[pi].text.slice(off + len);
                    simParas[pi].runs = undefined;
                    handled = true;
                    break;
                  }
                  if (startIndex >= s && startIndex < e && endIndex >= e && pi + 1 < simParas.length) {
                    const off = startIndex - s;
                    const remInNext = endIndex - e;
                    simParas[pi].text = simParas[pi].text.slice(0, off) + simParas[pi + 1].text.slice(remInNext);
                    simParas[pi].runs = undefined;
                    simParas.splice(pi + 1, 1);
                    handled = true;
                    break;
                  }
                }
              }
            }
          }
        }
        assert.ok(handled, `deleteContentRange [${startIndex}, ${endIndex}) did not match`);
      } else if ("insertTable" in req) {
        const { rows, columns, location } = req.insertTable;
        const raw = this.toResponse();
        const scanBody = raw.body?.content ?? [];
        let insertBlockIdx = this.blocks.length;
        for (let bi = 0; bi < scanBody.length; bi++) {
          const el = scanBody[bi];
          if (location.index >= el.startIndex! && location.index < el.endIndex!) {
            insertBlockIdx = bi + 1;
            break;
          }
        }
        const newTbl: SimTable = {
          kind: "t",
          rows: Array.from({ length: rows }, () =>
            Array.from({ length: columns }, () => ({
              paras: [{ kind: "p", text: "" }],
            }))
          ),
        };
        // Google Docs always ensures a trailing paragraph right after an inserted table
        this.blocks.splice(insertBlockIdx, 0, newTbl, { kind: "p", text: "" });
      } else if ("insertTableRow" in req) {
        const { tableStartLocation, rowIndex, insertBelow } = req.insertTableRow.tableCellLocation
          ? { ...req.insertTableRow.tableCellLocation, insertBelow: req.insertTableRow.insertBelow }
          : { tableStartLocation: { index: 0 }, rowIndex: 0, insertBelow: true };
        const raw = this.toResponse();
        const scanBody = raw.body?.content ?? [];
        for (let bi = 0; bi < scanBody.length; bi++) {
          const el = scanBody[bi];
          const simB = this.blocks[bi];
          if (el.table && simB.kind === "t" && el.startIndex === tableStartLocation.index) {
            const cols = simB.rows[0]?.length ?? 1;
            const newRow = Array.from({ length: cols }, () => ({
              paras: [{ kind: "p" as const, text: "" }],
            }));
            const at = insertBelow ? rowIndex + 1 : rowIndex;
            simB.rows.splice(at, 0, newRow);
            break;
          }
        }
      } else if ("updateTextStyle" in req) {
        const { startIndex, endIndex } = req.updateTextStyle.range;
        this.appliedTextStyles.push({
          startIndex,
          endIndex,
          text: this.extractTextAtRange(startIndex, endIndex),
          textStyle: req.updateTextStyle.textStyle,
          fields: req.updateTextStyle.fields,
        });
      } else if ("updateParagraphStyle" in req) {
        this.appliedParaStyles.push({
          startIndex: req.updateParagraphStyle.range.startIndex,
          endIndex: req.updateParagraphStyle.range.endIndex,
          paragraphStyle: req.updateParagraphStyle.paragraphStyle,
          fields: req.updateParagraphStyle.fields,
        });
      } else if ("createParagraphBullets" in req) {
        this.appliedBullets.push({
          startIndex: req.createParagraphBullets.range.startIndex,
          endIndex: req.createParagraphBullets.range.endIndex,
          bulletPreset: req.createParagraphBullets.bulletPreset,
        });
      } else if ("updateTableCellStyle" in req) {
        const loc = req.updateTableCellStyle.tableRange.tableCellLocation;
        this.appliedCellStyles.push({
          tableStart: loc.tableStartLocation.index,
          row: loc.rowIndex,
          col: loc.columnIndex,
          style: req.updateTableCellStyle.tableCellStyle,
          fields: req.updateTableCellStyle.fields,
        });
      }
    }
  }
}

function escapeV2(s: string): string {
  return s.replace(/\\/g, "\\\\").replace(/</g, "\\<");
}

/** Wrap a plain string as a realistic Codec v2 stream with a typo + DEL + pause. */
function makeRealisticV2(text: string): string {
  if (text.length < 6) return escapeV2(text);
  const mid = Math.floor(text.length / 2);
  const a = escapeV2(text.slice(0, mid));
  const b = escapeV2(text.slice(mid));
  return `${a}xz<DEL_2><W_500>${b}`;
}

// ---------------------------------------------------------------------------
// Test 1: Exact Template Fingerprint Matching
// ---------------------------------------------------------------------------

test("compareTemplateMatch: exact match on copy (different id/title), fails on any diff", () => {
  const blocks: SimBlock[] = [
    { kind: "p", text: "Lab Report Template" },
    { kind: "p", text: "Name: " },
    {
      kind: "t",
      rows: [
        [{ paras: [{ kind: "p", text: "Trial" }] }, { paras: [{ kind: "p", text: "Result" }] }],
        [{ paras: [{ kind: "p", text: "1" }] }, { paras: [{ kind: "p", text: "" }] }],
      ],
    },
  ];
  const tmpl = parseGoogleDoc(buildMockGoogleDoc("tmpl_1", "Original Template", blocks));
  const exactCopy = parseGoogleDoc(buildMockGoogleDoc("copy_99", "My Copy of Template", blocks));

  assert.deepEqual(compareTemplateMatch(tmpl.snapshot, exactCopy.snapshot), { ok: true });

  // Mutate 1 character in table cell (1,1)
  const mutatedBlocks = structuredClone(blocks);
  (mutatedBlocks[2] as SimTable).rows[1][1].paras[0].text = "42";
  const badTarget = parseGoogleDoc(buildMockGoogleDoc("copy_bad", "Bad Copy", mutatedBlocks));
  const res = compareTemplateMatch(tmpl.snapshot, badTarget.snapshot);
  assert.equal(res.ok, false);
  if (!res.ok) {
    assert.match(res.reason, /row 2, col 2/i);
  }

  // Mutate 1 paragraph
  const mutatedPara = structuredClone(blocks);
  (mutatedPara[1] as SimPara).text = "Name: Lucas";
  const badParaTarget = parseGoogleDoc(buildMockGoogleDoc("copy_bad2", "Bad Copy 2", mutatedPara));
  const res2 = compareTemplateMatch(tmpl.snapshot, badParaTarget.snapshot);
  assert.equal(res2.ok, false);
  if (!res2.ok) {
    assert.match(res2.reason, /Paragraph 2/i);
  }
});

// ---------------------------------------------------------------------------
// Test 2: Template Worksheet (Inline Prompt + Placeholder + Formatting + Colors + Bullets)
// ---------------------------------------------------------------------------

test("Template worksheet diff + formatting (bold, italic, bg highlight, fg color, heading, bullets)", async () => {
  const templateBlocks: SimBlock[] = [
    { kind: "p", text: "Physics Worksheet" },
    { kind: "p", text: "Name: " },
    { kind: "p", text: "Date: [DATE]" },
    { kind: "p", text: "Question 1: Explain gravity." },
    { kind: "p", text: "" },
    { kind: "p", text: "Question 2: Key takeaways." },
    { kind: "p", text: "" },
  ];

  const yellowBg = { color: { rgbColor: { red: 1, green: 0.95, blue: 0.4 } } };
  const blueFg = { color: { rgbColor: { red: 0.1, green: 0.3, blue: 0.9 } } };

  const fromBlocks: SimBlock[] = [
    { kind: "p", text: "Physics Worksheet" },
    {
      kind: "p",
      text: "Name: Lucas Zhang",
      runs: [
        { text: "Name: " },
        { text: "Lucas Zhang", style: { bold: true } },
      ],
    },
    {
      kind: "p",
      text: "Date: Nov 30, 2026",
      runs: [
        { text: "Date: " },
        { text: "Nov 30, 2026", style: { foregroundColor: blueFg } },
      ],
    },
    { kind: "p", text: "Question 1: Explain gravity." },
    {
      kind: "p",
      text: "Gravity pulls objects with mass together.",
      runs: [
        { text: "Gravity pulls " },
        { text: "objects with mass", style: { backgroundColor: yellowBg, italic: true } },
        { text: " together." },
      ],
    },
    {
      kind: "p",
      text: "It governs planetary orbits.",
      paragraphStyle: { alignment: "JUSTIFIED" },
    },
    { kind: "p", text: "Question 2: Key takeaways." },
    {
      kind: "p",
      text: "Proportional to mass",
      bullet: { listId: "list_1", nestingLevel: 0 },
    },
    {
      kind: "p",
      text: "Inverse square of distance",
      bullet: { listId: "list_1", nestingLevel: 0 },
    },
  ];

  const lists: GoogleDocResponse["lists"] = {
    list_1: { listProperties: { nestingLevels: [{ glyphSymbol: "●" }] } },
  };

  const parsedTmpl = parseGoogleDoc(buildMockGoogleDoc("t1", "Worksheet Blank", templateBlocks));
  const parsedFrom = parseGoogleDoc(buildMockGoogleDoc("f1", "Worksheet Filled", fromBlocks, lists));
  const plan = computeDocFillPlan(parsedTmpl, parsedFrom);

  // Should generate 4 missing text slots (Name suffix, Date replacement, Q1 multi-para, Q2 bullets)
  // and NEVER touch "Physics Worksheet", "Question 1:...", or "Question 2:..."!
  assert.equal(plan.summary.textSlots, 4);
  for (const s of plan.steps) {
    if (s.kind === "text_slot") {
      s.eventsV2 = makeRealisticV2(s.text);
    }
  }

  const engine = new MockGoogleDocsEngine(templateBlocks, lists);
  const res = await executeDocFillPlan(plan, {}, {
    isCancelled: () => false,
    sleep: async () => {},
    sendBatch: async (reqs) => {
      engine.applyBatch(reqs);
      return true;
    },
    fetchRawDoc: async () => engine.toResponse(),
    onProgress: async () => {},
  });

  assert.equal(res.completed, true);
  const finalParsed = parseGoogleDoc(engine.toResponse());
  assert.deepEqual(
    finalParsed.snapshot.blocks,
    parsedFrom.snapshot.blocks,
    "Replayed worksheet text & paragraphs must match From Doc 100% identically!"
  );

  // Verify exact formatting applied to exact text spans!
  assert.ok(
    engine.appliedTextStyles.some((s) => s.text === "Lucas Zhang" && s.textStyle.bold === true),
    "Bold must be applied to 'Lucas Zhang'"
  );
  assert.ok(
    engine.appliedTextStyles.some(
      (s) => s.text === "Nov 30, 2026" && s.fields.includes("foregroundColor")
    ),
    "Foreground color must be applied to 'Nov 30, 2026'"
  );
  assert.ok(
    engine.appliedTextStyles.some(
      (s) =>
        s.text === "objects with mass" &&
        s.textStyle.italic === true &&
        s.fields.includes("backgroundColor")
    ),
    "Yellow background highlight + italic must be applied to 'objects with mass'"
  );
  assert.ok(
    engine.appliedBullets.some((b) => b.bulletPreset === "BULLET_DISC_CIRCLE_SQUARE"),
    "Bullet list must be created for Q2 takeaways"
  );
  assert.ok(
    engine.appliedParaStyles.some((p) => p.paragraphStyle.alignment === "JUSTIFIED"),
    "Paragraph alignment must be preserved"
  );
});

// ---------------------------------------------------------------------------
// Test 3: Template Table Cell-by-Cell Diff + Extra Rows + Cell Background Color
// ---------------------------------------------------------------------------

test("Template table: cell-by-cell fill + extra table rows + cell shading + trailing paragraph", async () => {
  const templateBlocks: SimBlock[] = [
    { kind: "p", text: "Experiment Results" },
    {
      kind: "t",
      rows: [
        [{ paras: [{ kind: "p", text: "Sample" }] }, { paras: [{ kind: "p", text: "Observation" }] }],
        [{ paras: [{ kind: "p", text: "A" }] }, { paras: [{ kind: "p", text: "" }] }],
      ],
    },
    { kind: "p", text: "Summary:" },
    { kind: "p", text: "" },
  ];

  const greenCellBg = { color: { rgbColor: { red: 0.85, green: 0.96, blue: 0.85 } } };
  const fromBlocks: SimBlock[] = [
    { kind: "p", text: "Experiment Results" },
    {
      kind: "t",
      rows: [
        [{ paras: [{ kind: "p", text: "Sample" }] }, { paras: [{ kind: "p", text: "Observation" }] }],
        [
          { paras: [{ kind: "p", text: "A" }] },
          {
            cellStyle: { backgroundColor: greenCellBg },
            paras: [
              {
                kind: "p",
                text: "Turned bright blue",
                runs: [
                  { text: "Turned " },
                  { text: "bright blue", style: { bold: true } },
                ],
              },
              { kind: "p", text: "No precipitate formed" },
            ],
          },
        ],
        [
          { paras: [{ kind: "p", text: "B" }] },
          {
            cellStyle: { backgroundColor: greenCellBg },
            paras: [{ kind: "p", text: "Bubbled rapidly" }],
          },
        ],
      ],
    },
    { kind: "p", text: "Summary:" },
    { kind: "p", text: "Both reactions matched predictions." },
  ];

  const parsedTmpl = parseGoogleDoc(buildMockGoogleDoc("t2", "Lab Blank", templateBlocks));
  const parsedFrom = parseGoogleDoc(buildMockGoogleDoc("f2", "Lab Filled", fromBlocks));
  const plan = computeDocFillPlan(parsedTmpl, parsedFrom);

  assert.equal(plan.summary.addedTableRows, 1);
  assert.ok(plan.summary.tableCellSlots >= 3); // (1,1), (2,0), (2,1)
  for (const s of plan.steps) {
    if (s.kind === "text_slot") {
      s.eventsV2 = makeRealisticV2(s.text);
    }
  }

  const engine = new MockGoogleDocsEngine(templateBlocks);
  const res = await executeDocFillPlan(plan, {}, {
    isCancelled: () => false,
    sleep: async () => {},
    sendBatch: async (reqs) => {
      engine.applyBatch(reqs);
      return true;
    },
    fetchRawDoc: async () => engine.toResponse(),
    onProgress: async () => {},
  });

  assert.equal(res.completed, true);
  const finalParsed = parseGoogleDoc(engine.toResponse());
  assert.deepEqual(
    finalParsed.snapshot.blocks,
    parsedFrom.snapshot.blocks,
    "Table cells, newly added row, and trailing Summary paragraph must match 100%!"
  );
  assert.ok(
    engine.appliedCellStyles.some((c) => c.row === 1 && c.col === 1 && c.fields.includes("backgroundColor")),
    "Existing cell (1,1) background color must be applied"
  );
  assert.ok(
    engine.appliedCellStyles.some((c) => c.row === 2 && c.col === 1 && c.fields.includes("backgroundColor")),
    "New row cell (2,1) background color must be applied"
  );
  assert.ok(
    engine.appliedTextStyles.some((s) => s.text === "bright blue" && s.textStyle.bold === true),
    "Bold inside table cell must align to exact span 'bright blue'"
  );
});

// ---------------------------------------------------------------------------
// Test 4: Standard Mode (Empty Target) with Headings + New Table + Post-Table Paragraph
// ---------------------------------------------------------------------------

test("Standard mode (no template): heading + intro + brand-new table + closing paragraph", async () => {
  const fromBlocks: SimBlock[] = [
    {
      kind: "p",
      text: "Quarterly Overview",
      paragraphStyle: { namedStyleType: "HEADING_1" },
      runs: [{ text: "Quarterly Overview", style: { bold: true, fontSize: { magnitude: 18, unit: "PT" } } }],
    },
    {
      kind: "p",
      text: "See the metrics below.",
      runs: [
        { text: "See the " },
        { text: "metrics", style: { link: { url: "https://example.com" }, underline: true } },
        { text: " below." },
      ],
    },
    {
      kind: "t",
      rows: [
        [
          {
            cellStyle: { backgroundColor: { color: { rgbColor: { red: 0.9, green: 0.9, blue: 0.95 } } } },
            paras: [{ kind: "p", text: "Quarter", runs: [{ text: "Quarter", style: { bold: true } }] }],
          },
          {
            cellStyle: { backgroundColor: { color: { rgbColor: { red: 0.9, green: 0.9, blue: 0.95 } } } },
            paras: [{ kind: "p", text: "Growth", runs: [{ text: "Growth", style: { bold: true } }] }],
          },
        ],
        [
          { paras: [{ kind: "p", text: "Q1" }] },
          { paras: [{ kind: "p", text: "+18%" }] },
        ],
      ],
    },
    { kind: "p", text: "Outlook remains strong." },
  ];

  const parsedEmpty = parseGoogleDoc(createEmptyGoogleDoc());
  const parsedFrom = parseGoogleDoc(buildMockGoogleDoc("f3", "Quarterly", fromBlocks));
  const plan = computeDocFillPlan(parsedEmpty, parsedFrom);

  assert.equal(plan.summary.newTables, 1);
  for (const s of plan.steps) {
    if (s.kind === "text_slot") {
      s.eventsV2 = makeRealisticV2(s.text);
    }
  }

  const engine = new MockGoogleDocsEngine([{ kind: "p", text: "" }]);
  const res = await executeDocFillPlan(plan, {}, {
    isCancelled: () => false,
    sleep: async () => {},
    sendBatch: async (reqs) => {
      engine.applyBatch(reqs);
      return true;
    },
    fetchRawDoc: async () => engine.toResponse(),
    onProgress: async () => {},
  });

  assert.equal(res.completed, true);
  const finalParsed = parseGoogleDoc(engine.toResponse());
  assert.deepEqual(finalParsed.snapshot.blocks, parsedFrom.snapshot.blocks);
  assert.ok(
    engine.appliedParaStyles.some((p) => p.paragraphStyle.namedStyleType === "HEADING_1"),
    "HEADING_1 must be applied"
  );
  assert.ok(
    engine.appliedTextStyles.some((s) => s.text === "metrics" && s.textStyle.link?.url === "https://example.com"),
    "Link styling must be preserved"
  );
  assert.equal(engine.appliedCellStyles.length, 2, "Header row cell shading must be applied");
});

// ---------------------------------------------------------------------------
// Test 5: Style-Only Update on Unchanged Template Text
// ---------------------------------------------------------------------------

test("Style-only diff on unchanged template text applies highlight/bold cleanly", async () => {
  const tmplBlocks: SimBlock[] = [{ kind: "p", text: "Important Note" }];
  const fromBlocks: SimBlock[] = [
    {
      kind: "p",
      text: "Important Note",
      runs: [
        { text: "Important " },
        {
          text: "Note",
          style: {
            bold: true,
            backgroundColor: { color: { rgbColor: { red: 1, green: 1, blue: 0 } } },
          },
        },
      ],
    },
  ];
  const plan = computeDocFillPlan(
    parseGoogleDoc(buildMockGoogleDoc("t5", "T", tmplBlocks)),
    parseGoogleDoc(buildMockGoogleDoc("f5", "F", fromBlocks))
  );
  assert.equal(plan.summary.textSlots, 0);
  assert.equal(plan.summary.styleOnlyUpdates, 1);

  const engine = new MockGoogleDocsEngine(tmplBlocks);
  await executeDocFillPlan(plan, {}, {
    isCancelled: () => false,
    sleep: async () => {},
    sendBatch: async (reqs) => {
      engine.applyBatch(reqs);
      return true;
    },
    fetchRawDoc: async () => engine.toResponse(),
    onProgress: async () => {},
  });
  assert.ok(
    engine.appliedTextStyles.some((s) => s.text === "Note" && s.textStyle.bold === true && s.fields.includes("backgroundColor"))
  );
});

// ---------------------------------------------------------------------------
// Test 6: Pause & Character-Exact Resume Mid-Slot + Batched 1-Letter Verification
// ---------------------------------------------------------------------------

test("Pause mid-slot and resume produces 100% identical document with 1-letter sub-ops", async () => {
  const templateBlocks: SimBlock[] = [
    { kind: "p", text: "Section A:" },
    { kind: "p", text: "" },
    {
      kind: "t",
      rows: [
        [{ paras: [{ kind: "p", text: "Item" }] }, { paras: [{ kind: "p", text: "Details" }] }],
        [{ paras: [{ kind: "p", text: "1" }] }, { paras: [{ kind: "p", text: "" }] }],
      ],
    },
  ];
  const fromBlocks: SimBlock[] = [
    { kind: "p", text: "Section A:" },
    { kind: "p", text: "First answer written with typos and pauses cleanly." },
    {
      kind: "t",
      rows: [
        [{ paras: [{ kind: "p", text: "Item" }] }, { paras: [{ kind: "p", text: "Details" }] }],
        [
          { paras: [{ kind: "p", text: "1" }] },
          { paras: [{ kind: "p", text: "Detailed table explanation split across pause and resume!" }] },
        ],
      ],
    },
  ];

  const parsedTmpl = parseGoogleDoc(buildMockGoogleDoc("t6", "T6", templateBlocks));
  const parsedFrom = parseGoogleDoc(buildMockGoogleDoc("f6", "F6", fromBlocks));
  const plan = computeDocFillPlan(parsedTmpl, parsedFrom);
  for (const s of plan.steps) {
    if (s.kind === "text_slot") {
      s.eventsV2 = makeRealisticV2(s.text);
    }
  }

  const stats = countPlanOpsAndDuration(plan);
  assert.ok(stats.totalOps >= 4 && stats.totalDurationSec >= 5);

  const engine = new MockGoogleDocsEngine(templateBlocks);
  let batchesSent = 0;
  let paused = false;

  // Run 1: pause right after batch #2 (mid-execution!)
  const run1 = await executeDocFillPlan(plan, {}, {
    isCancelled: () => paused,
    sleep: async () => {},
    sendBatch: async (reqs) => {
      engine.applyBatch(reqs);
      batchesSent++;
      if (batchesSent >= 2) paused = true;
      return true;
    },
    fetchRawDoc: async () => engine.toResponse(),
    onProgress: async () => {},
  });

  assert.equal(run1.completed, false, "First run should pause mid-plan");

  // Run 2: resume from exact saved PlanProgressState
  const run2 = await executeDocFillPlan(plan, run1.state, {
    isCancelled: () => false,
    sleep: async () => {},
    sendBatch: async (reqs) => {
      engine.applyBatch(reqs);
      return true;
    },
    fetchRawDoc: async () => engine.toResponse(),
    onProgress: async () => {},
  });

  assert.equal(run2.completed, true, "Resumed run should complete cleanly");
  const finalParsed = parseGoogleDoc(engine.toResponse());
  assert.deepEqual(
    finalParsed.snapshot.blocks,
    parsedFrom.snapshot.blocks,
    "Paused & resumed document must match From Doc 100% identically!"
  );

  // Verify EVERY insertText from typing is 1 character per sub-request!
  const insertReqs = engine.allSentRequests.filter(
    (r): r is Extract<DocsBatchRequest, { insertText: unknown }> => "insertText" in r
  );
  assert.ok(insertReqs.length > 40);
  for (const ir of insertReqs) {
    assert.equal(
      Array.from(ir.insertText.text).length,
      1,
      `Expected 1-letter insertText sub-op, got ${JSON.stringify(ir.insertText.text)}`
    );
  }
});

// ---------------------------------------------------------------------------
// Test 7: Style Inheritance Reset + Surrogate-Pair Emojis + Coalesced Numbered List
// ---------------------------------------------------------------------------

test("Inline style reset after bold/highlighted prompt + surrogate emojis + contiguous numbered list", async () => {
  const yellow = { color: { rgbColor: { red: 1, green: 0.95, blue: 0.5 } } };
  const templateBlocks: SimBlock[] = [
    {
      kind: "p",
      text: "Author: ",
      runs: [{ text: "Author: ", style: { bold: true, backgroundColor: yellow } }],
    },
    { kind: "p", text: "Steps:" },
    { kind: "p", text: "" },
  ];

  const fromBlocks: SimBlock[] = [
    {
      kind: "p",
      text: "Author: Lucas 🚀 (Lead)",
      runs: [
        { text: "Author: ", style: { bold: true, backgroundColor: yellow } },
        { text: "Lucas 🚀 ", style: {} },
        { text: "(Lead)", style: { italic: true } },
      ],
    },
    { kind: "p", text: "Steps:" },
    { kind: "p", text: "First step ✨", bullet: { listId: "num1" } },
    { kind: "p", text: "Second step", bullet: { listId: "num1" } },
    { kind: "p", text: "Third step", bullet: { listId: "num1" } },
  ];

  const lists = {
    num1: { listProperties: { nestingLevels: [{ glyphType: "DECIMAL" }] } },
  };
  const parsedTmpl = parseGoogleDoc(buildMockGoogleDoc("t7", "T7", templateBlocks));
  const parsedFrom = parseGoogleDoc(
    buildMockGoogleDoc("f7", "F7", fromBlocks, lists)
  );

  const plan = computeDocFillPlan(parsedTmpl, parsedFrom);
  for (const s of plan.steps) {
    if (s.kind === "text_slot") {
      s.eventsV2 = makeRealisticV2(s.text);
    }
  }

  const engine = new MockGoogleDocsEngine(templateBlocks);
  const res = await executeDocFillPlan(plan, {}, {
    isCancelled: () => false,
    sleep: async () => {},
    sendBatch: async (reqs) => {
      engine.applyBatch(reqs);
      return true;
    },
    fetchRawDoc: async () => engine.toResponse(),
    onProgress: async () => {},
  });

  assert.equal(res.completed, true);
  const finalParsed = parseGoogleDoc(engine.toResponse());
  assert.deepEqual(finalParsed.snapshot.blocks, parsedFrom.snapshot.blocks);

  // Verify "Lucas 🚀 " explicitly resets bold: false & backgroundColor: {} (preventing bleed!)
  const resetRun = engine.appliedTextStyles.find(
    (s) => s.text === "Lucas 🚀 " && s.textStyle.bold === false
  );
  assert.ok(
    resetRun,
    `Expected style reset on "Lucas 🚀 ", got: ${JSON.stringify(engine.appliedTextStyles)}`
  );
  assert.ok(
    resetRun.fields.includes("backgroundColor"),
    "Expected backgroundColor to be cleared after yellow template prompt"
  );

  // Verify "(Lead)" got italic + bold: false at the exact UTF-16 offset after surrogate emoji!
  const leadRun = engine.appliedTextStyles.find(
    (s) => s.text === "(Lead)" && s.textStyle.italic === true && s.textStyle.bold === false
  );
  assert.ok(leadRun, 'Expected "(Lead)" to have italic:true and bold:false');

  // Verify all 3 numbered items coalesced into a SINGLE createParagraphBullets call!
  const numberedBullets = engine.appliedBullets.filter(
    (b) => b.bulletPreset === "NUMBERED_DECIMAL_ALPHA_ROMAN"
  );
  assert.equal(
    numberedBullets.length,
    1,
    `Expected 1 coalesced numbered list request, got ${numberedBullets.length}`
  );
});

// ---------------------------------------------------------------------------
// Test 8: Brand-New Table Inserted BEFORE an Existing Template Table
// ---------------------------------------------------------------------------

test("Brand-new table inserted BEFORE an existing template table preserves exact table indices", async () => {
  const templateBlocks: SimBlock[] = [
    { kind: "p", text: "Executive Summary" },
    { kind: "p", text: "" },
    { kind: "p", text: "Appendix Table" },
    {
      kind: "t",
      rows: [
        [{ paras: [{ kind: "p", text: "Key" }] }, { paras: [{ kind: "p", text: "Value" }] }],
        [{ paras: [{ kind: "p", text: "Status" }] }, { paras: [{ kind: "p", text: "" }] }],
      ],
    },
  ];

  const fromBlocks: SimBlock[] = [
    { kind: "p", text: "Executive Summary" },
    {
      kind: "t",
      rows: [
        [{ paras: [{ kind: "p", text: "Quarter" }] }, { paras: [{ kind: "p", text: "Score" }] }],
        [{ paras: [{ kind: "p", text: "Q4" }] }, { paras: [{ kind: "p", text: "98%" }] }],
      ],
    },
    { kind: "p", text: "Appendix Table" },
    {
      kind: "t",
      rows: [
        [{ paras: [{ kind: "p", text: "Key" }] }, { paras: [{ kind: "p", text: "Value" }] }],
        [{ paras: [{ kind: "p", text: "Status" }] }, { paras: [{ kind: "p", text: "Complete" }] }],
        [{ paras: [{ kind: "p", text: "Owner" }] }, { paras: [{ kind: "p", text: "Lucas" }] }],
      ],
    },
  ];

  const parsedTmpl = parseGoogleDoc(buildMockGoogleDoc("t8", "T8", templateBlocks));
  const parsedFrom = parseGoogleDoc(buildMockGoogleDoc("f8", "F8", fromBlocks));

  const plan = computeDocFillPlan(parsedTmpl, parsedFrom);
  assert.equal(plan.summary.newTables, 1);
  assert.equal(plan.summary.addedTableRows, 1);
  for (const s of plan.steps) {
    if (s.kind === "text_slot") {
      s.eventsV2 = makeRealisticV2(s.text);
    }
  }

  const engine = new MockGoogleDocsEngine(templateBlocks);
  const res = await executeDocFillPlan(plan, {}, {
    isCancelled: () => false,
    sleep: async () => {},
    sendBatch: async (reqs) => {
      engine.applyBatch(reqs);
      return true;
    },
    fetchRawDoc: async () => engine.toResponse(),
    onProgress: async () => {},
  });

  assert.equal(res.completed, true);
  const finalParsed = parseGoogleDoc(engine.toResponse());
  assert.equal(finalParsed.tables.length, 2);
  assert.deepEqual(
    finalParsed.tables[0].cells.map((r) => r.map((c) => c.paragraphs.map((p) => p.text))),
    [
      [["Quarter"], ["Score"]],
      [["Q4"], ["98%"]],
    ]
  );
  assert.deepEqual(
    finalParsed.tables[1].cells.map((r) => r.map((c) => c.paragraphs.map((p) => p.text))),
    [
      [["Key"], ["Value"]],
      [["Status"], ["Complete"]],
      [["Owner"], ["Lucas"]],
    ]
  );
});

// ---------------------------------------------------------------------------
// Test 9: Regression for MongoDB BSON null slotBaseIndex + 2-table rubric w/ multi-para cell
// ---------------------------------------------------------------------------

test("Regression: BSON null slotBaseIndex + 2-table rubric with multi-paragraph cell keeps all insertText indices inside valid paragraphs", async () => {
  const templateBlocks: SimBlock[] = [
    { kind: "p", text: "RUBRIC ROW 3:" },
    { kind: "p", text: "" },
    {
      kind: "t",
      rows: [
        [
          { paras: [{ kind: "p", text: "Performance technique" }] },
          { paras: [{ kind: "p", text: "student(s) involved" }] },
          { paras: [{ kind: "p", text: "Time stamp" }] },
        ],
        [
          { paras: [{ kind: "p", text: "1. Eye contact" }] },
          { paras: [{ kind: "p", text: "" }] },
          { paras: [{ kind: "p", text: "" }] },
        ],
      ],
    },
    { kind: "p", text: "" },
    { kind: "p", text: "RUBRIC ROW 4:" },
    {
      kind: "t",
      rows: [
        [
          { paras: [{ kind: "p", text: "Visual media principle" }] },
          { paras: [{ kind: "p", text: "Why was it effective?" }] },
          { paras: [{ kind: "p", text: "Time stamp" }] },
        ],
        [
          { paras: [{ kind: "p", text: "2. Simple does not equal dumb" }] },
          { paras: [{ kind: "p", text: "" }] },
          { paras: [{ kind: "p", text: "" }] },
        ],
      ],
    },
  ];

  const fromBlocks: SimBlock[] = [
    { kind: "p", text: "RUBRIC ROW 3:" },
    { kind: "p", text: "" },
    {
      kind: "t",
      rows: [
        [
          { paras: [{ kind: "p", text: "Performance technique" }] },
          { paras: [{ kind: "p", text: "student(s) involved" }] },
          { paras: [{ kind: "p", text: "Time stamp" }] },
        ],
        [
          { paras: [{ kind: "p", text: "1. Eye contact" }] },
          { paras: [{ kind: "p", text: "Jason, Michelle, Huxley" }] },
          { paras: [{ kind: "p", text: "6:54-7:11" }] },
        ],
      ],
    },
    { kind: "p", text: "" },
    { kind: "p", text: "RUBRIC ROW 4:" },
    {
      kind: "t",
      rows: [
        [
          { paras: [{ kind: "p", text: "Visual media principle" }] },
          { paras: [{ kind: "p", text: "Why was it effective?" }] },
          { paras: [{ kind: "p", text: "Time stamp" }] },
        ],
        [
          { paras: [{ kind: "p", text: "2. Simple does not equal dumb" }] },
          {
            paras: [
              { kind: "p", text: "First paragraph explanation." },
              { kind: "p", text: "Second paragraph with details." },
            ],
          },
          { paras: [{ kind: "p", text: "7:11 (Slide 10)" }] },
        ],
      ],
    },
  ];

  const parsedTmpl = parseGoogleDoc(buildMockGoogleDoc("t9", "T9", templateBlocks));
  const parsedFrom = parseGoogleDoc(buildMockGoogleDoc("f9", "F9", fromBlocks));
  const plan = computeDocFillPlan(parsedTmpl, parsedFrom);
  for (const s of plan.steps) {
    if (s.kind === "text_slot") {
      s.eventsV2 = makeRealisticV2(s.text);
    }
  }

  const engine = new MockGoogleDocsEngine(templateBlocks);
  // Explicitly pass MongoDB-style `slotBaseIndex: null`!
  const res = await executeDocFillPlan(
    plan,
    {
      currentStepIndex: 0,
      slotOpIndex: 0,
      slotBaseIndex: null as unknown as number,
      cumulativeDelta: 0,
    },
    {
      isCancelled: () => false,
      sleep: async () => {},
      sendBatch: async (reqs) => {
        for (const r of reqs) {
          if ("insertText" in r) {
            assert.ok(
              r.insertText.location.index >= 1,
              `insertText index must be >= 1, got ${r.insertText.location.index}`
            );
          }
        }
        engine.applyBatch(reqs);
        return true;
      },
      fetchRawDoc: async () => engine.toResponse(),
      onProgress: async () => {},
    }
  );

  assert.equal(res.completed, true);
  const finalParsed = parseGoogleDoc(engine.toResponse());
  assert.deepEqual(finalParsed.snapshot.blocks, parsedFrom.snapshot.blocks);
});
