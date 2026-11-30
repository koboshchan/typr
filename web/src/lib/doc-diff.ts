import crypto from "node:crypto";
import type {
  DocsBatchRequest,
  DocsOptionalColor,
  DocsParagraphStyle,
  DocsStructuralElement,
  DocsTableCellStyle,
  DocsTextStyle,
  GoogleDocResponse,
} from "./google-docs";

// ---------------------------------------------------------------------------
// 1. Parsed Google Doc Model & Exact Template Fingerprinting
// ---------------------------------------------------------------------------

export interface StyledRun {
  text: string;
  startUtf16: number; // offset inside paragraph text (0-based)
  endUtf16: number;
  style: DocsTextStyle;
  fields: string;
}

export interface ParsedParagraph {
  kind: "paragraph";
  startIndex: number; // Google Docs UTF-16 startIndex
  endIndex: number;   // Google Docs UTF-16 endIndex (includes trailing '\n')
  text: string;       // Paragraph text WITHOUT trailing '\n'
  runs: StyledRun[];
  paragraphStyle: DocsParagraphStyle;
  paragraphStyleFields: string;
  bulletPreset?: string;
  nestingLevel?: number;
}

export interface ParsedTableCell {
  row: number;
  col: number;
  startIndex: number;
  endIndex: number;
  cellStyle: DocsTableCellStyle;
  cellStyleFields: string;
  paragraphs: ParsedParagraph[];
}

export interface ParsedTable {
  kind: "table";
  tableIndex: number; // 0-based order among tables in document body
  startIndex: number;
  endIndex: number;
  rows: number;
  columns: number;
  cells: ParsedTableCell[][]; // [row][col]
}

export type ParsedBlock = ParsedParagraph | ParsedTable;

export interface ParsedDoc {
  documentId: string;
  title: string;
  blocks: ParsedBlock[];
  tables: ParsedTable[];
  isEmpty: boolean;
  fingerprint: string;
  snapshot: TemplateSnapshot;
}

export type TemplateSnapshotBlock =
  | { kind: "p"; text: string }
  | { kind: "t"; rows: number; cols: number; cells: string[][][] };

export interface TemplateSnapshot {
  fingerprint: string;
  blocks: TemplateSnapshotBlock[];
}

// ---------------------------------------------------------------------------
// 2. Sanitize Writable Style Payloads (Google Docs API field masks)
// ---------------------------------------------------------------------------

function hasColor(c: DocsOptionalColor | undefined): boolean {
  return Boolean(c && c.color && typeof c.color === "object");
}

export function sanitizeTextStyle(raw: DocsTextStyle | undefined): {
  style: DocsTextStyle;
  fields: string[];
} {
  if (!raw) return { style: {}, fields: [] };
  const style: DocsTextStyle = {};
  const fields: string[] = [];

  if (typeof raw.bold === "boolean") {
    style.bold = raw.bold;
    fields.push("bold");
  }
  if (typeof raw.italic === "boolean") {
    style.italic = raw.italic;
    fields.push("italic");
  }
  if (typeof raw.underline === "boolean") {
    style.underline = raw.underline;
    fields.push("underline");
  }
  if (typeof raw.strikethrough === "boolean") {
    style.strikethrough = raw.strikethrough;
    fields.push("strikethrough");
  }
  if (typeof raw.smallCaps === "boolean") {
    style.smallCaps = raw.smallCaps;
    fields.push("smallCaps");
  }
  if (hasColor(raw.foregroundColor)) {
    style.foregroundColor = raw.foregroundColor;
    fields.push("foregroundColor");
  }
  if (hasColor(raw.backgroundColor)) {
    style.backgroundColor = raw.backgroundColor;
    fields.push("backgroundColor");
  }
  if (raw.fontSize && typeof raw.fontSize.magnitude === "number") {
    style.fontSize = {
      magnitude: raw.fontSize.magnitude,
      unit: raw.fontSize.unit || "PT",
    };
    fields.push("fontSize");
  }
  if (raw.weightedFontFamily?.fontFamily) {
    style.weightedFontFamily = {
      fontFamily: raw.weightedFontFamily.fontFamily,
      ...(typeof raw.weightedFontFamily.weight === "number"
        ? { weight: raw.weightedFontFamily.weight }
        : {}),
    };
    fields.push("weightedFontFamily");
  }
  if (
    raw.baselineOffset &&
    raw.baselineOffset !== "BASELINE_OFFSET_UNSPECIFIED"
  ) {
    style.baselineOffset = raw.baselineOffset;
    fields.push("baselineOffset");
  }
  if (raw.link?.url) {
    style.link = { url: raw.link.url };
    fields.push("link");
  }

  return { style, fields };
}

export function sanitizeParagraphStyle(raw: DocsParagraphStyle | undefined): {
  style: DocsParagraphStyle;
  fields: string[];
} {
  if (!raw) return { style: {}, fields: [] };
  const style: DocsParagraphStyle = {};
  const fields: string[] = [];

  if (raw.namedStyleType && raw.namedStyleType !== "NAMED_STYLE_TYPE_UNSPECIFIED") {
    style.namedStyleType = raw.namedStyleType;
    fields.push("namedStyleType");
  }
  if (raw.alignment && raw.alignment !== "ALIGNMENT_UNSPECIFIED") {
    style.alignment = raw.alignment;
    fields.push("alignment");
  }
  if (typeof raw.lineSpacing === "number" && raw.lineSpacing > 0) {
    style.lineSpacing = raw.lineSpacing;
    fields.push("lineSpacing");
  }
  if (raw.direction && raw.direction !== "CONTENT_DIRECTION_UNSPECIFIED") {
    style.direction = raw.direction;
    fields.push("direction");
  }
  if (raw.spacingMode && raw.spacingMode !== "SPACING_MODE_UNSPECIFIED") {
    style.spacingMode = raw.spacingMode;
    fields.push("spacingMode");
  }
  for (const dimKey of [
    "spaceAbove",
    "spaceBelow",
    "indentFirstLine",
    "indentStart",
    "indentEnd",
  ] as const) {
    const d = raw[dimKey];
    if (d && typeof d.magnitude === "number") {
      style[dimKey] = { magnitude: d.magnitude, unit: d.unit || "PT" };
      fields.push(dimKey);
    }
  }
  if (typeof raw.keepLinesTogether === "boolean") {
    style.keepLinesTogether = raw.keepLinesTogether;
    fields.push("keepLinesTogether");
  }
  if (typeof raw.keepWithNext === "boolean") {
    style.keepWithNext = raw.keepWithNext;
    fields.push("keepWithNext");
  }
  if (raw.shading && hasColor(raw.shading.backgroundColor)) {
    style.shading = { backgroundColor: raw.shading.backgroundColor };
    fields.push("shading");
  }
  for (const bKey of [
    "borderTop",
    "borderBottom",
    "borderLeft",
    "borderRight",
  ] as const) {
    const b = raw[bKey];
    if (b && b.width && typeof b.width.magnitude === "number" && b.width.magnitude > 0) {
      style[bKey] = b;
      fields.push(bKey);
    }
  }

  return { style, fields };
}

export function sanitizeTableCellStyle(raw: DocsTableCellStyle | undefined): {
  style: DocsTableCellStyle;
  fields: string[];
} {
  if (!raw) return { style: {}, fields: [] };
  const style: DocsTableCellStyle = {};
  const fields: string[] = [];

  if (hasColor(raw.backgroundColor)) {
    style.backgroundColor = raw.backgroundColor;
    fields.push("backgroundColor");
  }
  for (const bKey of [
    "borderLeft",
    "borderRight",
    "borderTop",
    "borderBottom",
  ] as const) {
    const b = raw[bKey];
    if (b && b.width && typeof b.width.magnitude === "number") {
      style[bKey] = b;
      fields.push(bKey);
    }
  }
  for (const pKey of [
    "paddingLeft",
    "paddingRight",
    "paddingTop",
    "paddingBottom",
  ] as const) {
    const d = raw[pKey];
    if (d && typeof d.magnitude === "number") {
      style[pKey] = { magnitude: d.magnitude, unit: d.unit || "PT" };
      fields.push(pKey);
    }
  }
  if (raw.contentAlignment && raw.contentAlignment !== "CONTENT_ALIGNMENT_UNSPECIFIED") {
    style.contentAlignment = raw.contentAlignment;
    fields.push("contentAlignment");
  }

  return { style, fields };
}

function inferBulletPreset(
  doc: GoogleDocResponse,
  listId: string | undefined,
  nestingLevel: number
): string | undefined {
  if (!listId) return undefined;
  const levels = doc.lists?.[listId]?.listProperties?.nestingLevels;
  const lvl = levels?.[nestingLevel] ?? levels?.[0];
  if (!lvl) return "BULLET_DISC_CIRCLE_SQUARE";
  const gt = lvl.glyphType || "";
  if (
    gt === "DECIMAL" ||
    gt === "ZERO_DECIMAL" ||
    gt === "UPPER_ALPHA" ||
    gt === "ALPHA" ||
    gt === "UPPER_ROMAN" ||
    gt === "ROMAN"
  ) {
    return "NUMBERED_DECIMAL_ALPHA_ROMAN";
  }
  if (lvl.glyphSymbol === "☐" || lvl.glyphSymbol === "☑") {
    return "BULLET_CHECKBOX";
  }
  return "BULLET_DISC_CIRCLE_SQUARE";
}

function normalizeParaText(raw: string): string {
  // Strip trailing paragraph terminator '\n' and normalize CRLF
  const norm = raw.replace(/\r\n/g, "\n");
  return norm.endsWith("\n") ? norm.slice(0, -1) : norm;
}

function parseParagraphElement(
  el: DocsStructuralElement,
  doc: GoogleDocResponse
): ParsedParagraph | null {
  if (!el.paragraph) return null;
  const startIndex = el.startIndex ?? 1;
  const endIndex = el.endIndex ?? startIndex + 1;

  let rawAll = "";
  const runs: StyledRun[] = [];
  let offset = 0;

  for (const pe of el.paragraph.elements ?? []) {
    const content = pe.textRun?.content;
    if (!content) continue;
    rawAll += content;
    // Strip the final paragraph '\n' only from the very last character of the paragraph
    const cleanChunk = content.replace(/\r\n/g, "\n");
    const { style, fields } = sanitizeTextStyle(pe.textRun?.textStyle);
    runs.push({
      text: cleanChunk,
      startUtf16: offset,
      endUtf16: offset + cleanChunk.length,
      style,
      fields: fields.join(","),
    });
    offset += cleanChunk.length;
  }

  const text = normalizeParaText(rawAll);
  // Trim trailing '\n' off the final run so run offsets stay within [0, text.length]
  if (runs.length > 0 && offset > text.length) {
    const last = runs[runs.length - 1];
    const trimCount = offset - text.length;
    last.text = last.text.slice(0, Math.max(0, last.text.length - trimCount));
    last.endUtf16 = last.startUtf16 + last.text.length;
    if (last.text.length === 0) {
      runs.pop();
    }
  }

  const { style: pStyle, fields: pFields } = sanitizeParagraphStyle(
    el.paragraph.paragraphStyle
  );
  const bullet = el.paragraph.bullet;
  const nestingLevel = bullet ? (bullet.nestingLevel ?? 0) : undefined;
  const bulletPreset = bullet
    ? inferBulletPreset(doc, bullet.listId, nestingLevel ?? 0)
    : undefined;

  return {
    kind: "paragraph",
    startIndex,
    endIndex,
    text,
    runs,
    paragraphStyle: pStyle,
    paragraphStyleFields: pFields.join(","),
    bulletPreset,
    nestingLevel,
  };
}

function parseContentElements(
  elements: DocsStructuralElement[] | undefined,
  doc: GoogleDocResponse,
  tablesOut: ParsedTable[]
): ParsedBlock[] {
  const blocks: ParsedBlock[] = [];
  for (const el of elements ?? []) {
    if (el.paragraph) {
      const p = parseParagraphElement(el, doc);
      if (p) blocks.push(p);
    } else if (el.table) {
      const tableIndex = tablesOut.length;
      const rows = el.table.tableRows ?? [];
      const parsedCells: ParsedTableCell[][] = [];
      let maxCols = el.table.columns ?? 0;

      for (let r = 0; r < rows.length; r++) {
        const rowCells: ParsedTableCell[] = [];
        const tCells = rows[r].tableCells ?? [];
        if (tCells.length > maxCols) maxCols = tCells.length;
        for (let c = 0; c < tCells.length; c++) {
          const cell = tCells[c];
          const cellParas: ParsedParagraph[] = [];
          for (const celEl of cell.content ?? []) {
            if (celEl.paragraph) {
              const p = parseParagraphElement(celEl, doc);
              if (p) cellParas.push(p);
            }
          }
          const { style: cStyle, fields: cFields } = sanitizeTableCellStyle(
            cell.tableCellStyle
          );
          rowCells.push({
            row: r,
            col: c,
            startIndex: cell.startIndex ?? 1,
            endIndex: cell.endIndex ?? (cell.startIndex ?? 1) + 1,
            cellStyle: cStyle,
            cellStyleFields: cFields.join(","),
            paragraphs: cellParas,
          });
        }
        parsedCells.push(rowCells);
      }

      const tbl: ParsedTable = {
        kind: "table",
        tableIndex,
        startIndex: el.startIndex ?? 1,
        endIndex: el.endIndex ?? (el.startIndex ?? 1) + 1,
        rows: rows.length,
        columns: maxCols,
        cells: parsedCells,
      };
      tablesOut.push(tbl);
      blocks.push(tbl);
    }
  }
  return blocks;
}

export function parseGoogleDoc(doc: GoogleDocResponse): ParsedDoc {
  const tables: ParsedTable[] = [];
  const blocks = parseContentElements(doc.body?.content, doc, tables);

  const snapshotBlocks: TemplateSnapshotBlock[] = blocks.map((b) => {
    if (b.kind === "paragraph") {
      return { kind: "p", text: b.text };
    }
    return {
      kind: "t",
      rows: b.rows,
      cols: b.columns,
      cells: b.cells.map((row) =>
        row.map((cell) => cell.paragraphs.map((p) => p.text))
      ),
    };
  });

  const fingerprint = crypto
    .createHash("sha256")
    .update(JSON.stringify(snapshotBlocks))
    .digest("hex");

  const isEmpty =
    tables.length === 0 &&
    blocks.every((b) => b.kind === "paragraph" && b.text.trim().length === 0);

  return {
    documentId: doc.documentId,
    title: doc.title || "Untitled Document",
    blocks,
    tables,
    isEmpty,
    fingerprint,
    snapshot: {
      fingerprint,
      blocks: snapshotBlocks,
    },
  };
}

/**
 * Create a synthetic blank Google Doc (single empty paragraph at index 1..2)
 * so Standard Mode (no Template Doc) reuses the exact same diff & formatting engine!
 */
export function createEmptyGoogleDoc(): GoogleDocResponse {
  return {
    documentId: "__empty__",
    title: "Empty Document",
    body: {
      content: [
        {
          startIndex: 1,
          endIndex: 2,
          paragraph: {
            elements: [{ startIndex: 1, endIndex: 2, textRun: { content: "\n" } }],
          },
        },
      ],
    },
  };
}

/**
 * Verify that `target` matches `template` structure and text 100% identically
 * (independent of documentId, title, or revisionId).
 */
export function compareTemplateMatch(
  template: TemplateSnapshot,
  target: TemplateSnapshot
): { ok: true } | { ok: false; reason: string } {
  if (template.fingerprint === target.fingerprint) {
    return { ok: true };
  }

  if (template.blocks.length !== target.blocks.length) {
    return {
      ok: false,
      reason: `Target doc has ${target.blocks.length} top-level block(s), but the template doc has ${template.blocks.length}. Make an exact copy of the template doc and try again.`,
    };
  }

  for (let i = 0; i < template.blocks.length; i++) {
    const tb = template.blocks[i];
    const ob = target.blocks[i];
    if (tb.kind !== ob.kind) {
      return {
        ok: false,
        reason: `Block ${i + 1} is a ${ob.kind === "t" ? "table" : "paragraph"} in the target doc, but a ${tb.kind === "t" ? "table" : "paragraph"} in the template doc.`,
      };
    }
    if (tb.kind === "p" && ob.kind === "p") {
      if (tb.text !== ob.text) {
        return {
          ok: false,
          reason: `Paragraph ${i + 1} does not match the template doc (expected "${tb.text.slice(0, 40)}", found "${ob.text.slice(0, 40)}").`,
        };
      }
    } else if (tb.kind === "t" && ob.kind === "t") {
      if (tb.rows !== ob.rows || tb.cols !== ob.cols) {
        return {
          ok: false,
          reason: `Table at block ${i + 1} is ${ob.rows}×${ob.cols} in the target doc, but ${tb.rows}×${tb.cols} in the template doc.`,
        };
      }
      for (let r = 0; r < tb.rows; r++) {
        for (let c = 0; c < tb.cols; c++) {
          const tc = tb.cells[r]?.[c] ?? [];
          const oc = ob.cells[r]?.[c] ?? [];
          if (JSON.stringify(tc) !== JSON.stringify(oc)) {
            return {
              ok: false,
              reason: `Table cell (row ${r + 1}, col ${c + 1}) does not match the template doc.`,
            };
          }
        }
      }
    }
  }

  return {
    ok: false,
    reason: "Target doc does not match the template doc exactly.",
  };
}

// ---------------------------------------------------------------------------
// 3. Structural Fill Plan (Text Slots + Formatting + Tables)
// ---------------------------------------------------------------------------

export interface RelativeTextStyleRun {
  startUtf16: number; // relative to slot inserted text start
  endUtf16: number;
  style: DocsTextStyle;
  fields: string;
}

export interface RelativeParagraphFormat {
  startUtf16: number; // relative to slot inserted text start
  endUtf16: number;
  paragraphStyle: DocsParagraphStyle;
  fields: string;
  bulletPreset?: string;
  nestingLevel?: number;
}

export interface TableCellStyleTarget {
  row: number;
  col: number;
  style: DocsTableCellStyle;
  fields: string;
}

export type DocPlanStep =
  | {
      kind: "text_slot";
      slotId: string;
      label: string;
      /**
       * Where to insert/replace in the live document:
       *   - anchorType="index": `baseUtf16Index` in the template doc (shifted by prior delta)
       *   - anchorType="table_cell": resolved dynamically from table #`tableIndex`, cell (row, col)
       *   - anchorType="after_table": resolved dynamically to the paragraph right after table #`tableIndex`
       */
      anchorType: "index" | "table_cell" | "after_table";
      baseUtf16Index: number;
      tableIndex?: number;
      row?: number;
      col?: number;
      /** Optional UTF-16 length to delete at anchor before typing (e.g. placeholder "[INSERT]"). */
      deleteLengthUtf16: number;
      /** Optional literal prefix (e.g. "\n") inserted BEFORE ML-generated typing (e.g. new paragraph). */
      leadingLiteral: string;
      /** Optional literal suffix (e.g. "\n") inserted AFTER ML-generated typing. */
      trailingLiteral: string;
      /** Exact target text to be human-typed by Typr ML into this slot. */
      text: string;
      /** Generated Codec v2 event stream for `text` (populated during ML generation). */
      eventsV2?: string;
      /** Relative text styles (bold, italic, foregroundColor, backgroundColor, font, links, etc.). */
      styleRuns: RelativeTextStyleRun[];
      /** Relative paragraph styles & bullets (headings, alignment, shading, lists). */
      paragraphFormats: RelativeParagraphFormat[];
    }
  | {
      kind: "insert_table";
      slotId: string;
      label: string;
      baseUtf16Index: number;
      tableIndex: number; // resulting 0-based table index in document
      rows: number;
      columns: number;
      cellStyles: TableCellStyleTarget[];
    }
  | {
      kind: "add_table_rows";
      slotId: string;
      label: string;
      tableIndex: number;
      existingRows: number;
      addRows: number;
      cellStyles: TableCellStyleTarget[];
    }
  | {
      kind: "style_only";
      slotId: string;
      label: string;
      anchorType: "index" | "table_cell";
      baseUtf16Index: number;
      tableIndex?: number;
      row?: number;
      col?: number;
      lengthUtf16: number;
      styleRuns: RelativeTextStyleRun[];
      paragraphFormats: RelativeParagraphFormat[];
      cellStyle?: { style: DocsTableCellStyle; fields: string };
    };

export interface DocFillPlan {
  steps: DocPlanStep[];
  summary: {
    textSlots: number;
    tableCellSlots: number;
    newTables: number;
    addedTableRows: number;
    styleOnlyUpdates: number;
    totalCharsToType: number;
  };
}

// ---------------------------------------------------------------------------
// 4. LCS Alignment & Inline Diffing Helpers
// ---------------------------------------------------------------------------

function stylesEqual(a: unknown, b: unknown): boolean {
  return JSON.stringify(a ?? {}) === JSON.stringify(b ?? {});
}

/**
 * Extract relative `styleRuns` and `paragraphFormats` for a slice of one or more
 * paragraphs joined by `"\n"` (optionally shifted by `leadingOffset`).
 */
function buildFormattingForParagraphs(
  paras: ParsedParagraph[],
  leadingOffset = 0
): {
  joinedText: string;
  styleRuns: RelativeTextStyleRun[];
  paragraphFormats: RelativeParagraphFormat[];
} {
  const styleRuns: RelativeTextStyleRun[] = [];
  const paragraphFormats: RelativeParagraphFormat[] = [];
  let joined = "";
  let cursor = leadingOffset;

  for (let i = 0; i < paras.length; i++) {
    const p = paras[i];
    if (i > 0) {
      joined += "\n";
      cursor += 1;
    }
    const pStart = cursor;
    for (const run of p.runs) {
      if (run.fields && run.endUtf16 > run.startUtf16) {
        styleRuns.push({
          startUtf16: pStart + run.startUtf16,
          endUtf16: pStart + run.endUtf16,
          style: run.style,
          fields: run.fields,
        });
      }
    }
    joined += p.text;
    cursor += p.text.length;

    if (p.paragraphStyleFields || p.bulletPreset) {
      paragraphFormats.push({
        startUtf16: pStart,
        endUtf16: Math.max(pStart + 1, cursor),
        paragraphStyle: p.paragraphStyle,
        fields: p.paragraphStyleFields,
        bulletPreset: p.bulletPreset,
        nestingLevel: p.nestingLevel,
      });
    }
  }

  return { joinedText: joined, styleRuns, paragraphFormats };
}

/**
 * Slice styled runs from a single paragraph for UTF-16 range `[sliceStart, sliceEnd)`.
 * If `inheritedFromStyle` is provided (e.g. from the template run immediately preceding
 * an inline insertion), any active formatting on the template prefix that is NOT set on
 * the target run is explicitly reset (e.g. `bold: false`, `backgroundColor: {}`) so
 * Google Docs does not bleed prompt styling onto the typed answer.
 */
function sliceRunsForRange(
  para: ParsedParagraph,
  sliceStart: number,
  sliceEnd: number,
  inheritedFromStyle?: DocsTextStyle
): RelativeTextStyleRun[] {
  const out: RelativeTextStyleRun[] = [];
  if (sliceEnd <= sliceStart) return out;

  // Build full coverage over [sliceStart, sliceEnd) so even unstyled runs get resets if needed
  const needsReset =
    inheritedFromStyle &&
    (inheritedFromStyle.bold ||
      inheritedFromStyle.italic ||
      inheritedFromStyle.underline ||
      inheritedFromStyle.strikethrough ||
      inheritedFromStyle.smallCaps ||
      inheritedFromStyle.backgroundColor ||
      inheritedFromStyle.foregroundColor ||
      inheritedFromStyle.link ||
      (inheritedFromStyle.baselineOffset &&
        inheritedFromStyle.baselineOffset !== "NONE"));

  const applyResets = (
    baseStyle: DocsTextStyle,
    baseFields: string
  ): { style: DocsTextStyle; fields: string } => {
    if (!needsReset || !inheritedFromStyle) {
      return { style: baseStyle, fields: baseFields };
    }
    const style: DocsTextStyle = { ...baseStyle };
    const fieldSet = new Set(baseFields ? baseFields.split(",").filter(Boolean) : []);

    for (const boolKey of [
      "bold",
      "italic",
      "underline",
      "strikethrough",
      "smallCaps",
    ] as const) {
      if (inheritedFromStyle[boolKey] === true && !fieldSet.has(boolKey)) {
        style[boolKey] = false;
        fieldSet.add(boolKey);
      }
    }
    if (inheritedFromStyle.backgroundColor && !fieldSet.has("backgroundColor")) {
      style.backgroundColor = {};
      fieldSet.add("backgroundColor");
    }
    if (inheritedFromStyle.foregroundColor && !fieldSet.has("foregroundColor")) {
      style.foregroundColor = {};
      fieldSet.add("foregroundColor");
    }
    if (inheritedFromStyle.link && !fieldSet.has("link")) {
      style.link = {};
      fieldSet.add("link");
    }
    if (
      inheritedFromStyle.baselineOffset &&
      inheritedFromStyle.baselineOffset !== "NONE" &&
      !fieldSet.has("baselineOffset")
    ) {
      style.baselineOffset = "NONE";
      fieldSet.add("baselineOffset");
    }

    return { style, fields: Array.from(fieldSet).join(",") };
  };

  for (const run of para.runs) {
    const s = Math.max(run.startUtf16, sliceStart);
    const e = Math.min(run.endUtf16, sliceEnd);
    if (e > s) {
      const merged = applyResets(run.style, run.fields);
      if (merged.fields) {
        out.push({
          startUtf16: s - sliceStart,
          endUtf16: e - sliceStart,
          style: merged.style,
          fields: merged.fields,
        });
      }
    }
  }
  return out;
}

/**
 * Compute inline replacement `(prefixLen, deleteLen, insertedText)` between two paragraph strings
 * using exact UTF-16 common prefix + common suffix (codepoint-safe).
 */
function diffInlineParagraph(
  tmplText: string,
  fromText: string
): { prefixUtf16: number; deleteUtf16: number; insertText: string } {
  const tChars = Array.from(tmplText);
  const fChars = Array.from(fromText);

  let pre = 0;
  while (pre < tChars.length && pre < fChars.length && tChars[pre] === fChars[pre]) {
    pre++;
  }

  let tEnd = tChars.length;
  let fEnd = fChars.length;
  while (tEnd > pre && fEnd > pre && tChars[tEnd - 1] === fChars[fEnd - 1]) {
    tEnd--;
    fEnd--;
  }

  const prefixStr = tChars.slice(0, pre).join("");
  const deletedStr = tChars.slice(pre, tEnd).join("");
  const insertText = fChars.slice(pre, fEnd).join("");

  return {
    prefixUtf16: prefixStr.length,
    deleteUtf16: deletedStr.length,
    insertText,
  };
}

/**
 * Compute LCS index pairs matching identical-text paragraphs or tables between `tBlocks` and `fBlocks`.
 */
function lcsBlockAnchors(
  tBlocks: ParsedBlock[],
  fBlocks: ParsedBlock[]
): Array<[number, number]> {
  const n = tBlocks.length;
  const m = fBlocks.length;

  const isMatch = (a: ParsedBlock, b: ParsedBlock): boolean => {
    if (a.kind !== b.kind) return false;
    if (a.kind === "table" && b.kind === "table") return true;
    if (a.kind === "paragraph" && b.kind === "paragraph") {
      // Only match non-empty identical paragraphs as hard anchors so blank placeholder lines
      // stay freely aligned with filled content!
      return a.text.trim().length > 0 && a.text === b.text;
    }
    return false;
  };

  // Standard DP table
  const dp: number[][] = Array.from({ length: n + 1 }, () =>
    new Array<number>(m + 1).fill(0)
  );
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      if (isMatch(tBlocks[i], fBlocks[j])) {
        dp[i][j] = 1 + dp[i + 1][j + 1];
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const anchors: Array<[number, number]> = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (isMatch(tBlocks[i], fBlocks[j])) {
      anchors.push([i, j]);
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      i++;
    } else {
      j++;
    }
  }
  return anchors;
}

/**
 * Diff a paragraph container (either a top-level slice between anchors OR a single table cell's paragraphs).
 */
function diffParagraphGap(
  tParas: ParsedParagraph[],
  fParas: ParsedParagraph[],
  opts: {
    fallbackInsertIndex: number;
    prependNewlineIfNoTemplate: boolean;
    labelPrefix: string;
    anchorType: "index" | "table_cell" | "after_table";
    tableIndex?: number;
    row?: number;
    col?: number;
    nextSlotId: () => string;
  }
): DocPlanStep[] {
  const steps: DocPlanStep[] = [];
  if (fParas.length === 0) return steps;

  // Case 1: Template has NO paragraphs in this gap — insert new paragraphs after previous anchor
  if (tParas.length === 0) {
    const leading = opts.prependNewlineIfNoTemplate ? "\n" : "";
    const { joinedText, styleRuns, paragraphFormats } = buildFormattingForParagraphs(
      fParas,
      leading.length
    );
    if (joinedText.length > 0 || leading.length > 0) {
      steps.push({
        kind: "text_slot",
        slotId: opts.nextSlotId(),
        label: `${opts.labelPrefix}`,
        anchorType: opts.anchorType,
        baseUtf16Index: opts.fallbackInsertIndex,
        tableIndex: opts.tableIndex,
        row: opts.row,
        col: opts.col,
        deleteLengthUtf16: 0,
        leadingLiteral: leading,
        trailingLiteral: "",
        text: joinedText,
        styleRuns,
        paragraphFormats,
      });
    }
    return steps;
  }

  // Case 2: Template has 1 paragraph and From has 1+ paragraphs (very common: blank line or prompt line!)
  if (tParas.length === 1) {
    const tp = tParas[0];
    const fp0 = fParas[0];

    if (tp.text.length === 0) {
      // Blank template paragraph -> fill with ALL paragraphs in fParas joined by '\n'
      const { joinedText, styleRuns, paragraphFormats } = buildFormattingForParagraphs(
        fParas,
        0
      );
      if (joinedText.length > 0) {
        steps.push({
          kind: "text_slot",
          slotId: opts.nextSlotId(),
          label: opts.labelPrefix,
          anchorType: opts.anchorType,
          baseUtf16Index: tp.startIndex,
          tableIndex: opts.tableIndex,
          row: opts.row,
          col: opts.col,
          deleteLengthUtf16: 0,
          leadingLiteral: "",
          trailingLiteral: "",
          text: joinedText,
          styleRuns,
          paragraphFormats,
        });
      }
      return steps;
    }

    // Inline completion or placeholder replacement on paragraph 0
    const diff0 = diffInlineParagraph(tp.text, fp0.text);
    const extraParas = fParas.slice(1);
    if (diff0.insertText.length > 0 || diff0.deleteUtf16 > 0 || extraParas.length > 0) {
      let fullText = diff0.insertText;
      const precedingTemplateRun =
        diff0.prefixUtf16 > 0
          ? tp.runs.find(
              (r) =>
                r.startUtf16 < diff0.prefixUtf16 && r.endUtf16 >= diff0.prefixUtf16
            )
          : undefined;
      const runs0 = sliceRunsForRange(
        fp0,
        diff0.prefixUtf16,
        diff0.prefixUtf16 + diff0.insertText.length,
        precedingTemplateRun?.style
      );
      const pFormats: RelativeParagraphFormat[] = [];
      if (
        (fp0.paragraphStyleFields && !stylesEqual(tp.paragraphStyle, fp0.paragraphStyle)) ||
        (fp0.bulletPreset && fp0.bulletPreset !== tp.bulletPreset)
      ) {
        pFormats.push({
          startUtf16: 0,
          endUtf16: Math.max(1, diff0.insertText.length),
          paragraphStyle: fp0.paragraphStyle,
          fields: fp0.paragraphStyleFields,
          bulletPreset: fp0.bulletPreset,
          nestingLevel: fp0.nestingLevel,
        });
      }

      if (extraParas.length > 0) {
        const extraBuilt = buildFormattingForParagraphs(
          extraParas,
          fullText.length + 1
        );
        fullText = `${fullText}\n${extraBuilt.joinedText}`;
        runs0.push(...extraBuilt.styleRuns);
        pFormats.push(...extraBuilt.paragraphFormats);
      }

      steps.push({
        kind: "text_slot",
        slotId: opts.nextSlotId(),
        label: opts.labelPrefix,
        anchorType: opts.anchorType,
        baseUtf16Index: tp.startIndex + diff0.prefixUtf16,
        tableIndex: opts.tableIndex,
        row: opts.row,
        col: opts.col,
        deleteLengthUtf16: diff0.deleteUtf16,
        leadingLiteral: "",
        trailingLiteral: "",
        text: fullText,
        styleRuns: runs0,
        paragraphFormats: pFormats,
      });
    } else {
      // Identical text — check if formatting changed
      const styleChanged =
        !stylesEqual(tp.runs, fp0.runs) ||
        !stylesEqual(tp.paragraphStyle, fp0.paragraphStyle) ||
        tp.bulletPreset !== fp0.bulletPreset;
      if (styleChanged && fp0.text.length > 0) {
        const built = buildFormattingForParagraphs([fp0], 0);
        steps.push({
          kind: "style_only",
          slotId: opts.nextSlotId(),
          label: `${opts.labelPrefix} (formatting)`,
          anchorType: opts.anchorType === "table_cell" ? "table_cell" : "index",
          baseUtf16Index: tp.startIndex,
          tableIndex: opts.tableIndex,
          row: opts.row,
          col: opts.col,
          lengthUtf16: fp0.text.length,
          styleRuns: built.styleRuns,
          paragraphFormats: built.paragraphFormats,
        });
      }
    }
    return steps;
  }

  // Case 3: Multiple template paragraphs in this gap — pair them 1-to-1 and attach overflow to last
  const pairCount = Math.min(tParas.length, fParas.length);
  for (let k = 0; k < pairCount; k++) {
    const isLastPair = k === pairCount - 1;
    const fSlice = isLastPair ? fParas.slice(k) : [fParas[k]];
    steps.push(
      ...diffParagraphGap([tParas[k]], fSlice, {
        ...opts,
        labelPrefix: `${opts.labelPrefix} · line ${k + 1}`,
      })
    );
  }
  return steps;
}

/**
 * Compute a complete, exact `DocFillPlan` turning `templateDoc` into `fromDoc`
 * while preserving all text formatting, colors, headings, lists, and tables.
 */
export function computeDocFillPlan(
  templateDoc: ParsedDoc,
  fromDoc: ParsedDoc
): DocFillPlan {
  const steps: DocPlanStep[] = [];
  let slotCounter = 0;
  const nextSlotId = () => `slot_${++slotCounter}`;

  const tBlocks = templateDoc.blocks;
  const fBlocks = fromDoc.blocks;
  const anchors = lcsBlockAnchors(tBlocks, fBlocks);

  // Add sentinel boundaries for clean gap iteration
  const boundaries: Array<[number, number]> = [
    [-1, -1],
    ...anchors,
    [tBlocks.length, fBlocks.length],
  ];

  // Track the exact 0-based live table index top-to-bottom as existing tables are visited
  // and brand-new tables are inserted (works even if a new table is inserted BEFORE an existing table!)
  let liveTablesSeenSoFar = 0;

  for (let bi = 0; bi < boundaries.length - 1; bi++) {
    const [tPrev, fPrev] = boundaries[bi];
    const [tNext, fNext] = boundaries[bi + 1];

    // 1. Handle the matched anchor at (tPrev, fPrev) if it's a real block
    if (tPrev >= 0 && fPrev >= 0) {
      const tb = tBlocks[tPrev];
      const fb = fBlocks[fPrev];

      if (tb.kind === "paragraph" && fb.kind === "paragraph") {
        // Same text — check if formatting/colors/bullets changed
        const styleChanged =
          !stylesEqual(tb.runs, fb.runs) ||
          !stylesEqual(tb.paragraphStyle, fb.paragraphStyle) ||
          tb.bulletPreset !== fb.bulletPreset;
        if (styleChanged && fb.text.length > 0) {
          const built = buildFormattingForParagraphs([fb], 0);
          steps.push({
            kind: "style_only",
            slotId: nextSlotId(),
            label: `Formatting: "${fb.text.slice(0, 28)}"`,
            anchorType: "index",
            baseUtf16Index: tb.startIndex,
            lengthUtf16: fb.text.length,
            styleRuns: built.styleRuns,
            paragraphFormats: built.paragraphFormats,
          });
        }
      } else if (tb.kind === "table" && fb.kind === "table") {
        // Matched table: diff existing cells + add any extra rows from `fromDoc`
        const liveTblIdx = liveTablesSeenSoFar++;
        const commonRows = Math.min(tb.rows, fb.rows);
        const commonCols = Math.min(tb.columns, fb.columns);

        for (let r = 0; r < commonRows; r++) {
          for (let c = 0; c < commonCols; c++) {
            const tc = tb.cells[r][c];
            const fc = fb.cells[r][c];

            // Diff paragraphs inside this cell using LCS on cell paragraphs
            const cellAnchors = lcsBlockAnchors(tc.paragraphs, fc.paragraphs);
            const cBounds: Array<[number, number]> = [
              [-1, -1],
              ...cellAnchors,
              [tc.paragraphs.length, fc.paragraphs.length],
            ];
            for (let ci = 0; ci < cBounds.length - 1; ci++) {
              const [cpPrev, fpPrev] = cBounds[ci];
              const [cpNext, fpNext] = cBounds[ci + 1];

              if (cpPrev >= 0 && fpPrev >= 0) {
                const tpC = tc.paragraphs[cpPrev];
                const fpC = fc.paragraphs[fpPrev];
                if (
                  (!stylesEqual(tpC.runs, fpC.runs) ||
                    !stylesEqual(tpC.paragraphStyle, fpC.paragraphStyle) ||
                    tpC.bulletPreset !== fpC.bulletPreset) &&
                  fpC.text.length > 0
                ) {
                  const built = buildFormattingForParagraphs([fpC], 0);
                  steps.push({
                    kind: "style_only",
                    slotId: nextSlotId(),
                    label: `Table ${liveTblIdx + 1} (${r + 1},${c + 1}) formatting`,
                    anchorType: "index",
                    baseUtf16Index: tpC.startIndex,
                    lengthUtf16: fpC.text.length,
                    styleRuns: built.styleRuns,
                    paragraphFormats: built.paragraphFormats,
                  });
                }
              }

              const tGap = tc.paragraphs.slice(cpPrev + 1, cpNext);
              const fGap = fc.paragraphs.slice(fpPrev + 1, fpNext);
              if (fGap.length > 0) {
                const fallbackIdx =
                  cpPrev >= 0
                    ? tc.paragraphs[cpPrev].endIndex - 1
                    : tc.paragraphs[0]?.startIndex ?? tc.startIndex;
                steps.push(
                  ...diffParagraphGap(tGap, fGap, {
                    fallbackInsertIndex: fallbackIdx,
                    prependNewlineIfNoTemplate: cpPrev >= 0,
                    labelPrefix: `Table ${liveTblIdx + 1} cell (${r + 1},${c + 1})`,
                    anchorType: "index",
                    tableIndex: liveTblIdx,
                    row: r,
                    col: c,
                    nextSlotId,
                  })
                );
              }
            }

            // Cell background / border style diff
            if (fc.cellStyleFields && !stylesEqual(tc.cellStyle, fc.cellStyle)) {
              steps.push({
                kind: "style_only",
                slotId: nextSlotId(),
                label: `Table ${liveTblIdx + 1} cell (${r + 1},${c + 1}) style`,
                anchorType: "table_cell",
                baseUtf16Index: tc.startIndex,
                tableIndex: liveTblIdx,
                row: r,
                col: c,
                lengthUtf16: 0,
                styleRuns: [],
                paragraphFormats: [],
                cellStyle: { style: fc.cellStyle, fields: fc.cellStyleFields },
              });
            }
          }
        }

        // Extra rows added in From Doc's table
        if (fb.rows > tb.rows) {
          const extraCellStyles: TableCellStyleTarget[] = [];
          for (let r = tb.rows; r < fb.rows; r++) {
            for (let c = 0; c < commonCols; c++) {
              const fc = fb.cells[r][c];
              if (fc.cellStyleFields) {
                extraCellStyles.push({
                  row: r,
                  col: c,
                  style: fc.cellStyle,
                  fields: fc.cellStyleFields,
                });
              }
            }
          }
          steps.push({
            kind: "add_table_rows",
            slotId: nextSlotId(),
            label: `Add ${fb.rows - tb.rows} row(s) to Table ${liveTblIdx + 1}`,
            tableIndex: liveTblIdx,
            existingRows: tb.rows,
            addRows: fb.rows - tb.rows,
            cellStyles: extraCellStyles,
          });
          for (let r = tb.rows; r < fb.rows; r++) {
            for (let c = 0; c < commonCols; c++) {
              const fc = fb.cells[r][c];
              const built = buildFormattingForParagraphs(fc.paragraphs, 0);
              if (built.joinedText.length > 0) {
                steps.push({
                  kind: "text_slot",
                  slotId: nextSlotId(),
                  label: `Table ${liveTblIdx + 1} cell (${r + 1},${c + 1})`,
                  anchorType: "table_cell",
                  baseUtf16Index: 0,
                  tableIndex: liveTblIdx,
                  row: r,
                  col: c,
                  deleteLengthUtf16: 0,
                  leadingLiteral: "",
                  trailingLiteral: "",
                  text: built.joinedText,
                  styleRuns: built.styleRuns,
                  paragraphFormats: built.paragraphFormats,
                });
              }
            }
          }
        }
      }
    }

    // 2. Handle the unmatched gap between (tPrev, fPrev) and (tNext, fNext)
    const tGapBlocks = tBlocks.slice(tPrev + 1, tNext);
    const fGapBlocks = fBlocks.slice(fPrev + 1, fNext);
    if (fGapBlocks.length === 0) continue;

    // Split fGapBlocks into runs of paragraphs interleaved with any brand-new tables!
    const tGapParas = tGapBlocks.filter(
      (b): b is ParsedParagraph => b.kind === "paragraph"
    );
    let tParaCursor = 0;

    // Fallback UTF-16 insertion index in template doc when tGapParas is exhausted
    const getGapFallbackIndex = (): { idx: number; prependNewline: boolean } => {
      if (tPrev >= 0) {
        const prevB = tBlocks[tPrev];
        return {
          idx: prevB.kind === "paragraph" ? prevB.endIndex - 1 : prevB.endIndex,
          prependNewline: prevB.kind === "paragraph",
        };
      }
      if (tNext < tBlocks.length) {
        return { idx: tBlocks[tNext].startIndex, prependNewline: false };
      }
      return { idx: 1, prependNewline: false };
    };

    let idxInF = 0;
    let lastInsertedTableInGap: number | undefined = undefined;
    while (idxInF < fGapBlocks.length) {
      const fb = fGapBlocks[idxInF];
      if (fb.kind === "table") {
        // Brand-new table (not in templateDoc)!
        const newTableIndex = liveTablesSeenSoFar++;
        lastInsertedTableInGap = newTableIndex;
        const cellStyles: TableCellStyleTarget[] = [];
        for (let r = 0; r < fb.rows; r++) {
          for (let c = 0; c < fb.columns; c++) {
            const fc = fb.cells[r][c];
            if (fc.cellStyleFields) {
              cellStyles.push({
                row: r,
                col: c,
                style: fc.cellStyle,
                fields: fc.cellStyleFields,
              });
            }
          }
        }

        const insertLoc =
          tParaCursor < tGapParas.length
            ? tGapParas[tParaCursor].endIndex - 1
            : getGapFallbackIndex().idx;

        steps.push({
          kind: "insert_table",
          slotId: nextSlotId(),
          label: `Insert ${fb.rows}×${fb.columns} table`,
          baseUtf16Index: insertLoc,
          tableIndex: newTableIndex,
          rows: fb.rows,
          columns: fb.columns,
          cellStyles,
        });

        for (let r = 0; r < fb.rows; r++) {
          for (let c = 0; c < fb.columns; c++) {
            const fc = fb.cells[r][c];
            const built = buildFormattingForParagraphs(fc.paragraphs, 0);
            if (built.joinedText.length > 0) {
              steps.push({
                kind: "text_slot",
                slotId: nextSlotId(),
                label: `New Table (${r + 1},${c + 1})`,
                anchorType: "table_cell",
                baseUtf16Index: 0,
                tableIndex: newTableIndex,
                row: r,
                col: c,
                deleteLengthUtf16: 0,
                leadingLiteral: "",
                trailingLiteral: "",
                text: built.joinedText,
                styleRuns: built.styleRuns,
                paragraphFormats: built.paragraphFormats,
              });
            }
          }
        }
        idxInF++;
      } else {
        // Collect consecutive paragraphs up to next table (or end of gap)
        const fParaBatch: ParsedParagraph[] = [];
        while (idxInF < fGapBlocks.length && fGapBlocks[idxInF].kind === "paragraph") {
          fParaBatch.push(fGapBlocks[idxInF] as ParsedParagraph);
          idxInF++;
        }
        const hasMoreTablesAfter = idxInF < fGapBlocks.length;
        const tSlice =
          lastInsertedTableInGap !== undefined
            ? []
            : hasMoreTablesAfter
              ? tParaCursor < tGapParas.length
                ? [tGapParas[tParaCursor++]]
                : []
              : tGapParas.slice(tParaCursor);
        if (!hasMoreTablesAfter && lastInsertedTableInGap === undefined) {
          tParaCursor = tGapParas.length;
        }
        const fbInfo = getGapFallbackIndex();
        steps.push(
          ...diffParagraphGap(tSlice, fParaBatch, {
            fallbackInsertIndex: fbInfo.idx,
            prependNewlineIfNoTemplate:
              lastInsertedTableInGap !== undefined ? false : fbInfo.prependNewline,
            labelPrefix: `Section ${bi + 1}`,
            anchorType:
              lastInsertedTableInGap !== undefined ? "after_table" : "index",
            tableIndex: lastInsertedTableInGap,
            nextSlotId,
          })
        );
      }
    }
  }

  let textSlots = 0;
  let tableCellSlots = 0;
  let newTables = 0;
  let addedTableRows = 0;
  let styleOnlyUpdates = 0;
  let totalCharsToType = 0;

  for (const s of steps) {
    if (s.kind === "text_slot") {
      textSlots++;
      if (
        s.anchorType === "table_cell" ||
        (s.anchorType === "index" && s.tableIndex !== undefined)
      ) {
        tableCellSlots++;
      }
      totalCharsToType += Array.from(s.text).length;
    } else if (s.kind === "insert_table") {
      newTables++;
    } else if (s.kind === "add_table_rows") {
      addedTableRows += s.addRows;
    } else if (s.kind === "style_only") {
      styleOnlyUpdates++;
    }
  }

  return {
    steps,
    summary: {
      textSlots,
      tableCellSlots,
      newTables,
      addedTableRows,
      styleOnlyUpdates,
      totalCharsToType,
    },
  };
}

// ---------------------------------------------------------------------------
// 5. Build Google Docs Formatting Batch Requests for a Completed Slot
// ---------------------------------------------------------------------------

export function buildSlotStyleRequests(
  slotStartIndex: number,
  styleRuns: RelativeTextStyleRun[],
  paragraphFormats: RelativeParagraphFormat[]
): DocsBatchRequest[] {
  const reqs: DocsBatchRequest[] = [];

  // 1. Apply paragraph styles (headings, alignment, spacing, borders, shading)
  for (const pf of paragraphFormats) {
    const startIndex = slotStartIndex + pf.startUtf16;
    const endIndex = Math.max(startIndex + 1, slotStartIndex + pf.endUtf16);
    if (pf.fields) {
      reqs.push({
        updateParagraphStyle: {
          range: { startIndex, endIndex },
          paragraphStyle: pf.paragraphStyle,
          fields: pf.fields,
        },
      });
    }
  }

  // 2. Coalesce consecutive paragraphs sharing the same bulletPreset into a single
  //    `createParagraphBullets` range so numbered lists render 1, 2, 3 (not 1, 1, 1)!
  let bulletRunStart: number | null = null;
  let bulletRunEnd: number | null = null;
  let bulletRunPreset: string | null = null;

  const flushBulletRun = () => {
    if (
      bulletRunStart !== null &&
      bulletRunEnd !== null &&
      bulletRunPreset !== null
    ) {
      reqs.push({
        createParagraphBullets: {
          range: { startIndex: bulletRunStart, endIndex: bulletRunEnd },
          bulletPreset: bulletRunPreset,
        },
      });
    }
    bulletRunStart = null;
    bulletRunEnd = null;
    bulletRunPreset = null;
  };

  for (const pf of paragraphFormats) {
    if (!pf.bulletPreset) {
      flushBulletRun();
      continue;
    }
    const startIndex = slotStartIndex + pf.startUtf16;
    const endIndex = Math.max(startIndex + 1, slotStartIndex + pf.endUtf16);
    if (
      bulletRunPreset === pf.bulletPreset &&
      bulletRunEnd !== null &&
      startIndex <= bulletRunEnd + 1
    ) {
      bulletRunEnd = endIndex;
    } else {
      flushBulletRun();
      bulletRunStart = startIndex;
      bulletRunEnd = endIndex;
      bulletRunPreset = pf.bulletPreset;
    }
  }
  flushBulletRun();

  // 3. Apply inline text styles (bold, italic, colors, highlights, fonts, links)
  for (const run of styleRuns) {
    if (!run.fields || run.endUtf16 <= run.startUtf16) continue;
    reqs.push({
      updateTextStyle: {
        range: {
          startIndex: slotStartIndex + run.startUtf16,
          endIndex: slotStartIndex + run.endUtf16,
        },
        textStyle: run.style,
        fields: run.fields,
      },
    });
  }

  return reqs;
}
