export class GoogleDocsError extends Error {
  status: number;
  code: "UNAUTHORIZED" | "FORBIDDEN" | "NOT_FOUND" | "RATE_LIMITED" | "API_ERROR";

  constructor(
    message: string,
    status: number,
    code: GoogleDocsError["code"]
  ) {
    super(message);
    this.name = "GoogleDocsError";
    this.status = status;
    this.code = code;
  }
}

/**
 * Extract a Google Doc ID from either a full Docs URL or a raw document ID.
 * Handles `/document/d/<id>/edit?tab=t.0`, `/document/u/0/d/<id>/...`, etc.
 */
export function parseGoogleDocId(input: string): string | null {
  const trimmed = input.trim();
  if (!trimmed) return null;

  const urlMatch = trimmed.match(/\/document\/(?:u\/\d+\/)?d\/([a-zA-Z0-9_-]{10,})/);
  if (urlMatch) return urlMatch[1];

  if (/^[a-zA-Z0-9_-]{15,}$/.test(trimmed)) {
    return trimmed;
  }
  return null;
}

export interface DocsRgbColor {
  red?: number;
  green?: number;
  blue?: number;
}

export interface DocsOptionalColor {
  color?: {
    rgbColor?: DocsRgbColor;
  };
}

export interface DocsDimension {
  magnitude?: number;
  unit?: string;
}

export interface DocsTextStyle {
  bold?: boolean;
  italic?: boolean;
  underline?: boolean;
  strikethrough?: boolean;
  smallCaps?: boolean;
  backgroundColor?: DocsOptionalColor;
  foregroundColor?: DocsOptionalColor;
  fontSize?: DocsDimension;
  weightedFontFamily?: {
    fontFamily?: string;
    weight?: number;
  };
  baselineOffset?: string;
  link?: {
    url?: string;
    bookmarkId?: string;
    headingId?: string;
  };
}

export interface DocsParagraphBorder {
  color?: DocsOptionalColor;
  width?: DocsDimension;
  padding?: DocsDimension;
  dashStyle?: string;
}

export interface DocsParagraphStyle {
  namedStyleType?: string;
  alignment?: string;
  lineSpacing?: number;
  direction?: string;
  spacingMode?: string;
  spaceAbove?: DocsDimension;
  spaceBelow?: DocsDimension;
  indentFirstLine?: DocsDimension;
  indentStart?: DocsDimension;
  indentEnd?: DocsDimension;
  keepLinesTogether?: boolean;
  keepWithNext?: boolean;
  shading?: {
    backgroundColor?: DocsOptionalColor;
  };
  borderTop?: DocsParagraphBorder;
  borderBottom?: DocsParagraphBorder;
  borderLeft?: DocsParagraphBorder;
  borderRight?: DocsParagraphBorder;
}

export interface DocsBullet {
  listId?: string;
  nestingLevel?: number;
}

export interface DocsParagraphElement {
  startIndex?: number;
  endIndex?: number;
  textRun?: {
    content?: string;
    textStyle?: DocsTextStyle;
  };
}

export interface DocsTableCellBorder {
  color?: DocsOptionalColor;
  width?: DocsDimension;
  dashStyle?: string;
}

export interface DocsTableCellStyle {
  backgroundColor?: DocsOptionalColor;
  borderLeft?: DocsTableCellBorder;
  borderRight?: DocsTableCellBorder;
  borderTop?: DocsTableCellBorder;
  borderBottom?: DocsTableCellBorder;
  paddingLeft?: DocsDimension;
  paddingRight?: DocsDimension;
  paddingTop?: DocsDimension;
  paddingBottom?: DocsDimension;
  contentAlignment?: string;
}

export interface DocsTableCell {
  startIndex?: number;
  endIndex?: number;
  content?: DocsStructuralElement[];
  tableCellStyle?: DocsTableCellStyle;
}

export interface DocsTableRow {
  startIndex?: number;
  endIndex?: number;
  tableCells?: DocsTableCell[];
  tableRowStyle?: {
    minRowHeight?: DocsDimension;
    tableHeader?: boolean;
    preventOverflow?: boolean;
  };
}

export interface DocsTable {
  rows?: number;
  columns?: number;
  tableRows?: DocsTableRow[];
  tableStyle?: {
    tableColumnProperties?: Array<{
      widthType?: string;
      width?: DocsDimension;
    }>;
  };
}

export interface DocsStructuralElement {
  startIndex?: number;
  endIndex?: number;
  paragraph?: {
    elements?: DocsParagraphElement[];
    paragraphStyle?: DocsParagraphStyle;
    bullet?: DocsBullet;
  };
  table?: DocsTable;
  sectionBreak?: Record<string, unknown>;
}

export interface DocsListProperties {
  nestingLevels?: Array<{
    glyphType?: string;
    glyphFormat?: string;
    glyphSymbol?: string;
    bulletAlignment?: string;
    indentFirstLine?: DocsDimension;
    indentStart?: DocsDimension;
  }>;
}

export interface GoogleDocResponse {
  documentId: string;
  title?: string;
  revisionId?: string;
  body?: {
    content?: DocsStructuralElement[];
  };
  lists?: Record<
    string,
    {
      listProperties?: DocsListProperties;
    }
  >;
}

function extractElementsText(elements: DocsStructuralElement[] | undefined): string {
  if (!elements) return "";
  let out = "";
  for (const el of elements) {
    if (el.paragraph?.elements) {
      for (const pe of el.paragraph.elements) {
        if (pe.textRun?.content) {
          out += pe.textRun.content;
        }
      }
    } else if (el.table?.tableRows) {
      for (const row of el.table.tableRows) {
        for (const cell of row.tableCells ?? []) {
          out += extractElementsText(cell.content);
        }
      }
    }
  }
  return out;
}

function classifyError(status: number, body: string): GoogleDocsError {
  if (status === 401) {
    return new GoogleDocsError(
      "Google OAuth token expired or invalid. Run pushAccessToken in Apps Script to refresh it.",
      401,
      "UNAUTHORIZED"
    );
  }
  if (status === 403) {
    if (body.includes("SERVICE_DISABLED") || body.includes("docs.googleapis.com")) {
      return new GoogleDocsError(
        "Google Docs API is not enabled in your Apps Script project. Update appsscript.json (with enabledAdvancedServices for Docs v1) or click Services (+) → Google Docs API → Add in Apps Script, save, and run pushAccessToken once.",
        403,
        "FORBIDDEN"
      );
    }
    return new GoogleDocsError(
      "Google Docs denied access to this document. Check that your Google account can edit it and the Apps Script has the documents scope.",
      403,
      "FORBIDDEN"
    );
  }
  if (status === 404) {
    return new GoogleDocsError(
      "Google Doc not found. Double-check the document link.",
      404,
      "NOT_FOUND"
    );
  }
  if (status === 429) {
    return new GoogleDocsError(
      "Google Docs API rate limit hit; backing off automatically.",
      429,
      "RATE_LIMITED"
    );
  }
  return new GoogleDocsError(
    `Google Docs API error (${status}): ${body.slice(0, 240)}`,
    status,
    "API_ERROR"
  );
}

export async function fetchGoogleDocRaw(
  docId: string,
  accessToken: string
): Promise<GoogleDocResponse> {
  const res = await fetch(
    `https://docs.googleapis.com/v1/documents/${encodeURIComponent(docId)}`,
    {
      headers: {
        Authorization: `Bearer ${accessToken}`,
      },
      cache: "no-store",
    }
  );
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw classifyError(res.status, body);
  }
  return (await res.json()) as GoogleDocResponse;
}

export async function fetchGoogleDoc(
  docId: string,
  accessToken: string
): Promise<{
  documentId: string;
  title: string;
  text: string;
  isEmpty: boolean;
  raw: GoogleDocResponse;
}> {
  const doc = await fetchGoogleDocRaw(docId, accessToken);
  // Google Docs always includes a single trailing newline at the end of the body
  const raw = extractElementsText(doc.body?.content);
  const text = raw.endsWith("\n") ? raw.slice(0, -1) : raw;
  return {
    documentId: doc.documentId,
    title: doc.title || "Untitled Document",
    text: text.replace(/\r\n/g, "\n"),
    isEmpty: text.trim().length === 0 && !(doc.body?.content ?? []).some((e) => Boolean(e.table)),
    raw: doc,
  };
}

export type DocsBatchRequest =
  | {
      insertText: {
        location: { index: number };
        text: string;
      };
    }
  | {
      deleteContentRange: {
        range: { startIndex: number; endIndex: number };
      };
    }
  | {
      updateTextStyle: {
        range: { startIndex: number; endIndex: number };
        textStyle: DocsTextStyle;
        fields: string;
      };
    }
  | {
      updateParagraphStyle: {
        range: { startIndex: number; endIndex: number };
        paragraphStyle: DocsParagraphStyle;
        fields: string;
      };
    }
  | {
      createParagraphBullets: {
        range: { startIndex: number; endIndex: number };
        bulletPreset: string;
      };
    }
  | {
      deleteParagraphBullets: {
        range: { startIndex: number; endIndex: number };
      };
    }
  | {
      insertTable: {
        rows: number;
        columns: number;
        location: { index: number };
      };
    }
  | {
      insertTableRow: {
        tableCellLocation: {
          tableStartLocation: { index: number };
          rowIndex: number;
          columnIndex: number;
        };
        insertBelow: boolean;
      };
    }
  | {
      updateTableCellStyle: {
        tableRange: {
          tableCellLocation: {
            tableStartLocation: { index: number };
            rowIndex: number;
            columnIndex: number;
          };
          rowSpan: number;
          columnSpan: number;
        };
        tableCellStyle: DocsTableCellStyle;
        fields: string;
      };
    };

export async function batchUpdateGoogleDoc(
  docId: string,
  accessToken: string,
  requests: DocsBatchRequest[]
): Promise<void> {
  if (requests.length === 0) return;

  const res = await fetch(
    `https://docs.googleapis.com/v1/documents/${encodeURIComponent(docId)}:batchUpdate`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${accessToken}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ requests }),
      cache: "no-store",
    }
  );
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw classifyError(res.status, body);
  }
}
