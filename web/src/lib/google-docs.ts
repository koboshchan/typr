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

interface DocsParagraphElement {
  textRun?: { content?: string };
}

interface DocsStructuralElement {
  paragraph?: { elements?: DocsParagraphElement[] };
  table?: {
    tableRows?: Array<{
      tableCells?: Array<{ content?: DocsStructuralElement[] }>;
    }>;
  };
}

interface GoogleDocResponse {
  documentId: string;
  title?: string;
  body?: {
    content?: DocsStructuralElement[];
  };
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

export async function fetchGoogleDoc(
  docId: string,
  accessToken: string
): Promise<{
  documentId: string;
  title: string;
  text: string;
  isEmpty: boolean;
}> {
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
  const doc = (await res.json()) as GoogleDocResponse;
  // Google Docs always includes a single trailing newline at the end of the body
  const raw = extractElementsText(doc.body?.content);
  const text = raw.endsWith("\n") ? raw.slice(0, -1) : raw;
  return {
    documentId: doc.documentId,
    title: doc.title || "Untitled Document",
    text: text.replace(/\r\n/g, "\n"),
    isEmpty: text.trim().length === 0,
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
