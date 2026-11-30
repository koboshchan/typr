import http from "node:http";
import https from "node:https";
import { auth } from "@clerk/nextjs/server";
import { ObjectId } from "mongodb";
import { NextResponse } from "next/server";
import {
  computeDocFillPlan,
  createEmptyGoogleDoc,
  parseGoogleDoc,
  type DocFillPlan,
} from "@/lib/doc-diff";
import { countPlanOpsAndDuration } from "@/lib/doc-executor";
import {
  fetchGoogleDoc,
  GoogleDocsError,
  parseGoogleDocId,
} from "@/lib/google-docs";
import { getCollections } from "@/lib/mongo";

const ML_SERVER_URL = (
  process.env.ML_SERVER_URL || "http://typr-ml:8000"
).replace(/\/+$/, "");

const ML_TIMEOUT_MS = 30 * 60 * 1000; // 30 min — bypasses Node/undici's 5-min headersTimeout

function postJsonLongTimeout(
  urlStr: string,
  payload: unknown,
  timeoutMs = ML_TIMEOUT_MS
): Promise<{ status: number; body: string }> {
  return new Promise((resolve, reject) => {
    const url = new URL(urlStr);
    const data = Buffer.from(JSON.stringify(payload), "utf8");
    const transport = url.protocol === "https:" ? https : http;
    const req = transport.request(
      {
        protocol: url.protocol,
        hostname: url.hostname,
        port: url.port || (url.protocol === "https:" ? 443 : 80),
        path: `${url.pathname}${url.search}`,
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": data.length,
        },
        timeout: timeoutMs,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer) => chunks.push(chunk));
        res.on("end", () => {
          resolve({
            status: res.statusCode ?? 0,
            body: Buffer.concat(chunks).toString("utf8"),
          });
        });
      }
    );
    req.setTimeout(timeoutMs, () => {
      req.destroy(
        new Error(`ML server timed out after ${Math.round(timeoutMs / 1000)}s`)
      );
    });
    req.on("error", reject);
    req.write(data);
    req.end();
  });
}

interface MlGenerateResponse {
  events_v2: string;
  exact_match: boolean;
  human_score: number;
  n_rev_steps: number;
  elapsed_s: number;
  device: string;
  cold_start: boolean;
  features: Record<string, number>;
}

async function runPlanGenerationInBackground(
  jobId: ObjectId,
  fillPlan: DocFillPlan,
  requestedBestOf: number
): Promise<void> {
  const { jobs } = await getCollections();
  try {
    const textSteps = fillPlan.steps.filter(
      (s): s is Extract<DocFillPlan["steps"][number], { kind: "text_slot" }> =>
        s.kind === "text_slot"
    );
    const longSlotCount = textSteps.filter(
      (s) => Array.from(s.text.trim()).length >= 25
    ).length;

    let weightSum = 0;
    let pausesAcc = 0;
    let editsAcc = 0;
    let burstAcc = 0;
    let midAcc = 0;
    let jumpsAcc = 0;
    let smvAcc = 0;
    let humanAcc = 0;
    let allExact = true;
    const previewParts: string[] = [];

    for (const step of textSteps) {
      const trimmed = step.text.trim();
      if (!trimmed) {
        // Whitespace-only slot: type literally as leadingLiteral with empty ML stream
        step.leadingLiteral = `${step.leadingLiteral}${step.text}`;
        step.text = "";
        step.eventsV2 = "";
        continue;
      }

      // Move leading/trailing whitespace into literal prefix/suffix so ML operates on
      // clean coreText while preserving 100% exact UTF-16 alignment with styleRuns!
      const leadMatch = step.text.match(/^\s*/)?.[0] ?? "";
      const trailMatch = step.text.match(/\s*$/)?.[0] ?? "";
      const coreText = step.text.slice(
        leadMatch.length,
        step.text.length - trailMatch.length
      );

      if (!coreText) {
        step.leadingLiteral = `${step.leadingLiteral}${step.text}`;
        step.text = "";
        step.eventsV2 = "";
        continue;
      }

      if (leadMatch) {
        step.leadingLiteral = `${step.leadingLiteral}${leadMatch}`;
      }
      if (trailMatch) {
        step.trailingLiteral = `${trailMatch}${step.trailingLiteral}`;
      }
      step.text = coreText;

      const charLen = Array.from(coreText).length;
      const slotBestOf =
        charLen < 25
          ? 1
          : longSlotCount >= 4
            ? Math.min(2, requestedBestOf)
            : requestedBestOf;

      const res = await postJsonLongTimeout(`${ML_SERVER_URL}/generate`, {
        essay_text: coreText,
        job_id: jobId.toHexString(),
        persona_style: "typical",
        best_of: slotBestOf,
      });

      if (res.status < 200 || res.status >= 300) {
        throw new Error(
          `ML server returned ${res.status}: ${res.body.slice(0, 300)}`
        );
      }

      const ml = JSON.parse(res.body) as MlGenerateResponse;
      step.eventsV2 = ml.events_v2;
      previewParts.push(step.eventsV2);

      const f = ml.features || {};
      const w = Math.max(1, charLen);
      weightSum += w;
      pausesAcc += (f.pauses_per_100c ?? 0) * w;
      editsAcc += (f.edits_per_100c ?? 0) * w;
      burstAcc += (f.burst_len_mean ?? 0) * w;
      midAcc += (f.mid_doc_edit_frac ?? 0) * w;
      jumpsAcc += (f.jumps_per_1kc ?? 0) * w;
      smvAcc += (f.small_moves_per_1kc ?? 0) * w;
      humanAcc += (ml.human_score ?? 0) * w;
      if (!ml.exact_match) allExact = false;
    }

    const previewEventsV2 = previewParts.join("<JUMP_END><W_2s>\n\n");
    const { totalDurationSec, totalOps, totalCharsTyped } =
      countPlanOpsAndDuration(fillPlan);

    const denom = Math.max(1, weightSum);
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          status: "ready",
          eventsV2: previewEventsV2,
          fillPlan,
          metrics: {
            pausesPer100c: Number((pausesAcc / denom).toFixed(2)),
            editsPer100c: Number((editsAcc / denom).toFixed(2)),
            burstLenMean: Number((burstAcc / denom).toFixed(2)),
            midDocEditFrac: Number((midAcc / denom).toFixed(3)),
            jumpsPer1kc: Number((jumpsAcc / denom).toFixed(2)),
            smallMovesPer1kc: Number((smvAcc / denom).toFixed(2)),
            humanScore: Number((humanAcc / denom).toFixed(4)),
            exactMatch: allExact,
          },
          eta: {
            totalDurationSec,
            remainingSec: totalDurationSec,
          },
          progress: {
            currentOpIndex: 0,
            currentSubOffset: 0,
            currentStepIndex: 0,
            slotOpIndex: 0,
            cumulativeDelta: 0,
            totalOps,
            charsTyped: 0,
            totalChars: totalCharsTyped,
          },
          updatedAt: new Date(),
        },
      }
    );
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          status: "failed",
          error: message,
          updatedAt: new Date(),
        },
      }
    );
  }
}

export async function POST(req: Request) {
  const { userId } = await auth();
  if (!userId) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  let body: {
    fromDocUrl?: unknown;
    templateDocUrl?: unknown;
    bestOf?: unknown;
  };
  try {
    body = (await req.json()) as typeof body;
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const fromDocUrl =
    typeof body.fromDocUrl === "string" ? body.fromDocUrl.trim() : "";
  const fromDocId = parseGoogleDocId(fromDocUrl);

  if (!fromDocId) {
    return NextResponse.json(
      { error: "Enter a valid Google Docs link for the source (From) document." },
      { status: 400 }
    );
  }

  const templateDocUrl =
    typeof body.templateDocUrl === "string" ? body.templateDocUrl.trim() : "";
  let templateDocId: string | null = null;
  if (templateDocUrl) {
    templateDocId = parseGoogleDocId(templateDocUrl);
    if (!templateDocId) {
      return NextResponse.json(
        { error: "Enter a valid Google Docs link for the Template document (or leave it blank)." },
        { status: 400 }
      );
    }
    if (templateDocId === fromDocId) {
      return NextResponse.json(
        { error: "Template Doc must be a different document from the filled From Doc." },
        { status: 400 }
      );
    }
  }

  const { googleTokens, jobs } = await getCollections();
  const tokenDoc = await googleTokens.findOne({ clerkUserId: userId });
  if (!tokenDoc?.accessToken) {
    return NextResponse.json(
      {
        error:
          "Google Docs is not connected yet. Complete the Apps Script setup first.",
        needsOnboarding: true,
      },
      { status: 412 }
    );
  }

  let fromDoc: Awaited<ReturnType<typeof fetchGoogleDoc>>;
  let templateDoc: Awaited<ReturnType<typeof fetchGoogleDoc>> | null = null;
  try {
    fromDoc = await fetchGoogleDoc(fromDocId, tokenDoc.accessToken);
    if (templateDocId) {
      templateDoc = await fetchGoogleDoc(templateDocId, tokenDoc.accessToken);
    }
  } catch (err) {
    if (err instanceof GoogleDocsError) {
      return NextResponse.json(
        { error: err.message, code: err.code },
        { status: err.status === 401 ? 401 : 400 }
      );
    }
    throw err;
  }

  if (fromDoc.isEmpty) {
    return NextResponse.json(
      { error: "The source (From) Google Doc is empty." },
      { status: 400 }
    );
  }

  const parsedFrom = parseGoogleDoc(fromDoc.raw);
  const parsedTemplate = parseGoogleDoc(
    templateDoc ? templateDoc.raw : createEmptyGoogleDoc()
  );
  const fillPlan = computeDocFillPlan(parsedTemplate, parsedFrom);

  if (fillPlan.steps.length === 0) {
    return NextResponse.json(
      {
        error: templateDoc
          ? "No differences found between the Template Doc and the From Doc."
          : "Nothing to generate from the source document.",
      },
      { status: 400 }
    );
  }

  const bestOf =
    typeof body.bestOf === "number" && Number.isInteger(body.bestOf)
      ? Math.max(1, Math.min(8, body.bestOf))
      : 4;

  const now = new Date();
  const insertRes = await jobs.insertOne({
    clerkUserId: userId,
    fromDocUrl,
    fromDocId,
    fromDocTitle: fromDoc.title,
    ...(templateDoc && templateDocId
      ? {
          templateDocUrl,
          templateDocId,
          templateDocTitle: templateDoc.title,
          templateSnapshot: parsedTemplate.snapshot,
        }
      : {}),
    toDocUrl: "",
    toDocId: "",
    toDocTitle: "",
    sourceText: fromDoc.text.trim(),
    fillPlan,
    status: "generating",
    eta: { totalDurationSec: 0 },
    progress: {
      currentOpIndex: 0,
      currentSubOffset: 0,
      currentStepIndex: 0,
      slotOpIndex: 0,
      cumulativeDelta: 0,
      totalOps: 0,
      charsTyped: 0,
      totalChars: fillPlan.summary.totalCharsToType,
    },
    createdAt: now,
    updatedAt: now,
  });

  // Fire-and-forget multi-slot generation against internal http://typr-ml:8000/generate
  void runPlanGenerationInBackground(insertRes.insertedId, fillPlan, bestOf);

  return NextResponse.json(
    {
      id: insertRes.insertedId.toHexString(),
      status: "generating",
      fromDocTitle: fromDoc.title,
      templateDocTitle: templateDoc?.title ?? null,
      fillPlanSummary: fillPlan.summary,
      sourceChars: fillPlan.summary.totalCharsToType,
    },
    { status: 202 }
  );
}
