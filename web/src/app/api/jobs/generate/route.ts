import http from "node:http";
import https from "node:https";
import { auth } from "@clerk/nextjs/server";
import { ObjectId } from "mongodb";
import { NextResponse } from "next/server";
import { estimateStreamDurationSec } from "@/lib/codec-v2";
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
      req.destroy(new Error(`ML server timed out after ${Math.round(timeoutMs / 1000)}s`));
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

async function runGenerationInBackground(
  jobId: ObjectId,
  essayText: string,
  bestOf: number
): Promise<void> {
  const { jobs } = await getCollections();
  try {
    const res = await postJsonLongTimeout(`${ML_SERVER_URL}/generate`, {
      essay_text: essayText,
      job_id: jobId.toHexString(),
      persona_style: "typical",
      best_of: bestOf,
    });

    if (res.status < 200 || res.status >= 300) {
      throw new Error(
        `ML server returned ${res.status}: ${res.body.slice(0, 300)}`
      );
    }

    const ml = JSON.parse(res.body) as MlGenerateResponse;
    const { totalDurationSec, totalOps, totalCharsTyped } =
      estimateStreamDurationSec(ml.events_v2);

    const f = ml.features || {};
    await jobs.updateOne(
      { _id: jobId },
      {
        $set: {
          status: "ready",
          eventsV2: ml.events_v2,
          metrics: {
            pausesPer100c: Number((f.pauses_per_100c ?? 0).toFixed(2)),
            editsPer100c: Number((f.edits_per_100c ?? 0).toFixed(2)),
            burstLenMean: Number((f.burst_len_mean ?? 0).toFixed(2)),
            midDocEditFrac: Number((f.mid_doc_edit_frac ?? 0).toFixed(3)),
            jumpsPer1kc: Number((f.jumps_per_1kc ?? 0).toFixed(2)),
            smallMovesPer1kc: Number((f.small_moves_per_1kc ?? 0).toFixed(2)),
            humanScore: Number((ml.human_score ?? 0).toFixed(4)),
            exactMatch: Boolean(ml.exact_match),
          },
          eta: {
            totalDurationSec,
            remainingSec: totalDurationSec,
          },
          progress: {
            currentOpIndex: 0,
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
  try {
    fromDoc = await fetchGoogleDoc(fromDocId, tokenDoc.accessToken);
  } catch (err) {
    if (err instanceof GoogleDocsError) {
      return NextResponse.json(
        { error: err.message, code: err.code },
        { status: err.status === 401 ? 401 : 400 }
      );
    }
    throw err;
  }

  const essayText = fromDoc.text.trim();
  if (!essayText) {
    return NextResponse.json(
      { error: "The source (From) Google Doc is empty." },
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
    toDocUrl: "",
    toDocId: "",
    toDocTitle: "",
    sourceText: essayText,
    status: "generating",
    eta: { totalDurationSec: 0 },
    progress: {
      currentOpIndex: 0,
      totalOps: 0,
      charsTyped: 0,
      totalChars: Array.from(essayText).length,
    },
    createdAt: now,
    updatedAt: now,
  });

  // Fire-and-forget generation against internal http://typr-ml:8000/generate
  void runGenerationInBackground(insertRes.insertedId, essayText, bestOf);

  return NextResponse.json(
    {
      id: insertRes.insertedId.toHexString(),
      status: "generating",
      fromDocTitle: fromDoc.title,
      sourceChars: Array.from(essayText).length,
    },
    { status: 202 }
  );
}
