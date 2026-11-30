import { MongoClient, type Collection, type Db, type ObjectId } from "mongodb";

export interface UserDoc {
  _id?: ObjectId;
  clerkUserId: string;
  tokenHash: string;
  onboardingCompletedAt?: Date;
  createdAt: Date;
  updatedAt: Date;
}

export interface GoogleTokenDoc {
  _id?: ObjectId;
  clerkUserId: string;
  accessToken: string;
  expiresAt: Date;
  updatedAt: Date;
}

export interface JobMetrics {
  pausesPer100c: number;
  editsPer100c: number;
  burstLenMean: number;
  midDocEditFrac: number;
  jumpsPer1kc: number;
  smallMovesPer1kc: number;
  humanScore: number;
  exactMatch: boolean;
}

export type TypingMode = "micro" | "per_letter";

export type JobStatus =
  | "generating"
  | "ready"
  | "typing"
  | "completed"
  | "failed"
  | "cancelled";

export interface JobDoc {
  _id?: ObjectId;
  clerkUserId: string;
  fromDocUrl: string;
  fromDocId: string;
  fromDocTitle: string;
  toDocUrl: string;
  toDocId: string;
  toDocTitle: string;
  sourceText: string;
  typingMode?: TypingMode;
  status: JobStatus;
  eventsV2?: string;
  metrics?: JobMetrics;
  eta: {
    totalDurationSec: number;
    startedAt?: Date;
    estimatedFinishAt?: Date;
    remainingSec?: number;
  };
  progress: {
    currentOpIndex: number;
    totalOps: number;
    charsTyped: number;
    totalChars: number;
    lastSyncedAt?: Date;
    waitingForToken?: boolean;
  };
  error?: string;
  createdAt: Date;
  updatedAt: Date;
}

const MONGODB_URI = process.env.MONGODB_URI || "mongodb://mongo:27017/typr";

declare global {
  var __typrMongoPromise: Promise<MongoClient> | undefined;
  var __typrMongoIndexesReady: boolean | undefined;
}

function getClientPromise(): Promise<MongoClient> {
  if (!globalThis.__typrMongoPromise) {
    const client = new MongoClient(MONGODB_URI, {
      maxPoolSize: 20,
      serverSelectionTimeoutMS: 5000,
    });
    globalThis.__typrMongoPromise = client.connect();
  }
  return globalThis.__typrMongoPromise;
}

export async function getDb(): Promise<Db> {
  const client = await getClientPromise();
  const db = client.db();
  if (!globalThis.__typrMongoIndexesReady) {
    globalThis.__typrMongoIndexesReady = true;
    await Promise.all([
      db.collection("users").createIndex({ clerkUserId: 1 }, { unique: true }),
      db.collection("users").createIndex({ tokenHash: 1 }, { unique: true }),
      db
        .collection("google_tokens")
        .createIndex({ clerkUserId: 1 }, { unique: true }),
      db.collection("jobs").createIndex({ clerkUserId: 1, createdAt: -1 }),
      db.collection("jobs").createIndex({ status: 1 }),
    ]).catch(() => {
      // Allow retry on transient startup race
      globalThis.__typrMongoIndexesReady = false;
    });
  }
  return db;
}

export async function getCollections(): Promise<{
  users: Collection<UserDoc>;
  googleTokens: Collection<GoogleTokenDoc>;
  jobs: Collection<JobDoc>;
}> {
  const db = await getDb();
  return {
    users: db.collection<UserDoc>("users"),
    googleTokens: db.collection<GoogleTokenDoc>("google_tokens"),
    jobs: db.collection<JobDoc>("jobs"),
  };
}
