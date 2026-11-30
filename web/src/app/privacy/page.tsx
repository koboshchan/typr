import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = {
  title: "Privacy Policy — Typr",
  description:
    "How Typr (operated by koboshchan) collects, uses, stores, and deletes your data.",
};

const EFFECTIVE_DATE = "November 29, 2026";

export default function PrivacyPage() {
  return (
    <article className="mx-auto max-w-3xl px-4 py-12 sm:px-6 sm:py-16">
      <header className="border-b border-border pb-6">
        <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
          Legal
        </p>
        <h1 className="mt-1.5 text-3xl font-semibold tracking-tight text-foreground">
          Privacy Policy
        </h1>
        <p className="mt-2 text-sm text-muted-foreground">
          Effective Date: {EFFECTIVE_DATE} · Operator:{" "}
          <strong className="font-medium text-foreground">koboshchan</strong> ·
          Contact:{" "}
          <a
            href="mailto:lz@kjt.lol"
            className="text-primary underline-offset-4 hover:underline"
          >
            lz@kjt.lol
          </a>
        </p>
      </header>

      <div className="mt-8 space-y-8 text-[15px] leading-relaxed text-foreground/90">
        <section className="space-y-3">
          <h2 className="text-lg font-semibold tracking-tight text-foreground">
            1. Overview
          </h2>
          <p>
            This Privacy Policy explains how <strong>koboshchan</strong>{" "}
            (&ldquo;we&rdquo;, &ldquo;us&rdquo;, or &ldquo;our&rdquo;) handles
            information when you use <strong>Typr</strong> at{" "}
            <span className="font-mono text-sm">https://typr.kjt.lol</span>{" "}
            (the &ldquo;Service&rdquo;). We aim to collect only what is
            necessary to authenticate your account, read the source Google Doc
            you specify, generate a simulated typing history on our self-hosted
            inference server, and write that history into the target Google Doc
            you specify.
          </p>
          <p className="text-sm text-muted-foreground">
            We do <strong>not</strong> sell your personal data, run advertising
            trackers, include third-party analytics pixels, send your essays to
            external AI APIs, or use your documents to train or fine-tune
            machine learning models.
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="text-lg font-semibold tracking-tight text-foreground">
            2. Information We Collect &amp; Store
          </h2>
          <div className="overflow-x-auto rounded-xl border border-border bg-card">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-border bg-muted/40 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                  <th className="px-4 py-3">Category</th>
                  <th className="px-4 py-3">Exact Data Stored</th>
                  <th className="px-4 py-3">Storage &amp; Purpose</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/80">
                <tr>
                  <td className="px-4 py-3 font-medium text-foreground">
                    Account &amp; Auth
                  </td>
                  <td className="px-4 py-3 text-muted-foreground">
                    Email address, profile info, login credentials/OAuth
                    metadata, session cookies, and a randomly generated personal{" "}
                    <code className="font-mono text-xs">typrToken</code>.
                  </td>
                  <td className="px-4 py-3 text-muted-foreground">
                    Managed by <strong>Clerk</strong> (authentication) with a
                    SHA-256 hash of <code className="font-mono text-xs">typrToken</code>{" "}
                    and your Clerk user ID stored in our self-hosted MongoDB
                    database to authenticate Apps Script token pushes.
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-3 font-medium text-foreground">
                    Google OAuth Access Token
                  </td>
                  <td className="px-4 py-3 text-muted-foreground">
                    Short-lived (~60-minute) Google OAuth access token pushed by
                    your Google Apps Script, plus expiration and sync
                    timestamps. <strong>No Google refresh token</strong> is
                    stored.
                  </td>
                  <td className="px-4 py-3 text-muted-foreground">
                    Stored in MongoDB (<code className="font-mono text-xs">google_tokens</code>)
                    and overwritten on each 30-minute refresh push from your
                    Apps Script. Used strictly to call the Google Docs API on
                    the specific document URLs you submit.
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-3 font-medium text-foreground">
                    Document &amp; Session Data
                  </td>
                  <td className="px-4 py-3 text-muted-foreground">
                    Source (<code className="font-mono text-xs">From Doc</code>)
                    and target (<code className="font-mono text-xs">To Doc</code>)
                    URLs, document IDs, titles, plain text read from the source
                    doc, generated typing event stream, summary rhythm metrics,
                    and typing progress/ETA state.
                  </td>
                  <td className="px-4 py-3 text-muted-foreground">
                    Stored in MongoDB (<code className="font-mono text-xs">jobs</code>)
                    so you can preview generated histories, monitor live
                    background typing progress, and resume or cancel jobs.
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-3 font-medium text-foreground">
                    Infrastructure Logs
                  </td>
                  <td className="px-4 py-3 text-muted-foreground">
                    IP address, request path, timestamp, HTTP status code, and
                    user-agent string.
                  </td>
                  <td className="px-4 py-3 text-muted-foreground">
                    Recorded by our reverse proxy (Nginx) for security, abuse
                    prevention, and operational debugging.
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section className="space-y-3">
          <h2 className="text-lg font-semibold tracking-tight text-foreground">
            3. Google Docs &amp; Apps Script Permissions
          </h2>
          <p>
            Typr connects to Google Docs through a Google Apps Script you deploy
            and authorize under your own Google account using two OAuth scopes:
          </p>
          <ul className="list-disc space-y-1.5 pl-5 text-muted-foreground">
            <li>
              <code className="font-mono text-xs text-foreground">
                https://www.googleapis.com/auth/documents
              </code>{" "}
              — read the specific source Google Doc you submit and write edits
              into the specific target Google Doc you submit.
            </li>
            <li>
              <code className="font-mono text-xs text-foreground">
                https://www.googleapis.com/auth/script.external_request
              </code>{" "}
              — send the short-lived OAuth access token from your Apps Script to{" "}
              <span className="font-mono text-xs text-foreground">
                https://typr.kjt.lol/api/token
              </span>
              .
            </li>
          </ul>
          <p>
            Typr never lists, browses, or reads any other Google Docs or Google
            Drive files. You can revoke access at any time by deleting your Apps
            Script project/trigger or removing authorization in your{" "}
            <a
              href="https://myaccount.google.com/permissions"
              target="_blank"
              rel="noreferrer"
              className="text-primary underline-offset-4 hover:underline"
            >
              Google Account permissions
            </a>
            .
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="text-lg font-semibold tracking-tight text-foreground">
            4. Self-Hosted AI Processing &amp; Zero Model Training
          </h2>
          <p>
            When you click <strong>Generate Typr History</strong>, your source
            document text is sent over an internal private network to our
            self-hosted Python inference service (<code className="font-mono text-xs">typr-ml</code>).
            The text is processed solely in memory to generate the typing event
            stream and is not written to disk by the inference service. Models
            are automatically unloaded from memory after 5 minutes of
            inactivity.
          </p>
          <p>
            We <strong>never</strong> share your document content with external
            AI providers and <strong>never</strong> use your documents or
            generated histories to train, fine-tune, or evaluate machine
            learning models.
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="text-lg font-semibold tracking-tight text-foreground">
            5. Third-Party Service Providers
          </h2>
          <ul className="list-disc space-y-1.5 pl-5 text-muted-foreground">
            <li>
              <strong className="text-foreground">Clerk</strong> — provides user
              authentication, session management, and secure private metadata
              storage. See{" "}
              <a
                href="https://clerk.com/legal/privacy"
                target="_blank"
                rel="noreferrer"
                className="text-primary underline-offset-4 hover:underline"
              >
                Clerk&apos;s Privacy Policy
              </a>
              .
            </li>
            <li>
              <strong className="text-foreground">Google LLC</strong> — Google
              Docs API and Google Apps Script, accessed only with your explicit
              authorization. See{" "}
              <a
                href="https://policies.google.com/privacy"
                target="_blank"
                rel="noreferrer"
                className="text-primary underline-offset-4 hover:underline"
              >
                Google&apos;s Privacy Policy
              </a>
              .
            </li>
          </ul>
          <p>
            We do not use third-party analytics, advertising networks, or
            behavioral tracking cookies. Cookies set by the Service are strictly
            necessary for Clerk authentication and session security.
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="text-lg font-semibold tracking-tight text-foreground">
            6. Data Retention &amp; Deletion
          </h2>
          <p>
            Writing sessions (including source text and generated event streams)
            are retained in our MongoDB database until you delete them or
            request deletion. Your latest Google OAuth access token is
            overwritten every 30 minutes while your trigger is active and
            naturally expires after 60 minutes.
          </p>
          <p>You can delete your data in three ways:</p>
          <ul className="list-disc space-y-1.5 pl-5 text-muted-foreground">
            <li>
              <strong className="text-foreground">Individual sessions:</strong>{" "}
              click the delete icon next to any non-running session in Typr
              Studio to permanently remove its document text and event history
              from MongoDB immediately.
            </li>
            <li>
              <strong className="text-foreground">Google Docs access:</strong>{" "}
              remove the Apps Script trigger or revoke access in your Google
              Account settings.
            </li>
            <li>
              <strong className="text-foreground">
                Full account &amp; data deletion:
              </strong>{" "}
              email{" "}
              <a
                href="mailto:lz@kjt.lol?subject=Typr%20Data%20Deletion%20Request"
                className="text-primary underline-offset-4 hover:underline"
              >
                lz@kjt.lol
              </a>{" "}
              from the email address associated with your account. We will
              permanently delete your MongoDB records (user record, stored
              Google access token, and all writing sessions) and your Clerk
              account within <strong>30 days</strong> and confirm by email.
            </li>
          </ul>
        </section>

        <section className="space-y-3">
          <h2 className="text-lg font-semibold tracking-tight text-foreground">
            7. Security
          </h2>
          <p>
            All public traffic to Typr is encrypted via HTTPS/TLS. Our MongoDB
            database and ML inference server run strictly on isolated internal
            Docker networks with no public internet exposure. Personal Apps
            Script bearer tokens are stored in Clerk private metadata and
            verified via SHA-256 hashing and constant-time comparison. No system
            is 100% immune to risk; please keep your personal{" "}
            <code className="font-mono text-xs">Code.gs</code> token private and
            rotate it in onboarding if you believe it was exposed.
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="text-lg font-semibold tracking-tight text-foreground">
            8. Your Privacy Rights
          </h2>
          <p>
            Depending on your jurisdiction — including British Columbia&apos;s{" "}
            <em>Personal Information Protection Act</em> (PIPA), Canada&apos;s{" "}
            <em>PIPEDA</em>, the EU/UK GDPR, and the California CCPA/CPRA — you
            may have the right to access, correct, export, or delete personal
            information we hold about you, or withdraw consent to processing.
            To exercise any of these rights, email{" "}
            <a
              href="mailto:lz@kjt.lol"
              className="text-primary underline-offset-4 hover:underline"
            >
              lz@kjt.lol
            </a>
            .
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="text-lg font-semibold tracking-tight text-foreground">
            9. Children&apos;s Privacy
          </h2>
          <p>
            Typr is not directed to children under 13 years of age (or the
            applicable minimum age of digital consent in your jurisdiction), and
            we do not knowingly collect personal information from children. If
            you believe a child has provided personal data, email{" "}
            <a
              href="mailto:lz@kjt.lol"
              className="text-primary underline-offset-4 hover:underline"
            >
              lz@kjt.lol
            </a>{" "}
            and we will promptly delete it.
          </p>
        </section>

        <section className="space-y-3">
          <h2 className="text-lg font-semibold tracking-tight text-foreground">
            10. Changes &amp; Contact
          </h2>
          <p>
            We may update this Privacy Policy from time to time. Material
            changes will be reflected by updating the Effective Date at the top
            of this page. Questions, privacy requests, or deletion requests can
            be sent to{" "}
            <a
              href="mailto:lz@kjt.lol"
              className="text-primary underline-offset-4 hover:underline"
            >
              lz@kjt.lol
            </a>
            . Also review our{" "}
            <Link
              href="/tos"
              className="text-primary underline-offset-4 hover:underline"
            >
              Terms of Service
            </Link>
            .
          </p>
        </section>
      </div>
    </article>
  );
}
