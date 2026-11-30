import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import {
  ClerkProvider,
  Show,
  SignInButton,
  SignUpButton,
  UserButton,
} from "@clerk/nextjs";
import { shadcn } from "@clerk/ui/themes";
import { Geist, Geist_Mono } from "next/font/google";
import { Button } from "@/components/ui/button";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Typr — Human Writing Process Studio",
  description:
    "Generate authentic human typing histories and stream them naturally into Google Docs.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full`}
    >
      <body className="min-h-full flex flex-col">
        <ClerkProvider appearance={{ theme: shadcn }}>
          <header className="sticky top-0 z-30 border-b border-border/80 bg-card/85 backdrop-blur-md">
            <div className="mx-auto flex h-14 max-w-5xl items-center justify-between px-4 sm:px-6">
              <div className="flex items-center gap-6">
                <Link
                  href="/"
                  className="flex items-center gap-2 text-[15px] font-semibold tracking-tight text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring rounded-md"
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src="/logo.svg"
                    alt=""
                    aria-hidden="true"
                    width={26}
                    height={26}
                    className="size-[26px] shrink-0"
                  />
                  <span>Typr</span>
                </Link>
                <Suspense>
                  <Show when="signed-in">
                    <nav
                      aria-label="Primary"
                      className="flex items-center gap-1"
                    >
                      <Link
                        href="/dashboard"
                        className="rounded-md px-2.5 py-1.5 text-sm font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                      >
                        Studio
                      </Link>
                      <Link
                        href="/onboarding"
                        className="rounded-md px-2.5 py-1.5 text-sm font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                      >
                        Apps Script Setup
                      </Link>
                    </nav>
                  </Show>
                </Suspense>
              </div>

              <div className="flex items-center gap-2.5">
                <Suspense>
                  <Show when="signed-out">
                    <SignInButton mode="modal">
                      <Button variant="ghost" size="sm">
                        Sign In
                      </Button>
                    </SignInButton>
                    <SignUpButton mode="modal">
                      <Button size="sm">Get Started</Button>
                    </SignUpButton>
                  </Show>
                  <Show when="signed-in">
                    <UserButton />
                  </Show>
                </Suspense>
              </div>
            </div>
          </header>

          <main className="flex-1">{children}</main>

          <footer className="border-t border-border/70 bg-card/50">
            <div className="mx-auto flex max-w-5xl flex-col items-center justify-between gap-2 px-4 py-5 text-xs text-muted-foreground sm:flex-row sm:px-6">
              <p>© 2026 koboshchan · Typr</p>
              <nav aria-label="Legal" className="flex items-center gap-4">
                <Link
                  href="/privacy"
                  className="transition-colors hover:text-foreground"
                >
                  Privacy Policy
                </Link>
                <Link
                  href="/tos"
                  className="transition-colors hover:text-foreground"
                >
                  Terms of Service
                </Link>
                <a
                  href="mailto:lz@kjt.lol"
                  className="transition-colors hover:text-foreground"
                >
                  lz@kjt.lol
                </a>
              </nav>
            </div>
          </footer>
        </ClerkProvider>
      </body>
    </html>
  );
}
