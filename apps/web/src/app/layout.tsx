import type { Metadata, Viewport } from "next";
import { Inter_Tight } from "next/font/google";
import { SiteHeader } from "@/components/SiteHeader";
import "./globals.css";

const interTight = Inter_Tight({
  subsets: ["latin"],
  weight: ["300", "400", "500", "600", "700"],
  variable: "--font-inter-tight",
  display: "swap",
});

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#ffffff",
};

export const metadata: Metadata = {
  title: "Falcon | Backett Howe",
  description:
    "Hybrid programming studio: classical, parallel, and quantum methods — Backett Howe portfolio",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en-GB" className={interTight.variable}>
      <body
        className={interTight.className}
        style={{ backgroundColor: "#F2F2F2", fontFamily: "var(--font-inter-tight), sans-serif" }}
      >
        <SiteHeader />
        {children}
      </body>
    </html>
  );
}
