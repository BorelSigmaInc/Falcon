import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Falcon — Hybrid Max-Cut",
  description: "CPU + GPU + QPU cloud programming demo",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
