import { NextResponse } from "next/server";

const API = process.env.API_PUBLIC_URL ?? "http://127.0.0.1:4000";

export async function GET() {
  try {
    const r = await fetch(`${API}/api/v1/problems`, { cache: "no-store" });
    const body = await r.json();
    return NextResponse.json(body, { status: r.status });
  } catch (err) {
    return NextResponse.json(
      { error: "api_unreachable", detail: String(err) },
      { status: 502 },
    );
  }
}
