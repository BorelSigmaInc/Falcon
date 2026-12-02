import { NextResponse } from "next/server";

const API = process.env.API_PUBLIC_URL ?? "http://127.0.0.1:4000";

export async function POST(req: Request) {
  try {
    const payload = await req.json().catch(() => ({}));
    const r = await fetch(`${API}/api/v1/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await r.json();
    return NextResponse.json(body, { status: r.status });
  } catch (err) {
    return NextResponse.json(
      { error: "api_unreachable", detail: String(err) },
      { status: 502 },
    );
  }
}
