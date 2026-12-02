import { NextRequest, NextResponse } from "next/server";

const API = process.env.API_PUBLIC_URL ?? "http://127.0.0.1:4000";

export async function GET(req: NextRequest) {
  try {
    const id = req.nextUrl.searchParams.get("id") ?? "falcon-demo-v1";
    const prompt = req.nextUrl.searchParams.get("prompt");
    const qs = new URLSearchParams({ id });
    if (prompt) qs.set("prompt", prompt);
    const r = await fetch(`${API}/api/v1/problem?${qs.toString()}`, {
      cache: "no-store",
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
