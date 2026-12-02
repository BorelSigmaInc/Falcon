"""Bedrock-first Claude client with Anthropic API fallback for Falcon briefs."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BEDROCK_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_REGION = "us-east-1"
ANTHROPIC_MODEL_CANDIDATES = [
    "claude-haiku-4-5-20251001",
    "claude-sonnet-4-20250514",
    "claude-3-5-haiku-20241022",
]

BH_ROOT = Path("/home/rrmr/Desktop/RRMR/BProjects/BorelSIgmaInc/Mainweb/BH")
BH_BEDROCK_CSV = BH_ROOT / "keys" / "bedrock-long-term-api-key.csv"
BH_ENV_LOCAL = BH_ROOT / ".env.local"


def _read_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            out[key.strip()] = val.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def _token_from_csv(path: Path) -> str | None:
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) < 2:
            return None
        header = [h.strip().strip('"') for h in lines[0].split(",")]
        key_idx = next((i for i, h in enumerate(header) if h.lower() in {"api key", "api_key"}), -1)
        if key_idx < 0:
            return None
        cols = lines[1].split(",")
        token = cols[key_idx].strip().strip('"')
        return token or None
    except OSError:
        return None


def bedrock_token() -> str | None:
    from_env = (os.environ.get("AWS_BEARER_TOKEN_BEDROCK") or "").strip()
    if from_env:
        return from_env
    csv = Path(os.environ.get("BEDROCK_KEY_CSV") or BH_BEDROCK_CSV)
    return _token_from_csv(csv)


def anthropic_key() -> str | None:
    from_env = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    if from_env:
        return from_env
    local = _read_env_file(BH_ENV_LOCAL)
    key = (local.get("ANTHROPIC_API_KEY") or "").strip()
    return key or None


def llm_ready() -> bool:
    return bool(bedrock_token() or anthropic_key())


def llm_status() -> dict[str, Any]:
    return {
        "bedrock": bool(bedrock_token()),
        "anthropic": bool(anthropic_key()),
        "ready": llm_ready(),
        "bedrock_model": (os.environ.get("BEDROCK_MODEL_ID") or DEFAULT_BEDROCK_MODEL).strip(),
        "anthropic_model": (os.environ.get("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL).strip(),
        "region": (os.environ.get("AWS_REGION") or DEFAULT_REGION).strip(),
    }


def _http_json(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float = 90.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"http_{exc.code}:{err[:280]}") from exc


def ask_bedrock(prompt: str, system: str, max_tokens: int = 1200) -> str:
    token = bedrock_token()
    if not token:
        raise RuntimeError("bedrock_off")
    model = (os.environ.get("BEDROCK_MODEL_ID") or DEFAULT_BEDROCK_MODEL).strip()
    region = (os.environ.get("AWS_REGION") or DEFAULT_REGION).strip()
    enc_model = urllib.request.quote(model, safe=":")
    url = f"https://bedrock-runtime.{region}.amazonaws.com/model/{enc_model}/converse"
    body = {
        "messages": [{"role": "user", "content": [{"text": prompt}]}],
        "system": [{"text": system}],
        "inferenceConfig": {"maxTokens": max_tokens},
    }
    payload = _http_json(
        url,
        {
            "authorization": f"Bearer {token}",
            "content-type": "application/json",
            "accept": "application/json",
        },
        body,
    )
    parts = (((payload.get("output") or {}).get("message") or {}).get("content")) or []
    return "".join((p.get("text") or "") for p in parts).strip()


def ask_anthropic(prompt: str, system: str, max_tokens: int = 1200, model: str | None = None) -> str:
    key = anthropic_key()
    if not key:
        raise RuntimeError("anthropic_off")
    model_id = (model or os.environ.get("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL).strip()
    payload = _http_json(
        "https://api.anthropic.com/v1/messages",
        {
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
        {
            "model": model_id,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    return "".join(
        (block.get("text") or "") for block in (payload.get("content") or []) if block.get("type") == "text"
    ).strip()


def ask_claude(prompt: str, system: str, max_tokens: int = 1200) -> tuple[str, str]:
    """Return (text, provider). Prefer Bedrock, fall back to Anthropic model candidates."""
    bedrock_err: Exception | None = None
    if bedrock_token():
        try:
            return ask_bedrock(prompt, system, max_tokens=max_tokens), "bedrock"
        except Exception as exc:  # noqa: BLE001
            bedrock_err = exc
            if not anthropic_key():
                raise

    if not anthropic_key():
        raise bedrock_err or RuntimeError("anthropic_off")

    preferred = (os.environ.get("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL).strip()
    tried: set[str] = set()
    queue = [preferred, *ANTHROPIC_MODEL_CANDIDATES]
    last_err: Exception | None = bedrock_err
    for model_id in queue:
        if model_id in tried:
            continue
        tried.add(model_id)
        try:
            return ask_anthropic(prompt, system, max_tokens=max_tokens, model=model_id), "anthropic"
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue
    raise last_err or RuntimeError("anthropic_failed")


COMPILE_SYSTEM = """You are Falcon's problem compiler for a hybrid classical / parallel / quantum studio.
Convert the user's chat brief into ONE concrete solvable instance Falcon can execute.

Return ONLY compact JSON with these keys:
{
  "formulation": "route|maxcut|bv|schedule|knapsack|linear|search",
  "size_n": integer 2-16,
  "machines": integer 2-8 (schedule only, else 1),
  "capacity": integer (knapsack only, else 0),
  "summary": "one sentence of what will be solved",
  "objective": "one sentence objective",
  "rationale": "why this formulation fits the brief",
  "assistant_reply": "short chat reply to the user confirming what Falcon will solve"
}

Rules:
- Prefer route for delivery / TSP / visiting stops / courier / logistics briefs.
- Prefer the closest executable formulation; do not invent unsupported types.
- If the brief is vague, prefer route with 8 stops or schedule with a clear size.
- size_n must fit Falcon demo limits (2..16). For route, size_n is number of stops/cities.
- In assistant_reply and rationale, use textbook language only: classical, parallel, quantum,
  formulation names, algorithms. Never mention vendors, clouds, or hardware brands
  (no CPU, GPU, QPU, Bedrock, Anthropic, OpenCL, Aer, Qiskit, CUDA, etc.).
- No markdown, no commentary, JSON only.
"""


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError("llm_json_missing")
    return json.loads(m.group(0))


def compile_brief_with_llm(prompt: str) -> dict[str, Any]:
    raw, provider = ask_claude(
        prompt=f"User brief:\n{prompt.strip()}",
        system=COMPILE_SYSTEM,
        max_tokens=700,
    )
    data = _extract_json(raw)
    formulation = str(data.get("formulation") or "route").strip().lower()
    if formulation not in {"route", "maxcut", "bv", "schedule", "knapsack", "linear", "search"}:
        formulation = "route"
    size_n = int(data.get("size_n") or 8)
    size_n = max(2, min(16, size_n))
    machines = int(data.get("machines") or 3)
    machines = max(2, min(8, machines))
    capacity = int(data.get("capacity") or max(12, size_n * 4))
    capacity = max(5, min(200, capacity))
    assistant_reply = str(data.get("assistant_reply") or "").strip()
    if not assistant_reply:
        assistant_reply = (
            f"Compiling your brief as {formulation} with n={size_n}, then comparing "
            "classical, parallel, and quantum methods."
        )
    return {
        "formulation": formulation,
        "size_n": size_n,
        "machines": machines,
        "capacity": capacity,
        "summary": str(data.get("summary") or "").strip()
        or f"Compiled as {formulation} (n={size_n}).",
        "objective": str(data.get("objective") or "").strip()
        or f"Solve the compiled {formulation} instance.",
        "rationale": str(data.get("rationale") or "").strip(),
        "assistant_reply": assistant_reply,
        "provider": provider,
        "raw": raw[:1200],
    }
