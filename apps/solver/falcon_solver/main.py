"""Falcon hybrid solver HTTP service."""

from __future__ import annotations

import concurrent.futures
import re
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import __version__
from . import bv
from . import custom
from . import llm
from .cpu_solver import solve_cpu
from .gpu_solver import solve_gpu
from .graph import DEMO_ID, EDGES, N
from .qpu_solver import solve_qpu

app = FastAPI(title="Falcon Solver", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def maxcut_meta() -> dict[str, Any]:
    return {
        "id": DEMO_ID,
        "name": "Hybrid Max-Cut",
        "n": N,
        "edge_count": len(EDGES),
        "edges": [{"i": i, "j": j, "w": w} for i, j, w in EDGES],
        "score_metric": "cut weight (higher is better)",
        "layman": (
            "Weighted Max-Cut on a fixed 10-vertex instance. Partition vertices to "
            "maximise crossing edge weight. Classical enumeration finds the optimum; "
            "parallel search scores candidate cuts in batch; the quantum method runs QAOA."
        ),
        "objective": "Maximize weight of edges crossing a bipartition of vertices.",
        "ideal_solution": {
            "small_n": "Exact enumeration / DP",
            "medium_n": "Goemans–Williamson SDP (~0.878 approx)",
            "quantum": "QAOA / quantum annealing heuristics",
        },
        "falcon_approach": {
            "cpu": "Classical: exhaustive search over 2^(n−1) assignments, with a greedy baseline",
            "gpu": "Parallel: batch evaluation of cut masks, then local search",
            "qpu": "Quantum: QAOA (p=2) on an Ising Max-Cut encoding",
        },
    }


PROBLEMS: dict[str, dict[str, Any]] = {
    DEMO_ID: maxcut_meta(),
    bv.BV_ID: bv.problem_meta(),
}

MAXCUT_RUNNERS: dict[str, Callable[[], dict[str, Any]]] = {
    "cpu": solve_cpu,
    "gpu": solve_gpu,
    "qpu": solve_qpu,
}

BV_RUNNERS: dict[str, Callable[[], dict[str, Any]]] = {
    "cpu": bv.solve_cpu,
    "gpu": bv.solve_gpu,
    "qpu": bv.solve_qpu,
}

RUNNERS: dict[str, dict[str, Callable[[], dict[str, Any]]]] = {
    DEMO_ID: MAXCUT_RUNNERS,
    bv.BV_ID: BV_RUNNERS,
}


class SolveRequest(BaseModel):
    instance: str = Field(default=DEMO_ID)
    devices: list[str] = Field(default_factory=lambda: ["cpu", "gpu", "qpu"])
    prompt: str | None = None


class AnalyzeRequest(BaseModel):
    prompt: str = Field(min_length=1)


def _scrub_public_text(text: str, *, device: str | None = None) -> str:
    """Keep API copy textbook-level; hide vendors and hardware brands."""
    raw = text
    if re.search(
        r"(?i)radeon|geforce|rusticl|opencl|nvidia|cuda|rocm|llvm|drm|graphics|platform",
        raw,
    ):
        if (device or "").lower() == "gpu":
            return "parallel · batch evaluation"
        if (device or "").lower() == "qpu":
            return "quantum · circuit method"
        return "classical · exact / sequential method"

    cleaned = raw
    replacements = [
        (r"(?i)qiskit[- ]?aer", "circuit method"),
        (r"(?i)\bopencl\b", "batch"),
        (r"(?i)\brusticl\b", "batch"),
        (r"(?i)\b(AMD|NVIDIA|Intel|Apple|CUDA|ROCm)\b[^·,)]*", ""),
        (r"(?i)Radeon[^)·,]*", ""),
        (r"(?i)GeForce[^)·,]*", ""),
        (r"(?i)\bGPU\b", "parallel"),
        (r"(?i)\bCPU\b", "classical"),
        (r"(?i)\bQPU\b", "quantum"),
        (r"(?i)\bAer\b", "circuit simulator"),
        (r"(?i)Bedrock|Anthropic", "language model"),
        (r"(?i)host\s*·\s*", "classical · "),
        (r"(?i)accelerator", "parallel method"),
        (r"\([^)]*DRM[^)]*\)", ""),
        (r"\([^)]*LLVM[^)]*\)", ""),
        (r"\s{2,}", " "),
        (r"[·|]{2,}", " · "),
    ]
    for pattern, repl in replacements:
        cleaned = re.sub(pattern, repl, cleaned)
    cleaned = cleaned.strip(" ·|/,")
    if not cleaned or re.search(r"(?i)\b(phoenix|oem|drm|llvm)\b", cleaned):
        if (device or "").lower() == "gpu":
            return "parallel · batch evaluation"
        if (device or "").lower() == "qpu":
            return "quantum · circuit method"
        return "classical · exact / sequential method"
    return cleaned


def _looks_vendorish(text: str) -> bool:
    return bool(re.search(r"(?i)bedrock|anthropic|opencl|qiskit|cuda|radeon|geforce", text))


def _normalize_lane(lane: dict[str, Any]) -> dict[str, Any]:
    out = dict(lane)
    if out.get("score") is None and out.get("cut_value") is not None:
        out["score"] = out["cut_value"]
    if out.get("cut_value") is None and out.get("score") is not None:
        out["cut_value"] = out["score"]
    device = str(out.get("device") or "")
    if isinstance(out.get("backend"), str):
        out["backend"] = _scrub_public_text(out["backend"], device=device)
    if isinstance(out.get("notes"), str):
        out["notes"] = _scrub_public_text(out["notes"], device=device)
    return out


def _publicize_meta(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    if out.get("llm_provider"):
        out["llm_provider"] = "language-model"
    if isinstance(out.get("llm_rationale"), str) and _looks_vendorish(out["llm_rationale"]):
        out["llm_rationale"] = None
    req = out.get("requirements")
    if isinstance(req, dict):
        req = dict(req)
        if req.get("llm_provider"):
            req["llm_provider"] = "language-model"
        if isinstance(req.get("llm_rationale"), str) and _looks_vendorish(req["llm_rationale"]):
            req["llm_rationale"] = None
        out["requirements"] = req
    return out


def _publicize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    out = _publicize_meta(payload)
    out["results"] = [_normalize_lane(r) for r in out.get("results", [])]
    if isinstance(out.get("winner"), dict):
        winner = dict(out["winner"])
        device = str(winner.get("device") or "")
        if isinstance(winner.get("backend"), str):
            winner["backend"] = _scrub_public_text(winner["backend"], device=device)
        if isinstance(winner.get("notes"), str):
            winner["notes"] = _scrub_public_text(winner["notes"], device=device)
        out["winner"] = winner
    return out


def _pick_winner(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    scored = [r for r in results if r.get("score") is not None]
    if not scored:
        return None
    winner = max(scored, key=lambda r: float(r["score"]))
    return {
        "device": winner["device"],
        "score": winner["score"],
        "cut_value": winner.get("cut_value", winner["score"]),
        "bitstring": winner.get("bitstring"),
        "partition": winner.get("partition"),
        "backend": winner.get("backend"),
        "queries": winner.get("queries"),
        "secret_found": winner.get("secret_found"),
        "fit": winner.get("fit"),
        "quality": winner.get("quality"),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "service": "falcon-solver",
        "status": "ok",
        "version": __version__,
        "llm": llm.llm_status(),
    }


@app.get("/v1/problems")
def problems() -> dict[str, Any]:
    ordered = [
        PROBLEMS[DEMO_ID],
        PROBLEMS[bv.BV_ID],
        {
            "id": custom.CUSTOM_ID,
            "name": "Custom brief",
            "layman": (
                "Chat a brief — route optimisation is the default sample. Falcon compiles "
                "requirements into a concrete instance, then scores classical, parallel, "
                "and quantum methods on a real solution."
            ),
            "score_metric": "lane score = 1000 × fit × quality / (1 + seconds)",
            "n": None,
        },
    ]
    return {
        "problems": [
            {
                "id": p["id"],
                "name": p["name"],
                "layman": p.get("layman"),
                "score_metric": p.get("score_metric"),
                "n": p.get("n"),
            }
            for p in ordered
        ]
    }


@app.get("/v1/problem")
def problem(id: str = Query(default=DEMO_ID), prompt: str | None = None) -> dict[str, Any]:
    if id == custom.CUSTOM_ID:
        if not prompt or not prompt.strip():
            return {
                "id": custom.CUSTOM_ID,
                "name": "Custom brief",
                "n": None,
                "edge_count": 0,
                "score_metric": "lane score = 1000 × fit × quality / (1 + seconds)",
                "layman": (
                    "Describe the problem in plain language. Include size hints when useful "
                    "(n=8, 10 vertices, matrix, oracle, Max-Cut, etc.)."
                ),
                "objective": "Compile a free-text brief into classical, parallel, and quantum methods.",
                "ideal_solution": {
                    "classical": "Prefer when exact enumeration or sequential logic dominates",
                    "parallel": "Prefer when the brief is data-parallel / batchable",
                    "quantum": "Prefer when oracle or variational circuit structure is present",
                },
                "falcon_approach": {
                    "cpu": "Requirement fit × measured classical probe",
                    "gpu": "Requirement fit × measured parallel / batch probe",
                    "qpu": "Requirement fit × measured circuit probe",
                },
                "prompt": "",
                "requirements": None,
            }
        try:
            return _publicize_meta(custom.problem_meta_from_prompt(prompt))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc)}) from exc
    if id not in PROBLEMS:
        raise HTTPException(status_code=404, detail={"error": "unknown_problem", "supported": list(PROBLEMS)})
    return PROBLEMS[id]


@app.post("/v1/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    try:
        return _publicize_meta(custom.problem_meta_from_prompt(req.prompt))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"error": str(exc)}) from exc


@app.post("/v1/solve")
def solve(req: SolveRequest) -> dict[str, Any]:
    if req.instance == custom.CUSTOM_ID or (req.prompt and req.prompt.strip()):
        prompt = (req.prompt or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail={"error": "prompt_required"})
        try:
            payload = custom.solve_custom(prompt, req.devices)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail={"error": "custom_solve_failed", "detail": str(exc)}) from exc
        return _publicize_payload(payload)

    if req.instance not in RUNNERS:
        return {"error": f"Unknown instance {req.instance}", "supported": [*RUNNERS, custom.CUSTOM_ID]}

    runners = RUNNERS[req.instance]
    selected = [d for d in req.devices if d in runners]
    results: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(runners[d]): d for d in selected}
        for fut in concurrent.futures.as_completed(futs):
            device = futs[fut]
            try:
                results.append(_normalize_lane(fut.result()))
            except Exception as exc:  # noqa: BLE001
                results.append(
                    {
                        "device": device,
                        "error": str(exc),
                        "score": None,
                        "cut_value": None,
                        "elapsed_ms": None,
                    }
                )

    meta = PROBLEMS[req.instance]
    winner = _pick_winner(results)
    if isinstance(winner, dict) and isinstance(winner.get("backend"), str):
        winner["backend"] = _scrub_public_text(
            winner["backend"], device=str(winner.get("device") or "")
        )
    return {
        "instance": req.instance,
        "name": meta["name"],
        "score_metric": meta.get("score_metric"),
        "n": meta.get("n"),
        "results": sorted(results, key=lambda r: r.get("device", "")),
        "winner": winner,
    }
