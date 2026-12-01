"""Falcon hybrid solver HTTP service."""

from __future__ import annotations

import concurrent.futures
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import __version__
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


class SolveRequest(BaseModel):
    instance: str = Field(default=DEMO_ID)
    devices: list[str] = Field(default_factory=lambda: ["cpu", "gpu", "qpu"])


@app.get("/health")
def health() -> dict[str, Any]:
    return {"service": "falcon-solver", "status": "ok", "version": __version__}


@app.get("/v1/problem")
def problem() -> dict[str, Any]:
    return {
        "id": DEMO_ID,
        "name": "Hybrid Max-Cut",
        "n": N,
        "edge_count": len(EDGES),
        "edges": [{"i": i, "j": j, "w": w} for i, j, w in EDGES],
        "objective": "Maximize weight of edges crossing a bipartition of vertices.",
        "ideal_solution": {
            "small_n": "Exact enumeration / DP",
            "medium_n": "Goemans-Williamson SDP (~0.878 approx)",
            "quantum": "QAOA / quantum annealing heuristics",
        },
        "falcon_approach": {
            "cpu": "Exact brute-force + greedy baseline (ground truth)",
            "gpu": "OpenCL batch cut scoring on AMD Radeon + local search",
            "qpu": "QAOA p=2 via Qiskit Aer quantum circuit lane",
        },
    }


@app.post("/v1/solve")
def solve(req: SolveRequest) -> dict[str, Any]:
    if req.instance != DEMO_ID:
        return {"error": f"Unknown instance {req.instance}", "supported": [DEMO_ID]}

    runners = {
        "cpu": solve_cpu,
        "gpu": solve_gpu,
        "qpu": solve_qpu,
    }
    selected = [d for d in req.devices if d in runners]
    results: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(runners[d]): d for d in selected}
        for fut in concurrent.futures.as_completed(futs):
            device = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                results.append(
                    {
                        "device": device,
                        "error": str(exc),
                        "cut_value": None,
                        "elapsed_ms": None,
                    }
                )

    scored = [r for r in results if r.get("cut_value") is not None]
    winner = max(scored, key=lambda r: float(r["cut_value"])) if scored else None

    return {
        "instance": DEMO_ID,
        "n": N,
        "results": sorted(results, key=lambda r: r.get("device", "")),
        "winner": {
            "device": winner["device"],
            "cut_value": winner["cut_value"],
            "bitstring": winner.get("bitstring"),
            "partition": winner.get("partition"),
            "backend": winner.get("backend"),
        }
        if winner
        else None,
    }
