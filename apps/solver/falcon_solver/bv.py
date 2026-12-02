"""Bernstein–Vazirani: find secret bitstring with fewest oracle queries.

Classical needs n queries. Quantum finds it in 1 query → QPU wins on efficiency score.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

BV_ID = "falcon-bv-v1"
BV_N = 8
# Fixed secret for reproducible demos
SECRET = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.int8)


def oracle(x: np.ndarray) -> int:
    """Classical BV oracle: f(x) = s·x mod 2."""
    return int(np.dot(SECRET, x.astype(np.int8)) % 2)


def efficiency_score(queries: int, found: bool) -> float:
    if not found or queries <= 0:
        return 0.0
    return round(1000.0 / queries, 3)


def problem_meta() -> dict[str, Any]:
    return {
        "id": BV_ID,
        "name": "Bernstein–Vazirani",
        "n": BV_N,
        "edge_count": 0,
        "score_metric": "efficiency = 1000 / oracle_queries (higher is better)",
        "layman": (
            "Recover a fixed n-bit string from a phase oracle that returns the parity "
            "s·x. Classical basis queries need n oracle calls; the Bernstein–Vazirani "
            "circuit recovers s with one call. Score is 1000 / query count."
        ),
        "objective": (
            "Recover a hidden bitstring s using as few oracle queries as possible. "
            "Score = 1000 / queries when correct."
        ),
        "ideal_solution": {
            "classical": "Query standard basis vectors e_i — n oracle calls",
            "quantum": "Bernstein–Vazirani circuit — one oracle call recovers s",
        },
        "falcon_approach": {
            "cpu": "Classical: n oracle evaluations on the standard basis",
            "gpu": "Parallel: batch probe preparation; oracle cost remains n",
            "qpu": "Quantum: single Bernstein–Vazirani circuit (one query)",
        },
        "secret_length": BV_N,
    }


def solve_cpu() -> dict[str, Any]:
    t0 = time.perf_counter()
    recovered = np.zeros(BV_N, dtype=np.int8)
    queries = 0
    for i in range(BV_N):
        x = np.zeros(BV_N, dtype=np.int8)
        x[i] = 1
        recovered[i] = oracle(x)
        queries += 1
    found = bool(np.array_equal(recovered, SECRET))
    score = efficiency_score(queries, found)
    ms = (time.perf_counter() - t0) * 1000
    return {
        "device": "cpu",
        "backend": "classical-oracle-basis",
        "score": score,
        "cut_value": score,  # UI compatibility
        "queries": queries,
        "secret_found": found,
        "bitstring": recovered.tolist(),
        "true_secret": SECRET.tolist(),
        "elapsed_ms": round(ms, 3),
        "optimal": False,
        "notes": f"Standard-basis recovery: {queries} classical oracle evaluations.",
    }


def solve_gpu() -> dict[str, Any]:
    """Parallel method prepares basis probes; answers still come from n classical oracle calls."""
    t0 = time.perf_counter()
    used_gpu = False
    backend = "parallel probe prep + classical oracle"
    probes = np.eye(BV_N, dtype=np.int32)
    try:
        import pyopencl as cl

        platforms = cl.get_platforms()
        gpus = [d for p in platforms for d in p.get_devices(device_type=cl.device_type.GPU)]
        if not gpus:
            raise RuntimeError("no GPU")
        device = gpus[0]
        ctx = cl.Context([device])
        queue = cl.CommandQueue(ctx)
        mf = cl.mem_flags
        # Materialize identity probes on device (parallel prep), then query host oracle.
        kernel = """
        __kernel void basis_probes(__global int *out, const int n) {
            int i = get_global_id(0);
            if (i >= n) return;
            for (int j = 0; j < n; j++) {
                out[i * n + j] = (i == j) ? 1 : 0;
            }
        }
        """
        out = np.zeros((BV_N, BV_N), dtype=np.int32)
        o_buf = cl.Buffer(ctx, mf.WRITE_ONLY, out.nbytes)
        prg = cl.Program(ctx, kernel).build()
        prg.basis_probes(queue, (BV_N,), None, o_buf, np.int32(BV_N))
        cl.enqueue_copy(queue, out, o_buf)
        queue.finish()
        probes = out
        used_gpu = True
        backend = f"{device.platform.name} / {device.name}"
    except Exception as exc:  # noqa: BLE001
        backend = f"numpy-fallback ({exc})"

    recovered = np.zeros(BV_N, dtype=np.int8)
    queries = 0
    for i in range(BV_N):
        recovered[i] = oracle(probes[i].astype(np.int8))
        queries += 1

    found = bool(np.array_equal(recovered, SECRET))
    score = efficiency_score(queries, found)
    ms = (time.perf_counter() - t0) * 1000
    return {
        "device": "gpu",
        "backend": backend,
        "used_physical_gpu": used_gpu,
        "score": score,
        "cut_value": score,
        "queries": queries,
        "secret_found": found,
        "bitstring": recovered.tolist(),
        "true_secret": SECRET.tolist(),
        "elapsed_ms": round(ms, 3),
        "optimal": False,
        "notes": f"Parallel method prepared probe vectors; oracle complexity remains {queries}.",
    }


def solve_qpu() -> dict[str, Any]:
    t0 = time.perf_counter()
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator

    n = BV_N
    qc = QuantumCircuit(n + 1, n)
    qc.x(n)
    qc.h(range(n + 1))
    # Oracle for f(x)=s·x: CNOT from qubit i to ancilla when s_i=1
    for i, bit in enumerate(SECRET):
        if bit:
            qc.cx(i, n)
    qc.h(range(n))
    qc.measure(range(n), range(n))

    sim = AerSimulator(seed_simulator=7)
    tqc = transpile(qc, sim)
    counts = sim.run(tqc, shots=1).result().get_counts()
    bitstr = max(counts, key=counts.get)
    # Qiskit little-endian measure → reverse for qubit 0..n-1
    recovered = np.array([int(b) for b in bitstr[::-1]], dtype=np.int8)
    queries = 1
    found = bool(np.array_equal(recovered, SECRET))
    score = efficiency_score(queries, found)
    ms = (time.perf_counter() - t0) * 1000
    return {
        "device": "qpu",
        "backend": "circuit method · Bernstein–Vazirani (query complexity 1)",
        "score": score,
        "cut_value": score,
        "queries": queries,
        "secret_found": found,
        "bitstring": recovered.tolist(),
        "true_secret": SECRET.tolist(),
        "elapsed_ms": round(ms, 3),
        "optimal": True,
        "notes": "Circuit method recovers s with a single oracle evaluation.",
    }
