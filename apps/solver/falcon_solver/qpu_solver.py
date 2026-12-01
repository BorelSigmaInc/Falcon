"""QPU lane: QAOA Max-Cut (Qiskit Aer quantum circuit backend)."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from .graph import EDGES, N, adjacency, bits_from_mask, cut_value, partition_from_mask


def _maxcut_qaoa(p: int = 2, shots: int = 2048, seed: int = 11) -> tuple[int, float, str]:
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit import Parameter
    from qiskit_aer import AerSimulator
    from qiskit.quantum_info import SparsePauliOp
    from scipy.optimize import minimize

    # Cost Hamiltonian: sum w_ij/2 * (1 - Z_i Z_j)  →  maximize cut ≡ minimize -cut
    # Use Ising form with ZZ terms for edges.
    pauli_list: list[tuple[str, float]] = []
    for i, j, weight in EDGES:
        z = ["I"] * N
        z[i] = "Z"
        z[j] = "Z"
        # Qiskit Pauli string is little-endian (rightmost = qubit 0)
        label = "".join(reversed(z))
        pauli_list.append((label, float(weight) / 2.0))
    cost_op = SparsePauliOp.from_list(pauli_list)

    betas = [Parameter(f"b{k}") for k in range(p)]
    gammas = [Parameter(f"g{k}") for k in range(p)]
    qc = QuantumCircuit(N)
    qc.h(range(N))
    for layer in range(p):
        for i, j, weight in EDGES:
            qc.rzz(2 * gammas[layer] * weight, i, j)
        for q in range(N):
            qc.rx(2 * betas[layer], q)
    qc.measure_all()

    sim = AerSimulator(method="automatic", seed_simulator=seed)

    def energy(theta: np.ndarray) -> float:
        bind = {betas[k]: float(theta[k]) for k in range(p)}
        bind.update({gammas[k]: float(theta[p + k]) for k in range(p)})
        bound = qc.assign_parameters(bind)
        tqc = transpile(bound, sim)
        result = sim.run(tqc, shots=shots).result()
        counts = result.get_counts()
        # Expectation of cut (maximize) → return negative for minimizer
        exp = 0.0
        total = sum(counts.values())
        for bitstr, c in counts.items():
            # Qiskit bitstrings are little-endian relative to qubit index
            mask = int(bitstr[::-1], 2)
            exp += cut_value(mask) * (c / total)
        return -exp

    x0 = np.array([0.7] * p + [0.9] * p, dtype=np.float64)
    opt = minimize(energy, x0, method="COBYLA", options={"maxiter": 40})

    bind = {betas[k]: float(opt.x[k]) for k in range(p)}
    bind.update({gammas[k]: float(opt.x[p + k]) for k in range(p)})
    bound = qc.assign_parameters(bind)
    tqc = transpile(bound, sim)
    counts = sim.run(tqc, shots=shots).result().get_counts()
    # Pick most probable bitstring (and score true cut)
    best_bitstr, _ = Counter(counts).most_common(1)[0]
    mask = int(best_bitstr[::-1], 2)
    # Also scan top-k by count for best true cut
    best_val = -1.0
    best_mask = mask
    for bitstr, _c in Counter(counts).most_common(32):
        m = int(bitstr[::-1], 2)
        v = cut_value(m)
        if v > best_val:
            best_val = v
            best_mask = m

    backend = "qiskit-aer (QPU lane / quantum circuit simulator)"
    return best_mask, best_val, backend


def solve_qpu() -> dict:
    t0 = time.perf_counter()
    # Touch adjacency to keep graph path consistent
    _ = adjacency()
    mask, val, backend = _maxcut_qaoa()
    ms = (time.perf_counter() - t0) * 1000
    return {
        "device": "qpu",
        "backend": backend,
        "cut_value": val,
        "bitstring": bits_from_mask(mask),
        "partition": partition_from_mask(mask),
        "elapsed_ms": round(ms, 3),
        "optimal": False,
        "notes": "QAOA p=2 Max-Cut Ising; Aer simulates the QPU circuit path.",
    }
