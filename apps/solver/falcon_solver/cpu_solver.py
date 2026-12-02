"""CPU lane: exact Max-Cut + greedy baseline."""

from __future__ import annotations

import time

import numpy as np

from .graph import N, adjacency, bits_from_mask, cut_value, partition_from_mask


def greedy_maxcut(w: np.ndarray, seed: int = 7) -> tuple[int, float]:
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=N, dtype=np.int8)
    improved = True
    while improved:
        improved = False
        order = rng.permutation(N)
        for i in order:
            bits[i] ^= 1
            new_val = cut_value(bits, w)
            bits[i] ^= 1
            old_val = cut_value(bits, w)
            if new_val > old_val:
                bits[i] ^= 1
                improved = True
    mask = int(sum(int(b) << i for i, b in enumerate(bits)))
    return mask, cut_value(mask, w)


def exact_maxcut(w: np.ndarray) -> tuple[int, float]:
    """Enumerate 2^(n-1) assignments (fix vertex 0 in set 0)."""
    best_mask = 0
    best_val = -1.0
    limit = 1 << (N - 1)
    for half in range(limit):
        mask = half << 1  # bit0 = 0
        val = cut_value(mask, w)
        if val > best_val:
            best_val = val
            best_mask = mask
    return best_mask, best_val


def solve_cpu() -> dict:
    w = adjacency()
    t0 = time.perf_counter()
    greedy_mask, greedy_val = greedy_maxcut(w)
    exact_mask, exact_val = exact_maxcut(w)
    ms = (time.perf_counter() - t0) * 1000
    return {
        "device": "cpu",
        "backend": "classical · exact enumeration + greedy baseline",
        "cut_value": exact_val,
        "bitstring": bits_from_mask(exact_mask),
        "partition": partition_from_mask(exact_mask),
        "greedy_cut_value": greedy_val,
        "greedy_bitstring": bits_from_mask(greedy_mask),
        "elapsed_ms": round(ms, 3),
        "optimal": True,
        "notes": "Exhaustive search over 2^(n−1) masks fixes the optimum for this instance.",
    }
