"""Demo Max-Cut instance: falcon-demo-v1 (n=10)."""

from __future__ import annotations

import numpy as np

DEMO_ID = "falcon-demo-v1"
N = 10

# Undirected weighted edges (i, j, w), 0-based vertices.
EDGES: list[tuple[int, int, float]] = [
    (0, 1, 1.0),
    (0, 2, 1.2),
    (0, 5, 0.8),
    (1, 2, 1.0),
    (1, 3, 1.5),
    (1, 6, 0.9),
    (2, 3, 1.1),
    (2, 4, 1.3),
    (3, 4, 1.0),
    (3, 7, 0.7),
    (4, 5, 1.4),
    (4, 8, 1.0),
    (5, 6, 1.2),
    (5, 9, 0.6),
    (6, 7, 1.0),
    (6, 8, 1.1),
    (7, 8, 1.3),
    (7, 9, 1.0),
    (8, 9, 1.5),
    (0, 9, 0.5),
]


def adjacency() -> np.ndarray:
    w = np.zeros((N, N), dtype=np.float64)
    for i, j, weight in EDGES:
        w[i, j] = weight
        w[j, i] = weight
    return w


def cut_value(bitstring: int | np.ndarray, w: np.ndarray | None = None) -> float:
    """bitstring: int bitmask or length-n array of 0/1."""
    mat = adjacency() if w is None else w
    if isinstance(bitstring, (int, np.integer)):
        bits = np.array([(int(bitstring) >> i) & 1 for i in range(N)], dtype=np.int8)
    else:
        bits = np.asarray(bitstring, dtype=np.int8).reshape(N)
    total = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            if bits[i] != bits[j]:
                total += float(mat[i, j])
    return total


def bits_from_mask(mask: int) -> list[int]:
    return [(mask >> i) & 1 for i in range(N)]


def partition_from_mask(mask: int) -> dict[str, list[int]]:
    bits = bits_from_mask(mask)
    left = [i for i, b in enumerate(bits) if b == 0]
    right = [i for i, b in enumerate(bits) if b == 1]
    return {"S": left, "V_minus_S": right}
