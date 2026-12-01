# Sample problem: Hybrid Max-Cut

## What is the problem?

Given an undirected weighted graph \(G=(V,E,w)\), partition the vertices into two sets \(S\) and \(V\setminus S\) to **maximize** the total weight of edges that cross the cut:

\[
\mathrm{cut}(S)=\sum_{\{i,j\}\in E,\ i\in S,\ j\notin S} w_{ij}
\]

Max-Cut is **NP-hard**. It shows up in clustering, circuit layout, spin-glass models, and portfolio-style binary optimization.

**Our demo instance:** a fixed 10-vertex weighted graph (`falcon-demo-v1`) so results are reproducible across CPU, GPU, and QPU lanes.

## Ideal solution

| Regime | Method | Guarantee |
|--------|--------|-----------|
| Tiny (\(n \le 20\)) | Exact enumeration / DP | Optimal |
| Medium | Goemans–Williamson SDP + random hyperplane | \(\approx 0.878\) approx ratio |
| Larger / structured | Heuristics, classical annealing, **QAOA** | Heuristic / quantum-inspired |

Ideal pipeline: **exact when feasible**, else **best-of** classical approx + quantum variational search, with a single scored winner.

## How Falcon solves it

Falcon runs **three device lanes in parallel**, then selects the best cut:

1. **CPU** — exact brute-force over \(2^{n-1}\) assignments (fix one bit) + a fast greedy baseline. Establishes ground truth for the demo graph.
2. **GPU** — OpenCL on the local AMD Radeon 780M: evaluates large batches of random/local-search bitstrings in parallel against the adjacency matrix.
3. **QPU** — QAOA (\(p=2\)) Max-Cut Ising encoding via Qiskit Aer (quantum circuit lane). Swap-in a real QPU backend later via env without changing the API.

The control plane (`apps/api`) orchestrates; the solver worker (`apps/solver`) owns device code; the thin client (`apps/web`) shows per-device scores, timings, and the winning partition.
