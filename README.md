# Falcon

GitHub-native thin-client cloud programming environment.

Users sign in with **GitHub**, work from a basic laptop/browser, and run heavy workloads on **Hetzner**.

## Sample problem: Hybrid Max-Cut

See [`docs/PROBLEM.md`](docs/PROBLEM.md).

Falcon solves a 10-vertex weighted Max-Cut (`falcon-demo-v1`) with **three device lanes**:

| Lane | Method | Role |
|------|--------|------|
| **CPU** | Exact enumeration + greedy | Ground-truth optimum |
| **GPU** | OpenCL batch scoring (AMD Radeon) | Massively parallel heuristic search |
| **QPU** | QAOA p=2 (Qiskit Aer circuit lane) | Quantum variational heuristic |

Local demo result (reproducible): **winner CPU/GPU cut = 17.3** (exact); QAOA ≈ 15.6.

## Confirmed infrastructure

| Resource | Name / value |
|----------|----------------|
| GitHub repo (public) | https://github.com/BorelSigmaInc/Falcon |
| Vercel project | `borel-sigma/falcon` |
| Website repo | https://github.com/BorelSigmaInc/backetthowe |
| Portfolio (pending approval) | https://www.backetthowe.com/portfolio/falcon |
| Hetzner | `q-dit-main` · `46.224.200.113:4400` |

## Local run

```bash
# solver (CPU + GPU OpenCL + QPU/QAOA)
cd apps/solver && python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn falcon_solver.main:app --host 127.0.0.1 --port 4500

# api
pnpm install
SOLVER_URL=http://127.0.0.1:4500 pnpm --filter @falcon/api dev

# web (port 3100 if 3000 is taken)
API_PUBLIC_URL=http://127.0.0.1:4000 pnpm --filter @falcon/web exec next dev -p 3100
```

Open http://127.0.0.1:3100 and click **Solve with CPU + GPU + QPU**.

## Layout

```
apps/api      control plane (Express → solver)
apps/web      Next.js thin client
apps/solver   hybrid Max-Cut worker (CPU/GPU/QPU)
apps/agent    Go worker stub
packages/shared
infra/        OpenTofu stubs
deploy/compose
```
