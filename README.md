# Falcon

GitHub-native thin-client cloud programming environment.

Users sign in with **GitHub**, work from a basic laptop/browser, and run heavy workloads on **Hetzner**.

## Related projects

| Role | Name | URL |
|------|------|-----|
| This repo (public) | `BorelSigmaInc/Falcon` | https://github.com/BorelSigmaInc/Falcon |
| Website (main) | `BorelSigmaInc/backetthowe` | https://github.com/BorelSigmaInc/backetthowe |
| Portfolio page (after approval) | Backett Howe | https://www.backetthowe.com/portfolio/falcon |
| Vercel project | `falcon` (Borel Sigma) | _(linked after first deploy)_ |
| Backend host | Hetzner `q-dit-main` | `46.224.200.113` — dedicated Falcon API port **4400** |

## Status

Infrastructure bootstrap in progress. Application stack lands next (local test → approve → deploy).

## Stack (planned)

- `apps/web` — Next.js thin client (Vercel)
- `apps/api` — NestJS control plane (Hetzner :4400)
- `apps/agent` — Go worker agent (Hetzner, microVM/Docker sandboxes)
- GitHub App auth only — no passwords
