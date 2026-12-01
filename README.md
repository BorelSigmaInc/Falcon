# Falcon

GitHub-native thin-client cloud programming environment.

Users sign in with **GitHub**, work from a basic laptop/browser, and run heavy workloads on **Hetzner**.

## Confirmed infrastructure (bootstrap)

| Resource | Name / value |
|----------|----------------|
| GitHub repo (public, dedicated) | https://github.com/BorelSigmaInc/Falcon |
| GitHub SSH | `git@github.com:BorelSigmaInc/Falcon.git` |
| Vercel team | `borel-sigma` (Borel Sigma) |
| Vercel project | `falcon` — id `prj_uSfdismxXVsPsld4FVRZ1sOgUd2T` |
| Vercel ↔ GitHub | Connected to `BorelSigmaInc/Falcon` |
| Website GitHub (main) | https://github.com/BorelSigmaInc/backetthowe |
| Website Vercel | `backetthowe` — https://www.backetthowe.uk / https://www.backetthowe.com |
| Portfolio page (pending your approval) | https://www.backetthowe.com/portfolio/falcon |
| Hetzner server | `q-dit-main` (CPX62, 32 GB) — `46.224.200.113` |
| Falcon API port | **4400** (ufw open, bootstrap health live) |
| Backend health | http://46.224.200.113:4400/ |
| Server path | `/opt/falcon` |

## Separation

Falcon is an **independent public repo** and **independent Vercel project**, separate from `BorelSigmaInc/backetthowe`. The website will link to Falcon at `/portfolio/falcon` after you approve deployment.

## Next

Build + local-test the full stack (api / web / agent), then deploy backend to Hetzner `:4400` and frontend to Vercel `falcon`, then add the portfolio page on approval.
