# SwarmLab handoff

Updated 2026-12-16. The live app runs at http://127.0.0.1:8787 (app.py) and the Vite dev server at :5173.

## Repository & environment

- **Git:** pushed to the private repo <https://github.com/wastedpadre/swarmlab> (branch `main`). Development now continues on **Ubuntu** — clone there with `gh repo clone wastedpadre/swarmlab`.
- **Commit identity:** GitHub blocks pushing the account's private email (GH007), so this repo's git `user.email` is the noreply form `212017045+wastedpadre@users.noreply.github.com`. Keep using that (or `git config user.email` to your own) or pushes are rejected.
- **Not in the repo (gitignored):** `.venv/` (~4.5 GB), `data/` (~26 GB, incl. `swarmlab.db` and `data/hub` downloads), `node_modules/`, `.test/`, `dist/`, `*.zip`. On a fresh clone, recreate the venv and let the launcher/`npm` rebuild.
- **First-run on Ubuntu:** `python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt`, then `npm ci && npm run build`, then `python app.py`. (The Windows `Start-SwarmLab.cmd` is Windows-only.)

## artex (the pentest framework — separate, not in this repo)

Goal the operator set: stand up **artex** unrestricted, then fold its features into SwarmLab. Status:

- **Source:** `C:\dev\booty` and `C:\Users\skcun\Desktop\booty` (identical copies). Module `github.com/Autumn-27/artex`, Go 1.26.x, ~24 packages, built on the public `github.com/Autumn-27/norma` SDK. It is **not** committed to this repo (third-party Go code; lives outside SwarmLab).
- **Built:** `go build -o artex.exe ./cmd/artex` succeeds → `Desktop\booty\artex.exe` (~54 MB). The binary is real and runnable.
- **Runtime needs:** PostgreSQL (schema auto-creates on boot via `CREATE TABLE IF NOT EXISTS`) and an LLM. Auth is off on a fresh DB until a password is set, so it serves immediately. Run (point LLM at local Ollama, disable the MITM proxy, local sandbox):

  ```sh
  ARTEX_PG_DSN=postgres://artex:artexlocal@127.0.0.1:5433/artex?sslmode=disable \
  ARTEX_LLM_PROVIDER=openai ARTEX_LLM_BASE_URL=http://127.0.0.1:11434/v1 \
  ARTEX_LLM_MODEL=qwen3-32b-abliterated OPENAI_API_KEY=ollama \
  ARTEX_SANDBOX_MODE=local ./artex.exe -proxy "" -addr :8787 -data ./data
  ```

  (Note `:8787` collides with SwarmLab's backend — use a different `-addr` if both run.)
- **Blocker on this Windows box:** the only Postgres path was Docker, and Docker Desktop's engine service (`com.docker.service`) is Stopped and needs Administrator to start, which can't be done non-interactively. On Ubuntu this is trivial: `apt install postgresql` or `docker run postgres:16-alpine`, then the command above.
- **Incorporation into SwarmLab:** not started. It's a large build (porting a Go/Postgres multi-agent system into the Python/React app). Build what's feasible; leave out what isn't — no stub shells.

## Latest change: Hub tab (2026-12-16)

The Hub tab (`#hub`) browses Hugging Face for uncensored models of every type and downloads them.

| Piece | File |
|---|---|
| Search, repo detail, download worker | `hub.py` |
| API routes `/api/hub/search`, `/api/hub/model/{repo}`, `/api/hub/downloads[/{id}/pause\|resume\|cancel]` | `app.py` |
| UI | `src/Hub.tsx`, `src/hub.css`, tab 8 in `src/main.tsx` |
| Offline tests (14) | `test_hub.py` |
| Live browser test | `tests/hub.mjs [port]` (real HF search, downloads one README) |

How it works:
- Each selected term (uncensored, abliterated, unfiltered, unaligned, unrestricted, decensored, heretic, optional not-for-all-audiences) runs as two HF API queries, one as an id substring and one as a tag. The results are merged, de-duplicated, filtered to real matches and re-sorted. The paging cursor is base64 JSON of each query's next URL. The server rejects any cursor URL that is not `https://huggingface.co/api/models?`.
- Downloads go to `data/hub/<author>/<repo>/`. The ledger is `data/hub/downloads.json`, and jobs interrupted by a restart go back in the queue. Downloads use their own thread, not the training worker. They resume `.part` files with HTTP Range, verify the LFS SHA-256 and check free space plus 1 GB first.
- `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` env only. The token is stripped on redirects off huggingface.co. The snapshot reports only `token: true/false`.
- A file whose LFS sha256 equals the pinned Qwen3 digest (`qwen_source.DIGEST`) is hard-linked (or copied) into `data/base`.

Verified 2026-12-16: all 63 Python tests pass. `npm run build` passes, typecheck included. `tests/hub.mjs` passed against a throwaway instance on :8799 (409 results, 794 after Load more, 120 text-to-image, README download done, no overflow at 360/768/1500 px). A mutation check showed the tests catch token leakage, a skipped SHA-256 check and a broken resume.

## Not done / next

- **The running :8787 server has NOT been restarted.** It still serves the old backend, so the Hub tab shows errors until you restart Start-SwarmLab.cmd. `dist/` is rebuilt.
- **`SwarmLab-Windows.zip` has not been rebuilt** and lacks the Hub.
- **Training only uses the pinned Qwen3 8B GGUF.** The Hub downloads any model, but Models and Training cannot train it. A general trainer would be a separate project: LoRA via PEFT for Transformers models and diffusers LoRA for image models, sized to the RTX 5080's 16 GB.
- Repos that contain the pinned GGUF are rare on HF. The real pin comes from Ollama (`huihui_ai/qwen3-abliterated:8b-v2`), so the "SwarmLab base" badge seldom appears.
- No disk-usage view or delete button for finished downloads. Remove folders under `data/hub` by hand.
