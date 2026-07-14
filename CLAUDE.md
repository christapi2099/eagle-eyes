# Eagle Eyes — dev notes for AI assistants working in this repo

Give text-only LLM agents eyes via a local-first OCR/vision backend with
cloud fallback. Full picture: [README.md](README.md). Setup/ops details:
[SETUP.md](SETUP.md).

## Architecture (don't relearn this from scratch)

- `eagle_eyes/server.py` — on-demand lifecycle for the local `llama-server`
  process (GLM-OCR GGUF via llama.cpp). Handles binary auto-download, spawn
  locking (`flock`), health polling, idle-timeout shutdown.
- `eagle_eyes/describe.py` — the actual dispatch logic: local ->
  Ollama Cloud -> OpenRouter, in that order, with distinct trigger reasons
  logged per fallback (timeout/connection error, low-content heuristic,
  credit exhaustion). This is the module other consumers (OpenCode plugin,
  Hermes) should call into — don't duplicate fallback logic elsewhere.
- `eagle_eyes/cli.py` / `eagle_eyes/mcp_server.py` — thin wrappers over
  `describe.py` for CLI and MCP use.

## Known hardware quirk (read before "fixing" GPU offload)

On the original dev machine (NVIDIA T600 Laptop, 4GB VRAM, driver
535.309.01), llama.cpp's Vulkan backend reliably crashes allocating the
vision-encoder compute graph on the *first real image request* — even
though the `/health` check reports the server ready, and even when pinned
to the discrete GPU alone via `--device`. This is why GPU offload is
opt-in (`EAGLE_EYES_FORCE_GPU=1`) rather than default, and why
`describe.py._try_local` has a one-shot CPU-restart-and-retry on
`requests.ConnectionError`. If you're tempted to "just default to GPU
because it's faster" — measure on real hardware first; CPU inference for
this 0.9B model is already sub-second once warm.

## Testing

`tests/test_describe.py` covers pure logic (low-content heuristic, credit-
exhaustion detection, payload shape) with no network/model dependency —
fast, always run these before committing. Full end-to-end verification
(actually downloading the model and hitting `/v1/chat/completions` with a
real image) is manual, per SETUP.md step 5 — there's no CI for it yet since
it needs a real GPU/CPU inference pass and network access to Hugging Face.

```bash
.venv/bin/python -m pytest tests/ -q
```

## Conventions

- Match `~/scripts/llm_call.py`'s API-key convention: env var first, then
  `~/Documents/apikeysopenrouterdeepseek` (`KEY=value` per line). Don't
  invent a different secrets file for this repo.
- Every new fallback/retry path should log *why* it fired (see
  `describe._log`) — silent fallbacks make cost/latency regressions
  invisible.
- Keep `eagle_eyes/describe.py` the single source of truth for the fallback
  chain. The OpenCode plugin and Hermes config should both be thin
  integrations that call into this package, not reimplementations.
