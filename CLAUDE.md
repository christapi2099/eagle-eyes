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

## Known hardware quirk, and its fix (read before touching GPU offload)

On the original dev machine (NVIDIA T600 Laptop, 4GB VRAM, driver
535.309.01), llama.cpp's Vulkan backend used to crash allocating the
vision-encoder compute graph on the *first real image request* — even
though `/health` reported ready, and even when pinned to the discrete GPU
alone via `--device`. This looked like a Vulkan driver bug. **It wasn't
one.** It's a known llama.cpp bug (ggml-org/llama.cpp#18181): `--fit`
auto-budgeting reserves VRAM for LLM weights + KV cache at load time, but
not for the vision encoder's compute buffer, which only allocates lazily
on the first real image request. GLM-OCR's uncapped default KV cache ate
most of the 4GB before that buffer got a chance.

**Fix:** `server.py` caps `--ctx-size` (`GPU_CTX_SIZE`, default 8192) when
GPU offload is on, leaving headroom for the vision buffer. Verified with
zero crashes across repeated real requests, including large images
(2700+ vision tokens), with GPU warm latency (~0.9-1.3s) beating CPU
(~0.9-1.8s) by roughly 2x. GPU offload is still opt-in
(`EAGLE_EYES_FORCE_GPU=1`) rather than default — this fix is verified on
one machine/driver/GPU, not proven universal — and
`describe.py._try_local` still has a one-shot CPU-restart-and-retry on
`requests.ConnectionError` as a safety net for whoever hits a crash on
different hardware. If you're tempted to just default to GPU now that it
works here — it's a reasonable next step once verified on a couple more
GPU vendors/drivers, but don't flip the default off a single data point.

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
