# Setup

## 1. Install the package

```bash
cd eagle-eyes
python3 -m venv .venv
.venv/bin/pip install -e .
# optional, for the MCP server:
.venv/bin/pip install -e ".[mcp]"
```

Put `.venv/bin` on your `PATH`, or always invoke via
`.venv/bin/eagle-eyes` / `.venv/bin/python -m eagle_eyes.cli`.

## 2. Local llama-server binary

On first run, `eagle_eyes.server` auto-downloads a prebuilt `llama-server`
binary from the [llama.cpp releases page](https://github.com/ggml-org/llama.cpp/releases)
into `~/.local/share/eagle-eyes/bin/`. Supported automatically: Linux x86_64
(Ubuntu CPU or Vulkan build, picked based on whether an NVIDIA GPU is
detected and `EAGLE_EYES_FORCE_GPU=1` is set — GPU offload is opt-in, see
below). Other platforms: build `llama-server` yourself and point
`EAGLE_EYES_LLAMA_SERVER_BIN` at it, or install it on `PATH`.

The model (`ggml-org/GLM-OCR-GGUF`, ~1GB including the mmproj vision
projector) is downloaded by `llama-server -hf` on first start, cached under
`~/.cache/huggingface/hub/`.

## 3. GPU offload (optional)

**CPU is the default**, and it's fast enough for this model: ~4-8s cold
start (server spin-up + first inference), well under 1s per image once
warm. GPU offload is opt-in via:

```bash
export EAGLE_EYES_FORCE_GPU=1
```

Why opt-in rather than default: on the original dev machine (NVIDIA T600
Laptop, 4GB VRAM, driver 535.309.01), llama.cpp's Vulkan backend crashed
allocating the vision-encoder compute graph buffer on the very first real
image request — *after* the health check had already reported the server
ready. If you hit this, the `eagle_eyes.describe` module auto-recovers by
forcing a one-shot CPU restart and retrying, but it costs an extra ~8s on
that first request. If your GPU/driver combination handles Vulkan compute
reliably, `EAGLE_EYES_FORCE_GPU=1` should just work and be faster.

To debug GPU issues directly:
```bash
~/.local/share/eagle-eyes/bin/llama-server --list-devices
tail -f ~/.local/share/eagle-eyes/server.log
```

## 4. Cloud fallback credentials

Eagle Eyes falls back to Ollama Cloud, then OpenRouter, if the local tier
fails. It reads keys the same way `~/scripts/llm_call.py` does — either
from environment variables or from `~/Documents/apikeysopenrouterdeepseek`
(format: `KEY=value` per line):

| Tier | Env var(s) checked | Keys-file variable |
|---|---|---|
| Ollama Cloud | `OLLAMA_API_KEY_LLMCALL`, `OLLAMA_API_KEY` | `OLLAMAAPIKEY` |
| OpenRouter | `OPENROUTER_API_KEY` | `OPENROUTERAPIKEY` |

Defaults (verified 2026-07-14 against live `https://ollama.com/v1/models`
and `https://openrouter.ai/api/v1/models` + `models.dev` capability
metadata, AND an actual OCR accuracy test against a synthetic invoice image
— not picked from a spec sheet alone): **`gemma3:12b`** on Ollama Cloud,
and **`google/gemini-2.5-flash-lite`** on OpenRouter. Notes from testing:
`qwen3-vl` does *not* exist on Ollama Cloud, every `glm-*` entry there is
text-only, `gemma3:4b` (cheaper) dropped a word on the test invoice and hit
upstream 429 rate-limits on repeat calls, and `openai/gpt-5-nano` (cheap on
paper) returned an empty response entirely — see the comment above
`DEFAULT_OLLAMA_VISION_MODEL` in `eagle_eyes/describe.py` for the full
writeup. These catalogs change over time — re-check with:
```bash
curl -s https://ollama.com/v1/models | python3 -m json.tool
curl -s https://openrouter.ai/api/v1/models | python3 -c \
  "import json,sys; [print(m['id']) for m in json.load(sys.stdin)['data'] if 'image' in m.get('architecture',{}).get('input_modalities',[])]"
```
Override via `EAGLE_EYES_OLLAMA_VISION_MODEL` / `EAGLE_EYES_OPENROUTER_VISION_MODEL`
env vars, or `ollama_model=` / `openrouter_model=` passed to `describe()`.

## 5. Verify end-to-end

```bash
.venv/bin/eagle-eyes -v server start
.venv/bin/eagle-eyes -v describe /path/to/some/screenshot.png
.venv/bin/eagle-eyes server status
.venv/bin/eagle-eyes server stop
```

The `-v` flag logs which backend served the request and why any fallback
fired.

## 6. Idle shutdown

The local server self-shuts-down after `EAGLE_EYES_IDLE_TIMEOUT` seconds of
inactivity (default 900 = 15 min) via a watchdog thread started in the
process that first spawned it. This only fires while that process is still
alive; a fully detached server (e.g. started by a one-shot CLI invocation
that then exits) will stay resident until manually stopped
(`eagle-eyes server stop`) or the machine reboots. This is a known v1
limitation — see the roadmap in README.md.
