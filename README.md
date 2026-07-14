# Eagle Eyes 🦅👁️

Give text-only LLM agents eyes.

Many strong coding/agentic models (GLM-4.7, DeepSeek, Kimi-K2.7-code, …)
have no native vision support. Eagle Eyes is a small local-first backend
that lets any agent "look at" an image — a screenshot, a document scan, a
diagram — by routing it through an OCR/vision model and returning a Markdown
description or transcription.

## How it works

Every `describe(image)` call falls through three tiers:

1. **Local** — a tiny (0.9B parameter) OCR model, [GLM-OCR](https://huggingface.co/ggml-org/GLM-OCR-GGUF),
   served on-demand by `llama-server` (llama.cpp). Free, private, ~1GB
   footprint — comfortably fits even a 4GB laptop GPU, and runs fine on CPU
   alone if you don't want to bother with GPU offload.
2. **Ollama Cloud** — a cheap vision-capable cloud model, used when the
   local server is unreachable, times out, or returns a low-content/garbage
   response.
3. **OpenRouter** — used when Ollama Cloud specifically fails due to
   exhausted subscription credits, or is itself unreachable.

Every call logs which backend served it, the latency, and — if a fallback
fired — why, so you can tell "used the free local model" apart from "burned
a cloud credit" apart from "everything's on fire."

**Local-tier accuracy check (2026-07-14):** ran the local GLM-OCR model
against a synthetic invoice image (table, prices, dates) 4 times — 100%
correct transcription every time, ~0.9-1.8s warm depending on CPU vs GPU
(see SETUP.md — GPU offload was originally crash-prone but is now fixed and
verified). For comparison, the cheapest cloud candidates tested for the
fallback tiers (`gemma3:4b`, `openai/gpt-5-nano`) both had real failures on
the same image (a dropped word, and an empty response respectively) — the
free local model matched or beat them on accuracy while also being free
and private. Full comparison in `eagle_eyes/describe.py`.

## Why local-first

Running the OCR model locally means:
- **Free** — no per-image API cost for the common case.
- **Private** — screenshots/documents never leave your machine unless the
  local tier fails.
- **Fast once warm** — sub-second responses after the first (cold-start)
  request, since the server stays resident for a while (auto-idle-shutdown
  after inactivity, see [SETUP.md](SETUP.md)).

## Install

See [SETUP.md](SETUP.md) for the full walkthrough. Quick version:

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
eagle-eyes describe path/to/image.png
```

## Usage

```bash
# single image -> prints Markdown to stdout
eagle-eyes describe screenshot.png

# batch -> writes <image>.description.md next to each source file
eagle-eyes describe *.png --batch

# custom output directory + prompt
eagle-eyes describe *.png --out-dir ./descriptions --prompt "Describe this UI screenshot in detail."

# manage the local server directly
eagle-eyes server start | stop | status
```

As a library:

```python
from eagle_eyes.describe import describe

result = describe("screenshot.png")
print(result.backend, result.text)
```

As an MCP tool (for MCP-capable agent clients):

```bash
pip install -e ".[mcp]"
python -m eagle_eyes.mcp_server
```

### Does this work on PDFs?

Yes — `describe_pdf()` (also wired into `eagle-eyes describe file.pdf` and
the MCP server):

```bash
eagle-eyes describe document.pdf                       # digital PDF -> prints to stdout
eagle-eyes describe scanned.pdf --out-dir ./descriptions  # multi-page -> one file per page
```

Each page is decided **independently**: pages with a real embedded text
layer are read via `pdftotext` (free, instant, 100% accurate, zero vision
model calls). Pages without one are rasterized (`pdftoppm`) and routed
through the same three-tier `describe()` fallback used for images. This
means mixed documents — e.g. a digital cover page in front of scanned
content, or a scanned page with a text footer/watermark/Bates stamp —
are handled correctly: verified end-to-end (2026-07-14) against a 2-page
PDF with a real digital page 1 and an image-only page 2 — page 1 came
back via `pdftotext` in ~0ms, page 2 was correctly rasterized and OCR'd
through the local tier. An earlier design that decided digital-vs-scanned
**per document** instead of per page would have silently missed the
scanned page in that exact case — caught by an independent Opus review
before shipping, not discovered in production.

**Known limitations:**
- On a page with a text layer, only the text is read — an embedded image,
  diagram, or chart on that same page is not seen. Vision OCR only runs
  on pages with no usable text layer at all.
- Password-protected PDFs raise a clear error rather than being
  misdetected as "no pages."
- A safety limit (`--pdf-max-pages`, default 50, also
  `EAGLE_EYES_PDF_MAX_PAGES`) refuses large PDFs upfront — a big scanned
  document can trigger one vision-model call per page, some possibly
  hitting a paid cloud fallback tier, and this shouldn't happen silently.

Requires `pdfinfo`/`pdftotext`/`pdftoppm` (poppler-utils) — see SETUP.md.

## Integrations

- **OpenCode** — a plugin tool (`vision_describe`) plus a message-transform
  hook so both explicit "look at this file" requests and pasted image
  attachments work for text-only models.
- **Hermes** (NousResearch agent framework) — wired into its
  `auxiliary.vision` task via a per-task `base_url` override, so
  `vision_analyze` and browser-screenshot analysis route through the local
  model first.

Both integrations just shell out to / call into this package — the fallback
logic lives here, once.

## Model choice

GLM-OCR (0.9B) is the default. Documented, easy-to-swap alternatives if you
need something different:

| Model | Size | Notes |
|---|---|---|
| GLM-OCR (default) | 0.9B | Purpose-built document OCR |
| PaddleOCR-VL | 0.9B | Comparable size, stronger multilingual |
| DeepSeek-OCR | 3.3B | Best OCR benchmarks, needs more VRAM/RAM |
| Moondream2 | 1.9B | Better for general photo/scene captioning |

Swap by setting `EAGLE_EYES_HF_REPO` to a different `ggml-org`-style GGUF
repo — same `llama-server -hf` mechanism, no code changes.

## Status / roadmap

Early, actively developed, built for personal use first. Planned before a
wider release:
- Broader test coverage against real Ollama Cloud / OpenRouter responses
  (current tests cover the pure logic; live API calls are smoke-tested
  manually).
- Parallel cloud batching for large image sets (currently sequential by
  design — see `eagle_eyes/describe.py`).
- Verified support for AMD/Intel GPU offload paths (NVIDIA Vulkan is
  verified working and is now the default when an NVIDIA GPU is present —
  a suspected driver bug turned out to be a known llama.cpp
  memory-budgeting issue, fixed by capping context size, see SETUP.md;
  `EAGLE_EYES_FORCE_GPU=0` disables it. AMD/Intel Vulkan paths aren't
  verified yet — they may just work, or may hit a different variant of the
  same underlying issue).
- ~~Native PDF support~~ — **done**, see "Does this work on PDFs?" above
  (`describe_pdf()`, per-page digital/scanned detection, page-count safety
  limit). Parallel per-page cloud fallback for large scanned PDFs isn't
  built (sequential today, same as image batching above) — fine for the
  50-page default safety limit, worth revisiting if that limit gets
  raised for a real use case.

Contributions and issues welcome once this goes public.

## License

MIT — see [LICENSE](LICENSE).
