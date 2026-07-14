"""Three-tier vision dispatch: local GLM-OCR -> Ollama Cloud -> OpenRouter.

Tier 1 (local): free, private, ~1GB VRAM. Used first always.
Tier 2 (Ollama Cloud): cheap vision-capable cloud model, used when the local
    server is unreachable, times out, or returns a low-content/garbage
    response despite a 200.
Tier 3 (OpenRouter): used when Ollama Cloud specifically fails due to
    exhausted subscription credits (HTTP 402 / quota-style error body), or
    when Ollama Cloud itself is unreachable.

Every call logs one line: backend, latency, and — if a fallback fired — why.
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from . import server

KEYS_FILE = Path.home() / "Documents" / "apikeysopenrouterdeepseek"

OLLAMA_CLOUD_URL = "https://ollama.com/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Vision-capable, low-cost defaults. Override via describe(..., ollama_model=...,
# openrouter_model=...), or the env vars below, if you want a different cloud
# fallback model.
#
# Verified 2026-07-14 against the live catalogs AND an actual OCR accuracy
# test (a synthetic invoice image with a table, prices, and dates) — not
# picked from a spec sheet alone:
#   - Ollama Cloud /v1/models + models.dev capability metadata: "qwen3-vl"
#     does NOT exist on Ollama Cloud at all. Every zhipu/glm-* entry hosted
#     there is text-only (matches the `glm` skill's "GLM-5.2 is text-only"
#     note). Confirmed vision-capable + hosted: gemma3:4b/12b/27b, gemma4:31b,
#     gemini-3-flash-preview, kimi-k2.5, kimi-k2.6, mistral-large-3,
#     qwen3.5:397b. gemma3:4b (the cheapest) DROPPED A WORD on the invoice
#     test and hit upstream 429 rate-limits on repeat calls (OpenRouter's
#     gemma-3-4b-it, same weights, backed by DeepInfra) — disqualified
#     despite being cheapest. gemma3:12b was accurate across repeated
#     trials for barely more cost — safer default.
#   - OpenRouter: google/gemini-2.5-flash-lite ($0.10/$0.40 per M
#     prompt/completion) was accurate across repeated trials and fast
#     (~1.5-2.5s). openai/gpt-5-nano — despite looking cheap on paper — flat
#     out FAILED the same test (empty response after 43s); do not use it
#     here. qwen/qwen3-vl-8b-instruct was equally accurate and fast but
#     ~15% pricier; worth trying if flash-lite ever proves too weak on
#     dense/non-Latin-script documents (Qwen-VL is OCR-specialized). All
#     three z-ai/glm-*v models (4.5v, 4.6v, 5v-turbo) were also tested and
#     came back accurate/reliable — no correctness issue like gpt-5-nano or
#     gemma3:4b — but every one was slower AND pricier than flash-lite
#     (glm-4.6v: 4.4-4.6s, $0.30/$0.90; glm-4.5v: 7.8-8.5s, $0.60/$1.80;
#     glm-5v-turbo: 3.6-5.2s, $1.20/$4.00 — nicest formatting, priciest by
#     far). No case to switch; glm-4.6v is the pick if you need a GLM-family
#     vision fallback specifically. Note GLM has no vision-capable model on
#     Ollama Cloud at all (see above) — this is OpenRouter-only.
DEFAULT_OLLAMA_VISION_MODEL = os.environ.get("EAGLE_EYES_OLLAMA_VISION_MODEL", "gemma3:12b")
DEFAULT_OPENROUTER_VISION_MODEL = os.environ.get(
    "EAGLE_EYES_OPENROUTER_VISION_MODEL", "google/gemini-2.5-flash-lite"
)

OCR_PROMPT = (
    "You are an OCR and image-understanding engine. Transcribe all readable "
    "text in this image exactly as it appears, preserving structure (tables, "
    "lists, headings) as Markdown. If the image contains little or no "
    "readable text, instead give a concise, factual description of what the "
    "image shows. Output only the transcription/description — no preamble."
)

LOW_CONTENT_CHAR_THRESHOLD = 8

logger = logging.getLogger("eagle_eyes")


class DescribeError(RuntimeError):
    pass


@dataclass
class Result:
    text: str
    backend: str  # "local" | "ollama_cloud" | "openrouter" | "pdftotext"
    model: str
    latency_s: float
    fallback_reason: str | None = None
    page: int | None = None  # set by describe_pdf() for multi-page results


def _load_keys() -> dict:
    keys = {}
    if KEYS_FILE.exists():
        for line in KEYS_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                keys[k.strip()] = v.strip()
    return keys


def _encode_image(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _build_payload(model: str, image_data_url: str, prompt: str) -> dict:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        "temperature": 0.1,
        "max_tokens": 2048,
    }


def _is_low_content(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < LOW_CONTENT_CHAR_THRESHOLD:
        return True
    refusal_markers = ("i cannot", "i can't", "i'm unable", "no image")
    return stripped.lower().startswith(refusal_markers)


def _is_credit_exhausted(status_code: int, body_text: str) -> bool:
    if status_code == 402:
        return True
    lowered = body_text.lower()
    return any(term in lowered for term in ("insufficient credit", "insufficient_quota", "quota exceeded", "out of credits"))


def _post(url: str, payload: dict, headers: dict, timeout: float) -> tuple[int, str]:
    resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    return resp.status_code, resp.text


def _extract_content(status_code: int, body_text: str) -> str:
    data = json.loads(body_text)
    if status_code >= 400:
        raise DescribeError(f"HTTP {status_code}: {body_text[:300]}")
    return data["choices"][0]["message"]["content"]


def _try_local(image_path: Path, prompt: str, _retried: bool = False) -> Result:
    start = time.monotonic()
    was_already_healthy = server.status()["healthy"]
    base_url = server.ensure_running(wait_ready=True)
    timeout = server.WARM_TIMEOUT_SECONDS if was_already_healthy else server.COLD_START_GRACE_SECONDS

    # ask the running server what model id it's actually serving
    try:
        models_resp = requests.get(f"{base_url}/v1/models", timeout=5)
        model_id = models_resp.json()["data"][0]["id"]
    except (requests.RequestException, KeyError, IndexError, ValueError):
        model_id = "local"

    image_data_url = _encode_image(image_path)
    payload = _build_payload(model_id, image_data_url, prompt)
    try:
        status_code, body_text = _post(f"{base_url}/v1/chat/completions", payload, {}, timeout)
    except requests.ConnectionError:
        # The health check can pass but the server still crash on the first
        # real image request (e.g. a GPU compute-graph allocation failure
        # that only manifests once the vision encoder actually runs — see
        # server._gpu_offload_requested). One-shot recovery: force a CPU
        # restart and retry before giving up on the local tier entirely.
        if _retried:
            raise
        server.force_cpu_restart()
        return _try_local(image_path, prompt, _retried=True)

    text = _extract_content(status_code, body_text)
    latency = time.monotonic() - start

    if _is_low_content(text):
        raise DescribeError(f"local model returned low-content output: {text!r}")

    return Result(text=text, backend="local", model=model_id, latency_s=latency)


def _try_ollama_cloud(image_path: Path, prompt: str, model: str, keys: dict) -> Result:
    api_key = os.environ.get("OLLAMA_API_KEY_LLMCALL") or os.environ.get("OLLAMA_API_KEY") or keys.get("OLLAMAAPIKEY")
    if not api_key:
        raise DescribeError("no Ollama Cloud API key found (OLLAMA_API_KEY_LLMCALL / OLLAMAAPIKEY)")

    start = time.monotonic()
    image_data_url = _encode_image(image_path)
    payload = _build_payload(model, image_data_url, prompt)
    headers = {"Authorization": f"Bearer {api_key}"}
    status_code, body_text = _post(OLLAMA_CLOUD_URL, payload, headers, timeout=30)
    if _is_credit_exhausted(status_code, body_text):
        raise _CreditExhausted(f"Ollama Cloud: HTTP {status_code}: {body_text[:200]}")
    text = _extract_content(status_code, body_text)
    latency = time.monotonic() - start
    return Result(text=text, backend="ollama_cloud", model=model, latency_s=latency)


def _try_openrouter(image_path: Path, prompt: str, model: str, keys: dict) -> Result:
    api_key = os.environ.get("OPENROUTER_API_KEY") or keys.get("OPENROUTERAPIKEY")
    if not api_key:
        raise DescribeError("no OpenRouter API key found (OPENROUTER_API_KEY / OPENROUTERAPIKEY)")

    start = time.monotonic()
    image_data_url = _encode_image(image_path)
    payload = _build_payload(model, image_data_url, prompt)
    headers = {"Authorization": f"Bearer {api_key}"}
    status_code, body_text = _post(OPENROUTER_URL, payload, headers, timeout=30)
    text = _extract_content(status_code, body_text)
    latency = time.monotonic() - start
    return Result(text=text, backend="openrouter", model=model, latency_s=latency)


class _CreditExhausted(DescribeError):
    pass


def describe(
    image_path: str | Path,
    prompt: str = OCR_PROMPT,
    ollama_model: str = DEFAULT_OLLAMA_VISION_MODEL,
    openrouter_model: str = DEFAULT_OPENROUTER_VISION_MODEL,
    skip_local: bool = False,
) -> Result:
    """Describe/transcribe an image, falling through local -> Ollama Cloud -> OpenRouter.

    skip_local: skip the local tier entirely and go straight to Ollama
    Cloud. Used by describe_pdf() once local has failed on an earlier page
    in the same document, so a broken local server doesn't cost a fresh
    COLD_START_GRACE_SECONDS timeout on every remaining page.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise DescribeError(f"image not found: {image_path}")

    keys = _load_keys()
    fallback_reason = None

    if skip_local:
        fallback_reason = "local skipped (already failed earlier this run)"
    else:
        try:
            result = _try_local(image_path, prompt)
            _log(result)
            return result
        except (DescribeError, requests.RequestException, server.ServerError) as e:
            fallback_reason = f"local failed: {e}"
            logger.warning(fallback_reason)

    try:
        result = _try_ollama_cloud(image_path, prompt, ollama_model, keys)
        result.fallback_reason = fallback_reason
        _log(result)
        return result
    except _CreditExhausted as e:
        fallback_reason = f"{fallback_reason} | ollama cloud credits exhausted: {e}"
        logger.warning(str(e))
    except (DescribeError, requests.RequestException) as e:
        fallback_reason = f"{fallback_reason} | ollama cloud failed: {e}"
        logger.warning(str(e))

    result = _try_openrouter(image_path, prompt, openrouter_model, keys)
    result.fallback_reason = fallback_reason
    _log(result)
    return result


def _log(result: Result) -> None:
    msg = f"backend={result.backend} model={result.model} latency={result.latency_s:.2f}s"
    if result.fallback_reason:
        msg += f" fallback_reason={result.fallback_reason!r}"
    if result.page is not None:
        msg += f" page={result.page}"
    logger.info(msg)


# =============================================================================
# PDF support
#
# Design (see repo README for the full writeup): don't add a dedicated
# PDF-OCR ML model. Try pdftotext first — most "digital" PDFs already have
# an embedded text layer (free, instant, 100% accurate, zero OCR risk).
# Only fall back to pdftoppm-rasterize + the existing three-tier describe()
# for pages that are actually scanned/image-only.
#
# The digital-vs-scanned decision is made PER PAGE, not per document. An
# earlier draft decided per-document and had a real bug: a scanned PDF with
# a text footer/watermark/digital cover page (extremely common — Bates
# stamps, "CONFIDENTIAL" footers, a cover sheet in front of a scanned
# contract) would clear a whole-document text threshold and silently return
# only that stray text while the real scanned body was never read.
# =============================================================================

MIN_PAGE_TEXT_LAYER_CHARS = 20
DEFAULT_PDF_MAX_PAGES = int(os.environ.get("EAGLE_EYES_PDF_MAX_PAGES", "50"))


def _require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise DescribeError(f"'{name}' not found — install poppler-utils (e.g. `sudo apt install poppler-utils`)")
    return path


def _get_pdf_page_count(pdf_path: Path) -> int:
    _require_tool("pdfinfo")
    try:
        proc = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired as e:
        raise DescribeError(f"pdfinfo timed out on {pdf_path}") from e
    except OSError as e:
        raise DescribeError(f"pdfinfo failed to run: {e}") from e
    if proc.returncode != 0:
        raise DescribeError(f"pdfinfo failed on {pdf_path}: {proc.stderr.strip()[:300]}")
    for line in proc.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":", 1)[1].strip())
    raise DescribeError(f"could not determine page count for {pdf_path}")


def _split_pdftotext_output(stdout: str, expected_page_count: int) -> list[str] | None:
    """Split pdftotext's whole-document output into per-page text.

    Pure function (no I/O) so it's unit-testable without mocking a
    subprocess. pdftotext emits exactly (page_count - 1) form-feed (\\f)
    characters as page separators for a well-formed PDF. Returns None if
    the split doesn't match the expected page count (from pdfinfo) —
    signals the caller to distrust the split and rasterize every page
    instead of risking a misaligned page/text mapping.
    """
    pages = stdout.split("\f")
    if pages and pages[-1] == "":
        pages = pages[:-1]
    if len(pages) != expected_page_count:
        return None
    return pages


def _extract_pdf_page_texts(pdf_path: Path, page_count: int) -> list[str]:
    _require_tool("pdftotext")
    try:
        proc = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        logger.warning("pdftotext timed out on %s — treating every page as scanned", pdf_path)
        return [""] * page_count
    except OSError as e:
        raise DescribeError(f"pdftotext failed to run: {e}") from e

    if proc.returncode != 0:
        stderr_lower = proc.stderr.lower()
        if "password" in stderr_lower:
            raise DescribeError(f"{pdf_path} appears to be password-protected: {proc.stderr.strip()[:200]}")
        # Other non-fatal pdftotext failures (e.g. copy-protected but still
        # renderable) — fall through and let pdftoppm try instead.
        logger.warning("pdftotext failed on %s (%s) — treating every page as scanned", pdf_path, proc.stderr.strip()[:200])
        return [""] * page_count

    pages = _split_pdftotext_output(proc.stdout, page_count)
    if pages is None:
        logger.warning(
            "pdftotext page split didn't match pdfinfo's page count (%d) for %s — "
            "treating every page as scanned",
            page_count, pdf_path,
        )
        return [""] * page_count
    return pages


def _has_meaningful_text(text: str) -> bool:
    return len(text.strip()) >= MIN_PAGE_TEXT_LAYER_CHARS


def _rasterize_pdf_page(pdf_path: Path, page_num: int, dpi: int, out_dir: Path) -> Path:
    _require_tool("pdftoppm")
    prefix = out_dir / f"page-{page_num:04d}"
    try:
        proc = subprocess.run(
            [
                "pdftoppm", "-png", "-r", str(dpi),
                "-f", str(page_num), "-l", str(page_num),
                str(pdf_path), str(prefix),
            ],
            capture_output=True, text=True, timeout=60,
        )
    except subprocess.TimeoutExpired as e:
        raise DescribeError(f"pdftoppm timed out rasterizing page {page_num} of {pdf_path}") from e
    except OSError as e:
        raise DescribeError(f"pdftoppm failed to run: {e}") from e
    if proc.returncode != 0:
        raise DescribeError(f"pdftoppm failed on page {page_num} of {pdf_path}: {proc.stderr.strip()[:300]}")
    matches = sorted(out_dir.glob(f"{prefix.name}*.png"))
    if not matches:
        raise DescribeError(f"pdftoppm produced no image for page {page_num} of {pdf_path}")
    return matches[0]


def describe_pdf(
    pdf_path: str | Path,
    prompt: str = OCR_PROMPT,
    ollama_model: str = DEFAULT_OLLAMA_VISION_MODEL,
    openrouter_model: str = DEFAULT_OPENROUTER_VISION_MODEL,
    raster_dpi: int = 150,
    max_pages: int = DEFAULT_PDF_MAX_PAGES,
) -> list[Result]:
    """Describe/transcribe a PDF, page by page.

    Each page is decided independently: pages with a real embedded text
    layer are read directly via pdftotext (free, instant, no vision model
    involved). Pages without one are rasterized and routed through the
    existing three-tier describe() fallback. Mixed digital/scanned
    documents (e.g. a text cover page in front of scanned content) are
    handled correctly because the decision is per page, not per document.

    Raises DescribeError before doing any work if the PDF has more than
    max_pages pages — a large scanned PDF can trigger many slow, possibly
    paid, vision-model calls; this is a safety limit, not a silent cap.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise DescribeError(f"PDF not found: {pdf_path}")

    page_count = _get_pdf_page_count(pdf_path)
    if page_count == 0:
        raise DescribeError(f"{pdf_path} has no pages")
    if page_count > max_pages:
        raise DescribeError(
            f"{pdf_path} has {page_count} pages, exceeding the {max_pages}-page safety limit "
            f"(override via max_pages=... / --pdf-max-pages / EAGLE_EYES_PDF_MAX_PAGES) — "
            f"large scanned PDFs can trigger many slow/paid cloud-fallback calls"
        )
    logger.info("describe_pdf: %s has %d page(s)", pdf_path, page_count)

    page_texts = _extract_pdf_page_texts(pdf_path, page_count)

    results: list[Result] = []
    tmp_dir: Path | None = None
    local_failed = False
    try:
        for i, text in enumerate(page_texts):
            page_num = i + 1
            if _has_meaningful_text(text):
                result = Result(
                    text=text.strip(),
                    backend="pdftotext",
                    model="pdftotext-textlayer",
                    latency_s=0.0,
                    page=page_num,
                )
            else:
                if tmp_dir is None:
                    tmp_dir = Path(tempfile.mkdtemp(prefix="eagle-eyes-pdf-"))
                page_image = _rasterize_pdf_page(pdf_path, page_num, raster_dpi, tmp_dir)
                result = describe(
                    page_image, prompt=prompt, ollama_model=ollama_model,
                    openrouter_model=openrouter_model, skip_local=local_failed,
                )
                result.page = page_num
                if result.backend != "local":
                    local_failed = True
            _log(result)
            results.append(result)
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return results
