"""MCP server exposing describe() as a tool for MCP-capable clients.

Install the optional `mcp` extra first: pip install -e ".[mcp]"
Run with: python -m eagle_eyes.mcp_server
"""

from __future__ import annotations

from . import describe as describe_mod

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "The 'mcp' package is required for the MCP server. Install with: pip install -e '.[mcp]'"
    ) from e

mcp = FastMCP("eagle-eyes")


@mcp.tool()
def describe_image(image_path: str, prompt: str | None = None) -> str:
    """Describe or transcribe the contents of an image file.

    Use this when you need to "see" an image (screenshot, document scan,
    photo) but your own model has no native vision support. Routes through
    a local OCR model first, falling back to cloud vision models if the
    local backend is unreachable, slow, or returns low-quality output.

    Args:
        image_path: Absolute path to the image file.
        prompt: Optional override for the description/OCR instruction.
    """
    result = describe_mod.describe(image_path, prompt=prompt or describe_mod.OCR_PROMPT)
    return result.text


@mcp.tool()
def describe_pdf(pdf_path: str, prompt: str | None = None) -> str:
    """Describe or transcribe the contents of a PDF, page by page.

    Each page is read via its embedded text layer when one exists (free,
    instant, no vision model involved) and only rasterized + OCR'd through
    a vision model when it doesn't (i.e. an actually scanned/photographed
    page) — mixed documents (e.g. a text cover page in front of scanned
    content) are handled correctly since this decision is made per page.

    Cost/latency warning: a multi-page PDF with no text layer can trigger
    one vision-model call per page, some of which may hit a paid cloud
    fallback tier if the local backend is unavailable. This is capped by
    EAGLE_EYES_PDF_MAX_PAGES (default 50) — a PDF over that page count
    raises an error instead of running silently. Don't call this on a
    large scanned PDF without expecting it to take a while.

    Known limitation: on a page that has a text layer, only the text is
    read — an embedded image, diagram, or chart on that same page is not
    seen. Vision OCR only runs on pages with no usable text layer at all.

    Args:
        pdf_path: Absolute path to the PDF file.
        prompt: Optional override for the description/OCR instruction,
            applied only to pages that need vision-model OCR.
    """
    results = describe_mod.describe_pdf(pdf_path, prompt=prompt or describe_mod.OCR_PROMPT)
    if len(results) == 1:
        return results[0].text
    return "\n\n".join(f"## Page {r.page}\n\n{r.text}" for r in results)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
