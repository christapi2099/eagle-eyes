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


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
