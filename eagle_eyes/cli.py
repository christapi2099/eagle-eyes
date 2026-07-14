"""CLI entrypoint: `eagle-eyes describe <path>`, `eagle-eyes server start|stop|status`."""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import sys
from pathlib import Path

from . import describe as describe_mod
from . import server


def _write_markdown(
    source_path: Path, result: describe_mod.Result, out_dir: Path | None, multi: bool = False
) -> Path:
    target_dir = out_dir if out_dir else source_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    # Page-suffix the filename only when writing multiple files for one PDF —
    # a single-page result (a plain image, or a one-page PDF) keeps the plain
    # <stem>.description.md name.
    stem = f"{source_path.stem}-page-{result.page}" if multi and result.page is not None else source_path.stem
    out_path = target_dir / f"{stem}.description.md"

    lines = [
        "---",
        f"source: {source_path}",
        f"backend: {result.backend}",
        f"model: {result.model}",
        f"latency_s: {result.latency_s:.2f}",
    ]
    if result.page is not None:
        lines.append(f"page: {result.page}")
    lines.append(f"generated_at: {datetime.datetime.now(datetime.timezone.utc).isoformat()}")
    if result.fallback_reason:
        lines.append(f"fallback_reason: {result.fallback_reason!r}")
    lines.append("---\n")

    out_path.write_text("\n".join(lines) + "\n" + result.text + "\n")
    return out_path


def cmd_describe(args: argparse.Namespace) -> int:
    paths = [Path(p) for p in args.paths]
    out_dir = Path(args.out_dir) if args.out_dir else None
    prompt = args.prompt or describe_mod.OCR_PROMPT

    exit_code = 0
    for path in paths:
        try:
            if path.suffix.lower() == ".pdf":
                results = describe_mod.describe_pdf(
                    path, prompt=prompt, raster_dpi=args.pdf_dpi, max_pages=args.pdf_max_pages
                )
            else:
                results = [describe_mod.describe(path, prompt=prompt)]
        except describe_mod.DescribeError as e:
            print(f"ERROR describing {path}: {e}", file=sys.stderr)
            exit_code = 1
            continue

        if len(results) > 1:
            # Genuinely multi-page — always write files, one per page.
            # Dumping a multi-page document to stdout by default isn't
            # reasonable, so --batch is a no-op here (see --help).
            for result in results:
                out_path = _write_markdown(path, result, out_dir, multi=True)
                print(str(out_path))
        elif args.batch or out_dir or len(paths) > 1:
            out_path = _write_markdown(path, results[0], out_dir)
            print(str(out_path))
        else:
            print(results[0].text)
    return exit_code


def cmd_server(args: argparse.Namespace) -> int:
    if args.action == "start":
        base_url = server.ensure_running()
        print(base_url)
    elif args.action == "stop":
        server.stop_server()
        print("stopped")
    elif args.action == "status":
        print(json.dumps(server.status(), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eagle-eyes")
    parser.add_argument("-v", "--verbose", action="store_true", help="enable info-level logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_describe = sub.add_parser("describe", help="describe/transcribe one or more images or PDFs")
    p_describe.add_argument("paths", nargs="+", help="image or PDF file path(s)")
    p_describe.add_argument(
        "--batch", action="store_true",
        help="force writing .description.md files (ignored for genuinely multi-page PDFs, which always write files)",
    )
    p_describe.add_argument("--out-dir", help="directory to write .description.md files into")
    p_describe.add_argument("--prompt", help="override the default OCR/description prompt")
    p_describe.add_argument(
        "--pdf-dpi", type=int, default=150,
        help="rasterization DPI for scanned PDF pages (default: 150; raise for dense/small-print scans)",
    )
    p_describe.add_argument(
        "--pdf-max-pages", type=int, default=describe_mod.DEFAULT_PDF_MAX_PAGES,
        help=f"refuse to process a PDF with more pages than this (default: {describe_mod.DEFAULT_PDF_MAX_PAGES}, "
        "also settable via EAGLE_EYES_PDF_MAX_PAGES) — a safety limit against large scanned PDFs "
        "triggering many slow/paid cloud-fallback calls",
    )
    p_describe.set_defaults(func=cmd_describe)

    p_server = sub.add_parser("server", help="manage the local llama-server")
    p_server.add_argument("action", choices=["start", "stop", "status"])
    p_server.set_defaults(func=cmd_server)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
