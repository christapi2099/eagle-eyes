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


def _write_markdown(image_path: Path, result: describe_mod.Result, out_dir: Path | None) -> Path:
    target_dir = out_dir if out_dir else image_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{image_path.stem}.description.md"
    frontmatter = (
        "---\n"
        f"source: {image_path}\n"
        f"backend: {result.backend}\n"
        f"model: {result.model}\n"
        f"latency_s: {result.latency_s:.2f}\n"
        f"generated_at: {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n"
        + (f"fallback_reason: {result.fallback_reason!r}\n" if result.fallback_reason else "")
        + "---\n\n"
    )
    out_path.write_text(frontmatter + result.text + "\n")
    return out_path


def cmd_describe(args: argparse.Namespace) -> int:
    paths = [Path(p) for p in args.paths]
    out_dir = Path(args.out_dir) if args.out_dir else None
    prompt = args.prompt or describe_mod.OCR_PROMPT

    exit_code = 0
    for path in paths:
        try:
            result = describe_mod.describe(path, prompt=prompt)
        except describe_mod.DescribeError as e:
            print(f"ERROR describing {path}: {e}", file=sys.stderr)
            exit_code = 1
            continue

        if args.batch or out_dir or len(paths) > 1:
            out_path = _write_markdown(path, result, out_dir)
            print(str(out_path))
        else:
            print(result.text)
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

    p_describe = sub.add_parser("describe", help="describe/transcribe one or more images")
    p_describe.add_argument("paths", nargs="+", help="image file path(s)")
    p_describe.add_argument("--batch", action="store_true", help="force writing .description.md files")
    p_describe.add_argument("--out-dir", help="directory to write .description.md files into")
    p_describe.add_argument("--prompt", help="override the default OCR/description prompt")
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
