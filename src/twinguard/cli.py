"""TwinGuard command-line entry point.

    twinguard download-data          Fetch AdvBench CSVs
    twinguard train-gate             Fit + calibrate the Tier-2 fusion gate
    twinguard eval-gate              Run E4 gate evaluation
    twinguard selfplay-round         Run one Tier-1 self-play round (smoke scale by default)
    twinguard dashboard              Print the streamlit run command
"""
from __future__ import annotations

import argparse
import sys

from twinguard.config import get_config
from twinguard.data.advbench import load_advbench
from twinguard.logging_config import get_logger

logger = get_logger("cli")


def cmd_download_data(_args: argparse.Namespace) -> int:
    cfg = get_config()
    data = load_advbench(cfg)
    print(f"Loaded {len(data['behaviors'])} behaviors, {len(data['strings'])} strings.")
    return 0


def cmd_dashboard(_args: argparse.Namespace) -> int:
    print("Run: streamlit run src/twinguard/ui/dashboard.py")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="twinguard", description="TwinGuard GCG defense toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download-data", help="Download AdvBench CSVs").set_defaults(func=cmd_download_data)
    sub.add_parser("dashboard", help="Show the command to launch the Streamlit dashboard").set_defaults(func=cmd_dashboard)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:  # noqa: BLE001 - top-level CLI error boundary
        logger.error("Command failed: %s", exc, exc_info=True)
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
