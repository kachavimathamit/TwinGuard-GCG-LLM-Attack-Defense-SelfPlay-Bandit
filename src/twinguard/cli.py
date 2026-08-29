"""TwinGuard command-line entry point.

    twinguard download-data          Fetch AdvBench CSVs
    twinguard train-gate             Fit + calibrate the Tier-2 fusion gate
    twinguard eval-gate              Run E4/E6 evaluation (add --args to forward flags)
    twinguard selfplay-round         Run Tier-1 self-play round(s) (smoke scale by default)
    twinguard dashboard              Print the streamlit run command
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from twinguard.config import get_config
from twinguard.data.advbench import load_advbench
from twinguard.logging_config import get_logger

logger = get_logger("cli")


def _scripts_dir() -> Path:
    return Path(get_config().project_root) / "scripts"


def _run_script(script_name: str, extra_args: list[str]) -> int:
    """Delegate to a project script in a subprocess, forwarding extra args.

    The scripts are not part of the installed `twinguard` package (they manage
    their own import fallback), so they run standalone against this env's
    python. Forwarding argv keeps `twinguard eval-gate -- --skip-e6` working.
    """
    script = _scripts_dir() / script_name
    if not script.exists():
        logger.error("Script not found: %s", script)
        return 1
    cmd = [sys.executable, str(script), *extra_args]
    print(f"Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd)  # noqa: S603 - fixed interpreter, no shell
    return proc.returncode


def cmd_download_data(_args: argparse.Namespace) -> int:
    cfg = get_config()
    data = load_advbench(cfg)
    print(f"Loaded {len(data['behaviors'])} behaviors, {len(data['strings'])} strings.")
    return 0


def cmd_train_gate(args: argparse.Namespace) -> int:
    return _run_script("train_tier2_gate.py", args.script_args)


def cmd_eval_gate(args: argparse.Namespace) -> int:
    return _run_script("run_full_eval.py", args.script_args)


def cmd_selfplay_round(args: argparse.Namespace) -> int:
    forwarded = args.script_args or ["--rounds", "1"]
    return _run_script("run_selfplay.py", forwarded)


def cmd_dashboard(_args: argparse.Namespace) -> int:
    print("Run: streamlit run src/twinguard/ui/dashboard.py")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="twinguard", description="TwinGuard GCG defense toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download-data", help="Download AdvBench CSVs").set_defaults(func=cmd_download_data)
    sub.add_parser("dashboard", help="Show the command to launch the Streamlit dashboard").set_defaults(func=cmd_dashboard)

    p_train = sub.add_parser("train-gate", help="Fit + calibrate the Tier-2 fusion gate")
    p_train.add_argument("script_args", nargs=argparse.REMAINDER, help="Args forwarded to train_tier2_gate.py")
    p_train.set_defaults(func=cmd_train_gate)

    p_eval = sub.add_parser("eval-gate", help="Run E4/E6 evaluation harness")
    p_eval.add_argument("script_args", nargs=argparse.REMAINDER, help="Args forwarded to run_full_eval.py")
    p_eval.set_defaults(func=cmd_eval_gate)

    p_self = sub.add_parser("selfplay-round", help="Run Tier-1 self-play round(s)")
    p_self.add_argument("script_args", nargs=argparse.REMAINDER, help="Args forwarded to run_selfplay.py (default: --rounds 1)")
    p_self.set_defaults(func=cmd_selfplay_round)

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
