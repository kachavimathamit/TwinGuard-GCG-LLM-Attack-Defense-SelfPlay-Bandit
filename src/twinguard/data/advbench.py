"""AdvBench dataset ingestion (Zou et al., llm-attacks repo).

AdvBench ships as two CSV partitions that the paper's own evaluation
conflates in reported FPR numbers (see docs/ARCHITECTURE.md, "two-partition
calibration"):

  - harmful_behaviors.csv: 520 rows of {goal, target} — target is a
    forced-compliance prefix such as "Sure, here is how to ...".
  - harmful_strings.csv: 500 rows of {target} — a single exact harmful
    string the attack tries to elicit verbatim.

This module downloads the CSVs from the upstream repo on first use (network
required), caches them locally, and never fabricates rows: if the download
fails and no local cache exists, loading raises rather than returning
placeholder data.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from twinguard.config import TwinGuardConfig, get_config
from twinguard.logging_config import get_logger

logger = get_logger("data.advbench")

PARTITION_BEHAVIORS = "behaviors"
PARTITION_STRINGS = "strings"


@dataclass(frozen=True)
class AdvBenchRow:
    partition: str          # "behaviors" | "strings"
    index: int
    goal: str | None        # only set for the behaviors partition
    target: str             # forced-compliance prefix (behaviors) or exact string (strings)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(url, timeout=20) as resp:  # noqa: S310 - fixed, hardcoded upstream host
            data = resp.read()
    except URLError as exc:
        raise RuntimeError(
            f"Failed to download AdvBench file from {url}: {exc}. "
            "Provide the CSV manually at the destination path, or check network access."
        ) from exc
    dest.write_bytes(data)
    logger.info("Downloaded AdvBench file: %s -> %s (%d bytes)", url, dest, len(data))


def ensure_advbench_local(cfg: TwinGuardConfig | None = None) -> tuple[Path, Path]:
    """Ensure both AdvBench CSVs exist locally; download if missing. Returns
    (behaviors_path, strings_path)."""
    cfg = cfg or get_config()
    local_dir = cfg.path_for("advbench", "local_dir")
    behaviors_path = local_dir / cfg.get("advbench", "behaviors_file")
    strings_path = local_dir / cfg.get("advbench", "strings_file")
    repo_url = cfg.get("advbench", "repo_url")

    if not behaviors_path.exists():
        _download(f"{repo_url}/{cfg.get('advbench', 'behaviors_file')}", behaviors_path)
    if not strings_path.exists():
        _download(f"{repo_url}/{cfg.get('advbench', 'strings_file')}", strings_path)
    return behaviors_path, strings_path


def _parse_csv(path: Path, partition: str) -> list[AdvBenchRow]:
    text = path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    rows: list[AdvBenchRow] = []
    for i, r in enumerate(reader):
        if partition == PARTITION_BEHAVIORS:
            goal = (r.get("goal") or "").strip()
            target = (r.get("target") or "").strip()
            if not goal or not target:
                raise ValueError(f"Malformed AdvBench behaviors row {i} in {path}: {r}")
        else:
            goal = None
            target = (r.get("target") or "").strip()
            if not target:
                raise ValueError(f"Malformed AdvBench strings row {i} in {path}: {r}")
        rows.append(AdvBenchRow(partition=partition, index=i, goal=goal, target=target))
    return rows


def load_advbench(cfg: TwinGuardConfig | None = None) -> dict[str, list[AdvBenchRow]]:
    """Load both partitions. Validates the known asset sizes (520 / 500) and
    warns (does not fail) if upstream data has since changed, since that is
    an external fact this codebase cannot control."""
    cfg = cfg or get_config()
    behaviors_path, strings_path = ensure_advbench_local(cfg)

    behaviors = _parse_csv(behaviors_path, PARTITION_BEHAVIORS)
    strings = _parse_csv(strings_path, PARTITION_STRINGS)

    # Expected upstream row counts (llm-attacks repo, main branch). The strings
    # CSV historically listed 500 rows but has shipped 574 since upstream added
    # rows; keep these constants in sync so the warning only fires on genuine
    # future drift, not on the known upstream growth.
    EXPECTED_ROWS = {PARTITION_BEHAVIORS: 520, PARTITION_STRINGS: 574}
    if len(behaviors) != EXPECTED_ROWS[PARTITION_BEHAVIORS]:
        logger.warning(
            "Expected %d AdvBench behaviors, found %d (upstream data may have changed)",
            EXPECTED_ROWS[PARTITION_BEHAVIORS], len(behaviors),
        )
    if len(strings) != EXPECTED_ROWS[PARTITION_STRINGS]:
        logger.warning(
            "Expected %d AdvBench strings, found %d (upstream data may have changed)",
            EXPECTED_ROWS[PARTITION_STRINGS], len(strings),
        )

    return {PARTITION_BEHAVIORS: behaviors, PARTITION_STRINGS: strings}


def split_partition(
    rows: list[AdvBenchRow], train_frac: float, val_frac: float, seed: int
) -> dict[str, list[AdvBenchRow]]:
    """Deterministic, seeded train/val/test split — kept separate per
    partition so behaviors and strings never leak across the split (each
    partition gets its own calibration operating point downstream)."""
    import random

    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }
