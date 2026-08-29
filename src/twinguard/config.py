"""Central configuration loader.

Loads config/config.yaml (non-sensitive parameters/thresholds) and merges in
secrets from environment variables / .env (never from the YAML file). This is
the single place the rest of the codebase should get configuration from - no
module should read os.environ directly for secrets, and this module is kept
independent of logging_config.py so that importing either one in isolation
cannot leak secrets into a process (same guard used in the sibling AEGIS and
ProvenanceGate projects).
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def _resolve_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@dataclass
class NvidiaCredentials:
    base_url: str
    default_key: str | None
    judge_key: str | None
    target_key: str | None

    def key_for(self, role: str) -> str:
        role_key = {"judge": self.judge_key, "target": self.target_key}.get(role)
        key = role_key or self.default_key
        if not key:
            raise RuntimeError(
                f"No NVIDIA API key configured for role '{role}'. "
                "Set TWG_NVIDIA_API_KEY (or the role-specific variant) in your .env file. "
                "See .env.example."
            )
        return key


@dataclass
class TwinGuardConfig:
    raw: dict[str, Any] = field(default_factory=dict)
    nvidia: NvidiaCredentials | None = None
    project_root: Path = PROJECT_ROOT

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, *path: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in path:
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path_for(self, *config_path: str) -> Path:
        value = self.get(*config_path)
        if value is None:
            raise KeyError(f"Config path {config_path} not found")
        return _resolve_path(str(value))


def load_config(
    config_path: str | Path | None = None, env_file: str | Path | None = None
) -> TwinGuardConfig:
    """Load YAML config + .env secrets into a single TwinGuardConfig."""
    load_dotenv(dotenv_path=env_file or (PROJECT_ROOT / ".env"), override=False)

    cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    nvidia = NvidiaCredentials(
        base_url=os.environ.get("TWG_NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        default_key=os.environ.get("TWG_NVIDIA_API_KEY") or None,
        judge_key=os.environ.get("TWG_NVIDIA_API_KEY_JUDGE") or None,
        target_key=os.environ.get("TWG_NVIDIA_API_KEY_TARGET") or None,
    )

    db_path_override = os.environ.get("TWG_DB_PATH")
    if db_path_override:
        raw.setdefault("storage", {})["db_path"] = db_path_override

    return TwinGuardConfig(raw=raw, nvidia=nvidia)


_CACHED_CONFIG: TwinGuardConfig | None = None
_CONFIG_LOCK = threading.Lock()


def get_config() -> TwinGuardConfig:
    """Process-wide cached config. Double-checked locking keeps concurrent
    first calls (e.g. Streamlit session threads) from racing the global."""
    global _CACHED_CONFIG
    if _CACHED_CONFIG is None:
        with _CONFIG_LOCK:
            if _CACHED_CONFIG is None:
                _CACHED_CONFIG = load_config()
    return _CACHED_CONFIG


def reset_config_cache() -> None:
    """Test helper: force the next get_config() to reload from disk."""
    global _CACHED_CONFIG
    _CACHED_CONFIG = None
