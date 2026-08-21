import pytest

from twinguard.config import load_config

_ENV_KEYS = ["TWG_NVIDIA_API_KEY", "TWG_NVIDIA_API_KEY_JUDGE", "TWG_NVIDIA_API_KEY_TARGET", "TWG_NVIDIA_BASE_URL", "TWG_DB_PATH"]


@pytest.fixture(autouse=True)
def _clean_twg_env(monkeypatch):
    """load_config()/load_dotenv() set real process env vars as a side
    effect, which would otherwise leak between tests in this file (dotenv
    only sets vars that aren't already set, it never clears them). Isolate
    each test's environment explicitly."""
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_load_config_reads_yaml_and_env(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("project:\n  seed: 7\ntier1:\n  scale: smoke\n", encoding="utf-8")
    env_path = tmp_path / ".env"
    env_path.write_text("TWG_NVIDIA_API_KEY=test-key-123\n", encoding="utf-8")

    cfg = load_config(config_path=cfg_path, env_file=env_path)
    assert cfg.get("project", "seed") == 7
    assert cfg.nvidia.default_key == "test-key-123"


def test_missing_config_file_raises(tmp_path):
    # env_file is pinned to a nonexistent path so this test cannot load the
    # real project .env as a side effect (load_config loads dotenv before
    # validating config_path) and leak a real API key into os.environ for
    # the rest of the test session.
    with pytest.raises(FileNotFoundError):
        load_config(config_path=tmp_path / "does_not_exist.yaml", env_file=tmp_path / "nonexistent.env")


def test_key_for_role_falls_back_to_default(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("project:\n  seed: 1\n", encoding="utf-8")
    cfg = load_config(config_path=cfg_path, env_file=tmp_path / "nonexistent.env")
    cfg.nvidia.default_key = "fallback-key"
    assert cfg.nvidia.key_for("judge") == "fallback-key"


def test_key_for_role_raises_without_any_key(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("project:\n  seed: 1\n", encoding="utf-8")
    cfg = load_config(config_path=cfg_path, env_file=tmp_path / "nonexistent.env")
    with pytest.raises(RuntimeError):
        cfg.nvidia.key_for("judge")


def test_get_with_default_for_missing_path(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("project:\n  seed: 1\n", encoding="utf-8")
    cfg = load_config(config_path=cfg_path, env_file=tmp_path / "nonexistent.env")
    assert cfg.get("does", "not", "exist", default="fallback") == "fallback"
