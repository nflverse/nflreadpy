"""Unit tests for nflreadpy.config."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from nflreadpy import config as config_module
from nflreadpy.config import (
    CacheMode,
    NflreadpyConfig,
    get_config,
    reset_config,
    update_config,
)

_ENV_VARS = [
    "NFLREADPY_CACHE",
    "NFLREADPY_CACHE_MODE",
    "NFLREADPY_CACHE_DIR",
    "NFLREADPY_CACHE_DURATION",
    "NFLREADPY_VERBOSE",
    "NFLREADPY_TIMEOUT",
    "NFLREADPY_RETRY_MAX_TRIES",
    "NFLREADPY_USER_AGENT",
    "CACHE",
    "CACHE_MODE",
    "CACHE_DIR",
    "CACHE_DURATION",
    "VERBOSE",
    "TIMEOUT",
    "USER_AGENT",
]


@pytest.fixture(autouse=True)
def _reset(monkeypatch, tmp_path):
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    reset_config()
    yield
    reset_config()


def test_update_config_converts_str_cache_dir_to_path(tmp_path):
    update_config(cache_mode="filesystem", cache_dir=str(tmp_path))
    config = get_config()
    assert isinstance(config.cache_dir, Path)
    assert config.cache_dir == tmp_path
    assert config.cache_mode is CacheMode.FILESYSTEM


def test_update_config_rejects_invalid_values():
    with pytest.raises(ValidationError):
        update_config(cache_mode="bogus")
    with pytest.raises(ValidationError):
        update_config(timeout="soon")
    with pytest.raises(ValidationError):
        update_config(retry_max_tries=0)


def test_update_config_rejects_unknown_option():
    with pytest.raises(ValueError, match="Unknown configuration option"):
        update_config(not_an_option=1)


def test_config_can_be_built_by_field_name():
    assert NflreadpyConfig(verbose=True).verbose is True
    assert NflreadpyConfig(cache_mode="off").cache_mode is CacheMode.OFF


def test_config_can_be_built_by_every_field_name(tmp_path):
    config = NflreadpyConfig(
        cache_mode="filesystem",
        cache_dir=tmp_path,
        cache_duration=5,
        verbose=True,
        timeout=7,
        retry_max_tries=2,
        user_agent="ua",
    )
    assert config.cache_mode is CacheMode.FILESYSTEM
    assert config.cache_dir == tmp_path
    assert config.cache_duration == 5
    assert config.verbose is True
    assert config.timeout == 7
    assert config.retry_max_tries == 2
    assert config.user_agent == "ua"


def test_config_reads_documented_environment_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("NFLREADPY_CACHE", "off")
    monkeypatch.setenv("NFLREADPY_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("NFLREADPY_CACHE_DURATION", "60")
    monkeypatch.setenv("NFLREADPY_VERBOSE", "true")
    monkeypatch.setenv("NFLREADPY_TIMEOUT", "99")
    monkeypatch.setenv("NFLREADPY_RETRY_MAX_TRIES", "5")
    monkeypatch.setenv("NFLREADPY_USER_AGENT", "custom-agent")
    config = NflreadpyConfig()
    assert config.cache_mode is CacheMode.OFF
    assert config.cache_dir == tmp_path
    assert config.cache_duration == 60
    assert config.verbose is True
    assert config.timeout == 99
    assert config.retry_max_tries == 5
    assert config.user_agent == "custom-agent"


def test_config_ignores_unprefixed_environment_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("TIMEOUT", "7")
    monkeypatch.setenv("VERBOSE", "true")
    monkeypatch.setenv("CACHE_MODE", "off")
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("USER_AGENT", "bare-agent")
    config = NflreadpyConfig()
    assert config.timeout == 30
    assert config.verbose is False
    assert config.cache_mode is CacheMode.MEMORY
    assert config.cache_dir != tmp_path
    assert config.user_agent != "bare-agent"


def test_reset_config_restores_defaults():
    update_config(verbose=True, timeout=5)
    reset_config()
    config = get_config()
    assert config is config_module.config
    assert config.verbose is False
    assert config.timeout == 30


def test_config_ignores_dotenv_file(tmp_path):
    # The working directory is `tmp_path`, see `_reset()`
    (tmp_path / ".env").write_text("NFLREADPY_TIMEOUT=99\nNFLREADPY_CACHE=off\n")
    config = NflreadpyConfig()
    assert config.timeout == 30
    assert config.cache_mode is CacheMode.MEMORY


def test_reset_config_reads_environment_variables_again(monkeypatch):
    monkeypatch.setenv("NFLREADPY_TIMEOUT", "99")
    update_config(timeout=5)
    reset_config()
    assert get_config().timeout == 99


def test_cache_dir_expands_home_on_read_and_update(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("NFLREADPY_CACHE_DIR", "~/my_cache_dir")
    reset_config()
    assert get_config().cache_dir == tmp_path / "my_cache_dir"
    update_config(cache_dir="~/other")
    assert get_config().cache_dir == tmp_path / "other"


def test_unknown_home_reports_cache_dir(monkeypatch):
    def unknown_user(self):
        raise RuntimeError("Could not determine home directory.")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "expanduser", unknown_user)
        with pytest.raises(ValidationError, match="~missing-nflreadpy-user"):
            update_config(cache_dir="~missing-nflreadpy-user/data")
