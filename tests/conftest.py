"""Shared test setup."""

import os

import pytest
import requests

from nflreadpy import config as config_module
from nflreadpy.cache import get_cache_manager


@pytest.fixture(autouse=True)
def _isolated_config_and_cache(monkeypatch, tmp_path_factory):
    """Run each test with the default config and an empty, temporary cache.

    Ignores the developer's `NFLREADPY_*` variables, `.env` file and cache directory.
    """
    work_dir = tmp_path_factory.mktemp("nflreadpy")
    for name in list(os.environ):
        if name.upper().startswith("NFLREADPY_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("NFLREADPY_CACHE_DIR", str(work_dir / "cache"))
    monkeypatch.chdir(work_dir)
    monkeypatch.setattr(config_module, "config", config_module.NflreadpyConfig())
    monkeypatch.setattr(get_cache_manager(), "_memory_cache", {})


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    """Fail tests that download data without the `network` marker."""
    if request.node.get_closest_marker("network"):
        return

    def fail(self, prepared_request, **kwargs):
        # Not an `Exception`, so the downloader can't turn it into a `ValueError`
        pytest.fail(
            f"Test without the `network` marker requested {prepared_request.url}"
        )

    monkeypatch.setattr(requests.Session, "send", fail)
