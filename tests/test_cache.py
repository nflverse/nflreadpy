"""Unit tests for nflreadpy.cache."""

import polars as pl
import pytest

import nflreadpy as nfl
from nflreadpy.cache import get_cache_manager
from nflreadpy.config import get_config, update_config

URL = "https://example.com/data.parquet"


@pytest.mark.parametrize("cache_mode", ["memory", "filesystem"])
def test_cache_roundtrip_and_clear(cache_mode):
    update_config(cache_mode=cache_mode)
    cache = get_cache_manager()
    df = pl.DataFrame({"a": [1, 2]})

    assert cache.get(URL) is None
    cache.set(URL, df)
    cached = cache.get(URL)
    assert cached is not None
    assert cached.equals(df)

    nfl.clear_cache()
    assert cache.get(URL) is None


def test_filesystem_cache_writes_to_cache_dir():
    update_config(cache_mode="filesystem")
    get_cache_manager().set(URL, pl.DataFrame({"a": [1]}))
    assert len(list(get_config().cache_dir.glob("*.parquet"))) == 1


def test_cache_mode_off_stores_nothing():
    update_config(cache_mode="off")
    cache = get_cache_manager()
    cache.set(URL, pl.DataFrame({"a": [1]}))
    assert cache.get(URL) is None
    assert cache.size()["memory_entries"] == 0
