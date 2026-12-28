"""Unit tests for nflreadpy.cache."""

import time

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


def test_memory_cache_is_protected_from_changes():
    """Changing a stored or returned frame in place must not change the cache."""
    cache = get_cache_manager()
    original = pl.DataFrame({"a": [1, 2]})
    df = original.clone()

    cache.set(URL, df)
    for frame in (df, cache.get(URL)):
        frame.insert_column(0, pl.Series("b", [3, 4]))
        frame[0, "a"] = 99
        assert cache.get(URL).equals(original)


def test_corrupted_cache_file_is_removed():
    update_config(cache_mode="filesystem")
    cache = get_cache_manager()
    cache.set(URL, pl.DataFrame({"a": [1]}))
    (file_path,) = get_config().cache_dir.glob("*.parquet")
    file_path.write_bytes(b"not a parquet file")

    with pytest.warns(UserWarning, match="Failed to read cache file"):
        assert cache.get(URL) is None
    assert not file_path.exists()


def test_unusable_cache_dir_warns(tmp_path):
    """A cache that can't be written must not break loading data."""
    file_path = tmp_path / "file"
    file_path.touch()
    update_config(cache_mode="filesystem", cache_dir=file_path / "cache")
    cache = get_cache_manager()

    assert cache.get(URL) is None
    with pytest.warns(UserWarning, match="Failed to write cache file"):
        cache.set(URL, pl.DataFrame({"a": [1]}))


@pytest.mark.parametrize("cache_mode", ["memory", "filesystem"])
def test_expired_entries_are_removed(monkeypatch, cache_mode):
    update_config(cache_mode=cache_mode)
    cache = get_cache_manager()
    cache.set(URL, pl.DataFrame({"a": [1]}))
    later = time.time() + get_config().cache_duration + 60
    monkeypatch.setattr(time, "time", lambda: later)

    assert cache.get(URL) is None
    size = cache.size()
    assert size["memory_entries"] == 0
    assert size.get("filesystem_entries", 0) == 0


def test_clear_cache_in_home_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    update_config(cache_mode="filesystem", cache_dir="~/data")
    cache = get_cache_manager()
    cache.set(URL, pl.DataFrame({"a": [1]}))
    export = tmp_path / "data" / "stats.parquet"
    pl.DataFrame({"b": [2]}).write_parquet(export)
    dataset = export.with_name("c" * 32 + ".parquet")
    dataset.mkdir()
    other = export.with_name("d" * 32 + ".PARQUET")
    other.touch()

    assert cache.size()["filesystem_entries"] == 1
    nfl.clear_cache()
    assert cache.get(URL) is None
    assert dataset.is_dir()
    assert other.is_file()
    assert pl.read_parquet(export)["b"].item() == 2
