"""Tests for nflverse metadata, without network access."""

import io
import warnings

import polars as pl
import pytest

import nflreadpy as nfl
from nflreadpy import metadata as nfl_metadata
from nflreadpy.config import CacheMode, DataFormat, update_config
from nflreadpy.downloader import get_downloader

NFLVERSE_TYPE = "play by play data"
NFLVERSE_TIMESTAMP = "2026-08-13 08:26:02 EDT"
NFLVERSE_METADATA = {
    "nflverse_type": NFLVERSE_TYPE,
    "nflverse_timestamp": NFLVERSE_TIMESTAMP,
}


def make_parquet(metadata=None, season=2025):
    """Create a small parquet file in memory, optionally with key-value metadata."""
    if metadata is not None and not hasattr(pl, "read_parquet_metadata"):
        pytest.skip("Polars version has no parquet key-value metadata support")

    df = pl.DataFrame(
        {
            "season": [season, season, season],
            "play_id": [1, 2, 3],
            "roof": ["dome", "outdoors", "unknown"],
            "team_abbr": ["KC", "PHI", "OAK"],
        }
    )
    buffer = io.BytesIO()
    if metadata is None:
        df.write_parquet(buffer)
    else:
        df.write_parquet(buffer, metadata=metadata)
    return buffer.getvalue()


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, content):
        self.content = content
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        return None


class FakeSession:
    """Serves one file, or a dict of file name to content, and records the URLs."""

    def __init__(self, monkeypatch, content):
        self.content = content
        self.calls = []
        monkeypatch.setattr(get_downloader().session, "get", self.get)

    def get(self, url, **kwargs):
        self.calls.append(url)
        if isinstance(self.content, dict):
            return FakeResponse(self.content[url.rsplit("/", 1)[-1]])
        return FakeResponse(self.content)


class TestReadFileMetadata:
    """Test reading key-value metadata from parquet files."""

    def test_keeps_only_nflverse_keys(self):
        """Test that only the nflverse entries are returned."""
        content = make_parquet({**NFLVERSE_METADATA, "other": "value"})
        assert nfl_metadata.read_file_metadata(content) == NFLVERSE_METADATA

    def test_reads_from_path(self, tmp_path):
        """Test reading metadata from a file on disk."""
        file_path = tmp_path / "play_by_play_2025.parquet"
        file_path.write_bytes(make_parquet(NFLVERSE_METADATA))
        assert nfl_metadata.read_file_metadata(file_path) == NFLVERSE_METADATA

    def test_file_without_metadata(self):
        """Test that files saved without metadata return an empty dict."""
        assert nfl_metadata.read_file_metadata(make_parquet()) == {}

    def test_invalid_file(self):
        """Test that unreadable content returns an empty dict."""
        assert nfl_metadata.read_file_metadata(b"not a parquet file") == {}

    @pytest.mark.parametrize("cache_mode", list(CacheMode))
    def test_old_polars_version(self, monkeypatch, cache_mode):
        """Test that older Polars versions load silently, and get_metadata() warns."""
        monkeypatch.setattr(pl, "__version__", "1.29.0")
        monkeypatch.delattr(pl, "read_parquet_metadata", raising=False)
        FakeSession(monkeypatch, make_parquet())
        update_config(cache_mode=cache_mode)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            df = nfl.load_pbp([2024, 2025])

        with pytest.warns(UserWarning, match="requires Polars 1.30"):
            assert nfl.get_metadata(df) == {}

    @pytest.mark.parametrize("version", ["1.30.0", "1.100.0", "2.0.0-beta.1"])
    def test_no_version_warning_for_newer_polars(self, monkeypatch, version):
        """Test that a failed read in newer Polars doesn't blame the version."""
        monkeypatch.setattr(pl, "__version__", version)
        monkeypatch.delattr(pl, "read_parquet_metadata", raising=False)
        FakeSession(monkeypatch, make_parquet())

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert nfl.get_metadata(nfl.load_pbp(2025)) == {}


class TestGetMetadata:
    """Test metadata stored on DataFrames."""

    def test_unknown_frame(self):
        """Test that a DataFrame not loaded by nflreadpy has no metadata."""
        assert nfl.get_metadata(pl.DataFrame({"a": [1]})) == {}

    def test_attach_and_get(self):
        """Test that attached metadata is returned as a copy."""
        df = pl.DataFrame({"a": [1]})
        assert nfl_metadata.attach_metadata(df, NFLVERSE_METADATA) is df

        result = nfl.get_metadata(df)
        assert result == NFLVERSE_METADATA

        result["nflverse_type"] = "changed"
        assert nfl.get_metadata(df) == NFLVERSE_METADATA

    def test_empty_metadata_removes_entry(self):
        """Test that attaching empty metadata clears earlier metadata."""
        df = pl.DataFrame({"a": [1]})
        nfl_metadata.attach_metadata(df, NFLVERSE_METADATA)
        nfl_metadata.attach_metadata(df, {})
        assert nfl.get_metadata(df) == {}

    def test_copy_metadata(self):
        """Test copying metadata to a frame built from another frame."""
        source = pl.DataFrame({"a": [1, 2]})
        nfl_metadata.attach_metadata(source, NFLVERSE_METADATA)

        target = source.filter(pl.col("a") > 1)
        assert nfl_metadata.copy_metadata(source, target) is target
        assert nfl.get_metadata(target) == NFLVERSE_METADATA

    def test_copy_metadata_from_frame_without_metadata(self):
        """Test that copying from a frame without metadata leaves none."""
        target = pl.DataFrame({"a": [1]})
        nfl_metadata.attach_metadata(target, NFLVERSE_METADATA)
        nfl_metadata.copy_metadata(pl.DataFrame({"a": [1]}), target)
        assert nfl.get_metadata(target) == {}

    def test_new_frames_have_no_metadata(self):
        """Test that frames created by Polars operations have no metadata."""
        df = pl.DataFrame({"a": [1, 2]})
        nfl_metadata.attach_metadata(df, NFLVERSE_METADATA)
        assert nfl.get_metadata(df.filter(pl.col("a") > 1)) == {}


class TestDownloaderMetadata:
    """Test metadata handling in the downloader with a fake HTTP session."""

    def test_download_attaches_metadata(self, monkeypatch):
        """Test that the metadata of a downloaded parquet file is available."""
        FakeSession(monkeypatch, make_parquet(NFLVERSE_METADATA))
        df = get_downloader().download("nflverse-data", "pbp/play_by_play_2025")
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 3
        assert nfl.get_metadata(df) == NFLVERSE_METADATA

    def test_load_pbp_returns_metadata(self, monkeypatch):
        """Test that metadata is available on the frame load_pbp returns."""
        session = FakeSession(monkeypatch, make_parquet(NFLVERSE_METADATA))
        df = nfl.load_pbp(2025)
        assert session.calls == [
            "https://github.com/nflverse/nflverse-data/releases/download/"
            "pbp/play_by_play_2025.parquet"
        ]
        assert nfl.get_metadata(df) == NFLVERSE_METADATA

    def test_old_file_without_metadata(self, monkeypatch):
        """Test that files saved before the metadata change still load."""
        FakeSession(monkeypatch, make_parquet())
        df = get_downloader().download("nflverse-data", "pbp/play_by_play_1999")
        assert len(df) == 3
        assert nfl.get_metadata(df) == {}

    def test_csv_file_has_no_metadata(self, monkeypatch):
        """Test that csv downloads work and have no metadata."""
        FakeSession(monkeypatch, b"season,play_id\n2025,1\n2025,2\n")
        df = get_downloader().download(
            "dynastyprocess", "db_playerids", format=DataFormat.CSV
        )
        assert len(df) == 2
        assert nfl.get_metadata(df) == {}

    def test_memory_cache_keeps_metadata(self, monkeypatch):
        """Test that data served from the memory cache has metadata."""
        session = FakeSession(monkeypatch, make_parquet(NFLVERSE_METADATA))
        update_config(cache_mode=CacheMode.MEMORY)

        first = get_downloader().download("nflverse-data", "pbp/play_by_play_2025")
        second = get_downloader().download("nflverse-data", "pbp/play_by_play_2025")

        assert len(session.calls) == 1
        assert nfl.get_metadata(first) == NFLVERSE_METADATA
        assert nfl.get_metadata(second) == NFLVERSE_METADATA

    def test_filesystem_cache_keeps_metadata(self, monkeypatch, tmp_path):
        """Test that the metadata survives the parquet cache on disk."""
        session = FakeSession(monkeypatch, make_parquet(NFLVERSE_METADATA))
        update_config(cache_mode=CacheMode.FILESYSTEM, cache_dir=tmp_path)

        first = get_downloader().download("nflverse-data", "pbp/play_by_play_2025")
        second = get_downloader().download("nflverse-data", "pbp/play_by_play_2025")

        assert len(session.calls) == 1
        assert len(list(tmp_path.glob("*.parquet"))) == 1
        assert second is not first
        assert second.equals(first)
        assert nfl.get_metadata(first) == NFLVERSE_METADATA
        assert nfl.get_metadata(second) == NFLVERSE_METADATA

    def test_filesystem_cache_without_metadata(self, monkeypatch, tmp_path):
        """Test the cache on disk for files without metadata."""
        session = FakeSession(monkeypatch, make_parquet())
        update_config(cache_mode=CacheMode.FILESYSTEM, cache_dir=tmp_path)

        get_downloader().download("nflverse-data", "pbp/play_by_play_1999")
        second = get_downloader().download("nflverse-data", "pbp/play_by_play_1999")

        assert len(session.calls) == 1
        assert len(second) == 3
        assert nfl.get_metadata(second) == {}


class TestLoaderMetadata:
    """Test that load functions keep metadata when they build a new frame."""

    def test_multiple_seasons_use_last_file(self, monkeypatch):
        """Test that combined seasons carry the metadata of the last file."""
        older = {**NFLVERSE_METADATA, "nflverse_timestamp": "2026-08-13 08:26:18 EDT"}
        FakeSession(
            monkeypatch,
            {
                "play_by_play_2024.parquet": make_parquet(older, season=2024),
                "play_by_play_2025.parquet": make_parquet(NFLVERSE_METADATA),
            },
        )
        df = nfl.load_pbp([2024, 2025])
        assert len(df) == 6
        assert nfl.get_metadata(df) == NFLVERSE_METADATA

    def test_season_filter_keeps_metadata(self, monkeypatch):
        """Test loaders that filter one file by season."""
        FakeSession(monkeypatch, make_parquet(NFLVERSE_METADATA))
        df = nfl.load_draft_picks(2025)
        assert len(df) == 3
        assert nfl.get_metadata(df) == NFLVERSE_METADATA

    @pytest.mark.parametrize(("current", "n_teams"), [(True, 2), (False, 3)])
    def test_load_teams_keeps_metadata(self, monkeypatch, current, n_teams):
        """Test load_teams, which filters the current teams by default."""
        FakeSession(monkeypatch, make_parquet(NFLVERSE_METADATA))
        df = nfl.load_teams(current=current)
        assert len(df) == n_teams
        assert nfl.get_metadata(df) == NFLVERSE_METADATA

    def test_load_schedules_keeps_metadata(self, monkeypatch):
        """Test load_schedules, which filters and cleans the roof column."""
        FakeSession(monkeypatch, make_parquet(NFLVERSE_METADATA))
        for df in [nfl.load_schedules(), nfl.load_schedules(2025)]:
            assert df["roof"].to_list() == ["dome", "outdoors", None]
            assert nfl.get_metadata(df) == NFLVERSE_METADATA

    def test_multiple_seasons_without_metadata(self, monkeypatch):
        """Test that combined files without metadata still load."""
        FakeSession(monkeypatch, make_parquet())
        df = nfl.load_pbp([2024, 2025])
        assert len(df) == 6
        assert nfl.get_metadata(df) == {}
