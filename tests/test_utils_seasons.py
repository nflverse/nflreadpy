"""Tests for the `seasons` argument of the load functions, without network access."""

import io
import time
from datetime import date

import polars as pl
import pytest
import requests

import nflreadpy as nfl
from nflreadpy import utils_date
from nflreadpy.downloader import get_downloader
from nflreadpy.metadata import attach_metadata, attached_metadata
from nflreadpy.utils_seasons import download_seasons, filter_seasons, resolve_seasons

# Loaders with one file per season: first season, path, and whether the new season
# is the default and allowed before it starts
SEASONAL_LOADERS = [
    (nfl.load_pbp, 1999, "pbp/play_by_play_{}", False, False),
    (nfl.load_player_stats, 1999, "stats_player/stats_player_week_{}", False, False),
    (nfl.load_team_stats, 1999, "stats_team/stats_team_week_{}", False, False),
    (nfl.load_rosters, 1920, "rosters/roster_{}", True, True),
    (nfl.load_rosters_weekly, 2002, "weekly_rosters/roster_weekly_{}", True, True),
    (nfl.load_depth_charts, 2001, "depth_charts/depth_charts_{}", True, True),
    (nfl.load_transactions, 1990, "transactions/transactions_{}", True, True),
    (nfl.load_injuries, 2009, "injuries/injuries_{}", False, True),
    (nfl.load_snap_counts, 2012, "snap_counts/snap_counts_{}", False, False),
    (nfl.load_ftn_charting, 2022, "ftn_charting/ftn_charting_{}", False, False),
    (nfl.load_pfr_advstats, 2018, "pfr_advstats/advstats_week_pass_{}", False, False),
    (nfl.load_ff_opportunity, 2006, "latest-data/ep_weekly_{}", False, False),
]


@pytest.fixture
def paths(monkeypatch):
    """Replace the download and collect the requested paths."""
    paths = []

    def download(repository, path):
        paths.append(path)
        df = pl.DataFrame({"season": [2023, 2024, 2025, 2026]})
        return attach_metadata(df, {"nflverse_type": path})

    monkeypatch.setattr(get_downloader(), "download", download)
    return paths


@pytest.fixture
def offseason(monkeypatch):
    """Set the date to May 2026: roster year 2026, season 2025."""

    class FakeDate(date):
        @classmethod
        def today(cls):
            return cls(2026, 5, 1)

    monkeypatch.setattr(utils_date, "date", FakeDate)


@pytest.mark.usefixtures("offseason")
@pytest.mark.parametrize(
    ("loader", "first", "path", "new_is_default", "new_is_valid"),
    SEASONAL_LOADERS,
    ids=lambda value: getattr(value, "__name__", ""),
)
class TestSeasonalLoaders:
    """Test the season range of each loader with one file per season."""

    def test_default_and_all(
        self, paths, loader, first, path, new_is_default, new_is_valid
    ):
        """Test the current season and all seasons."""
        current = 2026 if new_is_default else 2025
        loader()
        assert paths == [path.format(current)]
        paths.clear()
        loader(True)
        assert paths == [path.format(year) for year in range(first, current + 1)]

    def test_limits(self, paths, loader, first, path, new_is_default, new_is_valid):
        """Test the first and last valid season."""
        last = 2026 if new_is_valid else 2025
        loader([first, last])
        assert paths == [path.format(first), path.format(last)]
        paths.clear()
        for season in (first - 1, last + 1):
            with pytest.raises(ValueError, match=f"between {first} and {last}"):
                loader(season)
        assert paths == []


@pytest.mark.usefixtures("offseason")
@pytest.mark.parametrize(
    "loader",
    [nfl.load_schedules, nfl.load_combine, nfl.load_draft_picks, nfl.load_trades],
)
class TestLoadersWithoutRange:
    """Test the loaders that filter one file and don't check the range."""

    def test_seasons(self, paths, loader):
        """Test that future seasons, such as the next schedule, are available."""
        assert loader()["season"].to_list() == [2023, 2024, 2025, 2026]
        assert loader(None)["season"].to_list() == [2025]
        assert loader(2026)["season"].to_list() == [2026]
        assert loader([2023, 2026])["season"].to_list() == [2023, 2026]
        assert loader(1800).is_empty()

    @pytest.mark.parametrize("seasons", [False, "2024", [2024, None], 2024.5])
    def test_invalid(self, paths, loader, seasons):
        """Test that values other than integers fail."""
        with pytest.raises(ValueError, match="must be an integer"):
            loader(seasons)


class TestResolveSeasons:
    """Test resolve_seasons function."""

    @pytest.mark.parametrize(
        ("seasons", "expected"),
        [
            (None, [2025]),
            (True, [2023, 2024, 2025]),
            (2024, [2024]),
            ([2025, 2023], [2025, 2023]),
            (range(2023, 2025), [2023, 2024]),
            (pl.Series([2023, 2024]), [2023, 2024]),
            ([], []),
        ],
    )
    def test_valid(self, seasons, expected):
        """Test the supported types."""
        assert resolve_seasons(seasons, 2025, min_season=2023) == expected

    @pytest.mark.parametrize("seasons", [2022, 2026, False, [True], "2024", 2024.0])
    def test_invalid(self, seasons):
        """Test that the error names the valid range."""
        with pytest.raises(ValueError, match="between 2023 and 2025"):
            resolve_seasons(seasons, 2025, min_season=2023)


def test_download_seasons_combines_files(paths):
    """Test that the metadata of the last file is kept."""
    df = download_seasons("nflverse-data", "x_{season}", [2023, 2024])
    assert df.height == 8
    assert attached_metadata(df) == {"nflverse_type": "x_2024"}


def test_download_seasons_empty(paths):
    """Test the error message without seasons."""
    with pytest.raises(ValueError, match="at least one season"):
        nfl.load_pbp([])
    assert paths == []


def test_filter_seasons_keeps_metadata():
    """Test that the filtered frame has the metadata."""
    df = attach_metadata(pl.DataFrame({"season": [2023, 2024]}), {"nflverse_type": "x"})
    filtered = filter_seasons(df, [2024])
    assert filtered["season"].to_list() == [2024]
    assert attached_metadata(filtered) == {"nflverse_type": "x"}


@pytest.fixture
def serve_seasons(monkeypatch):
    """Return a function that sets failures by season, and records the requests."""

    def set_failures(failures):
        requested = []

        def send(self, request, **kwargs):
            season = int(request.url.removesuffix(".parquet")[-4:])
            requested.append(season)
            failure = failures.get(season, 200)
            if isinstance(failure, Exception):
                raise failure
            buffer = io.BytesIO()
            pl.DataFrame({"season": [season]}).write_parquet(buffer)
            response = requests.Response()
            response.status_code = failure
            response.url = request.url
            response.raw = io.BytesIO(buffer.getvalue())
            return response

        monkeypatch.setattr(time, "sleep", lambda delay: None)
        monkeypatch.setattr(requests.Session, "send", send)
        return requested

    return set_failures


@pytest.mark.usefixtures("offseason")
@pytest.mark.parametrize("loader", [nfl.load_player_stats, nfl.load_team_stats])
class TestMissingStats:
    """Test the stats loaders if a file is missing. The current season is 2025."""

    def test_all_seasons(self, serve_seasons, loader):
        """Test that the other seasons are returned after the retries."""
        requested = serve_seasons({2025: 404})
        with pytest.warns(
            UserWarning, match="file for 2025 doesn't exist yet: .*_post_2025"
        ) as w:
            df = loader(True, summary_level="post")
        assert df["season"].to_list() == list(range(1999, 2025))
        assert requested.count(2025) == 3
        assert [warning.filename for warning in w] == [__file__]

    def test_default(self, serve_seasons, loader):
        """Test the error if there is nothing else to return."""
        serve_seasons({2025: 404})
        with pytest.raises(
            ConnectionError, match="file for 2025 doesn't exist yet: .*_post_2025"
        ):
            loader(summary_level="post")

    @pytest.mark.parametrize("seasons", [2025, [2025], [2024, 2025]])
    def test_explicit_season(self, serve_seasons, loader, seasons):
        """Test that a missing season is an error if it was requested explicitly."""
        serve_seasons({2025: 404})
        with pytest.raises(ConnectionError, match="Failed to download .*_post_2025"):
            loader(seasons, summary_level="post")

    @pytest.mark.parametrize("seasons", [True, None])
    @pytest.mark.parametrize(
        "failure", [403, 500, requests.exceptions.Timeout("too slow")]
    )
    def test_other_failures(self, serve_seasons, loader, seasons, failure):
        """Test that only HTTP 404 counts as a missing file."""
        serve_seasons({2025: failure})
        with pytest.raises(ConnectionError, match="Failed to download"):
            loader(seasons, summary_level="post")

    def test_older_season(self, serve_seasons, loader):
        """Test that a missing file of an older season is an error."""
        serve_seasons({2024: 404, 2025: 404})
        with pytest.raises(ConnectionError, match="Failed to download .*_post_2024"):
            loader(True, summary_level="post")


@pytest.mark.usefixtures("offseason")
def test_missing_file_other_loaders(serve_seasons):
    """Test that the other loaders still fail."""
    serve_seasons({2025: 404})
    with pytest.raises(ConnectionError, match="Failed to download"):
        nfl.load_pbp(True)
