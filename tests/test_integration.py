"""Integration tests for all nflreadpy functions."""

import importlib
import pkgutil
import re

import polars as pl
import pytest

import nflreadpy as nfl
from nflreadpy.downloader import get_downloader
from nflreadpy.metadata import attach_metadata, attached_metadata


class TestSeasonsArgument:
    """Test loaders that filter one file with all seasons."""

    @pytest.mark.parametrize("loader", [nfl.load_trades, nfl.load_nextgen_stats])
    @pytest.mark.parametrize(
        ("args", "expected"),
        [
            ([], [2016, 2023, 2024]),
            ([True], [2016, 2023, 2024]),
            ([2023], [2023]),
            ([[2016, 2024]], [2016, 2024]),
            ([None], [2024]),
        ],
    )
    def test_seasons(self, monkeypatch, loader, args, expected):
        """Test that all seasons are the default and others are filtered."""
        data = pl.DataFrame({"season": [2016, 2023, 2024]})
        monkeypatch.setattr(get_downloader(), "download", lambda *args, **kwargs: data)
        module = importlib.import_module(loader.__module__)
        monkeypatch.setattr(module, "get_current_season", lambda: 2024)

        assert loader(*args)["season"].to_list() == expected


def test_load_schedules_roof(monkeypatch):
    """Test that only valid roof values are kept, like in nflreadr."""
    valid = ["closed", "dome", "outdoors", "open", "retractable"]
    data = pl.DataFrame({"season": 2025, "roof": [*valid, "", "unknown", None]})
    monkeypatch.setattr(get_downloader(), "download", lambda *args: data)
    assert nfl.load_schedules()["roof"].to_list() == [*valid, None, None, None]


class TestEspnQbr:
    """Test load_espn_qbr function with a fake download."""

    @pytest.fixture(autouse=True)
    def paths(self, monkeypatch):
        """Replace the download and collect the requested paths."""
        paths = []

        def download(repository, path):
            paths.append(path)
            return pl.DataFrame({"season": [2006, 2023, 2024]})

        monkeypatch.setattr(get_downloader(), "download", download)
        module = importlib.import_module("nflreadpy.load_espn_qbr")
        monkeypatch.setattr(module, "get_current_season", lambda: 2024)
        return paths

    @pytest.mark.parametrize(
        ("args", "expected"),
        [
            ([], [2024]),
            ([None], [2024]),
            ([True], [2006, 2023, 2024]),
            ([2023], [2023]),
            ([[2006, 2024]], [2006, 2024]),
        ],
    )
    def test_seasons(self, args, expected):
        """Test that the current season is the default and others are filtered."""
        assert nfl.load_espn_qbr(*args)["season"].to_list() == expected

    def test_summary_type(self, paths):
        """Test that each summary type loads its own file, season by default."""
        nfl.load_espn_qbr()
        nfl.load_espn_qbr(summary_type="season")
        nfl.load_espn_qbr(summary_type="week")
        season, week = "espn_data/qbr_season_level", "espn_data/qbr_week_level"
        assert paths == [season, season, week]

    @pytest.mark.parametrize("seasons", [2005, 2025, [2024, 2005], "2024"])
    def test_invalid_season(self, paths, seasons):
        """Test that invalid seasons fail before the download."""
        with pytest.raises(ValueError, match="between 2006 and 2024"):
            nfl.load_espn_qbr(seasons)
        assert paths == []

    def test_invalid_summary_type(self, paths):
        """Test that an invalid summary type fails before the download."""
        with pytest.raises(ValueError, match="summary_type"):
            nfl.load_espn_qbr(summary_type="weekly")
        assert paths == []


class TestParticipationWithPbp:
    """Test load_participation(include_pbp=True) with fake downloads."""

    @pytest.fixture(autouse=True)
    def paths(self, monkeypatch):
        """Replace the download and collect the requested paths."""
        paths = []

        def download(repository, path):
            paths.append(path)
            season = int(path[-4:])
            game = f"{season}_01_A_B"
            if path.startswith("pbp/"):
                return pl.DataFrame(
                    {
                        "play_id": [1.0, 2.0, 4.0],
                        "game_id": [game] * 3,
                        "old_game_id": ["pbp"] * 3,
                        "desc": ["one", "two", "four"],
                    }
                )
            # play_id is an integer before 2023
            dtype = pl.Int32 if season < 2023 else pl.Float64
            df = pl.DataFrame(
                {
                    "nflverse_game_id": [game] * 3,
                    "old_game_id": ["participation"] * 3,
                    "play_id": pl.Series([3, 2, 1], dtype=dtype),
                    "n_offense": [13, 12, 11],
                }
            )
            return attach_metadata(
                df, {"nflverse_type": "x", "nflverse_timestamp": str(season)}
            )

        monkeypatch.setattr(get_downloader(), "download", download)
        module = importlib.import_module("nflreadpy.load_participation")
        monkeypatch.setattr(module, "get_current_week", lambda **kwargs: 22)
        monkeypatch.setattr(module, "get_current_season", lambda: 2024)
        return paths

    def test_default_does_not_load_pbp(self, paths):
        """Test that pbp is only loaded on request."""
        df = nfl.load_participation(2024)
        assert paths == ["pbp_participation/pbp_participation_2024"]
        assert "desc" not in df.columns

    @pytest.mark.parametrize("seasons", [2022, 2023, [2022, 2023]])
    def test_include_pbp(self, seasons):
        """Test that plays in both datasets are joined and sorted."""
        df = nfl.load_participation(seasons, include_pbp=True)
        years = seasons if isinstance(seasons, list) else [seasons]
        n = len(years)
        expected = pl.DataFrame(
            {
                "nflverse_game_id": [f"{y}_01_A_B" for y in years for _ in range(2)],
                "play_id": [1.0, 2.0] * n,
                "n_offense": [11, 12] * n,
                "old_game_id": ["pbp"] * 2 * n,
                "desc": ["one", "two"] * n,
            }
        )
        assert df.equals(expected)
        assert df.columns == expected.columns

    def test_metadata(self):
        """Test that the type is replaced and the timestamp is kept."""
        df = nfl.load_participation(2024, include_pbp=True)
        assert attached_metadata(df) == {
            "nflverse_type": "play-by-play participation",
            "nflverse_timestamp": "2024",
        }


class TestImports:
    """Test that all functions can be imported successfully."""

    @pytest.mark.parametrize("export", nfl.__all__)
    def test_all_exports(self, export):
        """Test that everything in `__all__` is available."""
        assert callable(getattr(nfl, export))

    def test_all_load_functions_are_exported(self):
        """Test that every load function of the package is in `__all__`."""
        load_functions = {
            name
            for module in pkgutil.iter_modules(nfl.__path__)
            for name in vars(importlib.import_module(f"nflreadpy.{module.name}"))
            if name.startswith("load_")
        }
        assert load_functions
        assert load_functions <= set(nfl.__all__)


class TestUtilityFunctions:
    """Test utility functions."""

    def test_get_current_season(self):
        """Test get_current_season function."""
        season = nfl.get_current_season()
        assert isinstance(season, int)
        assert 2025 <= season <= 2100  # Reasonable bounds

    def test_get_current_week_by_date(self):
        """Test get_current_week based on the date."""
        week = nfl.get_current_week(use_date=True)
        assert isinstance(week, int)
        assert 1 <= week <= 22  # Reasonable bounds for NFL weeks

    @pytest.mark.network
    def test_get_current_week_by_schedule(self):
        """Test get_current_week based on the schedule."""
        week = nfl.get_current_week(use_date=False, roster=True)
        assert isinstance(week, int)
        assert 1 <= week <= 22  # Reasonable bounds for NFL weeks

    def test_clear_cache(self):
        """Test clear_cache function."""
        # Should not raise an exception
        nfl.clear_cache()


@pytest.mark.network
class TestStaticDataLoaders:
    """Test loaders that don't require season parameters."""

    @pytest.mark.parametrize("current", [None, True, False])
    def test_load_teams_current(self, monkeypatch, current):
        """Filter aliases by default without changing the downloaded data."""
        teams = pl.DataFrame(
            {"team_abbr": ["LA", "STL", "LAR", "LV", "OAK"], "color": range(5)}
        )
        monkeypatch.setattr(get_downloader(), "download", lambda *args: teams)

        result = (
            nfl.load_teams() if current is None else nfl.load_teams(current=current)
        )
        expected = teams if current is False else teams[[0, 3]]
        assert result.equals(expected)
        # A filtered call must not discard historical rows for subsequent callers.
        assert nfl.load_teams(current=False).equals(teams)

    def test_load_teams(self):
        """Test load_teams function."""
        df = nfl.load_teams()
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0
        # Includes current teams and any league/conference entries.
        assert len(df) >= 32

    def test_load_players(self):
        """Test load_players function."""
        df = nfl.load_players()
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0

    def test_load_trades(self):
        """Test load_trades function."""
        df = nfl.load_trades()
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0

    def test_load_transactions(self):
        """Test load_transactions with the first and a recent season."""
        df = nfl.load_transactions([1990, 2025])
        assert isinstance(df, pl.DataFrame)
        assert df["season"].unique().sort().to_list() == [1990, 2025]
        assert df.schema["date"] == pl.Date
        assert df["esb_id"].null_count() == 0

    def test_load_contracts(self):
        """Test load_contracts function."""
        df = nfl.load_contracts()
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_ff_playerids(self):
        """Test load_ff_playerids function."""
        df = nfl.load_ff_playerids()
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0
        ids = [column for column in df.columns if column.endswith("_id")]
        assert {df.schema[column] for column in ids} == {pl.String}
        assert df.schema["birthdate"] == pl.Date

    def test_load_ff_rankings_draft(self):
        """Test load_ff_rankings with draft type."""
        df = nfl.load_ff_rankings("draft")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0
        assert df.schema["id"] == pl.String
        assert df.schema["scrape_date"] == pl.Date
        numbers = ["best", "worst", "rank_delta", "player_owned_avg"]
        # These have no values since August 2024
        numbers += ["player_owned_espn", "player_owned_yahoo"]
        assert {df.schema[column] for column in numbers} == {pl.Float64}

    def test_load_ff_rankings_week(self):
        """Test load_ff_rankings with week type."""
        df = nfl.load_ff_rankings("week")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0
        assert df.schema["fantasypros_id"] == pl.String
        assert df.schema["scrape_date"] == pl.Date
        assert df.schema["best"] == df.schema["worst"] == pl.Float64

    def test_load_ff_rankings_all(self):
        """Test load_ff_rankings with all type."""
        df = nfl.load_ff_rankings("all")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0


class TestDatasets:
    """Test the datasets that come with the package."""

    def test_team_abbr_mappings(self):
        """Test team_abbr_mappings."""
        df1 = nfl.team_abbr_mapping()
        df2 = nfl.team_abbr_mapping_norelocate()
        assert isinstance(df1, pl.DataFrame)
        assert isinstance(df2, pl.DataFrame)
        assert len(df1) > 0
        assert len(df2) > 0
        assert len(df1) >= 143
        assert len(df2) >= 149
        # Map to 32 teams + AFC, NFC, NFL
        assert df1.select("value").n_unique() == 35
        # Map to 32 teams + AFC, NFC, NFL + SD, STL, OAK
        assert df2.select("value").n_unique() == 38

    def test_player_name_mapping(self):
        """Test player_name_mapping."""
        df = nfl.player_name_mapping()
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0
        assert len(df) >= 148


@pytest.mark.network
class TestSeasonalDataLoaders:
    """Test loaders that require season parameters."""

    def test_load_pbp_2024_season(self):
        """Test load_pbp with 2024 season."""
        df = nfl.load_pbp(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0

    def test_load_rosters_2024_season(self):
        """Test load_rosters with 2024 season."""
        df = nfl.load_rosters(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0

    def test_load_schedules_2024_season(self):
        """Test load_schedules with 2024 season."""
        df = nfl.load_schedules(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0

    def test_load_player_stats_2024_season(self):
        """Test load_player_stats with 2024 season."""
        df = nfl.load_player_stats(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0

    def test_load_player_stats_multiple_seasons(self):
        """Test load_pbp with multiple seasons."""
        df = nfl.load_player_stats([2022, 2023])
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0

    def test_load_team_stats_2024_season(self):
        """Test load_team_stats with 2024 season."""
        df = nfl.load_team_stats(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0

    def test_load_injuries_specific_season(self):
        """Test load_injuries with current season."""
        df = nfl.load_injuries(2023)
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0

    def test_load_depth_charts_2024_season(self):
        """Test load_depth_charts with 2024 season."""
        df = nfl.load_depth_charts(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_snap_counts_2024_season(self):
        """Test load_snap_counts with 2024 season."""
        df = nfl.load_snap_counts(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_nextgen_stats_2024_season(self):
        """Test load_nextgen_stats with 2024 season."""
        df = nfl.load_nextgen_stats(2024, "passing")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    @pytest.mark.parametrize("summary_type", ["season", "week"])
    def test_load_espn_qbr_2024_season(self, summary_type):
        """Test load_espn_qbr with 2024 season."""
        df = nfl.load_espn_qbr(2024, summary_type)
        assert df["season"].unique().to_list() == [2024]
        assert "qbr_total" in df.columns

    def test_load_officials_2024_season(self):
        """Test load_officials with 2024 season."""
        df = nfl.load_officials(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_officials_2001_season(self):
        """Test load_officials with 2001, the first season."""
        df = nfl.load_officials(2001)
        assert df["season"].unique().to_list() == [2001]

    def test_load_participation_2024_season(self):
        """Test load_participation with 2024 season."""
        df = nfl.load_participation(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_participation_include_pbp(self):
        """Test load_participation joined with pbp for both types of play_id."""
        df = nfl.load_participation([2022, 2024], include_pbp=True)
        assert df["season"].unique().sort().to_list() == [2022, 2024]
        assert {"offense_personnel", "epa"} <= set(df.columns)
        assert not df.select("nflverse_game_id", "play_id").is_duplicated().any()

    def test_load_draft_picks_2024_season(self):
        """Test load_draft_picks with 2024 season."""
        df = nfl.load_draft_picks(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_ftn_charting_2024_season(self):
        """Test load_ftn_charting with 2024 season."""
        df = nfl.load_ftn_charting(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_rosters_weekly_2024_season(self):
        """Test load_rosters_weekly with 2024 season."""
        df = nfl.load_rosters_weekly(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_combine_2024_season(self):
        """Test load_combine with 2024 season."""
        df = nfl.load_combine(2024)
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_pfr_advstats_week_pass(self):
        """Test load_pfr_advstats with weekly passing stats."""
        df = nfl.load_pfr_advstats(2023, stat_type="pass", summary_level="week")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_pfr_advstats_season_pass(self):
        """Test load_pfr_advstats with season-level passing stats."""
        df = nfl.load_pfr_advstats(2023, stat_type="pass", summary_level="season")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_pfr_advstats_week_def(self):
        """Test load_pfr_advstats with weekly defensive stats."""
        df = nfl.load_pfr_advstats(2023, stat_type="def", summary_level="week")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_ff_opportunity_2024_season_week(self):
        """Test load_ff_opportunity week with specific season."""
        df = nfl.load_ff_opportunity(2024, stat_type="weekly")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_ff_opportunity_2024_season_pbp_rush(self):
        """Test load_ff_opportunity pbp_rush with specific season."""
        df = nfl.load_ff_opportunity(2024, stat_type="pbp_rush")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_ff_opportunity_2024_season_pbp_pass(self):
        """Test load_ff_opportunity pbp_pass with specific season."""
        df = nfl.load_ff_opportunity(2024, stat_type="pbp_pass")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0


class TestErrorHandling:
    """Test error handling for invalid inputs."""

    def test_load_pbp_invalid_season(self):
        """Test load_pbp with invalid season."""
        with pytest.raises(ValueError):
            nfl.load_pbp(1990)  # Too early

        with pytest.raises(ValueError):
            nfl.load_pbp(2100)  # Too far in future

    def test_load_pbp_invalid_type(self):
        """Test load_pbp with invalid type."""
        with pytest.raises((ValueError, TypeError)):
            nfl.load_pbp("invalid")

    def test_load_ff_rankings_invalid_type(self):
        """Test load_ff_rankings with invalid type."""
        with pytest.raises(ValueError):
            nfl.load_ff_rankings("invalid")

    def test_load_ff_opportunity_invalid_season(self):
        """Test load_ff_opportunity with invalid season."""
        with pytest.raises(ValueError):
            nfl.load_ff_opportunity(2005)  # Too early

    def test_load_ff_opportunity_invalid_stat_type(self):
        """Test load_ff_opportunity with invalid stat_type."""
        with pytest.raises(ValueError):
            nfl.load_ff_opportunity(2023, stat_type="invalid")

    def test_load_ff_opportunity_invalid_model_version(self):
        """Test load_ff_opportunity with invalid model_version."""
        with pytest.raises(ValueError):
            nfl.load_ff_opportunity(2023, model_version="invalid")

    def test_load_pfr_advstats_invalid_season(self):
        """Test load_pfr_advstats with invalid season."""
        with pytest.raises(ValueError):
            nfl.load_pfr_advstats(2017, summary_level="season")

    def test_load_pfr_advstats_invalid_stat_type(self):
        """Test load_pfr_advstats with invalid stat_type."""
        with pytest.raises(ValueError):
            nfl.load_pfr_advstats(2023, stat_type="invalid")

    def test_load_pfr_advstats_invalid_summary_level(self):
        """Test load_pfr_advstats with invalid summary_level."""
        with pytest.raises(ValueError):
            nfl.load_pfr_advstats(2023, summary_level="invalid")


@pytest.mark.network
class TestDataQuality:
    """Test basic data quality for a subset of functions."""

    def test_teams_data_structure(self):
        """Test that teams data has expected structure."""
        df = nfl.load_teams()
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0
        # Should have some basic columns (exact names may vary)
        assert len(df.columns) > 5

    def test_pbp_data_structure(self):
        """Test that PBP data has expected structure for a recent season."""
        df = nfl.load_pbp(2023)
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0
        # Should have many columns for PBP data
        assert len(df.columns) > 50

    def test_schedules_data_structure(self):
        """Test that schedules data has expected structure."""
        df = nfl.load_schedules(2023)
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0
        # Should have ~272 games per season (17 weeks * 16 games + playoffs)
        assert len(df) > 250


@pytest.mark.network
class TestMetadata:
    """Test the nflverse metadata stored in the parquet files."""

    @pytest.mark.skipif(
        not hasattr(pl, "read_parquet_metadata"), reason="Requires Polars 1.30"
    )
    def test_load_pbp_2025_metadata(self):
        """Test that the 2025 pbp file has the nflverse metadata."""
        df = nfl.load_pbp(2025)
        metadata = nfl.get_metadata(df)
        assert metadata["nflverse_type"] == "play by play data"
        # Stored in America/Toronto time, e.g. "2026-08-13 08:26:02 EDT"
        assert re.fullmatch(
            r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} E[SD]T",
            metadata["nflverse_timestamp"],
        )
