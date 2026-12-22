"""Integration tests for all nflreadpy functions."""

import importlib
import pkgutil

import polars as pl
import pytest

import nflreadpy as nfl
from nflreadpy.downloader import get_downloader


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


class TestNflverseGameId:
    """Test nflverse_game_id function."""

    def test_scalar_input(self):
        """Scalar arguments return a single game ID string."""
        assert nfl.nflverse_game_id(2022, 2, "LAC", "KC") == "2022_02_LAC_KC"

    def test_vector_input(self):
        """List arguments return a list of game ID strings."""
        assert nfl.nflverse_game_id(
            [2022, 2022], [2, 13], ["LAC", "LAC"], ["KC", "LV"]
        ) == ["2022_02_LAC_KC", "2022_13_LAC_LV"]

    def test_allows_old_names_and_cleans_abbrs(self):
        """Old team names (SD) are kept as-is; alt abbrs (LAR) are standardized."""
        assert nfl.nflverse_game_id(
            [2022, 2022], [2, 13], ["SD", "LAC"], ["KC", "LAR"]
        ) == ["2022_02_SD_KC", "2022_13_LAC_LA"]

    def test_season_out_of_range_raises(self):
        """Season below 1999 raises ValueError."""
        with pytest.raises(ValueError, match="must be between 1999"):
            nfl.nflverse_game_id(1998, 2, "LAC", "KC")

    def test_week_out_of_range_raises(self):
        """Week above 22 raises ValueError."""
        with pytest.raises(ValueError, match="must be between 1 and"):
            nfl.nflverse_game_id(2022, 30, "LAC", "KC")

    def test_invalid_away_raises(self):
        """Invalid away abbreviation raises ValueError."""
        with pytest.raises(ValueError, match="Invalid `away`"):
            nfl.nflverse_game_id(2022, 2, ["LACC", "LACC"], "KC")

    def test_invalid_home_raises(self):
        """Invalid home abbreviation raises ValueError."""
        with pytest.raises(ValueError, match="Invalid `home`"):
            nfl.nflverse_game_id(2022, 2, "LAC", ["KKC", "KKC"])

    def test_mismatched_length_warns(self):
        """Argument lengths that aren't 1 or the max length emit a warning."""
        with pytest.warns(UserWarning, match="Arguments should be of length one"):
            nfl.nflverse_game_id(2022, 2, ["LAC", "LAC"], ["KC", "KC", "KC"])

    def test_series_input(self):
        """Data frame columns return a Series that can be added as a column."""
        df = pl.DataFrame({"week": [2, 13], "away": ["LAC", "SD"], "home": "KC"})
        result = nfl.nflverse_game_id(2022, df["week"], df["away"], df["home"])
        assert isinstance(result, pl.Series)
        assert df.with_columns(result)["game_id"].to_list() == [
            "2022_02_LAC_KC",
            "2022_13_SD_KC",
        ]

    def test_empty_input(self):
        """Empty arguments give no game IDs."""
        assert nfl.nflverse_game_id(2022, 2, [], []) == []
        empty = pl.Series([], dtype=pl.String)
        result = nfl.nflverse_game_id(2022, 2, empty, empty)
        assert result.dtype == pl.String
        assert result.is_empty()

    @pytest.mark.parametrize(
        ("args", "match"),
        [
            ((2022.5, 2, "LAC", "KC"), "`season` must be"),
            ((2022, 2.5, "LAC", "KC"), "`week` must be"),
            ((2022, None, "LAC", "KC"), "`week` must be"),
            ((2022, 2, None, "KC"), "Invalid `away`"),
        ],
    )
    def test_fractional_and_missing_values_raise(self, args, match):
        """Fractional numbers and missing values raise ValueError."""
        with pytest.raises(ValueError, match=match):
            nfl.nflverse_game_id(*args)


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

    def test_load_ff_rankings_draft(self):
        """Test load_ff_rankings with draft type."""
        df = nfl.load_ff_rankings("draft")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

    def test_load_ff_rankings_week(self):
        """Test load_ff_rankings with week type."""
        df = nfl.load_ff_rankings("week")
        assert isinstance(df, pl.DataFrame)
        assert len(df) >= 0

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
        assert len(df) >= 136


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
