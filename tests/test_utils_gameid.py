"""Tests for the game ID function."""

import polars as pl
import pytest

import nflreadpy as nfl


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

    @pytest.mark.parametrize("home", [["KC", "KC", "KC"], []])
    def test_mismatched_length_raises(self, home):
        """Arguments with more than one value must have the same length."""
        with pytest.raises(ValueError, match="same length or length 1"):
            nfl.nflverse_game_id(2022, 2, ["LAC", "LAC"], home)

    def test_single_values_are_repeated(self):
        """Single values and lists of length one fit any length."""
        assert nfl.nflverse_game_id([2022], range(1, 3), "LAC", ("KC", "LV")) == [
            "2022_01_LAC_KC",
            "2022_02_LAC_LV",
        ]
        assert nfl.nflverse_game_id([2022], 2, "LAC", "KC") == ["2022_02_LAC_KC"]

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
        empty = pl.Series([], dtype=pl.Utf8)
        result = nfl.nflverse_game_id(2022, 2, empty, empty)
        assert result.dtype == pl.Utf8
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
