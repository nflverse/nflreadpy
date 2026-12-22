"""Tests for the name cleaning functions."""

import warnings

import polars as pl
import pytest

import nflreadpy as nfl

NAMES = [
    "PIE",
    "LAR",
    "PIT",
    "CRD",
    "OAK",
    "CLV",
    "AZ",
    "Niners",
    "49ers",
    "San Diego Chargers",
    "Oakland Raiders",
    "St Louis Rams",
]
CURRENT = "PIE LA PIT ARI LV CLE ARI SF SF LAC LV LA".split()
NO_RELOCATION = "PIE LA PIT ARI OAK CLE ARI SF SF SD OAK STL".split()

ignore_non_matches = pytest.mark.filterwarnings("ignore:Abbreviations not found")


@ignore_non_matches
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, CURRENT),
        ({"keep_non_matches": False}, [None, *CURRENT[1:]]),
        ({"current_location": False}, NO_RELOCATION),
    ],
)
def test_clean_team_abbrs(kwargs, expected):
    """Lists and Series give the same abbreviations as nflreadr."""
    assert nfl.clean_team_abbrs(NAMES, **kwargs) == expected

    result = nfl.clean_team_abbrs(pl.Series("team", NAMES), **kwargs)
    assert isinstance(result, pl.Series)
    assert result.name == "team"
    assert result.to_list() == expected


def test_single_string():
    """A string gives a string, also if it contains spaces."""
    assert nfl.clean_team_abbrs("San Diego Chargers") == "LAC"
    assert nfl.clean_team_abbrs("San Diego Chargers", current_location=False) == "SD"


@ignore_non_matches
def test_non_matches_keep_their_spelling():
    """Names without a match are returned unchanged or as `None`."""
    assert nfl.clean_team_abbrs("Pie") == "Pie"
    assert nfl.clean_team_abbrs("Pie", keep_non_matches=False) is None


def test_missing_and_empty_values():
    """Missing values stay missing without a warning, empty input stays empty."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert nfl.clean_team_abbrs(["LAR", None]) == ["LA", None]
        assert nfl.clean_team_abbrs([]) == []
        assert nfl.clean_team_abbrs(pl.Series([], dtype=pl.Utf8)).is_empty()


def test_data_frame_columns():
    """The function works on columns, including categorical ones."""
    df = pl.DataFrame({"team": ["LAR", "OAK"]})
    assert df.with_columns(nfl.clean_team_abbrs(df["team"]))["team"].to_list() == [
        "LA",
        "LV",
    ]
    categorical = df["team"].cast(pl.Categorical)
    assert nfl.clean_team_abbrs(categorical).to_list() == ["LA", "LV"]


def test_non_matches_warn_if_verbose():
    """The warning about names without a match depends on `verbose`."""
    nfl.config.update_config(verbose=True)
    with pytest.warns(UserWarning, match=r"`team_abbr_mapping\(\)`: PIE$"):
        nfl.clean_team_abbrs(["PIE", "KC", "PIE"])
    with pytest.warns(UserWarning, match=r"`team_abbr_mapping_norelocate\(\)`: PIE$"):
        nfl.clean_team_abbrs("PIE", current_location=False)

    nfl.config.update_config(verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nfl.clean_team_abbrs("PIE")


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((1,), "`abbr` must be"),
        (([1, "KC"],), "values of `abbr`"),
        ((pl.Series([1, 2]),), "Series of strings"),
        (("KC", "yes"), "`current_location`"),
        (("KC", True, "yes"), "`keep_non_matches`"),
    ],
)
def test_invalid_arguments_raise(args, match):
    """Invalid argument types raise TypeError."""
    with pytest.raises(TypeError, match=match):
        nfl.clean_team_abbrs(*args)
