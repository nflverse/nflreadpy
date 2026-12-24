"""Tests for the name cleaning functions."""

import warnings

import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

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


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("A.J. Green", "AJ Green"),
        ("Odell Beckham Jr.  ", "Odell Beckham"),
        ("Odell Beckham Jr", "Odell Beckham"),
        ("Steve Smith Sr", "Steve Smith"),
        ("Le'Veon Bell Sr.", "LeVeon Bell"),
        ("Le\u2019Veon Bell", "LeVeon Bell"),
        ("Le\u02bcVeon Bell", "LeVeon Bell"),
        ("Robert Griffin III", "Robert Griffin"),
        ("Will Fuller V", "Will Fuller"),
        ("Trubisky,      Mitch", "Mitchell Trubisky"),
        ("Atwell, Chatarius", "Tutu Atwell"),
        ("LENO JR., CHARLES", "CHARLES LENO"),
        ("Audric Estimé", "Audric Estime"),
        ("Cameron Ward", "Cam Ward"),
        # Like in nflreadr, only one suffix is removed
        ("Henry Ruggs III Jr.", "Henry Ruggs III"),
        ("", ""),
    ],
)
def test_clean_player_names(name, expected):
    """Names are cleaned like in nflreadr."""
    assert nfl.clean_player_names(name) == expected


def test_clean_player_names_options():
    """Each cleaning step can be switched on or off."""
    clean = nfl.clean_player_names
    assert clean("Elliott, Zeke", lowercase=True) == "ezekiel elliott"
    assert clean("Elliott, Zeke", use_name_database=False) == "Zeke Elliott"
    assert clean("Willie Gay, Jr.", convert_lastfirst=False) == "Willie Gay"
    assert clean("José Ramírez", convert_to_ascii=False) == "José Ramírez"
    assert clean("Le\u2019Veon Bell", convert_to_ascii=False) == "LeVeon Bell"


def test_player_name_mapping_keys():
    """Cleaning doesn't change the names in the mapping before the lookup."""
    names = nfl.player_name_mapping()["name"].to_list()
    assert nfl.clean_player_names(names, use_name_database=False) == names


def test_clean_player_names_ascii():
    """Latin letters become ASCII, also if decomposed. Other scripts are kept."""
    names = ["Bjørn Æther", "Łukasz Groß", "Jose\u0301", "Müller–Meyer", "Андрей"]
    expected = ["Bjorn AEther", "Lukasz Gross", "Jose", "Muller-Meyer", "Андрей"]
    assert nfl.clean_player_names(names) == expected


def test_clean_player_names_input_types():
    """Lists and Series keep their form, and missing values stay missing."""
    names = ["A.J. Green", None]
    assert nfl.clean_player_names(names) == ["AJ Green", None]
    assert nfl.clean_player_names([]) == []

    for dtype in (pl.Utf8, pl.Categorical):
        result = nfl.clean_player_names(pl.Series("player", names, dtype=dtype))
        assert_series_equal(result, pl.Series("player", ["AJ Green", None]))


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        ((1,), {}, "`player_name` must be"),
        ((["A", 1],), {}, "values of `player_name`"),
        ((pl.Series([1]),), {}, "Series of strings"),
        (("A",), {"lowercase": "yes"}, "`lowercase`"),
        (("A",), {"convert_to_ascii": None}, "`convert_to_ascii`"),
    ],
)
def test_clean_player_names_invalid_arguments(args, kwargs, match):
    """Invalid argument types raise TypeError."""
    with pytest.raises(TypeError, match=match):
        nfl.clean_player_names(*args, **kwargs)


GAMES = pl.DataFrame(
    {
        "game_id": ["2020_20_TB_GB", "2020_20_BUF_KC", "2020_21_KC_TB"],
        "away_team": ["TB", "BUF", "KC"],
        "away_score": [31, 24, 9],
        "home_team": ["GB", "KC", "TB"],
        "home_score": [26, 38, 31],
        "location": ["Home", None, "Neutral"],
        "result": [-5, 14, 22],
        "spread_line": [3.0, 3.0, None],
    }
)


def test_clean_homeaway():
    """Games become a home and an away row, in the same order as in nflreadr."""
    result = nfl.clean_homeaway(GAMES, invert=["result", "spread_line"])
    expected = pl.DataFrame(
        {
            "game_id": [game_id for game_id in GAMES["game_id"] for _ in range(2)],
            "opponent": ["TB", "GB", "BUF", "KC", "KC", "TB"],
            "opponent_score": [31, 26, 24, 38, 9, 31],
            "team": ["GB", "TB", "KC", "BUF", "TB", "KC"],
            "team_score": [26, 31, 38, 24, 31, 9],
            "location": ["home", "away", "home", "away", "neutral", "neutral"],
            "result": [-5, 5, 14, -14, 22, -22],
            "spread_line": [3.0, -3.0, 3.0, -3.0, None, None],
        }
    )
    assert_frame_equal(result, expected)


def test_clean_homeaway_suffixes():
    """Suffixes work too, `location` is added, and column types may differ."""
    games = pl.DataFrame(
        {
            "team_home": ["GB"],
            "team_away": ["TB"],
            "score_home": [26],
            "score_away": [31.5],
            "homecoming": [1],
        }
    )
    expected = pl.DataFrame(
        {
            "team": ["GB", "TB"],
            "team_opponent": ["TB", "GB"],
            "score": [26.0, -31.5],
            "score_opponent": [31.5, 26.0],
            "homecoming": [1, 1],
            "location": ["home", "away"],
        }
    )
    assert_frame_equal(nfl.clean_homeaway(games, invert="score"), expected)


def test_clean_homeaway_empty():
    """Data without games gives the same columns without rows."""
    result = nfl.clean_homeaway(GAMES.clear(), invert="result")
    assert_frame_equal(result, nfl.clean_homeaway(GAMES, invert="result").clear())


def test_clean_homeaway_invalid_input():
    """Unmatched columns and other types of data raise an error."""
    with pytest.raises(ValueError, match=r"don't match: \['team_score'\]"):
        nfl.clean_homeaway(GAMES.drop("away_score"))
    with pytest.raises(TypeError, match="must be a Polars DataFrame"):
        nfl.clean_homeaway(GAMES.to_dict())
