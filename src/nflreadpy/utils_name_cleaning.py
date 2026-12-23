"""Name cleaning functions for nflreadpy."""

import re
import unicodedata
import warnings
from collections.abc import Sequence
from functools import lru_cache
from typing import overload

import polars as pl

from .config import get_config
from .datasets import (
    player_name_mapping,
    team_abbr_mapping,
    team_abbr_mapping_norelocate,
)

# Latin letters and punctuation that Unicode doesn't decompose into ASCII characters
_ASCII_REPLACEMENTS = {
    "Æ": "AE",
    "æ": "ae",
    "Œ": "OE",
    "œ": "oe",
    "Ø": "O",
    "ø": "o",
    "Ð": "D",
    "ð": "d",
    "Đ": "D",
    "đ": "d",
    "Þ": "TH",
    "þ": "th",
    "ẞ": "SS",
    "ß": "ss",
    "Ł": "L",
    "ł": "l",
    "Ħ": "H",
    "ħ": "h",
    "Ŧ": "T",
    "ŧ": "t",
    "ı": "i",
    "ʻ": "'",
    "ʼ": "'",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "‐": "-",
    "‑": "-",
    "–": "-",
    "—": "-",
}


def _as_string_series(values: str | list[str] | pl.Series, argument: str) -> pl.Series:
    """Convert a string, a list of strings, or a Series to a Series of strings."""
    if isinstance(values, pl.Series):
        if values.dtype not in (pl.Utf8, pl.Categorical, pl.Enum, pl.Null):
            raise TypeError(f"argument `{argument}` must be a Series of strings")
        return values.cast(pl.Utf8)
    if isinstance(values, str):
        return pl.Series([values], dtype=pl.Utf8)
    if isinstance(values, list):
        if not all(elem is None or isinstance(elem, str) for elem in values):
            raise TypeError(f"all values of `{argument}` must be of type string")
        return pl.Series(values, dtype=pl.Utf8)
    raise TypeError(
        f"argument `{argument}` must be a string, a list of strings, or a Polars Series"
    )


def _like_input(
    cleaned: pl.Series, values: str | list[str] | pl.Series
) -> str | list[str | None] | pl.Series | None:
    """Return cleaned strings in the same form as the input."""
    if isinstance(values, pl.Series):
        return cleaned.alias(values.name)
    if isinstance(values, list):
        return cleaned.to_list()
    result: str | None = cleaned.item()
    return result


@lru_cache(maxsize=2)
def _team_abbr_lookup(current_location: bool) -> dict[str, str]:
    """Read a team mapping once and keep the first match of each name, like R."""
    mapping = (
        team_abbr_mapping() if current_location else team_abbr_mapping_norelocate()
    )
    return dict(mapping.unique(subset="name", keep="first").iter_rows())


def _match_team_abbrs(abbr: pl.Series, current_location: bool) -> pl.Series:
    """Standardize team abbreviations. Names without a match become null."""
    lookup = _team_abbr_lookup(current_location)
    return abbr.str.to_uppercase().replace_strict(
        lookup, default=None, return_dtype=pl.Utf8
    )


@overload
def clean_team_abbrs(
    abbr: str, current_location: bool = True, keep_non_matches: bool = True
) -> str | None: ...


@overload
def clean_team_abbrs(
    abbr: list[str], current_location: bool = True, keep_non_matches: bool = True
) -> list[str | None]: ...


@overload
def clean_team_abbrs(
    abbr: pl.Series, current_location: bool = True, keep_non_matches: bool = True
) -> pl.Series: ...


def clean_team_abbrs(
    abbr: str | list[str] | pl.Series,
    current_location: bool = True,
    keep_non_matches: bool = True,
) -> str | list[str | None] | pl.Series | None:
    """
    Standardize NFL team abbreviations.

    Args:
        abbr: Abbreviations, full team names, or team nicknames as a string, a list
            of strings, or a Polars Series (e.g. a data frame column).
        current_location: If `True` (the default), the abbreviation of the most recent
            team location will be used.
        keep_non_matches: If `True` (the default), an element of `abbr` that can't
            be matched to any of the internal mappings will be kept as is.
            Otherwise it will be replaced with `None`.

    Returns:
        The cleaned team abbreviations in the same form as `abbr`: a string, a list,\
        or a Polars Series with the same name. Abbreviations are cleaned if they are\
        included in `team_abbr_mapping()` or `team_abbr_mapping_norelocate()`\
        (depending on the value of `current_location`). Missing values stay missing\
        and, unlike in nflreadr, don't cause a warning.

    See Also:
        <https://nflreadr.nflverse.com/reference/clean_team_abbrs.html>
    """
    if not isinstance(current_location, bool):
        raise TypeError("argument `current_location` must be boolean")
    if not isinstance(keep_non_matches, bool):
        raise TypeError("argument `keep_non_matches` must be boolean")

    original = _as_string_series(abbr, "abbr")
    cleaned = _match_team_abbrs(original, current_location)

    if get_config().verbose:
        non_matches = original.filter(cleaned.is_null() & original.is_not_null())
        if len(non_matches) > 0:
            examples = non_matches.unique(maintain_order=True).head(10).to_list()
            mapping = (
                "team_abbr_mapping"
                if current_location
                else "team_abbr_mapping_norelocate"
            )
            warnings.warn(
                f"Abbreviations not found in `{mapping}()`: {', '.join(examples)}",
                stacklevel=2,
            )

    if keep_non_matches:
        cleaned = cleaned.zip_with(cleaned.is_not_null(), original)

    return _like_input(cleaned, abbr)


@lru_cache(maxsize=1)
def _player_name_lookup() -> dict[str, str]:
    """Read the player name mapping once."""
    return dict(player_name_mapping().iter_rows())


def _char_to_ascii(char: str) -> str:
    """Convert a character to ASCII, or keep it if there is no replacement."""
    if char in _ASCII_REPLACEMENTS:
        return _ASCII_REPLACEMENTS[char]
    # Split e.g. "é" into "e" and the accent
    decomposed = unicodedata.normalize("NFKD", char)
    base = "".join(c for c in decomposed if not unicodedata.combining(c))
    return base if base.isascii() else char


def _to_ascii(name: str | None) -> str | None:
    """Convert Latin letters and punctuation in a name to ASCII."""
    if name is None or name.isascii():
        return name
    return "".join(_char_to_ascii(char) for char in unicodedata.normalize("NFC", name))


@overload
def clean_player_names(
    player_name: str,
    lowercase: bool = False,
    convert_lastfirst: bool = True,
    use_name_database: bool = True,
    convert_to_ascii: bool = True,
) -> str: ...


@overload
def clean_player_names(
    player_name: list[str],
    lowercase: bool = False,
    convert_lastfirst: bool = True,
    use_name_database: bool = True,
    convert_to_ascii: bool = True,
) -> list[str | None]: ...


@overload
def clean_player_names(
    player_name: pl.Series,
    lowercase: bool = False,
    convert_lastfirst: bool = True,
    use_name_database: bool = True,
    convert_to_ascii: bool = True,
) -> pl.Series: ...


def clean_player_names(
    player_name: str | list[str] | pl.Series,
    lowercase: bool = False,
    convert_lastfirst: bool = True,
    use_name_database: bool = True,
    convert_to_ascii: bool = True,
) -> str | list[str | None] | pl.Series | None:
    """
    Clean player names to make joins by name easier.

    Removes periods, apostrophes, commas, extra whitespace, and the suffixes
    Jr, Sr, II, III, IV, and V.

    Args:
        player_name: Player names as a string, a list of strings, or a Polars Series
            (e.g. a data frame column).
        lowercase: If `True`, convert the names to lowercase.
        convert_lastfirst: If `True` (the default), convert names from "Last, First"
            to "First Last".
        use_name_database: If `True` (the default), replace common alternate names
            using `player_name_mapping()`, e.g. "Mitch Trubisky" with
            "Mitchell Trubisky".
        convert_to_ascii: If `True` (the default), convert Latin letters to ASCII,
            e.g. "é" to "e".

    Returns:
        The cleaned player names in the same form as `player_name`: a string, a list,\
        or a Polars Series with the same name. Missing values stay missing.

    See Also:
        <https://nflreadr.nflverse.com/reference/clean_player_names.html>
    """
    for argument, value in (
        ("lowercase", lowercase),
        ("convert_lastfirst", convert_lastfirst),
        ("use_name_database", use_name_database),
        ("convert_to_ascii", convert_to_ascii),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"argument `{argument}` must be boolean")

    cleaned = _as_string_series(player_name, "player_name")
    # This comes first because it turns curly apostrophes into straight ones
    if convert_to_ascii:
        cleaned = pl.Series([_to_ascii(name) for name in cleaned], dtype=pl.Utf8)
    cleaned = cleaned.str.replace_all(r"\s+", " ").str.strip_chars()
    if convert_lastfirst:
        cleaned = cleaned.str.replace(r"^(.+), (.+)$", "${2} ${1}")
    cleaned = cleaned.str.replace_all(r"(?i) (?:Jr\.?|Sr\.?|III|II|IV|V)$|['’.,]", "")
    if use_name_database:
        cleaned = cleaned.replace(_player_name_lookup())
    if lowercase:
        cleaned = cleaned.str.to_lowercase()

    return _like_input(cleaned, player_name)


def _team_perspective(
    dataframe: pl.DataFrame, team: str, opponent: str
) -> pl.DataFrame:
    """Rename columns and set the location from the view of the home or away team."""

    def rename(column: str) -> str:
        for pattern, replacement in (
            (f"^{team}_", "team_"),
            (f"^{opponent}_", "opponent_"),
            (f"_{team}$", ""),
            (f"_{opponent}$", "_opponent"),
            ("team_team", "team"),
            ("opponent_team", "opponent"),
        ):
            column = re.sub(pattern, replacement, column)
        return column

    location = pl.lit(team)
    if "location" in dataframe.columns:
        is_neutral = pl.col("location") == "Neutral"
        location = pl.when(is_neutral).then(pl.lit("neutral")).otherwise(location)

    return dataframe.rename(
        {name: rename(name) for name in dataframe.columns}
    ).with_columns(location.alias("location"))


def clean_homeaway(
    dataframe: pl.DataFrame, invert: str | Sequence[str] | None = None
) -> pl.DataFrame:
    """
    Convert data with one row per game to one row per team.

    Args:
        dataframe: A Polars DataFrame with pairs of home and away columns, marked by
            the prefixes `home_` and `away_` or the suffixes `_home` and `_away`.
        invert: Column name(s) to multiply by -1 in the rows of the away team, e.g.
            `["result", "spread_line"]`. Use the names of the returned columns.

    Returns:
        A Polars DataFrame with two rows per input row, the home team first. The\
        prefixes become `team_` and `opponent_`, the suffixes are dropped or become\
        `_opponent`, and `home_team` and `away_team` become `team` and `opponent`.\
        The column `location` is `"home"` or `"away"`, or `"neutral"` in both rows if\
        it is `"Neutral"` in the input.

    Raises:
        ValueError: If a home column has no matching away column, or vice versa.

    See Also:
        <https://nflreadr.nflverse.com/reference/clean_homeaway.html>
    """
    if not isinstance(dataframe, pl.DataFrame):
        raise TypeError("argument `dataframe` must be a Polars DataFrame")

    home = _team_perspective(dataframe, "home", "away")
    away = _team_perspective(dataframe, "away", "home")
    if unmatched := set(home.columns) - set(away.columns):
        raise ValueError(f"Home and away columns don't match: {sorted(unmatched)}")
    if invert is not None:
        away = away.with_columns(pl.col(invert) * -1)

    # Put the two rows of each game next to each other, home team first
    row = pl.int_range(0, 2 * dataframe.height)
    return pl.concat([home, away.select(home.columns)], how="vertical_relaxed").sort(
        row % dataframe.height, row
    )
