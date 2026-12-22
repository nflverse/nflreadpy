"""Name cleaning functions for nflreadpy."""

import re
import warnings
from collections.abc import Sequence
from functools import lru_cache
from typing import overload

import polars as pl

from .config import get_config
from .datasets import team_abbr_mapping, team_abbr_mapping_norelocate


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

    if isinstance(abbr, pl.Series):
        if abbr.dtype not in (pl.Utf8, pl.Categorical, pl.Enum, pl.Null):
            raise TypeError("argument `abbr` must be a Series of strings")
        original = abbr.cast(pl.Utf8)
    elif isinstance(abbr, str):
        original = pl.Series([abbr], dtype=pl.Utf8)
    elif isinstance(abbr, list):
        if not all(elem is None or isinstance(elem, str) for elem in abbr):
            raise TypeError("all values of `abbr` must be of type string")
        original = pl.Series(abbr, dtype=pl.Utf8)
    else:
        raise TypeError(
            "argument `abbr` must be a string, a list of strings, or a Polars Series"
        )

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

    if isinstance(abbr, pl.Series):
        return cleaned.alias(abbr.name)
    if isinstance(abbr, list):
        return cleaned.to_list()
    result: str | None = cleaned.item()
    return result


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
