"""Game ID utility for nflreadpy."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from typing import Any

import polars as pl

from .datasets import team_abbr_mapping_norelocate
from .utils_date import get_current_season

_MIN_SEASON = 1999
_MAX_WEEK = 22


def _is_vector(value: object) -> bool:
    return isinstance(value, (pl.Series, Sequence)) and not isinstance(value, str)


def _as_list(value: Any) -> list[Any]:
    return list(value) if _is_vector(value) else [value]


def _in_range(value: Any, lower: int, upper: int) -> bool:
    """Check for a whole number (or a string of one) between two bounds."""
    try:
        return float(value).is_integer() and lower <= int(value) <= upper
    except (TypeError, ValueError):
        return False


def _unique(values: Iterable[Any]) -> list[Any]:
    return list(dict.fromkeys(values))


def _is_team(value: object, lookup: dict[str, str]) -> bool:
    return isinstance(value, str) and value.upper() in lookup


def _team_abbr_lookup() -> dict[str, str]:
    """Build a name -> standardized abbreviation lookup, first match wins."""
    lookup: dict[str, str] = {}
    for row in team_abbr_mapping_norelocate().iter_rows(named=True):
        lookup.setdefault(row["name"], row["value"])
    return lookup


def nflverse_game_id(
    season: int | Sequence[int] | pl.Series,
    week: int | Sequence[int] | pl.Series,
    away: str | Sequence[str] | pl.Series,
    home: str | Sequence[str] | pl.Series,
) -> str | list[str] | pl.Series:
    """
    Compute nflverse Game Identifiers.

    Args:
        season: 4 digit season(s) between 1999 and the current season.
        week: Week number(s) between 1 and 22.
        away: Away team abbreviation(s), full name(s), or nickname(s), as found
            in `team_abbr_mapping_norelocate`.
        home: Home team abbreviation(s), full name(s), or nickname(s), as found
            in `team_abbr_mapping_norelocate`.

    Returns:
        A single game ID string if all arguments are scalars, a Polars Series
        named `game_id` if any argument is a Polars Series, otherwise a list of
        game ID strings. Arguments are recycled to the longest argument's
        length, matching R's `nflverse_game_id()` behavior.

    See Also:
        <https://nflreadr.nflverse.com/reference/nflverse_game_id.html>
    """
    args = (season, week, away, home)

    seasons = _as_list(season)
    weeks = _as_list(week)
    aways = _as_list(away)
    homes = _as_list(home)

    max_season = get_current_season(roster=True)
    invalid_seasons = _unique(
        s for s in seasons if not _in_range(s, _MIN_SEASON, max_season)
    )
    if invalid_seasons:
        raise ValueError(
            f"`season` must be between {_MIN_SEASON} and {max_season}, "
            f"got {invalid_seasons}"
        )

    invalid_weeks = _unique(w for w in weeks if not _in_range(w, 1, _MAX_WEEK))
    if invalid_weeks:
        raise ValueError(
            f"`week` must be between 1 and {_MAX_WEEK}, got {invalid_weeks}"
        )

    lookup = _team_abbr_lookup()

    invalid_home = _unique(h for h in homes if not _is_team(h, lookup))
    if invalid_home:
        raise ValueError(f"Invalid `home` abbreviation(s): {invalid_home}")

    invalid_away = _unique(a for a in aways if not _is_team(a, lookup))
    if invalid_away:
        raise ValueError(f"Invalid `away` abbreviation(s): {invalid_away}")

    lengths = {len(seasons), len(weeks), len(aways), len(homes)}
    # An empty argument (e.g. a column of an empty data frame) gives no game IDs
    max_length = max(lengths) if 0 not in lengths else 0
    if max_length > 0 and not lengths <= {1, max_length}:
        warnings.warn(
            "Arguments should be of length one or of length "
            f"{max_length}. Recycling may produce unexpected results.",
            stacklevel=2,
        )

    def recycle(values: list[Any], length: int) -> list[Any]:
        return [values[i % len(values)] for i in range(length)]

    recycled_seasons = recycle([int(s) for s in seasons], max_length)
    recycled_weeks = recycle([int(w) for w in weeks], max_length)
    recycled_aways = recycle([lookup[a.upper()] for a in aways], max_length)
    recycled_homes = recycle([lookup[h.upper()] for h in homes], max_length)

    game_ids = [
        f"{s}_{w:02d}_{a}_{h}"
        for s, w, a, h in zip(
            recycled_seasons,
            recycled_weeks,
            recycled_aways,
            recycled_homes,
            strict=True,
        )
    ]

    if any(isinstance(arg, pl.Series) for arg in args):
        return pl.Series("game_id", game_ids, dtype=pl.String)
    if any(_is_vector(arg) for arg in args):
        return game_ids
    return game_ids[0]
