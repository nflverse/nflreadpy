"""Game ID utility for nflreadpy."""

from collections.abc import Sequence
from typing import Any, overload

import polars as pl

from .utils_date import get_current_season
from .utils_name_cleaning import _match_team_abbrs

_MIN_SEASON = 1999
_MAX_WEEK = 22


def _is_scalar(value: Any) -> bool:
    return isinstance(value, str) or not hasattr(value, "__len__")


def _unique(values: pl.Series) -> list[Any]:
    # Oldest supported Polars: `Series.unique()` fails if all values are null
    return list(dict.fromkeys(values.to_list()))


def _check_number(name: str, value: Any, lower: int, upper: int) -> pl.Series:
    """Convert to a Series of whole numbers between two bounds."""
    values = pl.Series([value] if _is_scalar(value) else value)
    numbers = values.cast(pl.Float64, strict=False)
    valid = numbers.is_between(lower, upper) & (numbers == numbers.floor())
    invalid = _unique(values.filter(~valid.fill_null(False)))
    if invalid:
        raise ValueError(f"`{name}` must be between {lower} and {upper}, got {invalid}")
    return numbers.cast(pl.Int64)


def _check_team(name: str, value: Any) -> pl.Series:
    """Convert to a Series of standardized team abbreviations."""
    values = pl.Series([value] if _is_scalar(value) else value).cast(pl.Utf8)
    teams = _match_team_abbrs(values, current_location=False)
    invalid = _unique(values.filter(teams.is_null()))
    if invalid:
        raise ValueError(f"Invalid `{name}` abbreviation(s): {invalid}")
    return teams


# mypy reports overlapping overloads, because a single value also fits the later ones.
# Type checkers use the first one that fits, so the result is still right.
@overload
def nflverse_game_id(  # type: ignore[overload-overlap]
    season: int, week: int, away: str, home: str
) -> str: ...


@overload
def nflverse_game_id(  # type: ignore[overload-overlap]
    season: int | Sequence[int],
    week: int | Sequence[int],
    away: str | Sequence[str],
    home: str | Sequence[str],
) -> list[str]: ...


@overload
def nflverse_game_id(
    season: int | Sequence[int] | pl.Series,
    week: int | Sequence[int] | pl.Series,
    away: str | Sequence[str] | pl.Series,
    home: str | Sequence[str] | pl.Series,
) -> pl.Series: ...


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
            in `team_abbr_mapping_norelocate()`.
        home: Home team abbreviation(s), full name(s), or nickname(s), as found
            in `team_abbr_mapping_norelocate()`.

    Returns:
        A single game ID string if all arguments are single values, a Polars Series\
        named `game_id` if any argument is a Polars Series, otherwise a list of\
        game ID strings. Single values are repeated to the length of the other\
        arguments.

    Raises:
        ValueError: If a value is invalid, or if arguments with more than one\
            value differ in length (nflreadr only warns about the latter).

    See Also:
        <https://nflreadr.nflverse.com/reference/nflverse_game_id.html>
    """
    args = (season, week, away, home)
    columns = {
        "season": _check_number(
            "season", season, _MIN_SEASON, get_current_season(roster=True)
        ),
        "week": _check_number("week", week, 1, _MAX_WEEK),
        "away": _check_team("away", away),
        "home": _check_team("home", home),
    }

    lengths = {name: len(values) for name, values in columns.items()}
    other_lengths = set(lengths.values()) - {1}
    if len(other_lengths) > 1:
        raise ValueError(f"Arguments must have the same length or length 1: {lengths}")
    length = other_lengths.pop() if other_lengths else 1

    game_ids = (
        pl.DataFrame(
            {
                name: values.new_from_index(0, length) if len(values) == 1 else values
                for name, values in columns.items()
            }
        )
        .select(
            pl.concat_str(
                pl.col("season"),
                pl.col("week").cast(pl.Utf8).str.zfill(2),
                pl.col("away"),
                pl.col("home"),
                separator="_",
            ).alias("game_id")
        )
        .to_series()
    )

    if any(isinstance(arg, pl.Series) for arg in args):
        return game_ids
    if all(_is_scalar(arg) for arg in args):
        result: str = game_ids.item()
        return result
    return game_ids.to_list()
