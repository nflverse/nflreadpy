"""Name cleaning functions for nflreadpy."""

import warnings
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
