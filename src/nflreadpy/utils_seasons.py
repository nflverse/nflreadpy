"""Helpers for the `seasons` argument of the load functions."""

import warnings
from collections.abc import Iterable
from operator import index
from typing import Any

import polars as pl
import requests

from .downloader import get_downloader
from .metadata import copy_metadata


def resolve_seasons(
    seasons: int | Iterable[int] | bool | None,
    current_season: int,
    min_season: int | None = None,
    max_season: int | None = None,
) -> list[int]:
    """Convert the `seasons` argument of a load function to a list of seasons.

    Args:
        seasons: None for the current season, True for all seasons from
            `min_season` to `current_season`, or one or more seasons.
        current_season: The current season for this type of data.
        min_season: First available season. If None, the range isn't checked.
        max_season: Last valid season, if it differs from `current_season`.

    Raises:
        ValueError: If a season is not an integer or out of range.
    """
    if max_season is None:
        max_season = current_season

    if seasons is None:
        return [current_season]
    if seasons is True and min_season is not None:
        return list(range(min_season, current_season + 1))

    values: Any = seasons
    # Strings are invalid, but iterable
    if isinstance(values, str) or not isinstance(values, Iterable):
        values = [values]
    resolved = []
    for value in values:
        season = _as_season(value)
        if min_season is None:
            if season is None:
                raise ValueError(f"Season must be an integer, got {value!r}")
        elif season is None or not min_season <= season <= max_season:
            raise ValueError(f"Season must be between {min_season} and {max_season}")
        resolved.append(season)
    return resolved


def _as_season(value: Any) -> int | None:
    """Convert to int (also from numpy integers), or None if it isn't an integer."""
    if isinstance(value, bool):
        return None
    try:
        return index(value)
    except TypeError:
        return None


def download_seasons(
    repository: str,
    path: str,
    seasons: list[int],
    unreleased_season: int | None = None,
) -> pl.DataFrame:
    """Download one file per season and combine them.

    Args:
        repository: The repository name (e.g., 'nflverse-data').
        path: Path of the files, with `{season}` as placeholder.
        seasons: Seasons to load, from `resolve_seasons()`.
        unreleased_season: Season whose file may not exist yet. If it is missing
            (HTTP 404), warn and return the other seasons.

    Returns:
        The combined data with the metadata of the last file.

    Raises:
        ConnectionError: If a download fails, except for a missing file of
            `unreleased_season` when there are other seasons.
    """
    if not seasons:
        raise ValueError("`seasons` must contain at least one season")

    downloader = get_downloader()
    dataframes = []
    for season in seasons:
        file = path.format(season=season)
        try:
            dataframes.append(downloader.download(repository, file))
        except ConnectionError as e:
            if season != unreleased_season or not _is_missing_file(e):
                raise
            message = f"The file for {season} doesn't exist yet: {file}"
            if len(seasons) == 1:
                raise ConnectionError(message) from e
            # Point to the call of the load function
            warnings.warn(f"{message}. Returning the other seasons.", stacklevel=4)
    if len(dataframes) == 1:
        return dataframes[0]
    combined = pl.concat(dataframes, how="diagonal_relaxed")
    return copy_metadata(dataframes[-1], combined)


def _is_missing_file(error: ConnectionError) -> bool:
    """Check if a download failed with HTTP 404."""
    cause = error.__cause__
    return (
        isinstance(cause, requests.exceptions.HTTPError)
        and cause.response is not None
        and cause.response.status_code == 404
    )


def filter_seasons(df: pl.DataFrame, seasons: list[int]) -> pl.DataFrame:
    """Keep the rows of some seasons, and the metadata."""
    return copy_metadata(df, df.filter(pl.col("season").is_in(seasons)))
