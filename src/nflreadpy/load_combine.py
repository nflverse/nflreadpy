"""Load NFL Combine data."""

import polars as pl

from .downloader import get_downloader
from .utils_date import get_current_season
from .utils_seasons import filter_seasons, resolve_seasons


def load_combine(seasons: int | list[int] | bool | None = True) -> pl.DataFrame:
    """
    Load NFL Combine data.

    Args:
        seasons: Season(s) to load. If True (default), loads all available data.
                If int or list of ints, loads specified season(s).
                If None, loads current season.

    Returns:
        Polars DataFrame with NFL Combine data including player measurements,\
        test results (40-yard dash, bench press, etc.), and draft information.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_combine.html>

    Data Dictionary:
        <https://nflreadr.nflverse.com/articles/dictionary_combine.html>
    """
    df = get_downloader().download("nflverse-data", "combine/combine")
    if seasons is True:
        return df
    return filter_seasons(df, resolve_seasons(seasons, get_current_season()))
