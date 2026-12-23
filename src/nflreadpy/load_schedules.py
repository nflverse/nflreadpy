"""Load NFL schedule data."""

import polars as pl

from .downloader import get_downloader
from .metadata import copy_metadata
from .utils_date import get_current_season
from .utils_seasons import filter_seasons, resolve_seasons


def load_schedules(seasons: int | list[int] | bool | None = True) -> pl.DataFrame:
    """
    Load NFL schedules.

    Args:
        seasons: Season(s) to load. If True (default), loads all available data.
                If int or list of ints, loads specified season(s).
                If None, loads current season.

    Returns:
        Polars DataFrame with schedule data.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_schedules.html>

    Data Dictionary:
        <https://nflreadr.nflverse.com/articles/dictionary_schedules.html>
    """
    df = get_downloader().download("nflverse-data", "schedules/games")
    if seasons is not True:
        df = filter_seasons(df, resolve_seasons(seasons, get_current_season()))

    # Validate and clean roof values (matching nflreadr logic)
    if "roof" in df.columns:
        valid_roof_values = ["closed", "dome", "outdoors", "open", "retractable"]
        cleaned = df.with_columns(
            pl.when(pl.col("roof").is_in(valid_roof_values))
            .then(pl.col("roof"))
            .otherwise(None)
            .alias("roof")
        )
        df = copy_metadata(df, cleaned)

    return df
