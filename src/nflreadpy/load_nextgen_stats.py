"""Load NFL Next Gen Stats data."""

from typing import Literal

import polars as pl

from .downloader import get_downloader
from .utils_date import get_current_season
from .utils_seasons import filter_seasons, resolve_seasons


def load_nextgen_stats(
    seasons: int | list[int] | bool | None = True,
    stat_type: Literal["passing", "receiving", "rushing"] = "passing",
) -> pl.DataFrame:
    """
    Load NFL Next Gen Stats data.

    Data available since 2016.

    Args:
        seasons: Season(s) to load. If True (default), loads all available
                data since 2016.
                If int or list of ints, loads specified season(s).
                If None, loads current season.
        stat_type: Type of stats to load. Options: "passing", "receiving", "rushing".

    Returns:
        Polars DataFrame with Next Gen Stats data including advanced metrics\
        for passing, receiving, or rushing performance.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_nextgen_stats.html>

    Data Dictionary:
        <https://nflreadr.nflverse.com/articles/dictionary_nextgen_stats.html>
    """
    if stat_type not in ["passing", "receiving", "rushing"]:
        raise ValueError("stat_type must be 'passing', 'receiving', or 'rushing'")

    seasons = resolve_seasons(seasons, get_current_season(), min_season=2016)

    # Load the full dataset for the stat type
    df = get_downloader().download(
        "nflverse-data", f"nextgen_stats/ngs_{stat_type}", stat_type=stat_type
    )
    return filter_seasons(df, seasons)
