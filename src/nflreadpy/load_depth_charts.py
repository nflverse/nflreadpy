"""Load NFL depth charts data."""

import polars as pl

from .utils_date import get_current_season
from .utils_seasons import download_seasons, resolve_seasons


def load_depth_charts(seasons: int | list[int] | bool | None = None) -> pl.DataFrame:
    """
    Load NFL depth charts data.

    Data available from 2001 onwards.

    Args:
        seasons: Season(s) to load. If None, loads current season.
                If True, loads all available data since 2001.
                If int or list of ints, loads specified season(s).

    Returns:
        Polars DataFrame with depth charts data including player positions,\
        depth chart rankings, and team information.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_depth_charts.html>

    Data Dictionary:
        <https://nflreadr.nflverse.com/articles/dictionary_depth_charts.html>
    """
    seasons = resolve_seasons(seasons, get_current_season(roster=True), min_season=2001)
    return download_seasons(
        "nflverse-data", "depth_charts/depth_charts_{season}", seasons
    )
