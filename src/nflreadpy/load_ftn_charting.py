"""Load FTN charting data."""

import polars as pl

from .utils_date import get_current_season
from .utils_seasons import download_seasons, resolve_seasons


def load_ftn_charting(seasons: int | list[int] | bool | None = None) -> pl.DataFrame:
    """
    Load FTN charting data.

    Data available since 2022.

    Args:
        seasons: Season(s) to load. If None, loads current season.
                If True, loads all available data since 2022.
                If int or list of ints, loads specified season(s).

    Returns:
        Polars DataFrame with FTN charting data including detailed\
        play-by-play charting information and advanced metrics.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_ftn_charting.html>

    Data Dictionary:
        <https://nflreadr.nflverse.com/articles/dictionary_ftn_charting.html>
    """
    seasons = resolve_seasons(seasons, get_current_season(), min_season=2022)
    return download_seasons(
        "nflverse-data", "ftn_charting/ftn_charting_{season}", seasons
    )
