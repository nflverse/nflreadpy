"""Load NFL injury data."""

import polars as pl

from .utils_date import get_current_season
from .utils_seasons import download_seasons, resolve_seasons


def load_injuries(seasons: int | list[int] | bool | None = None) -> pl.DataFrame:
    """
    Load NFL injury data.

    Data available since 2009.

    Args:
        seasons: Season(s) to load. If None, loads current season.
                If True, loads all available data since 2009.
                If int or list of ints, loads specified season(s).

    Returns:
        Polars DataFrame with injury data including player information,\
        injury details, and status reports.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_injuries.html>

    Data Dictionary:
        <https://nflreadr.nflverse.com/articles/dictionary_injuries.html>
    """
    seasons = resolve_seasons(
        seasons,
        get_current_season(),
        min_season=2009,
        # Like nflreadr, allow the new season before it starts
        max_season=get_current_season(roster=True),
    )
    return download_seasons("nflverse-data", "injuries/injuries_{season}", seasons)
