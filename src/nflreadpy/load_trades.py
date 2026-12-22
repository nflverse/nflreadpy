"""Load NFL trades data."""

import polars as pl

from .downloader import get_downloader
from .utils_date import get_current_season
from .utils_seasons import filter_seasons, resolve_seasons


def load_trades(seasons: int | list[int] | bool | None = True) -> pl.DataFrame:
    """
    Load NFL trades data.

    Args:
        seasons: Season(s) to load. If True (default), loads all available data.
                If int or list of ints, loads specified season(s).
                If None, loads current season.

    Returns:
        Polars DataFrame with NFL trade information including players,\
        teams, draft picks, and trade details.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_trades.html>

    Data Dictionary:
        <https://nflreadr.nflverse.com/articles/dictionary_trades.html>
    """
    df = get_downloader().download("nflverse-data", "trades/trades")
    if seasons is True:
        return df
    return filter_seasons(df, resolve_seasons(seasons, get_current_season()))
