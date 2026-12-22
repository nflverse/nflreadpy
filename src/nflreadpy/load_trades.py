"""Load NFL trades data."""

import polars as pl

from .downloader import get_downloader
from .metadata import copy_metadata
from .utils_date import get_current_season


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
    downloader = get_downloader()

    # Load the full trades dataset
    df = downloader.download("nflverse-data", "trades/trades")

    # Filter by seasons if specified
    if seasons is not True:
        if seasons is None:
            seasons = [get_current_season()]
        elif isinstance(seasons, int):
            seasons = [seasons]

        # Filter the dataframe by season
        df = copy_metadata(df, df.filter(pl.col("season").is_in(seasons)))

    return df
