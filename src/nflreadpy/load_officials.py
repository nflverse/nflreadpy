"""Load NFL officials data."""

import polars as pl

from .downloader import get_downloader
from .utils_date import get_current_season
from .utils_seasons import filter_seasons, resolve_seasons


def load_officials(seasons: int | list[int] | bool | None = True) -> pl.DataFrame:
    """
    Load NFL officials data.

    Data covers NFL officials assigned to games from 2001 onwards, extracted
    from the NFL's official game reports.

    Args:
        seasons: Season(s) to load. If True (default), loads all available data.
                If int or list of ints, loads specified season(s).
                If None, loads current season.

    Returns:
        Polars DataFrame with one row per official and game: name, position,
        jersey number and nflverse official ID (e.g. "OFF0001").

    See Also:
        <https://nflreadr.nflverse.com/reference/load_officials.html>

    Data Dictionary:
        <https://nflverse.com/dictionary/#officials>
    """
    if seasons is not True:
        seasons = resolve_seasons(seasons, get_current_season(), min_season=2001)

    df = get_downloader().download("nflverse-data", "officials/officials")
    return df if seasons is True else filter_seasons(df, seasons)
