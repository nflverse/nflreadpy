"""Load NFL transactions data."""

import polars as pl

from .utils_date import get_current_season
from .utils_seasons import download_seasons, resolve_seasons


def load_transactions(seasons: int | list[int] | bool | None = None) -> pl.DataFrame:
    """
    Load NFL transactions data.

    Player transactions: signings, trades, waivers, reserve list moves,
    terminations and others. Data available from 1990 onwards.

    The source lacks some transactions: reserve/future deals, activations from
    a reserve list, releases from the practice squad and the non-football injury
    and illness lists. So the data can't be used to rebuild a team's roster on a
    given day. For draft picks in trades, see `load_trades()`.

    Args:
        seasons: Season(s) to load. If None, loads current roster year.
                If True, loads all available data since 1990.
                If int or list of ints, loads specified season(s).
                A season is the league year, which starts in March, so
                transactions in January and February usually belong to the
                previous season. A new season is available from March 15, even
                if the league year starts a few days earlier.

    Returns:
        Polars DataFrame with one row per transaction.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_transactions.html>

    Data Dictionary:
        <https://nflverse.com/dictionary/#transactions>
    """
    seasons = resolve_seasons(seasons, get_current_season(roster=True), min_season=1990)
    return download_seasons(
        "nflverse-data", "transactions/transactions_{season}", seasons
    )
