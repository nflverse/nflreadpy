"""Load NFL player and team statistics."""

from typing import Literal

import polars as pl

from .utils_date import get_current_season
from .utils_seasons import download_seasons, resolve_seasons


def _load_stats(
    stat_type: str,
    seasons: int | list[int] | bool | None = None,
    summary_level: Literal["week", "reg", "post", "reg+post"] = "week",
) -> pl.DataFrame:
    """
    Internal function to load NFL statistics.

    Args:
        stat_type: Type of stats ("player" or "team").
        seasons: Season(s) to load. If None, loads current season.
                If True, loads all available data, and warns if there is no
                file for the current season yet.
                If int or list of ints, loads specified season(s).
        summary_level: Summary level ("week", "reg", "post", "reg+post").

    Returns:
        Polars DataFrame with statistics.
    """
    if summary_level not in ["week", "reg", "post", "reg+post"]:
        raise ValueError("summary_level must be 'week', 'reg', 'post', or 'reg+post'")

    if stat_type not in ["player", "team"]:
        raise ValueError("stat_type must be 'player' or 'team'")

    # Convert summary level for URL path
    level_str = summary_level.replace("+", "")  # "reg+post" becomes "regpost"

    current_season = get_current_season()
    # E.g. the postseason file is only released after the first playoff games
    may_be_unreleased = seasons is None or seasons is True
    return download_seasons(
        "nflverse-data",
        f"stats_{stat_type}/stats_{stat_type}_{level_str}_{{season}}",
        resolve_seasons(seasons, current_season, min_season=1999),
        unreleased_season=current_season if may_be_unreleased else None,
    )


def load_player_stats(
    seasons: int | list[int] | bool | None = None,
    summary_level: Literal["week", "reg", "post", "reg+post"] = "week",
) -> pl.DataFrame:
    """
    Load NFL player statistics.

    Args:
        seasons: Season(s) to load. If None, loads current season.
                If True, loads all available data, and warns if there is no
                file for the current season yet.
                If int or list of ints, loads specified season(s).
        summary_level: Summary level ("week", "reg", "post", "reg+post").

    Returns:
        Polars DataFrame with player statistics.

    Raises:
        ValueError: If `seasons` or `summary_level` are invalid.
        ConnectionError: If a download fails, except for a missing file of the
            current season with `seasons=True`.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_player_stats.html>

    Data Dictionary:
        <https://nflverse.com/dictionary/#player_stats_week>
    """
    return _load_stats("player", seasons, summary_level)


def load_team_stats(
    seasons: int | list[int] | bool | None = None,
    summary_level: Literal["week", "reg", "post", "reg+post"] = "week",
) -> pl.DataFrame:
    """
    Load NFL team statistics.

    Args:
        seasons: Season(s) to load. If None, loads current season.
                If True, loads all available data, and warns if there is no
                file for the current season yet.
                If int or list of ints, loads specified season(s).
        summary_level: Summary level ("week", "reg", "post", "reg+post").

    Returns:
        Polars DataFrame with team statistics.

    Raises:
        ValueError: If `seasons` or `summary_level` are invalid.
        ConnectionError: If a download fails, except for a missing file of the
            current season with `seasons=True`.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_team_stats.html>

    Data Dictionary:
        <https://nflverse.com/dictionary/#team_stats_week>
    """
    return _load_stats("team", seasons, summary_level)
