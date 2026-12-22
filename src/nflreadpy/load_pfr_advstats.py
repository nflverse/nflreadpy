"""Load Pro Football Reference advanced statistics."""

from typing import Literal

import polars as pl

from .downloader import get_downloader
from .utils_date import get_current_season
from .utils_seasons import download_seasons, filter_seasons, resolve_seasons


def load_pfr_advstats(
    seasons: int | list[int] | bool | None = None,
    stat_type: Literal["pass", "rush", "rec", "def"] = "pass",
    summary_level: Literal["week", "season"] = "week",
) -> pl.DataFrame:
    """
    Load Pro Football Reference advanced statistics.

    Args:
        seasons: Season(s) to load. If None, loads current season.
                If True, loads all available data (2018-current).
                If int or list of ints, loads specified season(s).
                Only used when summary_level="week".
        stat_type: Type of statistics to load:
                  - "pass": Passing statistics
                  - "rush": Rushing statistics
                  - "rec": Receiving statistics
                  - "def": Defensive statistics
        summary_level: Summary level:
                      - "week": Weekly statistics by season
                      - "season": Season-level statistics (all seasons combined)

    Returns:
        Polars DataFrame with Pro Football Reference advanced statistics.

    Note:
        Data is available from 2018 onwards.

    See Also:
       - [nflreadr docs](https://nflreadr.nflverse.com/reference/load_pfr_advstats.html)
       - [example of advanced passing season-level stats](https://www.pro-football-reference.com/years/2025/passing_advanced.htm)
       - [example of advanced passing week-level stats](https://www.pro-football-reference.com/boxscores/202509040phi.htm#all_passing_advanced)

    """
    # Validate stat_type
    if stat_type not in ["pass", "rush", "rec", "def"]:
        raise ValueError("stat_type must be 'pass', 'rush', 'rec', or 'def'")

    # Validate summary_level
    if summary_level not in ["week", "season"]:
        raise ValueError("summary_level must be 'week' or 'season'")

    seasons = resolve_seasons(seasons, get_current_season(), min_season=2018)

    if summary_level == "week":
        return download_seasons(
            "nflverse-data",
            f"pfr_advstats/advstats_week_{stat_type}_{{season}}",
            seasons,
            stat_type=stat_type,
            summary_level=summary_level,
        )

    # One file with all seasons
    df = get_downloader().download(
        "nflverse-data",
        f"pfr_advstats/advstats_season_{stat_type}",
        stat_type=stat_type,
        summary_level=summary_level,
    )
    return filter_seasons(df, seasons)
