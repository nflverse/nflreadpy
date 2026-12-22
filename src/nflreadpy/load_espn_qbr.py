"""Load ESPN QBR data."""

from typing import Literal

import polars as pl

from .downloader import get_downloader
from .metadata import copy_metadata
from .utils_date import get_current_season


def load_espn_qbr(
    seasons: int | list[int] | bool | None = None,
    summary_type: Literal["season", "week"] = "season",
) -> pl.DataFrame:
    """
    Load ESPN's Total QBR.

    Data available since 2006.

    Args:
        seasons: Season(s) to load. If None (default), loads current season.
                If True, loads all available data since 2006.
                If int or list of ints, loads specified season(s).
        summary_type: Summary level. Options: "season" (default), "week".

    Returns:
        Polars DataFrame with ESPN QBR data, summarized according to\
        `summary_type`.

    Raises:
        ValueError: If `summary_type` or a season is invalid.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_espn_qbr.html>

        Issues with this data should be filed here:
        <https://github.com/nflverse/nflverse-qbr>

    Data Dictionary:
        <https://nflreadr.nflverse.com/articles/dictionary_espn_qbr.html>
    """
    if summary_type not in ["season", "week"]:
        raise ValueError("summary_type must be 'season' or 'week'")

    if seasons is not True:
        current_season = get_current_season()
        if seasons is None:
            seasons = [current_season]
        elif isinstance(seasons, int):
            seasons = [seasons]

        # Validate seasons (2006 minimum)
        for season in seasons:
            if not isinstance(season, int) or season < 2006 or season > current_season:
                raise ValueError(f"Season must be between 2006 and {current_season}")

    # Load the full dataset for the summary type
    df = get_downloader().download(
        "nflverse-data", f"espn_data/qbr_{summary_type}_level"
    )

    # Filter by seasons if specified
    if seasons is not True:
        df = copy_metadata(df, df.filter(pl.col("season").is_in(seasons)))

    return df
