"""Load fantasy football data from ffverse."""

from typing import Literal

import polars as pl

from .config import DataFormat
from .downloader import get_downloader
from .utils_date import get_current_season
from .utils_seasons import download_seasons, resolve_seasons

# DynastyProcess publishes these files as csv, which doesn't store types. Use the
# types that nflreadr returns for IDs and dates. As numbers, IDs would lose leading
# zeros.
_PLAYERIDS_TYPES: dict[str, type[pl.DataType]] = {
    "mfl_id": pl.String,
    "sportradar_id": pl.String,
    "fantasypros_id": pl.String,
    "gsis_id": pl.String,
    "pff_id": pl.String,
    "sleeper_id": pl.String,
    "nfl_id": pl.String,
    "espn_id": pl.String,
    "yahoo_id": pl.String,
    "fleaflicker_id": pl.String,
    "cbs_id": pl.String,
    "pfr_id": pl.String,
    "cfbref_id": pl.String,
    "rotowire_id": pl.String,
    "rotoworld_id": pl.String,
    "ktc_id": pl.String,
    "stats_id": pl.String,
    "stats_global_id": pl.String,
    "fantasy_data_id": pl.String,
    "swish_id": pl.String,
    "birthdate": pl.Date,
}
# The numbers are the ones that `type="all"` returns as floats
_RANKINGS_TYPES: dict[str, type[pl.DataType]] = {
    "id": pl.String,
    "fantasypros_id": pl.String,
    "sportsdata_id": pl.String,
    "yahoo_id": pl.String,
    "cbs_id": pl.String,
    "player_opponent_id": pl.String,
    "scrape_date": pl.Date,
    "best": pl.Float64,
    "worst": pl.Float64,
    "rank_delta": pl.Float64,
    "player_owned_avg": pl.Float64,
    "player_owned_espn": pl.Float64,
    "player_owned_yahoo": pl.Float64,
}


def load_ff_playerids() -> pl.DataFrame:
    """
    Load fantasy football player IDs from DynastyProcess.com database.

    Returns:
        Polars DataFrame with comprehensive player ID mappings across platforms.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_ff_playerids.html>

    Data Dictionary:
        <https://nflverse.com/dictionary/#ff_playerids>
    """
    return get_downloader().download(
        "dynastyprocess",
        "db_playerids",
        format=DataFormat.CSV,
        csv_types=_PLAYERIDS_TYPES,
    )


def load_ff_rankings(type: Literal["draft", "week", "all"] = "draft") -> pl.DataFrame:
    """
    Load fantasy football rankings and projections.

    Args:
        type: Type of rankings to load:
            - "draft": Draft rankings/projections
            - "week": Weekly rankings/projections
            - "all": All historical rankings/projections

    Returns:
        Polars DataFrame with fantasy football rankings data.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_ff_rankings.html>

    Data Dictionary:
        <https://nflverse.com/dictionary/#ff_rankings>
    """
    downloader = get_downloader()

    # Map ranking types to file names
    file_mapping = {
        "draft": "db_fpecr_latest",
        "week": "fp_latest_weekly",
        "all": "db_fpecr",
    }

    if type not in file_mapping:
        raise ValueError(f"Invalid type '{type}'. Must be one of: draft, week, all")

    filename = file_mapping[type]

    if type == "all":
        df = downloader.download("dynastyprocess", filename)
    else:
        df = downloader.download(
            "dynastyprocess",
            filename,
            format=DataFormat.CSV,
            csv_types=_RANKINGS_TYPES,
        )

    return df


def load_ff_opportunity(
    seasons: int | list[int] | bool | None = None,
    stat_type: Literal["weekly", "pbp_pass", "pbp_rush"] = "weekly",
    model_version: Literal["latest", "v1.0.0"] = "latest",
) -> pl.DataFrame:
    """
    Load fantasy football opportunity data.

    This function loads opportunity and target share data for fantasy football
    analysis from the ffverse/ffopportunity repository.

    Args:
        seasons: Season(s) to load. If None (default), loads current season.
                If int or list of ints, loads specified season(s). True loads all seasons.
        stat_type: Type of stats to load:
            - "weekly": Weekly opportunity data
            - "pbp_pass": Play-by-play passing data
            - "pbp_rush": Play-by-play rushing data
        model_version: Model version to load:
            - "latest": Most recent model version
            - "v1.0.0": Specific model version

    Returns:
        Polars DataFrame with fantasy football opportunity data.

    Raises:
        ValueError: If season is outside valid range or invalid parameters provided.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_ff_opportunity.html>

    Data Dictionary:
        <https://nflverse.com/dictionary/#ff_opportunity_weekly>
    """
    # Validate parameters
    valid_stat_types = ["weekly", "pbp_pass", "pbp_rush"]
    if stat_type not in valid_stat_types:
        raise ValueError(
            f"Invalid stat_type '{stat_type}'. Must be one of: {valid_stat_types}"
        )

    valid_versions = ["latest", "v1.0.0"]
    if model_version not in valid_versions:
        raise ValueError(
            f"Invalid model_version '{model_version}'. Must be one of: {valid_versions}"
        )

    seasons = resolve_seasons(seasons, get_current_season(), min_season=2006)
    return download_seasons(
        "ffopportunity",
        f"{model_version}-data/ep_{stat_type}_{{season}}",
        seasons,
    )
