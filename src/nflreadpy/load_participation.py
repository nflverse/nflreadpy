"""Load NFL participation data."""

import polars as pl

from .downloader import get_downloader
from .load_pbp import load_pbp
from .metadata import attach_metadata, attached_metadata, copy_metadata
from .utils_date import get_current_season, get_current_week


def load_participation(
    seasons: int | list[int] | bool | None = None,
    include_pbp: bool = False,
) -> pl.DataFrame:
    """
    Load NFL participation data.

    Data available since 2016.

    Args:
        seasons: Season(s) to load. If None, loads current season.
                If True, loads all available data since 2016.
                If int or list of ints, loads specified season(s).
        include_pbp: If True, also loads play-by-play data and joins it to the
                participation data. Only plays in both datasets are returned.

    Returns:
        Polars DataFrame with participation data including player involvement\
        on specific plays and snap participation details, optionally joined\
        with play-by-play data.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_participation.html>

    Data Dictionary:
        <https://nflreadr.nflverse.com/articles/dictionary_participation.html>
    """
    # we expect to have participation data available after the final week of the
    # season from FTN
    current_week = get_current_week(use_date=False)
    if current_week == 22:
        max_season = get_current_season()
    else:
        max_season = get_current_season() - 1

    if seasons is None:
        seasons = [max_season]
    elif seasons is True:
        # Load all available seasons (2016 to max_season)
        seasons = list(range(2016, max_season + 1))
    elif isinstance(seasons, int):
        seasons = [seasons]

    # Validate seasons
    for season in seasons:
        if not isinstance(season, int) or season < 2016 or season > max_season:
            raise ValueError(f"Season must be between 2016 and {max_season}")

    downloader = get_downloader()
    dataframes = []

    for season in seasons:
        path = f"pbp_participation/pbp_participation_{season}"
        df = downloader.download("nflverse-data", path, season=season)
        dataframes.append(df)

    if len(dataframes) == 1:
        participation = dataframes[0]
    else:
        combined = pl.concat(dataframes, how="diagonal_relaxed")
        participation = copy_metadata(dataframes[-1], combined)

    if not include_pbp:
        return participation

    return _join_pbp(participation, load_pbp(seasons))


def _join_pbp(participation: pl.DataFrame, pbp: pl.DataFrame) -> pl.DataFrame:
    """Join play-by-play data to participation data, like nflreadr."""
    keys = ["nflverse_game_id", "play_id"]
    # The type of play_id differs between the files, and joins need equal types
    play_id = pl.col("play_id").cast(pl.Float64)

    # Both have old_game_id, keep the one of pbp
    left = participation.drop("old_game_id").with_columns(play_id)
    right = pbp.rename({"game_id": "nflverse_game_id"}).with_columns(play_id)

    joined = left.join(right, on=keys, how="inner").sort(keys)
    joined = joined.select(*keys, pl.exclude(keys))

    metadata = attached_metadata(participation)
    metadata["nflverse_type"] = "play-by-play participation"
    return attach_metadata(joined, metadata)
