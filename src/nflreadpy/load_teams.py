"""Load NFL team data."""

import polars as pl

from .datasets import team_abbr_mapping
from .downloader import get_downloader
from .metadata import copy_metadata


def load_teams(current: bool = True) -> pl.DataFrame:
    """
    Load NFL team information.

    Args:
        current: If True (the default), return only standardized current team
            abbreviations from team_abbr_mapping(). Set False to include
            historical and alternate abbreviations.

    Returns:
        Polars DataFrame with team data including abbreviations, names,\
        colors, logos, and other team metadata.

    See Also:
        <https://nflreadr.nflverse.com/reference/load_teams.html>
    """
    downloader = get_downloader()

    # Load teams data from nflverse-data repository
    df = downloader.download("nflverse-data", "teams/teams_colors_logos")

    if current:
        current_teams = df.filter(
            pl.col("team_abbr").is_in(team_abbr_mapping()["value"].to_list())
        )
        df = copy_metadata(df, current_teams)

    return df
