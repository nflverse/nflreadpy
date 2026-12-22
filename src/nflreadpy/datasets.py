"""Load nflreadpy datasets."""

from importlib import resources

import polars as pl


def _read_dataset(name: str) -> pl.DataFrame:
    """Read a parquet file that comes with the package."""
    path = resources.files("nflreadpy") / "data" / f"{name}.parquet"
    return pl.read_parquet(str(path))


def team_abbr_mapping() -> pl.DataFrame:
    """Alternate team abbreviation mappings

    A lookup table mapping common alternate team abbreviations.

    Returns:
        Polars DataFrame with two columns `name` and `value` where `value` reflects
        the standardized nflverse team abbreviation.

    See Also:
        <https://nflreadr.nflverse.com/reference/team_abbr_mapping.html>

    """
    return _read_dataset("team_abbr_mapping")


def team_abbr_mapping_norelocate() -> pl.DataFrame:
    """Alternate team abbreviation mappings, no relocation

    A lookup table mapping common alternate team abbreviations,
    but does not follow relocations to their current city.

    Returns:
        Polars DataFrame with two columns `name` and `value` where `value` reflects
        the standardized nflverse team abbreviation.

    See Also:
        <https://nflreadr.nflverse.com/reference/team_abbr_mapping_norelocate.html>

    """
    return _read_dataset("team_abbr_mapping_norelocate")


def player_name_mapping() -> pl.DataFrame:
    """Alternate player name mappings

    A lookup table mapping common alternate player names.

    Returns:
        Polars DataFrame with two columns `name` and `value` where `value` reflects
        the standardized player name.

    See Also:
        <https://nflreadr.nflverse.com/reference/player_name_mapping.html>

    """
    return _read_dataset("player_name_mapping")
