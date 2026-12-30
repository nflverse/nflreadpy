"""nflverse metadata (nflverse_type, nflverse_timestamp) of parquet files."""

import io
import warnings
from contextlib import suppress
from pathlib import Path

import polars as pl

# Skip other footer keys such as "ARROW:schema" and the R attributes ("r")
METADATA_PREFIX = "nflverse_"

# Polars operations return new frames without this attribute
_ATTRIBUTE = "_nflverse_metadata"


def _polars_reads_metadata() -> bool:
    """Whether the installed Polars version (1.30 or newer) can read metadata."""
    major, minor = pl.__version__.split(".")[:2]
    return (int(major), int(minor)) >= (1, 30)


def read_file_metadata(source: bytes | Path) -> dict[str, str]:
    """Read the nflverse_* key-value metadata of a parquet file.

    Args:
        source: Parquet file content or path.

    Returns:
        The nflverse_* entries, or an empty dict if there are none or Polars
        is older than 1.30.
    """
    if not _polars_reads_metadata():
        return {}

    try:
        file = io.BytesIO(source) if isinstance(source, bytes) else source
        raw = pl.read_parquet_metadata(file)
    except Exception:
        # Metadata is optional
        return {}

    return {key: value for key, value in raw.items() if key.startswith(METADATA_PREFIX)}


def attach_metadata(df: pl.DataFrame, metadata: dict[str, str]) -> pl.DataFrame:
    """Store metadata on a DataFrame and return the DataFrame."""
    # Metadata is optional, so never fail a load because of it
    with suppress(AttributeError):
        setattr(df, _ATTRIBUTE, dict(metadata))
    return df


def attached_metadata(df: pl.DataFrame) -> dict[str, str]:
    """Return a copy of the metadata stored on a DataFrame, without warnings."""
    return dict(getattr(df, _ATTRIBUTE, {}))


def copy_metadata(source: pl.DataFrame, target: pl.DataFrame) -> pl.DataFrame:
    """Copy the metadata of `source` to `target` and return `target`.

    Loaders that combine several files pass the last one, like
    `rbindlist_with_attrs()` in nflreadr.
    """
    return attach_metadata(target, attached_metadata(source))


def get_metadata(df: pl.DataFrame) -> dict[str, str]:
    """
    Get the nflverse metadata of a DataFrame returned by a load function.

    Args:
        df: A DataFrame returned by one of the `load_*()` functions.

    Returns:
        Dictionary with `nflverse_type` and `nflverse_timestamp`. Some data,
        e.g. play-by-play, also has the version of the package that built it,
        as `nflverse_nflfastR_version` (missing in older files). Empty for
        csv files, parquet files without metadata and frames not loaded by
        nflreadpy.

    Examples:
        >>> import nflreadpy as nfl
        >>> pbp = nfl.load_pbp(2025)
        >>> nfl.get_metadata(pbp)
        {'nflverse_timestamp': '2026-08-13 08:26:02 EDT',
         'nflverse_type': 'play by play data'}

    Note:
        Requires Polars 1.30 or newer. Older versions can't read the metadata,
        so the function warns and returns an empty dictionary.

        With several seasons the metadata of the last file is returned, like
        nflreadr. Frames you create with `filter()`, `pl.concat()` etc. have
        no metadata.
    """
    if not _polars_reads_metadata():
        warnings.warn(
            "Reading nflverse metadata requires Polars 1.30 or newer "
            f"(installed: {pl.__version__}).",
            stacklevel=2,
        )
    return attached_metadata(df)
