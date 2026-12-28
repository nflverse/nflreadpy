"""Caching functionality for nflreadpy.

This module provides intelligent caching capabilities for NFL data to improve performance
and reduce network requests. It supports both memory and filesystem caching with
configurable expiration and cache modes.

The caching system is designed to be transparent to users - data functions automatically
check the cache before downloading and store results after successful downloads.

Key Features:
- Memory caching for fast repeated access
- Filesystem caching for persistence across sessions
- Configurable cache duration and storage location
- Automatic cache expiration and cleanup

Examples:
    >>> import nflreadpy as nfl
    >>>
    >>> # Data is automatically cached
    >>> pbp = nfl.load_pbp([2023])
    >>>
    >>> # Subsequent calls use cached data
    >>> pbp_again = nfl.load_pbp([2023])  # Much faster!
    >>>
    >>> # Clear all cached data
    >>> nfl.clear_cache()
"""

import hashlib
import re
import time
import warnings
from contextlib import suppress
from pathlib import Path

import polars as pl

from .config import CacheMode, get_config
from .metadata import (
    attach_metadata,
    attached_metadata,
    copy_metadata,
    read_file_metadata,
)


def _cache_files(directory: Path) -> list[Path]:
    """Only count or clear files with the names written by CacheManager."""
    return [
        path
        for path in directory.glob("*.parquet")
        if re.fullmatch(r"[0-9a-f]{32}\.parquet", path.name) and path.is_file()
    ]


class CacheManager:
    """Manages caching for nflreadpy data.

    The CacheManager handles both memory and filesystem caching of NFL data to improve
    performance and reduce network requests. It supports configurable cache modes and
    automatic expiration of cached data.

    Attributes:
        _memory_cache: Internal dictionary storing cached DataFrames with timestamps.
    """

    def __init__(self) -> None:
        """Initialize a new CacheManager instance."""
        self._memory_cache: dict[str, tuple[pl.DataFrame, float]] = {}

    def _get_cache_key(self, url: str) -> str:
        """Generate a unique cache key from the URL.

        Args:
            url: The data source URL.

        Returns:
            MD5 hash string to use as cache key.
        """
        return hashlib.md5(url.encode()).hexdigest()

    def _get_file_path(self, cache_key: str) -> Path:
        """Get the filesystem path for storing cached data.

        Args:
            cache_key: The unique cache identifier.

        Returns:
            Path to the cache file.
        """
        return get_config().cache_dir / f"{cache_key}.parquet"

    def get(self, url: str) -> pl.DataFrame | None:
        """Retrieve cached data if available and not expired.

        Args:
            url: The data source URL.

        Returns:
            Cached DataFrame if available and valid, None otherwise.

        Note:
            Checks memory cache first (if using MEMORY mode), then filesystem cache.
            Automatically removes expired cache entries.
        """
        config = get_config()

        if config.cache_mode == CacheMode.OFF:
            return None

        cache_key = self._get_cache_key(url)
        current_time = time.time()

        # Try memory cache first
        if config.cache_mode == CacheMode.MEMORY:
            cached_item = self._memory_cache.get(cache_key)
            if cached_item:
                data, timestamp = cached_item
                if current_time - timestamp < config.cache_duration:
                    # Changes to the returned frame must not affect the cache
                    return copy_metadata(data, data.clone())
                # Remove expired item
                del self._memory_cache[cache_key]

        # Try filesystem cache
        elif config.cache_mode == CacheMode.FILESYSTEM:
            file_path = self._get_file_path(cache_key)
            if file_path.exists():
                try:
                    # Check if file is expired based on modification time
                    file_mtime = file_path.stat().st_mtime
                    if current_time - file_mtime < config.cache_duration:
                        data = pl.read_parquet(file_path)
                        attach_metadata(data, read_file_metadata(file_path))
                        return data
                    # Remove expired cache file
                    file_path.unlink(missing_ok=True)
                except (pl.exceptions.PolarsError, OSError) as e:
                    warnings.warn(
                        f"Failed to read cache file {file_path}: {e}", stacklevel=2
                    )
                    # Remove corrupted cache file
                    with suppress(OSError):
                        file_path.unlink(missing_ok=True)

        return None

    def set(self, url: str, data: pl.DataFrame) -> None:
        """Store data in the cache.

        Args:
            url: The data source URL.
            data: The DataFrame to cache.

        Note:
            Storage location depends on cache mode configuration:
            - MEMORY: Stores in memory with timestamp
            - FILESYSTEM: Saves as Parquet file with current timestamp
            - OFF: No caching performed
        """
        config = get_config()

        if config.cache_mode == CacheMode.OFF:
            return

        cache_key = self._get_cache_key(url)

        # Store in memory cache
        if config.cache_mode == CacheMode.MEMORY:
            copy = copy_metadata(data, data.clone())
            self._memory_cache[cache_key] = (copy, time.time())

        # Store in filesystem cache
        elif config.cache_mode == CacheMode.FILESYSTEM:
            file_path = self._get_file_path(cache_key)
            try:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                # Keep the nflverse metadata in the cache file
                metadata = attached_metadata(data)
                if metadata:
                    data.write_parquet(file_path, metadata=metadata)
                else:
                    data.write_parquet(file_path)
            except (pl.exceptions.PolarsError, OSError) as e:
                warnings.warn(
                    f"Failed to write cache file {file_path}: {e}", stacklevel=2
                )

    def clear(self) -> None:
        """Clear all cache entries.

        Examples:
            >>> cache_manager = get_cache_manager()
            >>> cache_manager.clear()

        Note:
            Always clears the memory cache. Clears the filesystem cache only if
            the cache mode is FILESYSTEM.
        """
        config = get_config()

        # Clear memory cache
        self._memory_cache.clear()

        # Clear filesystem cache
        if config.cache_mode == CacheMode.FILESYSTEM:
            cache_dir = config.cache_dir
            if cache_dir.exists():
                for cache_file in _cache_files(cache_dir):
                    cache_file.unlink()

    def size(self) -> dict[str, int | float]:
        """Get cache size and entry count information.

        Returns:
            Dictionary containing cache statistics:
            - memory_entries: Number of entries in memory cache
            - filesystem_entries: Number of files in filesystem cache (if enabled)
            - filesystem_size_mb: Total size of filesystem cache in MB (if enabled)

        Examples:
            >>> cache_manager = get_cache_manager()
            >>> stats = cache_manager.size()
            >>> print(f"Memory entries: {stats['memory_entries']}")
            >>> print(f"Disk entries: {stats.get('filesystem_entries', 0)}")
        """
        config = get_config()
        result: dict[str, int | float] = {"memory_entries": len(self._memory_cache)}

        if config.cache_mode == CacheMode.FILESYSTEM:
            cache_dir = config.cache_dir
            if cache_dir.exists():
                cache_files = _cache_files(cache_dir)
                result["filesystem_entries"] = len(cache_files)
                result["filesystem_size_mb"] = sum(
                    f.stat().st_size for f in cache_files
                ) / (1024 * 1024)
            else:
                result["filesystem_entries"] = 0
                result["filesystem_size_mb"] = 0.0

        return result


# Global cache manager instance
_cache_manager = CacheManager()


def get_cache_manager() -> CacheManager:
    """Get the global cache manager instance.

    Returns:
        The singleton CacheManager instance used by all nflreadpy functions.

    Examples:
        >>> cache_manager = get_cache_manager()
        >>> cache_stats = cache_manager.size()
        >>> cache_manager.clear()
    """
    return _cache_manager


def clear_cache() -> None:
    """Clear all cached data.

    This is the main function for clearing nflreadpy's cache. It provides a simple
    interface to the underlying CacheManager functionality.

    Examples:
        >>> import nflreadpy as nfl
        >>> nfl.clear_cache()

    Note:
        This affects both memory and filesystem cache depending on your
        cache configuration. See nflreadpy.config for cache settings.

    See Also:
        [nflreadr clear_cache reference](https://nflreadr.nflverse.com/reference/clear_cache.html)
    """
    _cache_manager.clear()
