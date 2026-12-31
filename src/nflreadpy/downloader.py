"""Data downloading functionality for nflreadpy."""

import random
import time
from collections.abc import Mapping
from urllib.parse import urljoin

import polars as pl
import requests
from tqdm import tqdm

from .cache import get_cache_manager
from .config import DataFormat, get_config
from .metadata import attach_metadata, read_file_metadata

# GitHub sometimes answers 404 for a release asset for a moment, e.g. while it is
# replaced
_TRANSIENT_STATUS_CODES = {404, 408, 429, 500, 502, 503, 504}
_MAX_RETRY_DELAY = 60


def _is_transient(error: requests.exceptions.RequestException) -> bool:
    """Check if a failed request is worth another try."""
    if error.response is not None:
        return error.response.status_code in _TRANSIENT_STATUS_CODES
    return isinstance(
        error,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ),
    )


def _retry_delay(error: requests.exceptions.RequestException, tries: int) -> float:
    """Get the seconds to wait before the next try.

    Uses the `Retry-After` header if the server sends seconds, otherwise
    exponential backoff with jitter.
    """
    if error.response is not None:
        retry_after = error.response.headers.get("Retry-After", "")
        if retry_after.isdecimal():
            return min(int(retry_after), _MAX_RETRY_DELAY)
    return min(random.uniform(1, 2**tries), _MAX_RETRY_DELAY)


class NflverseDownloader:
    """Downloads data from nflverse repositories."""

    BASE_URLS = {
        "nflverse-data": "https://github.com/nflverse/nflverse-data/releases/download/",
        "dynastyprocess": "https://github.com/dynastyprocess/data/raw/master/files/",
        "ffopportunity": "https://github.com/ffverse/ffopportunity/releases/download/",
    }

    def __init__(self) -> None:
        self.session = requests.Session()
        self.cache = get_cache_manager()

    def _get_headers(self) -> dict[str, str]:
        """Get HTTP headers for requests."""
        config = get_config()
        return {
            "User-Agent": config.user_agent,
            "Accept": "application/octet-stream, text/csv, */*",
        }

    def _build_url(self, repository: str, path: str, format_type: DataFormat) -> str:
        """Build the full URL for a data file."""
        if repository not in self.BASE_URLS:
            raise ValueError(f"Unknown repository: {repository}")

        base_url = self.BASE_URLS[repository]

        # Add format extension if not present
        if not path.endswith((".parquet", ".csv")):
            ext = ".parquet" if format_type == DataFormat.PARQUET else ".csv"
            path = f"{path}{ext}"

        return urljoin(base_url, path)

    def _request(self, url: str) -> bytes:
        """Request a file once, with a progress bar if verbose."""
        config = get_config()
        with self.session.get(
            url, headers=self._get_headers(), timeout=config.timeout, stream=True
        ) as response:
            response.raise_for_status()

            total_size = int(response.headers.get("content-length", 0))
            if not config.verbose or total_size == 0:
                return response.content

            chunks = []
            with tqdm(
                total=total_size, unit="B", unit_scale=True, desc="Downloading"
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    chunks.append(chunk)
                    pbar.update(len(chunk))
            return b"".join(chunks)

    def _fetch(self, url: str) -> bytes:
        """Download a file. Transient failures are retried like in nflreadr."""
        config = get_config()
        if config.verbose:
            print(f"Downloading {url}")

        tries = 0
        while True:
            tries += 1
            try:
                return self._request(url)
            except requests.exceptions.RequestException as e:
                if tries >= config.retry_max_tries or not _is_transient(e):
                    times = "once" if tries == 1 else f"{tries} times"
                    raise ConnectionError(
                        f"Failed to download {url} (tried {times}): {e}"
                    ) from e
                delay = _retry_delay(e, tries)
                if config.verbose:
                    print(
                        f"{e}. Trying again in {delay:.1f} seconds "
                        f"({tries + 1}/{config.retry_max_tries})"
                    )
            time.sleep(delay)

    def _parse(
        self, url: str, content: bytes, csv_types: Mapping[str, type[pl.DataType]]
    ) -> pl.DataFrame:
        """Parse a file. `_build_url()` only returns parquet and csv URLs."""
        try:
            if url.endswith(".parquet"):
                data = pl.read_parquet(content)
                return attach_metadata(data, read_file_metadata(content))
            # Old Polars versions misread overrides of columns that don't exist
            columns = pl.read_csv(content, n_rows=0, infer_schema_length=0).columns
            # Use all rows to guess the types of columns that aren't in `csv_types`
            return pl.read_csv(
                content,
                null_values=["NA", "NULL", ""],
                schema_overrides={c: t for c, t in csv_types.items() if c in columns},
                infer_schema_length=None,
            )
        except pl.exceptions.PolarsError as e:
            raise ValueError(f"Failed to parse data from {url}: {e}") from e

    def _download_file(
        self, url: str, csv_types: Mapping[str, type[pl.DataType]]
    ) -> pl.DataFrame:
        """Get a data file from the cache, or download and cache it."""
        # Cached csv data depends on the types, e.g. those of older versions
        key = f"{url}#{csv_types}" if csv_types else url
        data = self.cache.get(key)
        if data is None:
            data = self._parse(url, self._fetch(url), csv_types)
            self.cache.set(key, data)
        return data

    def download(
        self,
        repository: str,
        path: str,
        format: DataFormat = DataFormat.PARQUET,
        csv_types: Mapping[str, type[pl.DataType]] | None = None,
    ) -> pl.DataFrame:
        """
        Download data from an nflverse repository.

        Args:
            repository: The repository name (e.g., 'nflverse-data')
            path: The path to the data file within the repository
            format: Data format (parquet or csv)
            csv_types: Types of csv columns, as csv files don't store them.
                Columns that aren't in the file are ignored.

        Returns:
            Polars DataFrame with the requested data
        """
        url = self._build_url(repository, path, format)
        return self._download_file(url, csv_types or {})


# Global downloader instance
_downloader = NflverseDownloader()


def get_downloader() -> NflverseDownloader:
    """Get the global downloader instance."""
    return _downloader
