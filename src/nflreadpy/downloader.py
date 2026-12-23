"""Data downloading functionality for nflreadpy."""

from urllib.parse import urljoin

import polars as pl
import requests
from tqdm import tqdm

from .cache import get_cache_manager
from .config import DataFormat, get_config
from .metadata import attach_metadata, read_file_metadata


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

    def _fetch(self, url: str) -> bytes:
        """Download a file, with a progress bar if verbose."""
        config = get_config()
        if config.verbose:
            print(f"Downloading {url}")

        try:
            response = self.session.get(
                url, headers=self._get_headers(), timeout=config.timeout, stream=True
            )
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
        except requests.exceptions.RequestException as e:
            raise ConnectionError(f"Failed to download {url}: {e}") from e

    def _parse(self, url: str, content: bytes) -> pl.DataFrame:
        """Parse a file. `_build_url()` only returns parquet and csv URLs."""
        try:
            if url.endswith(".parquet"):
                data = pl.read_parquet(content)
                return attach_metadata(data, read_file_metadata(content))
            return pl.read_csv(content, null_values=["NA", "NULL", ""])
        except pl.exceptions.PolarsError as e:
            raise ValueError(f"Failed to parse data from {url}: {e}") from e

    def _download_file(self, url: str) -> pl.DataFrame:
        """Get a data file from the cache, or download and cache it."""
        data = self.cache.get(url)
        if data is None:
            data = self._parse(url, self._fetch(url))
            self.cache.set(url, data)
        return data

    def download(
        self,
        repository: str,
        path: str,
        format: DataFormat = DataFormat.PARQUET,
    ) -> pl.DataFrame:
        """
        Download data from an nflverse repository.

        Args:
            repository: The repository name (e.g., 'nflverse-data')
            path: The path to the data file within the repository
            format: Data format (parquet or csv)

        Returns:
            Polars DataFrame with the requested data
        """
        url = self._build_url(repository, path, format)
        return self._download_file(url)


# Global downloader instance
_downloader = NflverseDownloader()


def get_downloader() -> NflverseDownloader:
    """Get the global downloader instance."""
    return _downloader
