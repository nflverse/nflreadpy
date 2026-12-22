"""Unit tests for nflreadpy.downloader with fake HTTP responses."""

import io

import polars as pl
import pytest
import requests

from nflreadpy.config import DataFormat, update_config
from nflreadpy.downloader import get_downloader

DATA = pl.DataFrame({"season": [2024, 2025], "team": ["KC", None]})


def to_parquet(df):
    buffer = io.BytesIO()
    df.write_parquet(buffer)
    return buffer.getvalue()


@pytest.fixture
def serve(monkeypatch):
    """Return a function that sets the response, and records the requests."""

    def set_response(content=b"", status=200, error=None):
        sent = []

        def send(self, request, **kwargs):
            sent.append((request, kwargs))
            if error is not None:
                raise error
            response = requests.Response()
            response.status_code = status
            response.url = request.url
            response.headers["content-length"] = str(len(content))
            response.raw = io.BytesIO(content)
            return response

        monkeypatch.setattr(requests.Session, "send", send)
        return sent

    return set_response


@pytest.mark.parametrize("verbose", [False, True])
def test_download_parquet(serve, capsys, verbose):
    # Larger than one chunk
    df = pl.DataFrame({"a": range(20_000)})
    sent = serve(to_parquet(df))
    update_config(verbose=verbose)

    assert get_downloader().download("nflverse-data", "a/b").equals(df)
    url = "https://github.com/nflverse/nflverse-data/releases/download/a/b.parquet"
    assert [request.url for request, _ in sent] == [url]
    assert capsys.readouterr().out == (f"Downloading {url}\n" if verbose else "")


def test_download_csv(serve):
    serve(b"season,team\n2024,KC\n2025,NA\n")
    df = get_downloader().download("dynastyprocess", "x", format=DataFormat.CSV)
    assert df.equals(DATA)


def test_config_is_used_for_requests(serve):
    sent = serve(to_parquet(DATA))
    update_config(user_agent="test agent", timeout=5)
    get_downloader().download("nflverse-data", "a/b")
    ((request, kwargs),) = sent
    assert request.headers["User-Agent"] == "test agent"
    assert kwargs["timeout"] == 5


def test_second_download_uses_cache(serve):
    sent = serve(to_parquet(DATA))
    for _ in range(2):
        assert get_downloader().download("nflverse-data", "a/b").equals(DATA)
    assert len(sent) == 1


@pytest.mark.parametrize(
    "response", [{"status": 404}, {"error": requests.exceptions.Timeout("too slow")}]
)
def test_failed_download(serve, response):
    serve(**response)
    with pytest.raises(ConnectionError, match="Failed to download .*a/b.parquet"):
        get_downloader().download("nflverse-data", "a/b")


@pytest.mark.parametrize("format", list(DataFormat))
def test_unreadable_file(serve, format):
    serve(b"")
    with pytest.raises(ValueError, match="Failed to parse data from"):
        get_downloader().download("nflverse-data", "a/b", format=format)


def test_corrupted_parquet_file(serve):
    serve(b"not a parquet file")
    with pytest.raises(ValueError, match="Failed to parse data from"):
        get_downloader().download("nflverse-data", "a/b")


def test_other_errors_are_not_hidden(serve, monkeypatch):
    """Only errors of Polars mean that the file can't be parsed."""

    def fail(*args, **kwargs):
        raise RuntimeError("a bug")

    serve(to_parquet(DATA))
    monkeypatch.setattr(pl, "read_parquet", fail)
    with pytest.raises(RuntimeError, match="a bug"):
        get_downloader().download("nflverse-data", "a/b")


def test_unknown_repository():
    with pytest.raises(ValueError, match="Unknown repository: x"):
        get_downloader().download("x", "a/b")
