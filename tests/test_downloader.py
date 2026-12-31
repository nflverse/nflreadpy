"""Unit tests for nflreadpy.downloader with fake HTTP responses."""

import io
import time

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


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Record the delays before retries instead of waiting."""
    delays = []
    monkeypatch.setattr(time, "sleep", delays.append)
    return delays


@pytest.fixture
def serve(monkeypatch):
    """Return a function that sets the response, and records the requests.

    `failures` are the arguments of responses that come before it.
    """

    def set_response(content=b"", status=200, error=None, failures=()):
        sent = []
        final = {"content": content, "status": status, "error": error}
        queue = list(failures)

        def send(self, request, **kwargs):
            sent.append((request, kwargs))
            return respond(request, **(queue.pop(0) if queue else final))

        def respond(request, content=b"", status=200, error=None, headers=None):
            if error is not None:
                raise error
            response = requests.Response()
            response.status_code = status
            response.url = request.url
            response.headers.update(headers or {})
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


def test_csv_types(serve):
    """IDs keep leading zeros, and types don't depend on the first rows."""
    rows = "1,NA,NA\n" + "NA,NA,NA\n" * 200 + "0123,2001-08-31,5\n"
    serve(("id,date,late\n" + rows).encode())
    df = get_downloader().download(
        "dynastyprocess",
        "file",
        format=DataFormat.CSV,
        csv_types={"id": pl.String, "date": pl.Date, "not_in_file": pl.String},
    )
    assert df.schema == {"id": pl.String, "date": pl.Date, "late": pl.Int64}
    assert df["id"][-1] == "0123"


@pytest.mark.parametrize("cache_mode", ["memory", "filesystem"])
def test_csv_types_are_part_of_the_cache_key(serve, cache_mode):
    update_config(cache_mode=cache_mode)
    sent = serve(b"id\n0123\n")

    def load(csv_types):
        return get_downloader().download(
            "dynastyprocess", "file", format=DataFormat.CSV, csv_types=csv_types
        )

    assert load(None)["id"].to_list() == [123]
    assert load({"id": pl.String})["id"].to_list() == ["0123"]
    assert load({"id": pl.String})["id"].to_list() == ["0123"]
    assert len(sent) == 2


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


def test_transient_failures_are_retried(serve, sleeps):
    failures = [
        {"status": 404},
        {"error": requests.exceptions.ChunkedEncodingError("cut off")},
        {"status": 503, "headers": {"Retry-After": "7"}},
        {"status": 429, "headers": {"Retry-After": "3600"}},
    ]
    sent = serve(to_parquet(DATA), failures=failures)
    update_config(retry_max_tries=5)

    assert get_downloader().download("nflverse-data", "a/b").equals(DATA)
    assert len(sent) == 5
    assert 1 <= sleeps[0] <= 2
    assert 1 <= sleeps[1] <= 4
    assert sleeps[2:] == [7, 60]


@pytest.mark.parametrize(
    ("response", "max_tries", "tries"),
    [
        ({"status": 404}, 3, 3),
        ({"status": 404}, 1, 1),
        ({"status": 403}, 3, 1),
        ({"error": requests.exceptions.TooManyRedirects("loop")}, 3, 1),
    ],
)
def test_retries_stop(serve, sleeps, response, max_tries, tries):
    """After the last try, or at once if the failure isn't transient."""
    sent = serve(**response)
    update_config(retry_max_tries=max_tries)
    with pytest.raises(ConnectionError, match="Failed to download"):
        get_downloader().download("nflverse-data", "a/b")
    assert len(sent) == tries
    assert len(sleeps) == tries - 1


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
