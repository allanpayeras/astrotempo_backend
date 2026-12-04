import pytest
import asyncio

from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import downloader_wrf

# ---------------------------------------------------------------------------
# Async Context Manager Helpers for aiohttp Mocking
# ---------------------------------------------------------------------------


class _AsyncChunkIterator:
    """Async iterator yielding byte chunks."""

    def __init__(self, chunks: list[bytes]):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class _MockResponse:
    """Mock aiohttp ClientResponse supporting `async with`."""

    def __init__(
        self,
        status: int = 200,
        chunks: list[bytes] | None = None,
        exc: BaseException | None = None,
    ):
        self.status = status
        self._chunks = chunks or []
        self._exc = exc
        self.content = MagicMock()
        self.content.iter_chunked = MagicMock(side_effect=self._iter_chunked)

    def _iter_chunked(self, _chunk_size: int):
        if self._exc is not None:
            raise self._exc
        return _AsyncChunkIterator(self._chunks)

    async def __aenter__(self):
        if isinstance(self._exc, asyncio.TimeoutError):
            raise self._exc
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return False


class _MockSession:
    """Mock aiohttp ClientSession whose `.get()` returns async context managers."""

    def __init__(self, responses: list[_MockResponse]):
        self._responses = list(responses)
        self.calls: list[str] = []

    def get(self, url: str, timeout=None):
        self.calls.append(url)
        if not self._responses:
            raise RuntimeError("No more mock responses configured")
        return self._responses.pop(0)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return False


# ---------------------------------------------------------------------------
# Tests for download_file
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_download_file_success(tmp_path: Path):
    dest = tmp_path / "nested" / "sample.grib2"
    session = _MockSession([_MockResponse(status=200, chunks=[b"part1-", b"part2"])])

    await downloader_wrf.download_file(
        session, "https://example.com/sample.grib2", dest
    )

    assert dest.exists()
    assert dest.read_bytes() == b"part1-part2"
    assert len(session.calls) == 1


@pytest.mark.asyncio
async def test_download_file_404_does_not_retry(tmp_path: Path):
    dest = tmp_path / "missing.grib2"
    session = _MockSession([_MockResponse(status=404)])

    await downloader_wrf.download_file(
        session, "https://example.com/missing.grib2", dest
    )

    assert not dest.exists()
    assert len(session.calls) == 1


@pytest.mark.asyncio
async def test_download_file_retries_on_500_then_succeeds(tmp_path: Path):
    dest = tmp_path / "flaky.grib2"
    session = _MockSession(
        [
            _MockResponse(status=500),
            _MockResponse(status=503),
            _MockResponse(status=200, chunks=[b"recovered"]),
        ]
    )

    await downloader_wrf.download_file(session, "https://example.com/flaky.grib2", dest)

    assert dest.exists()
    assert dest.read_bytes() == b"recovered"
    assert len(session.calls) == 3


@pytest.mark.asyncio
async def test_download_file_cleans_up_partial_file_on_error(tmp_path: Path):
    dest = tmp_path / "broken.grib2"

    class _FailingStreamResponse(_MockResponse):
        def __init__(self):
            super().__init__(status=200, chunks=[b"partial-bytes"])
            self._first_call = True

        def _iter_chunked(self, _chunk_size: int):
            if self._first_call:
                self._first_call = False

                async def _gen():
                    yield b"partial-bytes"
                    raise ConnectionResetError("stream dropped")

                return _gen()
            return _AsyncChunkIterator([])

    session = _MockSession(
        [_FailingStreamResponse(), _MockResponse(status=200, chunks=[b"complete"])]
    )

    await downloader_wrf.download_file(
        session, "https://example.com/broken.grib2", dest
    )

    assert dest.exists()
    assert dest.read_bytes() == b"complete"


@pytest.mark.asyncio
async def test_download_file_exhausts_retries_on_timeout(tmp_path: Path):
    dest = tmp_path / "slow.grib2"
    session = _MockSession(
        [
            _MockResponse(exc=asyncio.TimeoutError()),
            _MockResponse(exc=asyncio.TimeoutError()),
            _MockResponse(exc=asyncio.TimeoutError()),
        ]
    )

    await downloader_wrf.download_file(session, "https://example.com/slow.grib2", dest)

    assert not dest.exists()
    assert len(session.calls) == downloader_wrf.RETRIES


# ---------------------------------------------------------------------------
# Tests for download_many
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_download_many_empty_list(tmp_path: Path):
    with patch("downloader_wrf.aiohttp.ClientSession") as mock_session_cls:
        mock_session_cls.return_value = _MockSession([])
        await downloader_wrf.download_many([], tmp_path)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_download_many_downloads_all_files(tmp_path: Path):
    urls = [
        "https://example.com/file_a.grib2",
        "https://example.com/file_b.grib2",
    ]
    responses = [
        _MockResponse(status=200, chunks=[b"AAA"]),
        _MockResponse(status=200, chunks=[b"BBB"]),
    ]

    with patch("downloader_wrf.aiohttp.ClientSession") as mock_session_cls:
        mock_session_cls.return_value = _MockSession(responses)
        await downloader_wrf.download_many(urls, tmp_path)

    assert (tmp_path / "file_a.grib2").read_bytes() == b"AAA"
    assert (tmp_path / "file_b.grib2").read_bytes() == b"BBB"


# ---------------------------------------------------------------------------
# Tests for get_latest_forecast_run_hour
# ---------------------------------------------------------------------------


def test_get_latest_forecast_run_hour_picks_highest_valid_hour():
    target_date = datetime(2026, 11, 26, tzinfo=timezone.utc)

    def _fake_head(url: str, timeout: int = 10):
        resp = MagicMock()
        if url.endswith("/00/") or url.endswith("/12/"):
            resp.status_code = 200
        elif url.endswith("/18/"):
            resp.status_code = 403  # directory listing forbidden, run exists
        else:
            resp.status_code = 404
        return resp

    with patch("downloader_wrf.requests.head", side_effect=_fake_head):
        hour = downloader_wrf.get_latest_forecast_run_hour(target_date)

    assert hour == 18


def test_get_latest_forecast_run_hour_raises_when_none_available():
    target_date = datetime(2026, 11, 26, tzinfo=timezone.utc)

    def _fake_head(url: str, timeout: int = 10):
        resp = MagicMock()
        resp.status_code = 404
        return resp

    with patch("downloader_wrf.requests.head", side_effect=_fake_head):
        with pytest.raises(ValueError, match="No available forecast found"):
            downloader_wrf.get_latest_forecast_run_hour(target_date)


# ---------------------------------------------------------------------------
# Tests for get_latest_forecast_urls
# ---------------------------------------------------------------------------


def test_get_latest_forecast_urls_format_and_count():
    fixed_now = datetime(2026, 11, 26, 15, 0, tzinfo=timezone.utc)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now if tz is None else fixed_now.astimezone(tz)

    with (
        patch("downloader_wrf.datetime", _FixedDatetime),
        patch("downloader_wrf.get_latest_forecast_run_hour", return_value=12),
    ):
        urls = downloader_wrf.get_latest_forecast_urls()

    assert len(urls) == 24 * 7
    assert urls[0] == (
        "https://dataserver.cptec.inpe.br/dataserver_modelos/wrf/ams_07km/brutos/"
        "2026/11/26/12/WRF_cpt_07KM_2026112612_2026112613.grib2"
    )
    assert urls[-1] == (
        "https://dataserver.cptec.inpe.br/dataserver_modelos/wrf/ams_07km/brutos/"
        "2026/11/26/12/WRF_cpt_07KM_2026112612_2026120312.grib2"
    )


def test_get_latest_forecast_urls_falls_back_to_yesterday():
    fixed_now = datetime(2026, 11, 26, 1, 0, tzinfo=timezone.utc)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now if tz is None else fixed_now.astimezone(tz)

    def _run_hour_side_effect(d: datetime) -> int:
        if d.day == 26:
            raise ValueError("No forecast for today yet")
        return 18

    with (
        patch("downloader_wrf.datetime", _FixedDatetime),
        patch(
            "downloader_wrf.get_latest_forecast_run_hour",
            side_effect=_run_hour_side_effect,
        ),
    ):
        urls = downloader_wrf.get_latest_forecast_urls()

    assert len(urls) == 24 * 7
    assert urls[0].startswith(
        "https://dataserver.cptec.inpe.br/dataserver_modelos/wrf/ams_07km/brutos/"
        "2026/11/25/18/WRF_cpt_07KM_2026112518_2026112519.grib2"
    )


# ---------------------------------------------------------------------------
# Tests for get_current_latest_files and update_forecast_data
# ---------------------------------------------------------------------------


def test_get_current_latest_files_missing_dir(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert downloader_wrf.get_current_latest_files() == []


def test_get_current_latest_files_lists_only_files(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    latest_dir = tmp_path / "latest_wrf_files"
    latest_dir.mkdir()
    (latest_dir / "a.grib2").write_bytes(b"data")
    (latest_dir / "b.grib2").write_bytes(b"data")
    (latest_dir / "subdir").mkdir()

    files = downloader_wrf.get_current_latest_files()
    assert sorted(files) == ["a.grib2", "b.grib2"]


@pytest.mark.asyncio
async def test_update_forecast_data_skips_when_up_to_date(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    latest_dir = tmp_path / "latest_wrf_files"
    latest_dir.mkdir()
    (latest_dir / "file1.grib2").write_bytes(b"existing")

    with (
        patch(
            "downloader_wrf.get_latest_forecast_urls",
            return_value=["https://example.com/file1.grib2"],
        ),
        patch("downloader_wrf.download_many") as mock_download_many,
    ):
        await downloader_wrf.update_forecast_data()

    mock_download_many.assert_not_awaited()
    assert (latest_dir / "file1.grib2").read_bytes() == b"existing"


@pytest.mark.asyncio
async def test_update_forecast_data_stages_new_files_and_replaces_old(
    tmp_path: Path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    latest_dir = tmp_path / "latest_wrf_files"
    latest_dir.mkdir()
    (latest_dir / "stale.grib2").write_bytes(b"old")

    sample_urls = [
        "https://example.com/stale.grib2",
        "https://example.com/new_file.grib2",
    ]

    async def _fake_download_many(urls, output_dir):
        output_path = Path(output_dir)
        for u in urls:
            (output_path / u.split("/")[-1]).write_bytes(b"fresh-content")

    with (
        patch("downloader_wrf.get_latest_forecast_urls", return_value=sample_urls),
        patch("downloader_wrf.download_many", side_effect=_fake_download_many),
    ):
        await downloader_wrf.update_forecast_data()

    assert not (latest_dir / "stale.grib2").exists()
    assert (latest_dir / "new_file.grib2").read_bytes() == b"fresh-content"
