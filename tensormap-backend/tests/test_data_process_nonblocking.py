"""Regression tests: heavy data-process handlers must not block the event loop.

The four endpoints covered here call synchronous pandas/DB code (``pd.read_csv``,
``DataFrame.corr()``, a full-file row count, ...). Declared ``async def`` they run
on the event loop, so one large CSV request freezes every other request, including
the Socket.IO events that carry training progress. Declared ``def``, FastAPI runs
them in its threadpool and the loop stays free to serve other clients.

Each test blocks the handler on a ``threading.Event`` and checks that ``GET
/health`` still answers while that request is in flight. Against the original
``async def`` handlers this times out; with ``def`` handlers it passes.
"""

import asyncio
import contextlib
import threading
import uuid

import httpx
import pytest

import app.routers.data_process as data_process_router
from app.main import app

BLOCKING_CASES = [
    ("stats", "get_column_stats_service"),
    ("distribution", "get_feature_distribution_service"),
    ("correlation", "get_correlation_matrix"),
    ("file", "get_file_data"),
]

BLOCK_TIMEOUT_SECONDS = 5.0
PROBE_TIMEOUT_SECONDS = 2.5


@pytest.mark.parametrize(("route_segment", "service_name"), BLOCKING_CASES)
async def test_data_process_handler_does_not_block_the_event_loop(monkeypatch, route_segment, service_name):
    """A blocked data-process handler must not prevent /health from answering."""
    started = threading.Event()
    release = threading.Event()

    def blocking_service(*_args, **_kwargs):
        started.set()
        release.wait(timeout=BLOCK_TIMEOUT_SECONDS)
        return {"success": True, "message": "blocked", "data": []}, 200

    monkeypatch.setattr(data_process_router, service_name, blocking_service)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        slow_request = asyncio.create_task(client.get(f"/api/v1/data/process/{route_segment}/{uuid.uuid4()}"))

        async def probe_health_while_handler_is_blocked():
            assert await asyncio.to_thread(started.wait, PROBE_TIMEOUT_SECONDS), (
                "the data-process handler never started"
            )
            return await client.get("/health")

        try:
            health = await asyncio.wait_for(
                probe_health_while_handler_is_blocked(),
                timeout=PROBE_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            release.set()
            slow_request.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await slow_request
            raise AssertionError(
                f"GET /health did not answer while '{service_name}' was blocked: "
                "the data-process handler is running on the event loop instead of the threadpool"
            ) from None
        finally:
            release.set()

        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        slow_response = await slow_request
        assert slow_response.status_code == 200
        assert slow_response.json()["message"] == "blocked"
