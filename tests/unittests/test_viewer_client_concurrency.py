import asyncio
from types import SimpleNamespace

from bespokelabs.curator import client as client_module
from bespokelabs.curator.client import Client


class _LoopBoundAsyncClient:
    """Fake AsyncClient that enforces single-event-loop affinity like real httpx/httpcore."""

    def __init__(self):
        self._loop = asyncio.get_running_loop()
        self.is_closed = False
        self.requests = []

    def _check_loop(self):
        if self.is_closed:
            raise RuntimeError("Client is closed")
        if asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("Event loop mismatch")

    async def put(self, url, json=None, headers=None):
        self._check_loop()
        await asyncio.sleep(0.01)
        self.requests.append(("PUT", url, json))
        return SimpleNamespace(status_code=200, text="")

    async def post(self, url, data=None, headers=None):
        self._check_loop()
        await asyncio.sleep(0)
        self.requests.append(("POST", url, data))
        return SimpleNamespace(status_code=200, text="")

    async def aclose(self):
        self._check_loop()
        self.is_closed = True


def _run_in_fresh_loop(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def test_client_handles_sequential_event_loops_without_closed_loop_error(monkeypatch):
    created_clients = []

    def _factory():
        c = _LoopBoundAsyncClient()
        created_clients.append(c)
        return c

    monkeypatch.setattr(client_module.httpx, "AsyncClient", _factory)

    client = Client(hosted=True)
    client._session = "sess-multi-file"

    # Simulate BaseOnlineRequestProcessor.requests_to_responses running each
    # request file in its own distinct event loop (even if nest_asyncio patched asyncio.run).
    _run_in_fresh_loop(client.stream_response('{"row": 0}', 0))
    _run_in_fresh_loop(client.stream_response('{"row": 1}', 1))
    _run_in_fresh_loop(client.log_cost_projection(SimpleNamespace(cost_info=lambda: {"total_cost_milli_dollars": 5}), force_log=True))

    async def _finish_in_same_loop():
        await client.session_completed()
        await client.close()

    _run_in_fresh_loop(_finish_in_same_loop())

    assert len(created_clients) == 4
    assert created_clients[-1].is_closed is True


def test_update_state_reuses_shared_async_client_within_same_loop(monkeypatch):
    created_clients = []

    def _factory():
        c = _LoopBoundAsyncClient()
        created_clients.append(c)
        return c

    monkeypatch.setattr(client_module.httpx, "AsyncClient", _factory)

    client = Client(hosted=True)
    client._session = "sess-reuse"

    async def _run():
        await client.session_inprogress()
        await client.stream_response('{"row": 0}', 0)
        await client.log_cost_projection(SimpleNamespace(cost_info=lambda: {"total_cost_milli_dollars": 1}))
        await client.session_completed()
        await client.close()
        # Second close must be a safe no-op.
        await client.close()

    asyncio.run(_run())

    assert len(created_clients) == 1
    assert len(created_clients[0].requests) == 4
    assert created_clients[0].is_closed is True


def test_log_cost_projection_thundering_herd_throttled_under_concurrency(monkeypatch):
    created_clients = []

    def _factory():
        c = _LoopBoundAsyncClient()
        created_clients.append(c)
        return c

    monkeypatch.setattr(client_module.httpx, "AsyncClient", _factory)

    client = Client(hosted=True)
    client._session = "sess-herd"
    tracker = SimpleNamespace(cost_info=lambda: {"total_cost_milli_dollars": 10})

    async def _run():
        await asyncio.gather(*(client.log_cost_projection(tracker) for _ in range(12)))
        # force_log=True must still bypass the 10-second throttle.
        await client.log_cost_projection(tracker, force_log=True)
        await client.close()

    asyncio.run(_run())

    put_requests = [r for r in created_clients[0].requests if r[0] == "PUT"]
    assert len(put_requests) == 2


def test_hosted_client_without_session_skips_network_requests(monkeypatch):
    def _fail_factory():
        raise AssertionError("httpx.AsyncClient should not be created when session is None")

    monkeypatch.setattr(client_module.httpx, "AsyncClient", _fail_factory)

    client = Client(hosted=True)
    assert client.session is None

    async def _run():
        await client.session_inprogress()
        await client.stream_response('{"row": 0}', 0)
        await client.log_cost_projection(SimpleNamespace(cost_info=lambda: {"total_cost_milli_dollars": 1}))
        await client.session_completed()
        await client.session_failed()
        await client.close()

    asyncio.run(_run())


def test_close_drops_stale_client_from_closed_loop_safely(monkeypatch):
    monkeypatch.setattr(client_module.httpx, "AsyncClient", _LoopBoundAsyncClient)

    client = Client(hosted=True)
    client._session = "sess-stale"

    async def _create_in_loop1():
        client._get_async_client()

    asyncio.run(_create_in_loop1())
    assert client._async_client is not None

    # Calling close() in a brand-new loop must drop the stale client without raising.
    asyncio.run(client.close())
    assert client._async_client is None


def test_semaphore_rotates_across_event_loops_when_saturated(monkeypatch):
    created_clients = []

    def _factory():
        c = _LoopBoundAsyncClient()
        created_clients.append(c)
        return c

    monkeypatch.setattr(client_module.httpx, "AsyncClient", _factory)
    monkeypatch.setattr(client_module, "N_CONCURRENT_VIEWER_REQUESTS", 2)

    client = Client(hosted=True)
    client._session = "sess-sem-rotate"
    sem_loop1 = client.semaphore

    async def _saturate_loop1():
        # Exceeding N_CONCURRENT_VIEWER_REQUESTS forces waiters to bind the semaphore to loop 1.
        await asyncio.gather(*(client.session_inprogress() for _ in range(5)))
        await client.close()

    _run_in_fresh_loop(_saturate_loop1())

    async def _saturate_loop2():
        await asyncio.gather(*(client.stream_response('{"row": 0}', i) for i in range(5)))
        await client.session_completed()
        await client.close()

    _run_in_fresh_loop(_saturate_loop2())

    assert client.semaphore is not sem_loop1
    assert len(created_clients) == 2
    assert created_clients[1].is_closed is True
