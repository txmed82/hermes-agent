"""Host filesystem routes must stay off the asyncio event loop and bound stalled syscalls.

Regression for a production outage on macOS where a wedged ``sandboxd`` caused
``os.access()`` / ``os.scandir()`` on TCC-protected folders (Desktop, Documents,
Downloads, Removable Volumes) to block indefinitely in the kernel:

- ``/api/fs/list`` and ``_fs_download_path`` called ``_agent_fs_path()`` (which
  calls ``os.access(host, os.R_OK)``) directly on the asyncio event loop,
  freezing ``/api/health`` and every WebSocket connection.
- Retrying clients against a stalled path would also exhaust ``asyncio.to_thread``'s
  shared worker pool if not isolated on bounded daemon probes with per-path
  stall deduplication.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path

import pytest

from hermes_cli import web_server, web_server_files
from hermes_cli.web_routers import files as file_routes

pytest.importorskip("httpx")
pytest.importorskip("starlette.testclient")
import httpx  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    previous_auth_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield test_client
    finally:
        if previous_auth_required is None:
            try:
                delattr(web_server.app.state, "auth_required")
            except AttributeError:
                pass
        else:
            web_server.app.state.auth_required = previous_auth_required


def _wait_for_probes_clear(timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with web_server_files._FS_PROBE_LOCK:
            if (
                not web_server_files._INFLIGHT_FS_PROBES
                and web_server_files._ACTIVE_FS_PROBE_COUNT == 0
                and web_server_files._STALLED_FS_PROBE_COUNT == 0
            ):
                return
        time.sleep(0.01)
    with web_server_files._FS_PROBE_LOCK:
        assert not web_server_files._INFLIGHT_FS_PROBES
        assert web_server_files._ACTIVE_FS_PROBE_COUNT == 0
        assert web_server_files._STALLED_FS_PROBE_COUNT == 0


def test_fs_list_does_not_block_event_loop_while_os_access_stalls(monkeypatch, tmp_path):
    """Heartbeats and /api/health stay responsive while os.access() blocks on a host path."""
    target_dir = tmp_path / "stalled-folder"
    target_dir.mkdir()
    (target_dir / "note.txt").write_text("ok")

    entered = threading.Event()
    release = threading.Event()
    real_access = os.access

    def _blocking_access(path, mode, *args, **kwargs):
        if Path(path) == target_dir.resolve():
            entered.set()
            release.wait(timeout=5.0)
        return real_access(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "access", _blocking_access)
    previous_auth = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False

    async def _scenario():
        ticks = 0
        stop = asyncio.Event()

        async def _heartbeat():
            nonlocal ticks
            while not stop.is_set():
                await asyncio.sleep(0.02)
                ticks += 1

        hb = asyncio.create_task(_heartbeat())
        await asyncio.sleep(0)
        transport = httpx.ASGITransport(app=web_server.app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                ac.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
                list_task = asyncio.create_task(ac.get("/api/fs/list", params={"path": str(target_dir)}))
                loop = asyncio.get_running_loop()
                assert await loop.run_in_executor(None, entered.wait, 5.0), "os.access was never reached"
                # While /api/fs/list is blocked inside os.access(), /api/health must answer promptly.
                health = await asyncio.wait_for(ac.get("/api/health"), timeout=2.0)
                assert health.status_code == 200
                await asyncio.sleep(0.25)
                release.set()
                resp = await asyncio.wait_for(list_task, timeout=5.0)
        finally:
            release.set()
            stop.set()
            await hb
        return resp, ticks

    try:
        resp, ticks = asyncio.run(_scenario())
    finally:
        if previous_auth is None:
            web_server.app.state.__dict__.pop("auth_required", None)
        else:
            web_server.app.state.auth_required = previous_auth
        _wait_for_probes_clear()

    assert resp.status_code == 200
    assert [e["name"] for e in resp.json()["entries"]] == ["note.txt"]
    assert ticks >= 5, f"event loop only ticked {ticks} time(s) while os.access() blocked"


def test_fs_list_times_out_deduplicates_stalled_paths_and_recovers(client, monkeypatch, tmp_path):
    """A stalled path returns ETIMEDOUT, short-circuits retries and descendants, keeps healthy
    paths working, and recovers automatically once the underlying syscall returns."""
    stalled_dir = tmp_path / "Desktop"
    stalled_dir.mkdir()
    (stalled_dir / "photo.png").write_bytes(b"png")
    healthy_dir = tmp_path / "workspace"
    healthy_dir.mkdir()
    (healthy_dir / "ok.txt").write_text("hi")

    entered = threading.Event()
    release = threading.Event()
    access_calls = 0
    real_access = os.access

    def _blocking_access(path, mode, *args, **kwargs):
        nonlocal access_calls
        if Path(path) == stalled_dir.resolve():
            access_calls += 1
            entered.set()
            release.wait(timeout=5.0)
        return real_access(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "access", _blocking_access)
    monkeypatch.setattr(file_routes, "_HOST_FS_IO_TIMEOUT_S", 0.15)
    monkeypatch.setattr(file_routes, "_HOST_FS_PROBE_TIMEOUT_S", 0.15)

    try:
        first = client.get("/api/fs/list", params={"path": str(stalled_dir)})
        assert first.status_code == 200
        assert first.json() == {"entries": [], "error": "ETIMEDOUT"}
        assert entered.is_set()
        assert access_calls == 1

        # Exact retry, child path, and managed-files route must all fail fast without spawning new probes.
        t0 = time.monotonic()
        retry = client.get("/api/fs/list", params={"path": str(stalled_dir)})
        child = client.get("/api/fs/list", params={"path": str(stalled_dir / "photo.png")})
        managed = client.get("/api/files", params={"path": str(stalled_dir)})
        elapsed = time.monotonic() - t0

        assert retry.status_code == 200
        assert retry.json() == {"entries": [], "error": "ETIMEDOUT"}
        assert child.status_code == 200
        assert child.json() == {"entries": [], "error": "ETIMEDOUT"}
        assert managed.status_code == 504
        assert access_calls == 1
        assert elapsed < 0.12, f"stalled retries should fail fast, took {elapsed:.3f}s"

        # Unrelated healthy paths remain unaffected.
        healthy = client.get("/api/fs/list", params={"path": str(healthy_dir)})
        assert healthy.status_code == 200
        assert [e["name"] for e in healthy.json()["entries"]] == ["ok.txt"]

        # Unblock the original syscall: the probe clears itself and subsequent requests succeed.
        release.set()
        _wait_for_probes_clear()

        recovered = client.get("/api/fs/list", params={"path": str(stalled_dir)})
        assert recovered.status_code == 200
        assert [e["name"] for e in recovered.json()["entries"]] == ["photo.png"]
    finally:
        release.set()
        _wait_for_probes_clear()


@pytest.mark.parametrize(
    "endpoint,method,make_kwargs",
    [
        ("/api/fs/read-text", "GET", lambda p: {"params": {"path": str(p)}}),
        ("/api/fs/read-data-url", "GET", lambda p: {"params": {"path": str(p)}}),
        ("/api/fs/download", "GET", lambda p: {"params": {"path": str(p)}}),
        ("/api/fs/write-text", "POST", lambda p: {"json": {"path": str(p), "content": "updated"}}),
        ("/api/fs/git-root", "GET", lambda p: {"params": {"path": str(p)}}),
    ],
)
def test_fs_routes_return_504_when_host_probe_stalls(
    client, monkeypatch, tmp_path, endpoint, method, make_kwargs,
):
    target = tmp_path / "doc.txt"
    target.write_text("hello")

    release = threading.Event()
    real_access = os.access
    real_stat = Path.stat

    def _blocking_access(path, mode, *args, **kwargs):
        if Path(path) == target.resolve():
            release.wait(timeout=5.0)
        return real_access(path, mode, *args, **kwargs)

    def _blocking_stat(self, *args, **kwargs):
        if self == target.resolve():
            release.wait(timeout=5.0)
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(os, "access", _blocking_access)
    if endpoint == "/api/fs/git-root":
        monkeypatch.setattr(Path, "stat", _blocking_stat)
    monkeypatch.setattr(file_routes, "_HOST_FS_PROBE_TIMEOUT_S", 0.12)
    monkeypatch.setattr(file_routes, "_HOST_FS_IO_TIMEOUT_S", 0.12)

    try:
        resp = client.request(method, endpoint, **make_kwargs(target))
        assert resp.status_code == 504
        assert "timed out" in resp.json()["detail"].lower()
    finally:
        release.set()
        _wait_for_probes_clear()


def test_stalled_probe_cap_and_concurrent_waiter_fail_fast(monkeypatch):
    """Concurrent waiters wake as soon as the owning probe stalls, and the global stalled-probe
    cap prevents unbounded thread accumulation across distinct hung paths."""
    release = threading.Event()
    entered_a = threading.Event()
    calls_a = 0

    def _stall_a():
        nonlocal calls_a
        calls_a += 1
        entered_a.set()
        release.wait(timeout=5.0)
        return "a"

    def _stall_b():
        release.wait(timeout=5.0)
        return "b"

    monkeypatch.setattr(web_server_files, "_MAX_STALLED_FS_PROBES", 2)

    async def _scenario():
        task_a = asyncio.create_task(
            web_server_files.run_host_fs_async("/tmp/stalled-a", _stall_a, timeout=0.12),
        )
        loop = asyncio.get_running_loop()
        assert await loop.run_in_executor(None, entered_a.wait, 5.0)

        # Waiter has a much longer 5s budget, yet must fail fast as soon as owner stalls at ~0.12s.
        t0 = time.monotonic()
        task_waiter = asyncio.create_task(
            web_server_files.run_host_fs_async("/tmp/stalled-a", _stall_a, timeout=5.0),
        )
        with pytest.raises(web_server_files.HostFsTimeoutError):
            await task_a
        with pytest.raises(web_server_files.HostFsTimeoutError):
            await task_waiter
        waiter_elapsed = time.monotonic() - t0
        assert waiter_elapsed < 1.0, f"concurrent waiter did not wake on owner stall ({waiter_elapsed:.2f}s)"
        assert calls_a == 1

        # Stall a second distinct path to reach _MAX_STALLED_FS_PROBES=2.
        with pytest.raises(web_server_files.HostFsTimeoutError):
            await web_server_files.run_host_fs_async("/tmp/stalled-b", _stall_b, timeout=0.08)

        # Third distinct path fails fast without executing fn.
        ran_c = False

        def _probe_c():
            nonlocal ran_c
            ran_c = True
            return "c"

        with pytest.raises(web_server_files.HostFsTimeoutError):
            await web_server_files.run_host_fs_async("/tmp/healthy-c", _probe_c, timeout=1.0)
        assert not ran_c

    try:
        asyncio.run(_scenario())
    finally:
        release.set()
        _wait_for_probes_clear()

    # After stalled threads unwind, capacity is restored.
    assert web_server_files.run_host_fs("/tmp/healthy-c", lambda: "ok", timeout=1.0) == "ok"


def test_get_media_returns_504_when_host_fs_stalls(client, monkeypatch, tmp_path):
    """GET /api/media resolves/stats off the event loop and returns 504 on stall."""
    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")

    release = threading.Event()
    real_resolve = Path.resolve

    def _blocking_resolve(self, *args, **kwargs):
        if str(self) == str(img):
            release.wait(timeout=5.0)
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", _blocking_resolve)
    monkeypatch.setattr(file_routes, "_HOST_FS_IO_TIMEOUT_S", 0.12)

    try:
        resp = client.get("/api/media", params={"path": str(img)})
        assert resp.status_code == 504
        assert "timed out" in resp.json()["detail"].lower()
    finally:
        release.set()
        _wait_for_probes_clear()


def test_cancelled_probe_does_not_poison_path_or_stall_cap():
    """Cancelling an owning run_host_fs_async task must not mark the path stalled,
    increment _STALLED_FS_PROBE_COUNT, or fail-close a concurrent waiter."""
    entered = threading.Event()
    release = threading.Event()
    second_ran = False

    def _first():
        entered.set()
        release.wait(timeout=5.0)
        return "first"

    def _second():
        nonlocal second_ran
        second_ran = True
        return "second"

    async def _scenario():
        path = "/tmp/cancel-no-poison-path"
        t1 = asyncio.create_task(web_server_files.run_host_fs_async(path, _first, timeout=5.0))
        loop = asyncio.get_running_loop()
        assert await loop.run_in_executor(None, entered.wait, 5.0)

        t2 = asyncio.create_task(web_server_files.run_host_fs_async(path, _second, timeout=5.0))
        # Let t2 register as a waiter on t1's in-flight probe.
        await asyncio.sleep(0.03)

        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1

        # Waiter must remain pending (not fail-closed with HostFsTimeoutError) and stall cap must stay 0.
        await asyncio.sleep(0.05)
        assert not t2.done(), "waiter should keep waiting until the cancelled owner's worker finishes"
        with web_server_files._FS_PROBE_LOCK:
            assert web_server_files._STALLED_FS_PROBE_COUNT == 0

        release.set()
        result = await asyncio.wait_for(t2, timeout=5.0)
        assert result == "second"
        assert second_ran

    try:
        asyncio.run(_scenario())
    finally:
        release.set()
        _wait_for_probes_clear()


def test_upload_stream_bounds_mkstemp_dedupes_same_parent_and_avoids_to_thread(client, monkeypatch, tmp_path):
    """A wedged mkstemp in stream_upload_to_path returns 504, fails fast on a second upload to
    the same parent without spawning another probe, and never uses asyncio.to_thread."""
    import tempfile as _tempfile

    dest_dir = tmp_path / "uploads"
    dest_dir.mkdir()
    entered = threading.Event()
    release = threading.Event()
    mkstemp_calls = 0
    real_mkstemp = _tempfile.mkstemp

    def _blocking_mkstemp(*args, **kwargs):
        nonlocal mkstemp_calls
        if kwargs.get("dir") == str(dest_dir.resolve()):
            mkstemp_calls += 1
            entered.set()
            release.wait(timeout=5.0)
        return real_mkstemp(*args, **kwargs)

    to_thread_calls = 0

    async def _forbid_to_thread(*args, **kwargs):
        nonlocal to_thread_calls
        to_thread_calls += 1
        raise AssertionError("stream_upload_to_path must not park host FS I/O on asyncio.to_thread")

    monkeypatch.setattr(_tempfile, "mkstemp", _blocking_mkstemp)
    monkeypatch.setattr(file_routes.asyncio, "to_thread", _forbid_to_thread)
    monkeypatch.setattr(file_routes, "_HOST_FS_IO_TIMEOUT_S", 0.12)
    monkeypatch.setattr(file_routes, "_HOST_FS_PROBE_TIMEOUT_S", 0.12)

    try:
        r1 = client.post(
            "/api/files/upload-stream",
            data={"path": str(dest_dir / "a.bin"), "overwrite": "true"},
            files={"file": ("a.bin", b"hello", "application/octet-stream")},
        )
        assert r1.status_code == 504
        assert entered.is_set()
        assert mkstemp_calls == 1
        assert to_thread_calls == 0

        t0 = time.monotonic()
        r2 = client.post(
            "/api/files/upload-stream",
            data={"path": str(dest_dir / "b.bin"), "overwrite": "true"},
            files={"file": ("b.bin", b"world", "application/octet-stream")},
        )
        elapsed = time.monotonic() - t0
        assert r2.status_code == 504
        assert mkstemp_calls == 1
        assert to_thread_calls == 0
        assert elapsed < 0.1, f"second upload to stalled parent should fail fast, took {elapsed:.3f}s"

        release.set()
        _wait_for_probes_clear()

        r3 = client.post(
            "/api/files/upload-stream",
            data={"path": str(dest_dir / "b.bin"), "overwrite": "true"},
            files={"file": ("b.bin", b"world", "application/octet-stream")},
        )
        assert r3.status_code == 200
        assert (dest_dir / "b.bin").read_bytes() == b"world"
        assert to_thread_calls == 0
    finally:
        release.set()
        _wait_for_probes_clear()


def test_first_wave_concurrent_distinct_paths_bounded_by_cap(monkeypatch):
    """A burst of distinct hung paths before any timeout elapses must still be bounded by
    _MAX_STALLED_FS_PROBES so the first wave cannot spawn unbounded daemon threads."""
    entered = [threading.Event(), threading.Event()]
    release = threading.Event()
    started_keys: list[str] = []
    started_lock = threading.Lock()

    def _make_worker(idx: int, key: str):
        def _run():
            with started_lock:
                started_keys.append(key)
            if idx < len(entered):
                entered[idx].set()
            release.wait(timeout=5.0)
            return key
        return _run

    monkeypatch.setattr(web_server_files, "_MAX_STALLED_FS_PROBES", 2)

    async def _scenario():
        t0 = asyncio.create_task(
            web_server_files.run_host_fs_async("/tmp/wave-a", _make_worker(0, "a"), timeout=5.0),
        )
        t1 = asyncio.create_task(
            web_server_files.run_host_fs_async("/tmp/wave-b", _make_worker(1, "b"), timeout=5.0),
        )
        loop = asyncio.get_running_loop()
        assert await loop.run_in_executor(None, entered[0].wait, 5.0)
        assert await loop.run_in_executor(None, entered[1].wait, 5.0)

        # Before t0/t1 time out, a 3rd distinct key must fail fast without starting fn.
        with pytest.raises(web_server_files.HostFsTimeoutError):
            await web_server_files.run_host_fs_async("/tmp/wave-c", _make_worker(2, "c"), timeout=5.0)
        assert sorted(started_keys) == ["a", "b"]

        release.set()
        assert await asyncio.gather(t0, t1) == ["a", "b"]

    try:
        asyncio.run(_scenario())
    finally:
        release.set()
        _wait_for_probes_clear()


def test_stream_upload_cancel_mid_write_and_stalled_replace_clean_temp_file(monkeypatch, tmp_path):
    """Cancelling stream_upload_to_path mid-write (or timing out on os.replace) must still
    clean up the sibling temp file off the event loop and close the UploadFile."""
    dest_dir = tmp_path / "cancel-uploads"
    dest_dir.mkdir()
    target = dest_dir / "payload.bin"

    # Case 1: cancel mid-write while chunk write is in flight.
    write_entered = threading.Event()
    write_release = threading.Event()
    real_fdopen = os.fdopen

    class _SlowWriter:
        def __init__(self, inner):
            self._inner = inner

        def write(self, data):
            write_entered.set()
            write_release.wait(timeout=5.0)
            return self._inner.write(data)

        def close(self):
            return self._inner.close()

    class _FakeUpload:
        def __init__(self, chunks):
            self._chunks = list(chunks)
            self.closed = False

        async def read(self, _size=-1):
            return self._chunks.pop(0) if self._chunks else b""

        async def close(self):
            self.closed = True

    monkeypatch.setattr(os, "fdopen", lambda fd, mode: _SlowWriter(real_fdopen(fd, mode)))

    async def _cancel_scenario():
        upload = _FakeUpload([b"part1", b"part2"])
        task = asyncio.create_task(
            file_routes.stream_upload_to_path(
                upload, target, too_large="big", not_writable="ro", write_failed="fail",
            ),
        )
        loop = asyncio.get_running_loop()
        assert await loop.run_in_executor(None, write_entered.wait, 5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert upload.closed
        # Releasing the in-flight write drains the deferred cleanup on that worker thread.
        write_release.set()

    try:
        asyncio.run(_cancel_scenario())
        _wait_for_probes_clear()
        assert list(dest_dir.iterdir()) == [], "temp upload file was leaked after mid-write cancel"
    finally:
        write_release.set()
        monkeypatch.setattr(os, "fdopen", real_fdopen)
        _wait_for_probes_clear()

    # Case 2: os.replace stalls past timeout -> deferred cleanup removes temp file once replace returns.
    replace_entered = threading.Event()
    replace_release = threading.Event()

    def _stalled_replace(src, dst):
        replace_entered.set()
        replace_release.wait(timeout=5.0)
        raise OSError("simulated stalled mount failure")

    monkeypatch.setattr(os, "replace", _stalled_replace)
    monkeypatch.setattr(file_routes, "_HOST_FS_IO_TIMEOUT_S", 0.12)

    async def _stall_replace_scenario():
        upload = _FakeUpload([b"hello"])
        with pytest.raises(file_routes.HTTPException) as exc_info:
            await file_routes.stream_upload_to_path(
                upload, target, too_large="big", not_writable="ro", write_failed="fail",
            )
        assert exc_info.value.status_code == 504
        assert replace_entered.is_set()
        assert upload.closed
        replace_release.set()

    try:
        asyncio.run(_stall_replace_scenario())
        _wait_for_probes_clear()
        assert list(dest_dir.iterdir()) == [], "temp upload file was leaked after stalled os.replace"
    finally:
        replace_release.set()
        _wait_for_probes_clear()


def test_is_host_file_resolve_stall_keeps_health_responsive_and_dedupes(monkeypatch, tmp_path):
    """Blocking Path.resolve() inside _is_host_file (before _fs_backend) must not block the
    event loop or occupy asyncio.to_thread, and retries must fail fast with 504."""
    target = tmp_path / "blocked.txt"
    target.write_text("data")

    entered = threading.Event()
    release = threading.Event()
    resolve_calls = 0
    real_resolve = Path.resolve

    def _blocking_resolve(self, *args, **kwargs):
        nonlocal resolve_calls
        if str(self) == str(target):
            resolve_calls += 1
            entered.set()
            release.wait(timeout=5.0)
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", _blocking_resolve)
    monkeypatch.setattr(file_routes, "_HOST_FS_PROBE_TIMEOUT_S", 0.15)
    monkeypatch.setattr(file_routes, "_HOST_FS_IO_TIMEOUT_S", 0.15)
    previous_auth = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False

    async def _scenario():
        transport = httpx.ASGITransport(app=web_server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            ac.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
            t1 = asyncio.create_task(ac.get("/api/fs/read-text", params={"path": str(target)}))
            loop = asyncio.get_running_loop()
            assert await loop.run_in_executor(None, entered.wait, 5.0)
            health = await asyncio.wait_for(ac.get("/api/health"), timeout=2.0)
            assert health.status_code == 200
            r1 = await asyncio.wait_for(t1, timeout=5.0)
            assert r1.status_code == 504
            assert resolve_calls == 1

            t0 = time.monotonic()
            r2 = await asyncio.wait_for(
                ac.get("/api/fs/read-text", params={"path": str(target)}), timeout=2.0,
            )
            elapsed = time.monotonic() - t0
            assert r2.status_code == 504
            assert resolve_calls == 1
            assert elapsed < 0.12

    try:
        asyncio.run(_scenario())
    finally:
        release.set()
        if previous_auth is None:
            web_server.app.state.__dict__.pop("auth_required", None)
        else:
            web_server.app.state.auth_required = previous_auth
        _wait_for_probes_clear()


def test_defer_cleanup_binds_exact_child_probe_over_stalled_ancestor(monkeypatch, tmp_path):
    """When an ancestor path is stalled while a child upload write is active, cancelling the
    child upload attaches cleanup to the child worker so the temp file is removed as soon as
    the child syscall finishes without waiting for the stalled ancestor."""
    ancestor_dir = tmp_path / "root"
    child_dir = ancestor_dir / "child"
    child_dir.mkdir(parents=True)
    target = child_dir / "payload.bin"

    ancestor_entered = threading.Event()
    ancestor_release = threading.Event()
    write_entered = threading.Event()
    write_release = threading.Event()
    real_fdopen = os.fdopen

    class _SlowWriter:
        def __init__(self, inner):
            self._inner = inner

        def write(self, data):
            write_entered.set()
            write_release.wait(timeout=5.0)
            return self._inner.write(data)

        def close(self):
            return self._inner.close()

    class _FakeUpload:
        def __init__(self, chunks):
            self._chunks = list(chunks)
            self.closed = False

        async def read(self, _size=-1):
            return self._chunks.pop(0) if self._chunks else b""

        async def close(self):
            self.closed = True

    monkeypatch.setattr(os, "fdopen", lambda fd, mode: _SlowWriter(real_fdopen(fd, mode)))

    async def _scenario():
        # Start child upload first so its write is actively in flight on child_dir.
        upload = _FakeUpload([b"chunk"])
        upload_task = asyncio.create_task(
            file_routes.stream_upload_to_path(
                upload, target, too_large="big", not_writable="ro", write_failed="fail",
            ),
        )
        loop = asyncio.get_running_loop()
        assert await loop.run_in_executor(None, write_entered.wait, 5.0)

        # Now stall the ancestor directory while the child write is still active.
        def _stall_ancestor():
            ancestor_entered.set()
            ancestor_release.wait(timeout=5.0)
            return None

        with pytest.raises(web_server_files.HostFsTimeoutError):
            await web_server_files.run_host_fs_async(ancestor_dir, _stall_ancestor, timeout=0.08)
        assert ancestor_entered.is_set()

        # Cancel child upload; cleanup must attach to child_dir's active probe, NOT ancestor_dir.
        upload_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await upload_task
        assert upload.closed

        # Release only the child write while ancestor_dir stays stalled.
        write_release.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and list(child_dir.iterdir()):
            await asyncio.sleep(0.01)
        assert list(child_dir.iterdir()) == [], (
            "child temp file was not removed when child write finished while ancestor stayed stalled"
        )

    try:
        asyncio.run(_scenario())
    finally:
        write_release.set()
        ancestor_release.set()
        monkeypatch.setattr(os, "fdopen", real_fdopen)
        _wait_for_probes_clear()


@pytest.mark.parametrize("mode", ["timeout", "cancel"])
def test_stream_upload_stalled_or_cancelled_mkstemp_closes_fd_and_removes_file(monkeypatch, tmp_path, mode):
    """When tempfile.mkstemp times out (504) or is cancelled (CancelledError), completing the
    stalled mkstemp later must close the returned fd and remove the sibling .upload file."""
    import errno
    import tempfile as _tempfile

    dest_dir = tmp_path / f"mkstemp-{mode}"
    dest_dir.mkdir()
    target = dest_dir / "blob.bin"

    entered = threading.Event()
    release = threading.Event()
    captured: list[tuple[int, str]] = []
    real_mkstemp = _tempfile.mkstemp

    def _stalled_mkstemp(*args, **kwargs):
        entered.set()
        release.wait(timeout=5.0)
        fd, name = real_mkstemp(*args, **kwargs)
        captured.append((fd, name))
        return fd, name

    class _FakeUpload:
        def __init__(self):
            self.closed = False

        async def read(self, _size=-1):
            return b""

        async def close(self):
            self.closed = True

    monkeypatch.setattr(_tempfile, "mkstemp", _stalled_mkstemp)
    monkeypatch.setattr(file_routes, "_HOST_FS_IO_TIMEOUT_S", 0.1 if mode == "timeout" else 5.0)

    async def _scenario():
        upload = _FakeUpload()
        task = asyncio.create_task(
            file_routes.stream_upload_to_path(
                upload, target, too_large="big", not_writable="ro", write_failed="fail",
            ),
        )
        loop = asyncio.get_running_loop()
        assert await loop.run_in_executor(None, entered.wait, 5.0)
        if mode == "timeout":
            with pytest.raises(file_routes.HTTPException) as exc_info:
                await task
            assert exc_info.value.status_code == 504
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert upload.closed
        release.set()

    try:
        asyncio.run(_scenario())
        _wait_for_probes_clear()
        assert len(captured) == 1
        fd, name = captured[0]
        assert not Path(name).exists(), "sibling .upload file was leaked after abandoned mkstemp"
        assert list(dest_dir.glob("*.upload")) == []
        with pytest.raises(OSError) as fd_exc:
            os.fstat(fd)
        assert fd_exc.value.errno == errno.EBADF, "fd returned by abandoned mkstemp was not closed"
    finally:
        release.set()
        _wait_for_probes_clear()
