# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from benchmark_lab import comfy


@pytest.mark.parametrize("status, error", [
    ({"status_str": "success", "completed": True}, None),
    ({"status_str": "error", "completed": False}, "Prompt failed"),
    ({"status_str": "success", "completed": True,
      "messages": [["execution_cached", {"nodes": ["1"]}]]}, "Unexpected cached nodes"),
    (None, "Prompt exceeded"),
])
def test_history_response_at_deadline(tmp_path, monkeypatch, status, error):
    server = comfy.Server(tmp_path, "python", {}, tmp_path)
    server.url = "http://localhost"
    server.proc = SimpleNamespace(poll=lambda: None)
    now = [0.0]
    requests = []

    def get(url, timeout):
        assert timeout == pytest.approx(1)
        requests.append(url)
        now[0] = 1.0
        data = {} if status is None else {"prompt": {"status": status}}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: data)

    server.http.close()
    server.http = SimpleNamespace(
        post=lambda *args, **kwargs: SimpleNamespace(ok=True, json=lambda: {"prompt_id": "prompt"}),
        get=get,
    )
    monkeypatch.setattr(comfy, "time", SimpleNamespace(
        perf_counter=lambda: now[0],
        sleep=lambda value: pytest.fail("No extra polling delay expected"),
    ))
    if error is None:
        assert server.execute({}, timeout=1)["wall_time_s"] == 1
    else:
        expected = TimeoutError if status is None else RuntimeError
        with pytest.raises(expected, match=error):
            server.execute({}, timeout=1)
    assert len(requests) == 1


def test_expired_deadline_does_not_start_history_request(tmp_path, monkeypatch):
    server = comfy.Server(tmp_path, "python", {}, tmp_path)
    server.url = "http://localhost"
    server.http.close()
    server.http = SimpleNamespace(
        post=lambda *args, **kwargs: SimpleNamespace(ok=True, json=lambda: {"prompt_id": "prompt"}),
        get=lambda *args, **kwargs: pytest.fail("Deadline already expired"),
    )
    server.proc = SimpleNamespace(poll=lambda: None)
    clock = iter((0.0, 0.9, 1.0))
    monkeypatch.setattr(comfy, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    with pytest.raises(TimeoutError, match="Prompt exceeded"):
        server.execute({}, timeout=1)


def test_startup_port_failure_closes_http_session(tmp_path, monkeypatch):
    server = comfy.Server(tmp_path, "python", {}, tmp_path)
    closed = []
    server.http.close()
    server.http = SimpleNamespace(close=lambda: closed.append(True))

    def fail_socket():
        raise OSError("port selection failed")

    monkeypatch.setattr(comfy.socket, "socket", fail_socket)
    with pytest.raises(OSError, match="port selection failed"), server:
        pytest.fail("Unexpected startup success")
    assert closed == [True]
    assert server.proc is None


def test_startup_retries_until_ready(tmp_path, monkeypatch):
    server = comfy.Server(tmp_path, "python", {"uuid": "GPU-test"}, tmp_path)
    server.http.close()
    responses = iter([
        comfy.requests.ConnectionError("not ready"),
        comfy.requests.Timeout("not ready"),
        SimpleNamespace(ok=False),
        SimpleNamespace(ok=True),
    ])
    requests = []
    closed = []

    def get(url, timeout):
        requests.append(url)
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    server.http = SimpleNamespace(get=get, close=lambda: closed.append(True))
    sock = SimpleNamespace(bind=lambda address: None, getsockname=lambda: ("127.0.0.1", 12345))
    monkeypatch.setattr(comfy.socket, "socket", lambda: nullcontext(sock))
    monkeypatch.setattr(comfy.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(comfy, "cleanup_process", lambda *args, **kwargs: None)
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(comfy, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))

    with server as active:
        assert active is server
        assert requests == ["http://127.0.0.1:12345/system_stats"] * 4
        assert now[0] == 1.5
    assert closed == [True]


def test_comfy_cleanup_preserves_startup_failure(tmp_path, monkeypatch):
    def cleanup(process, trial, row, **kwargs):
        row.update(status="failed", cleanup_error="cleanup failed")

    monkeypatch.setattr(comfy, "cleanup_process", cleanup)
    server = comfy.Server(tmp_path, "python", {}, tmp_path)
    exc = RuntimeError("startup failed")
    server.__exit__(type(exc), exc, None)
    assert server.cleanup_error == "cleanup failed"

    server = comfy.Server(tmp_path, "python", {}, tmp_path)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        server.__exit__(None, None, None)
