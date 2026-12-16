# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import csv
import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark_lab.common import (
    check_integer,
    cleanup_process,
    plan,
    read_json,
    save_csv,
    sha256,
    write_json,
)


def test_integer_bounds():
    check_integer("value", 0, 0)
    check_integer("value", 1, 1, 1)
    check_integer("value", 2**32 - 1, 0, 2**32 - 1)


@pytest.mark.parametrize("value", [True, False, 1.0, "1", None])
def test_integer_rejects_non_integers(value):
    with pytest.raises(ValueError, match="value"):
        check_integer("value", value, 0)


@pytest.mark.parametrize("value", [-1, 2**32])
def test_integer_rejects_out_of_range(value):
    with pytest.raises(ValueError, match="value"):
        check_integer("value", value, 0, 2**32 - 1)


def test_plan():
    order = plan(8, 42)
    assert order == plan(8, 42)
    assert len(order) == 16
    for i in range(8):
        assert set(order[i * 2:i * 2 + 2]) == {(i + 1, "baseline"), (i + 1, "candidate")}


def test_hash(tmp_path):
    path = tmp_path / "a"
    path.write_bytes(b'abc')
    assert sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize("size", [0, 2 * 1024 * 1024 + 17])
def test_hash_block_boundaries(tmp_path, size):
    path = tmp_path / "input.bin"
    data = b"x" * size
    path.write_bytes(data)
    assert sha256(path) == hashlib.sha256(data).hexdigest()


def test_json_failure_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "result.json"
    write_json(path, {"previous": 1})

    def fail(*args):
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        write_json(path, {"new": 2})
    assert read_json(path) == {"previous": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_csv_replace_failure_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "results.csv"
    save_csv(path, [{"pair": 1, "status": "ok"}])
    original = path.read_bytes()

    def fail_replace(*args):
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        save_csv(path, [{"pair": 2, "status": "failed", "error": "new"}])
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_csv_round_trip_with_missing_columns(tmp_path):
    path = tmp_path / "nested" / "rows.csv"
    save_csv(path, [{"status": "ok", "duration": 1}, {"status": "failed", "error": "a,b\nc"}])
    with path.open(encoding="utf-8", newline="") as file:
        assert list(csv.DictReader(file)) == [
            {"status": "ok", "duration": "1", "error": ""},
            {"status": "failed", "duration": "", "error": "a,b\nc"},
        ]


def test_cleanup_retains_primary_failure(tmp_path):
    def kill():
        raise OSError("cannot kill")

    row = {"status": "failed", "error": "compute failed"}
    cleanup_process(SimpleNamespace(poll=lambda: None, kill=kill), tmp_path, row)
    assert row["error"] == "compute failed"
    assert row["cleanup_error"] == "cannot kill"


def test_cleanup_does_not_kill_exited_process(tmp_path):
    row = {"status": "ok"}
    process = SimpleNamespace(poll=lambda: 0, kill=lambda: pytest.fail("Already exited"))
    cleanup_process(process, tmp_path, row)
    assert row == {"status": "ok"}


def test_cleanup_wait_is_bounded(tmp_path):
    def wait(timeout):
        assert timeout == 5
        raise subprocess.TimeoutExpired("worker", timeout)

    row = {"status": "failed", "error": "compute failed"}
    process = SimpleNamespace(poll=lambda: None, kill=lambda: None, wait=wait)
    cleanup_process(process, tmp_path, row)
    assert row["error"] == "compute failed"
    assert "timed out" in row["cleanup_error"]


def test_cleanup_reports_surviving_child(tmp_path, monkeypatch):
    child = SimpleNamespace(pid=42, kill=lambda: None)
    monkeypatch.setattr("psutil.Process", lambda pid: SimpleNamespace(children=lambda **kw: [child]))
    monkeypatch.setattr("psutil.wait_procs", lambda children, timeout: ([], children))
    process = SimpleNamespace(pid=100, poll=lambda: None, kill=lambda: None, wait=lambda timeout: -9)
    row = {"status": "ok"}
    cleanup_process(process, tmp_path, row, descendants=True)
    assert row["status"] == "failed"
    assert "42" in row["cleanup_error"]
