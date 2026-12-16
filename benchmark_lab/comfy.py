# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# ComfyUI server and API client.

import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import requests

from .common import cleanup_process, cuda_env


class Server:
    def __init__(self, comfy: str | Path, python: str | Path, gpu,
                 out: str | Path, extra_args: Sequence[str] = (), startup_timeout: float = 180) -> None:
        self.comfy = Path(comfy)
        self.python = Path(python)
        self.gpu = gpu
        self.out = Path(out)
        self.extra_args = extra_args
        self.startup_timeout = startup_timeout
        self.proc = None
        self.log = None
        self.cleanup_error = None
        self.http = requests.Session()
        self.http.trust_env = False

    def __enter__(self):
        try:
            self.out.mkdir(parents=True, exist_ok=True)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            self.url = f'http://127.0.0.1:{port}'
            self.command = [
                str(self.python), str(self.comfy / "main.py"),
                "--listen", "127.0.0.1", "--port", str(port),
                "--cache-none", "--disable-auto-launch",
                "--output-directory", str(self.out / "media"),
                *self.extra_args,
            ]
            self.log = (self.out / "server.log").open("wb")
            self.proc = subprocess.Popen(
                self.command,
                cwd=self.comfy,
                env=cuda_env(self.gpu),
                stdout=self.log,
                stderr=subprocess.STDOUT
            )
            deadline = time.monotonic() + self.startup_timeout
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError("ComfyUI exited at startup; see server.log")
                try:
                    response = self.http.get(
                        self.url + "/system_stats", timeout=min(2, max(0.001, deadline - time.monotonic())),
                    )
                except (requests.ConnectionError, requests.Timeout):
                    pass
                else:
                    if response.ok and self.proc.poll() is None:
                        return self
                time.sleep(min(0.5, max(0, deadline - time.monotonic())))
            raise TimeoutError("ComfyUI startup timed out; see server.log")
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, exc_type, exc, tb):
        row = {"status": "ok"}
        try:
            cleanup_process(self.proc, self.out, row, descendants=True, graceful=True)
            self.cleanup_error = row.get("cleanup_error")
        finally:
            if self.log:
                self.log.close()
            self.http.close()
        if self.cleanup_error and exc is None:
            raise RuntimeError(self.cleanup_error)

    def stats(self):
        response = self.http.get(self.url + "/system_stats", timeout=10)
        response.raise_for_status()
        return response.json()

    def execute(self, workflow, timeout: float, poll: float = 0.25):
        start = time.perf_counter()
        response = self.http.post(self.url + "/prompt", json={"prompt": workflow}, timeout=min(30, timeout))
        if not response.ok:
            raise RuntimeError(f'Prompt rejected: {response.status_code} {response.text[:3000]}')
        prompt_id = response.json()["prompt_id"]
        deadline = start + timeout
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("ComfyUI exited during prompt")
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            history = self.http.get(
                self.url + "/history/" + prompt_id,
                timeout=min(15, remaining),
            )
            history.raise_for_status()
            result = history.json().get(prompt_id)
            if result is None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                time.sleep(min(poll, remaining))
                continue

            status = result.get("status", {})
            if status.get("status_str") != "success" or not status.get("completed"):
                raise RuntimeError(f"Prompt failed: {status}")
            cached = []
            for event, data in status.get("messages", []):
                if event == "execution_cached":
                    cached.extend(data.get("nodes", []))
            if cached:
                raise RuntimeError(f"Unexpected cached nodes: {cached}")
            return {
                "prompt_id": prompt_id,
                "wall_time_s": time.perf_counter() - start,
                "history": result,
                "cached_nodes": cached,
            }
        raise TimeoutError(f"Prompt exceeded {timeout} seconds")
