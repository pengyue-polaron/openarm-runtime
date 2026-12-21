"""Opt-in pytest transport for sandboxes without loopback or policy sockets.

Run with OPENARM_OFFLINE_TESTS=1 PYTHONPATH=tests python -m pytest -p offline_transport.
Keep real encoders, HTTP handlers, skill registry, recording code and assertions.
This mode does not test the kernel transport or subprocess isolation.
"""

import os
import queue
import socket
from pathlib import Path

import pytest

if os.environ.get("OPENARM_OFFLINE_TESTS") != "1":
    raise RuntimeError("Set OPENARM_OFFLINE_TESTS=1 when using offline_transport")


@pytest.fixture(autouse=True)
def memory_transport(request, monkeypatch):
    if request.node.name not in ("test_recorded_transfer", "test_rejected_before_ready"):
        return
    root = request.getfixturevalue("tmp_path")

    channels = {}

    class Datagram:
        def __init__(self, family, kind):
            assert family == socket.AF_UNIX
            assert kind == socket.SOCK_DGRAM
            self.inbox = queue.Queue()

        def bind(self, path):
            assert Path(path).parent == root
            Path(path).touch()
            channels[path] = self.inbox

        def settimeout(self, val):
            self.timeout = val

        def setblocking(self, b):
            self.timeout = None if b else 0.0

        def sendto(self, msg, path):
            channels[path].put(msg)
            return len(msg)

        def recv(self, n):
            try:
                return self.inbox.get(timeout=self.timeout)[:n]
            except queue.Empty:
                raise TimeoutError from None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()

        def close(self):
            pass

    monkeypatch.setattr(socket, "socket", Datagram)


@pytest.fixture(autouse=True)
def http_transport(request, monkeypatch):
    if "model" not in request.fixturenames or request.path.name != "test_grasp.py":
        return
    import contextlib
    import http.client
    import http.server
    import io
    import runpy
    import subprocess
    import sys

    servers = {}

    def start(self, addr, cls):
        assert addr[0] == "127.0.0.1"
        self.server_port = 22221 + len(servers)
        self.server_address = addr[0], self.server_port
        self.RequestHandlerClass = cls
        servers[self.server_port] = self

    class Pipe:
        def __init__(self, port):
            self.handler = servers[port]
            self.data = io.BytesIO()
            self.answer = io.BytesIO()
            self.reading = False

        def sendall(self, data):
            (self.answer if self.reading else self.data).write(data)

        def makefile(self, *a):
            if self.reading:
                return io.BytesIO(self.data.getvalue())
            self.reading = True
            self.handler.finish_request(self, ("127.0.0.1", 1234))
            return io.BytesIO(self.answer.getvalue())

        def settimeout(self, val):
            pass

        def close(self):
            pass

    def connect(self):
        assert self.host == "127.0.0.1"
        self.sock = Pipe(self.port)

    def check(args, **kw):
        assert args[1].endswith("/graspgen_check.py")
        with monkeypatch.context() as mp, contextlib.redirect_stdout(io.StringIO()) as out:
            mp.setattr(sys, "argv", args[1:])
            runpy.run_path(args[1], run_name="__main__")
        return out.getvalue()

    monkeypatch.setattr(http.server.HTTPServer, "__init__", start)
    for name in ["serve_forever", "server_close", "shutdown"]:
        monkeypatch.setattr(http.server.HTTPServer, name, lambda *a, **kw: None)
    monkeypatch.setattr(http.client.HTTPConnection, "connect", connect)
    monkeypatch.setattr(subprocess, "check_output", check)


@pytest.fixture(autouse=True)
def aiohttp_transport(request, monkeypatch):
    modules = {"test_calibration_dashboard.py", "test_scene_align.py", "test_web_workspace.py"}
    if request.path.name not in modules and request.node.name != "test_teleop_reset_route":
        return
    import asyncio
    import json as codec
    import selectors

    from aiohttp import web

    # Sandboxed event loops can lose self-pipe wakeups from worker threads.
    select = selectors.DefaultSelector.select
    monkeypatch.setattr(
        selectors.DefaultSelector,
        "select",
        lambda self, timeout=None: select(
            self, min(0.02, timeout if timeout is not None else 0.02)
        ),
    )
    from unittest.mock import Mock

    from aiohttp.streams import StreamReader
    from aiohttp.test_utils import make_mocked_request

    class Response:
        def __init__(self, response):
            self.response = response
            self.status = response.status
            self.headers = response.headers

        async def read(self):
            if isinstance(self.response, web.FileResponse):
                return self.response._path.read_bytes()
            return self.response.body

        async def text(self):
            return (await self.read()).decode()

        async def json(self):
            return codec.loads(await self.read())

    class Client:
        def __init__(self, server):
            self.app = server.app

        def make_url(self, path):
            return "http://127.0.0.1" + path

        async def __aenter__(self):
            self.app.on_startup.freeze()
            await self.app.startup()
            self.app.freeze()
            return self

        async def __aexit__(self, *a):
            await self.app.shutdown()
            await self.app.cleanup()

        async def call(self, method, path, headers=None, json=None):
            h = {"Host": "127.0.0.1", **(headers or {})}
            stream = StreamReader(Mock(_reading_paused=False), 2**16)
            if json is not None:
                data = codec.dumps(json).encode()
                h.update({"Content-Type": "application/json", "Content-Length": str(len(data))})
                stream.feed_data(data)
            stream.feed_eof()
            req = make_mocked_request(
                method,
                path,
                headers=h,
                payload=stream,
                app=self.app,
                loop=asyncio.get_running_loop(),
            )
            try:
                response = await self.app._handle(req)
            except web.HTTPException as e:
                response = e
            return Response(response)

        async def get(self, *a, **kw):
            return await self.call("GET", *a, **kw)

        async def post(self, *a, **kw):
            return await self.call("POST", *a, **kw)

    # Some tests import TestClient inside the test function.
    monkeypatch.setattr("aiohttp.test_utils.TestClient", Client)
    if hasattr(request.module, "TestClient"):
        monkeypatch.setattr(request.module, "TestClient", Client)
