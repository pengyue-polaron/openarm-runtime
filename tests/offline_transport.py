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
    modules = {
        "test_calibration_dashboard.py",
        "test_scene_align.py",
        "test_web_workspace.py",
        "test_eval_dashboard.py",
    }
    if request.path.name not in modules and request.node.name != "test_teleop_reset_route":
        return
    import asyncio
    import selectors

    from aiohttp import TCPConnector, web_fileresponse
    from aiohttp.test_utils import TestServer
    from yarl import URL

    # Sandboxed event loops can lose self-pipe wakeups from worker threads.
    select = selectors.DefaultSelector.select
    monkeypatch.setattr(
        selectors.DefaultSelector,
        "select",
        lambda self, timeout=None: select(
            self, min(0.02, timeout if timeout is not None else 0.02)
        ),
    )

    # Keep TestClient, the HTTP parsers and the streaming response writer intact.
    # Pair the protocols in memory, including for HEAD and media range requests.
    servers = {}

    async def start(server, loop=None, **kwargs):
        if server.runner:
            return
        server.runner = await server._make_runner(handler_cancellation=True)
        await server.runner.setup()
        server.port = 43000 + len(servers)
        server._root = URL(f"http://127.0.0.1:{server.port}")
        servers[server.port] = server.handler

    class Endpoint(asyncio.Transport):
        closed = False

        def __init__(self, protocol):
            super().__init__()
            self.protocol = protocol
            self.loop = asyncio.get_running_loop()

        def get_protocol(self):
            return self.protocol

        def get_write_buffer_size(self):
            return 0

        def is_closing(self):
            return self.closed

        def write(self, data):
            self.loop.call_soon(self.peer.protocol.data_received, bytes(data))

        def writelines(self, lines):
            self.write(b"".join(lines))

        def pause_reading(self):
            pass

        def resume_reading(self):
            pass

        def close(self):
            if not self.closed:
                self.closed = self.peer.closed = True
                for endpoint in (self, self.peer):
                    self.loop.call_soon(endpoint.protocol.connection_lost, None)

        abort = close

    async def connect(connector, req, *args, **kwargs):
        assert req.host == "127.0.0.1"
        client = Endpoint(connector._factory())
        server = Endpoint(servers[req.port]())
        client.peer, server.peer = server, client
        server.protocol.connection_made(server)
        client.protocol.connection_made(client)
        return client.protocol

    monkeypatch.setattr(web_fileresponse, "NOSENDFILE", True)
    monkeypatch.setattr(TestServer, "start_server", start)
    monkeypatch.setattr(TCPConnector, "_create_connection", connect)
