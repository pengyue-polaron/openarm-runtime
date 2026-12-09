"""One disk writer, one pending latest snapshot; never owns motor control."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from threading import Condition, Thread


class TaskStatusWriter:
    def __init__(self, output: Path):
        self.output = output
        self._condition = Condition()
        self._pending = None
        self._closing = False
        self._error = None
        self._written = 0
        self._coalesced = 0
        self._maximum_write_s = 0.0
        self._thread = Thread(target=self._run, name="task-status-writer", daemon=True)
        self._thread.start()

    def submit(self, status):
        # The controller replaces state dictionaries, but copy nested values too
        # so a later mutation cannot change an already submitted snapshot.
        snapshot = copy.deepcopy(status)
        with self._condition:
            self._raise_error()
            if self._closing:
                raise RuntimeError("task status writer is closed")
            self._coalesced += self._pending is not None
            self._pending = snapshot
            self._condition.notify()

    def _write(self, snapshot):
        temporary = self.output / "task-status.tmp"
        temporary.write_text(json.dumps(snapshot) + "\n")
        temporary.replace(self.output / "task-status.json")

    def _raise_error(self):
        if self._error is not None:
            raise RuntimeError(f"task status writer failed: {self._error}") from self._error

    def _run(self):
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._pending is not None or self._closing)
                    if self._pending is None:
                        return
                    snapshot, self._pending = self._pending, None
                # Neither file operations nor JSON serialization hold the lock.
                started = time.monotonic()
                self._write(snapshot)
                elapsed = time.monotonic() - started
                with self._condition:
                    self._written += 1
                    self._maximum_write_s = max(self._maximum_write_s, elapsed)
        except Exception as exc:
            with self._condition:
                self._error = exc
                self._pending = None
                self._condition.notify_all()

    def finish(self, terminal, *, timeout_s=2.0):
        """After motor cleanup only: terminal is the last write by this owner.

        If disk I/O remains blocked, leave terminal pending with the same sole
        writer. A competing synchronous write could be overwritten by an old
        in-flight snapshot and is deliberately not attempted.
        """
        snapshot = copy.deepcopy(terminal)
        with self._condition:
            self._closing = True
            self._pending = snapshot
            self._condition.notify()
        self._thread.join(timeout=timeout_s)
        if self._thread.is_alive():
            raise TimeoutError("task status writer did not finish; terminal status pending")
        with self._condition:
            self._raise_error()

    def statistics(self):
        with self._condition:
            return {
                "snapshots_written": self._written,
                "snapshots_coalesced": self._coalesced,
                "maximum_write_s": self._maximum_write_s,
                "error": None if self._error is None else str(self._error),
            }
