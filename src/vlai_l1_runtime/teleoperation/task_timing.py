"""Bounded, memory-only task loop timing; persisted only after shutdown."""

import time
from collections import deque


class TaskLoopTiming:
    def __init__(self, capacity=24000):
        self.rows = deque(maxlen=capacity)
        self.total = 0
        self.maxima = {}
        self.previous = None
        self.error = None

    def mark(self, stage, *, native_ns=None, motor_ns=None):
        row = (stage, time.monotonic_ns(), time.thread_time_ns(), native_ns, motor_ns)
        if self.previous is not None:
            name, wall, cpu, _, _ = self.previous
            elapsed = row[1] - wall
            if elapsed > self.maxima.get(name, (0,))[0]:
                self.maxima[name] = (elapsed, row[2] - cpu, wall, row[1])
        self.rows.append(row)
        self.previous = row
        self.total += 1

    def fail(self, exc):
        self.error = f"{type(exc).__name__}: {exc}"
        self.mark("exception")

    def payload(self):
        return {
            "version": 1,
            "clock": "CLOCK_MONOTONIC; CPU time is supervisor thread only",
            "interpretation": "Each stage lasts until the next row. Wall minus CPU includes both blocking and scheduling; it does not distinguish them.",
            "columns": ["stage", "monotonic_ns", "thread_cpu_ns", "native_ns", "motor_ns"],
            "maxima_columns": ["wall_ns", "thread_cpu_ns", "start_ns", "end_ns"],
            "maxima": self.maxima,
            "error": self.error,
            "total_marks": self.total,
            "evicted_marks": self.total - len(self.rows),
            "rows": list(self.rows),
        }
