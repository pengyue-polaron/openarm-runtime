"""Single writer, single dispatcher Route A stream. No hardware dependencies."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from threading import Lock
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicSpline

from . import route_a as a

# A fault follows exactly the same swept curve with a monotonically slowing clock.
# At the moving gate the initially installed tail already stops outside the bore.
U = np.arange(a.BRAKE + 1) / a.BRAKE
CLOCK = a.brake_clock(U * a.BRAKE)
RATE = 1 - U**3 * (10 - 15 * U + 6 * U**2)


class Buffer:
    def __init__(self, plan):
        self.plan = plan
        q = plan.q[: plan.end + 1]
        self.curve = CubicSpline(np.arange(len(q)), q, bc_type="clamped")
        self.dq = self.curve(np.arange(len(q)), 1) * a.HZ
        if not np.isfinite(self.dq).all() or abs(self.dq).max() > 1.81:
            raise ValueError("Invalid speed")
        for v in (plan.q, plan.path, plan.grip, self.dq):
            v.flags.writeable = False


def continuity(old, new, k):
    """Compare positions and one-sided derivatives of the two tails at their join."""
    if k + 6 > min(old.end, new.end) or not np.array_equal(old.q[:k], new.q[:k]):
        raise ValueError("Rewritten prefix")
    delta = (new.q - old.q)[k : k + 7]
    coeff = np.polynomial.polynomial.polyfit(np.arange(7) / a.HZ, delta, 6)
    errors = np.max(abs(coeff[:3]), axis=1) * [1, 1, 2]
    if not np.all(errors <= [1e-10, 1e-5, 1e-2]):
        raise ValueError(f"Discontinuous join {errors}")
    return errors


class RouteStream:
    """Validate private proposals off-thread. Publish only before their first sample."""

    def __init__(self, plan):
        self.lock = Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="route-validation")
        self.buffer = Buffer(plan)
        self.tick = -1
        self.pending = None
        self.busy = False
        self.queued = None
        self.fault = ""
        self.stop = None
        self.closed = False
        self.costs = []
        self.joins = []
        self.late = 0
        self.last_exposure = None

    def close(self):
        with self.lock:
            self.closed = True
        self.pool.shutdown(wait=True, cancel_futures=True)

    def submit(self, exposure, fit, *args):
        """One active fit and one replaceable, frozen exposure. No plant references."""
        with self.lock:
            if self.closed or self.fault or self.buffer.plan.status != "tracking":
                return False
            if exposure > self.tick or self.tick - exposure > 40:
                self.fault = "invalid exposure"
                return False
            job = (exposure, fit, args)
            if self.busy:
                self.queued = job
                return True
            self.busy = True
        # Thread creation must never own the dispatch lock.
        try:
            self.pending = self.pool.submit(self._drain, job)
        except RuntimeError:
            with self.lock:
                self.fault = self.fault or "planner unavailable"
            return False
        return True

    def _drain(self, job):
        while True:
            exposure, fit, args = job
            with self.lock:
                old = self.buffer
                lead = 27 if exposure < 1200 else 22
                join = a.GATE if a.GATE - exposure <= 40 else min(self.tick + lead, exposure + 40)
            self._prepare(old, join, exposure, fit, args)
            with self.lock:
                if (
                    self.closed
                    or self.fault
                    or self.buffer.plan.status != "tracking"
                    or self.queued is None
                ):
                    self.busy = False
                    return
                job, self.queued = self.queued, None

    def _prepare(self, old, k, exposure, fit, args):
        start = perf_counter()
        try:
            obs = fit(*args)
            if obs.tick != exposure or exposure < a.LIFT or not obs.valid(self.tick):
                raise ValueError("invalid observation")
            with self.lock:
                if self.last_exposure is not None and exposure <= self.last_exposure:
                    raise ValueError("out-of-order exposure")
                self.last_exposure = exposure
            plan = copy(old.plan)
            plan.episode = copy(plan.episode)
            plan.q = plan.q.copy()
            plan.splices = plan.splices.copy()
            plan.recent = plan.recent.copy()
            if hasattr(plan.check, "controller"):
                plan.check.controller = plan
            plan.update(k, obs)
            if plan.status == "braked":
                raise ValueError(plan.reason)
            changed = len(plan.splices) != len(old.plan.splices)
            errors = continuity(old.plan, plan, k) if changed else None
            candidate = Buffer(plan)
            with self.lock:
                if self.closed or self.fault or self.buffer is not old:
                    return
                if self.tick >= k - 1:
                    self.late += 1
                    self.fault = "late validation"
                    return
                self.buffer = candidate
                if changed:
                    self.joins.append((k, *errors))
        except Exception as exc:
            with self.lock:
                self.fault = self.fault or f"validation: {exc}"
        finally:
            self.costs.append((perf_counter() - start) * 1000)

    def read(self, tick, cancel=False, *, overrun=False):
        with self.lock:
            if self.closed or tick != self.tick + 1:
                raise RuntimeError("invalid stream cursor")
            self.tick = tick
            b = self.buffer
            p = b.plan
            if overrun:
                self.fault = self.fault or "dispatch overrun"
            if cancel:
                self.fault = self.fault or "cancelled"
            if p.status == "tracking":
                if tick >= a.GATE:
                    self.fault = self.fault or "gate not admitted"
                elif (
                    tick >= a.GATE - 300
                    if self.last_exposure is None
                    else tick - self.last_exposure > 40
                ):
                    self.fault = self.fault or "stale tracking"
            if self.fault and self.stop is None:
                self.stop = tick
        if self.stop is not None:
            j = tick - self.stop
            t = min(self.stop + CLOCK[j], p.end)
            # Keep the loaded grip. Never advance into a release on a fault.
            return b.curve(t), b.curve(t, 1) * (a.HZ * RATE[j]), p.grip[self.stop], j == a.BRAKE
        return p.q[tick], b.dq[tick], p.grip[tick], tick == p.end
