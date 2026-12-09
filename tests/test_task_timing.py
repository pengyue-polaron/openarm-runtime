from vlai_l1_runtime.teleoperation import task_timing


def test_bounded_timeline_retains_stage_maxima_and_fault(monkeypatch):
    wall = iter([0, 10_000_000, 160_000_000, 161_000_000, 162_000_000])
    cpu = iter([0, 1_000_000, 2_000_000, 3_000_000, 4_000_000])
    monkeypatch.setattr(task_timing.time, "monotonic_ns", lambda: next(wall))
    monkeypatch.setattr(task_timing.time, "thread_time_ns", lambda: next(cpu))
    trace = task_timing.TaskLoopTiming(capacity=3)
    trace.mark("pipe_read")
    trace.mark("console_write")
    trace.mark("feedback_update", native_ns=9_000_000, motor_ns=8_000_000)
    trace.fail(TimeoutError("task feedback stale"))
    trace.mark("supervisor_cleanup")
    data = trace.payload()
    assert len(data["rows"]) == 3
    assert data["evicted_marks"] == 2
    assert data["maxima"]["console_write"] == (150_000_000, 1_000_000, 10_000_000, 160_000_000)
    assert data["rows"][0][3:] == (9_000_000, 8_000_000)
    assert data["error"] == "TimeoutError: task feedback stale"


def test_timing_does_not_write_files(monkeypatch):
    import builtins

    def forbidden(*args, **kwargs):
        raise AssertionError("timing must remain memory-only")

    monkeypatch.setattr(builtins, "open", forbidden)
    trace = task_timing.TaskLoopTiming()
    for _ in range(100):
        trace.mark("select")
        trace.mark("pipe_read")
    assert trace.payload()["total_marks"] == 200
