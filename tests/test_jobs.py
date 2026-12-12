from askdocs import jobs


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make(tmp_path, clock=None, **kwargs):
    return jobs.Queue(tmp_path / "jobs.sqlite", clock=clock or Clock(), **kwargs)


def test_the_same_key_is_queued_once(tmp_path):
    queue = make(tmp_path)
    assert queue.enqueue("delivery-1", {"ref": "refs/heads/main"}) is True
    assert queue.enqueue("delivery-1", {"ref": "refs/heads/other"}) is False
    assert queue.counts() == {"queued": 1}
    assert queue.get("delivery-1").payload == {"ref": "refs/heads/main"}


def test_jobs_run_oldest_first_and_finish(tmp_path):
    queue = make(tmp_path)
    queue.enqueue("a", {"n": 1})
    queue.enqueue("b", {"n": 2})
    seen = []
    assert jobs.run_one(queue, seen.append).key == "a"
    assert jobs.run_one(queue, seen.append).key == "b"
    assert jobs.run_one(queue, seen.append) is None
    assert seen == [{"n": 1}, {"n": 2}]
    assert queue.counts() == {"done": 2}


def test_a_job_survives_a_restart(tmp_path):
    queue = make(tmp_path)
    queue.enqueue("a", {"n": 1})
    queue.enqueue("b", {"n": 2})
    assert queue.claim().key == "a"  # the process dies while "a" is running
    queue.close()

    queue = make(tmp_path)
    assert queue.counts() == {"queued": 2}
    seen = []
    while jobs.run_one(queue, seen.append):
        pass
    assert seen == [{"n": 1}, {"n": 2}]
    assert queue.get("a").attempts == 2  # the interrupted try counts
    assert queue.enqueue("a", {}) is False  # and the key is still remembered


def test_a_failing_job_backs_off_then_is_marked_failed(tmp_path):
    clock = Clock()
    queue = make(tmp_path, clock, max_attempts=3, backoff=2.0)
    queue.enqueue("a", {})
    calls = []

    def broken(payload):
        calls.append(clock.now)
        raise OSError("disk is full")

    assert jobs.run_one(queue, broken).attempts == 1
    assert queue.get("a").status == "queued"
    assert queue.get("a").run_after == 1002.0  # 2 seconds after the first failure
    assert jobs.run_one(queue, broken) is None  # not due yet

    clock.now = 1002.0
    assert jobs.run_one(queue, broken).attempts == 2
    assert queue.get("a").run_after == 1006.0  # then 4 seconds
    clock.now = 1005.9
    assert jobs.run_one(queue, broken) is None

    clock.now = 1006.0
    assert jobs.run_one(queue, broken).attempts == 3
    job = queue.get("a")
    assert job.status == "failed" and job.last_error == "OSError: disk is full"
    clock.now = 9999.0
    assert jobs.run_one(queue, broken) is None  # a failed job is not tried again
    assert len(calls) == 3


def test_a_job_that_fails_once_then_works(tmp_path):
    clock = Clock()
    queue = make(tmp_path, clock)
    queue.enqueue("a", {})
    state = {"calls": 0}

    def flaky(payload):
        state["calls"] += 1
        if state["calls"] == 1:
            raise TimeoutError("network")

    jobs.run_one(queue, flaky)
    clock.now += 60
    jobs.run_one(queue, flaky)
    job = queue.get("a")
    assert job.status == "done" and job.attempts == 2 and job.last_error is None


def test_the_worker_thread_drains_the_queue(tmp_path):
    import threading
    import time

    queue = jobs.Queue(tmp_path / "jobs.sqlite")
    done = threading.Event()
    queue.enqueue("a", {"n": 1})
    worker = jobs.Worker(queue, lambda payload: done.set(), poll=0.01)
    worker.start()
    assert done.wait(5)
    deadline = time.time() + 5
    while queue.counts() != {"done": 1} and time.time() < deadline:
        time.sleep(0.01)
    worker.stop()
    assert queue.counts() == {"done": 1}
