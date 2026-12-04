# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GNU make jobserver client of ``tensilelite.Common.Parallel``: ``MAKEFLAGS`` parsing,
slot handling, and the number of pool processes running tasks at once under a jobserver
FIFO with a given number of tokens."""

import importlib
import os
import time

import pytest

from tensilelite.Common.GlobalParameters import globalParameters

J = importlib.import_module("tensilelite.Common.Jobserver")
P = importlib.import_module("tensilelite.Common.Parallel")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(os.name == "nt", reason="GNU make jobserver FIFOs are POSIX only"),
]


@pytest.fixture
def jobserver(tmp_path, monkeypatch):
    """Returns ``make(tokens)``: a jobserver FIFO holding ``tokens`` tokens, announced in
    ``MAKEFLAGS``. ``read()`` takes the tokens that are in the FIFO."""
    monkeypatch.delenv(J._IN_SLOT, raising=False)
    fds = []

    class Jobserver:
        def __init__(self, tokens):
            self.path = str(tmp_path / "jobserver")
            os.mkfifo(self.path)
            # Keep the FIFO open so its buffer outlives the clients.
            self.fd = os.open(self.path, os.O_RDWR | os.O_NONBLOCK)
            fds.append(self.fd)
            os.write(self.fd, b"+" * tokens)
            monkeypatch.setenv("MAKEFLAGS", "-j%d --jobserver-auth=fifo:%s" % (tokens + 1, self.path))

        def read(self):
            try:
                return os.read(self.fd, 64)
            except BlockingIOError:
                return b""

    yield Jobserver
    for fd in fds:
        os.close(fd)


def _record(directory, i):
    """Runs for a while and records when, for the overlap count."""
    start = time.monotonic()
    time.sleep(0.3)
    with open(os.path.join(directory, str(i)), "w") as f:
        f.write("%r %r" % (start, time.monotonic()))
    return i


def _maxOverlap(directory):
    events = []
    for name in os.listdir(directory):
        with open(os.path.join(directory, name)) as f:
            start, end = map(float, f.read().split())
        events += [(start, 1), (end, -1)]
    running = most = 0
    for _, step in sorted(events):
        running += step
        most = max(most, running)
    return most


@pytest.mark.parametrize(
    "makeflags, fifo",
    [
        ("", None),
        ("-j8", None),
        ("-j8 --jobserver-auth=3,4", None),
        ("-j8 --jobserver-auth=fifo:{path}", "{path}"),
        (" --jobserver-auth=fifo:/nonexistent -j2 --jobserver-auth=fifo:{path}", "{path}"),
        ("-j8 --jobserver-auth=fifo:{path} --jobserver-auth=3,4", None),
        ("-j8 --jobserver-auth=fifo:/nonexistent", None),
    ],
)
def test_jobserver_fifo_from_makeflags(tmp_path, makeflags, fifo):
    path = str(tmp_path / "fifo")
    os.mkfifo(path)
    expected = None if fifo is None else fifo.format(path=path)
    assert J.jobserverFifo(makeflags.format(path=path)) == expected


@pytest.mark.parametrize(
    "makeflags, limit",
    [("", None), ("s -j", None), ("s -j4 --jobserver-auth=fifo:/x", 4), ("-j2 -j16", 16)],
)
def test_job_limit_from_makeflags(makeflags, limit):
    assert J.jobLimit(makeflags) == limit


def test_pool_size_is_capped_by_the_job_limit(jobserver, monkeypatch):
    jobserver(3)
    monkeypatch.setattr(P, "poolSizeBudget", lambda workers=None: 64)
    monkeypatch.setitem(globalParameters, "CpuThreads", -1)
    assert P.CPUThreadCount() == 4
    monkeypatch.delenv("MAKEFLAGS")
    assert P.CPUThreadCount() == 64


def test_no_jobserver_runs_the_function_itself(monkeypatch):
    monkeypatch.delenv("MAKEFLAGS", raising=False)
    assert J.jobSlots() is None
    assert J.inJobSlot(_record) is _record


def test_task_uses_the_implicit_slot_first(jobserver):
    server = jobserver(1)
    assert J.runInJobSlot(J.jobSlots(), lambda: os.environ.get(J._IN_SLOT)) == "1"
    assert os.environ.get(J._IN_SLOT) is None
    assert server.read() == b"+"


def test_task_returns_its_token(jobserver):
    import fcntl

    server = jobserver(1)
    slots = J.jobSlots()
    fd = os.open(slots[1], os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)  # another task holds the implicit slot
    try:
        with pytest.raises(ZeroDivisionError):
            J.runInJobSlot(slots, lambda: 1 / 0)
    finally:
        os.close(fd)
    assert server.read() == b"+"


def test_no_slots_inside_a_slot(jobserver, monkeypatch):
    jobserver(1)
    monkeypatch.setenv(J._IN_SLOT, "1")
    assert J.jobSlots() is None


@pytest.mark.parametrize("tokens", [0, 1, 2])
def test_pool_runs_at_most_one_task_more_than_the_tokens(jobserver, monkeypatch, tmp_path, tokens):
    server = jobserver(tokens)
    monkeypatch.setattr(P, "CPUThreadCount", lambda enable=True: 4)
    out = tmp_path / "tasks"
    out.mkdir()
    rv = P.ParallelMap2(_record, [(str(out), i) for i in range(8)], "jobserver")
    assert sorted(rv) == list(range(8))
    assert _maxOverlap(str(out)) <= tokens + 1
    assert server.read() == b"+" * tokens
