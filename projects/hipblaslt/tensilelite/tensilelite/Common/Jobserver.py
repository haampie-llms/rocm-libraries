# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GNU make jobserver client for the process pools in ``Parallel``.

Under ``make -jN`` (GNU make 4.4 or later, or any parent that passes
``--jobserver-auth=fifo:PATH`` in ``MAKEFLAGS``), a pool process takes a job slot
before it runs a task and returns it afterwards. A Tensile invocation then shares
the N slots with the other jobs of the build instead of running a pool per
available CPU next to them. The slot make granted to the Tensile process itself
(the implicit slot) goes to one pool process at a time, through a lock file.

The older ``--jobserver-auth=R,W`` pipe form is not supported: the pool's worker
processes do not inherit its file descriptors."""

import atexit
import functools
import os
import select
import tempfile

_FIFO_PREFIX = "--jobserver-auth=fifo:"

# Set in a process while it runs a task in a job slot. Pools started from that task
# (and their processes, which inherit the environment) run in the same slot.
_IN_SLOT = "TENSILELITE_IN_JOB_SLOT"

_implicitSlot = None


def jobserverFifo(makeflags=None):
    """Path of the jobserver FIFO in ``MAKEFLAGS``, or None. The last
    ``--jobserver-auth`` option counts, as in GNU make."""
    if makeflags is None:
        makeflags = os.environ.get("MAKEFLAGS", "")
    path = None
    for word in makeflags.split():
        if word.startswith("--jobserver-auth="):
            path = word[len(_FIFO_PREFIX):] if word.startswith(_FIFO_PREFIX) else None
    if path and os.path.exists(path):
        return path
    return None


def jobLimit(makeflags=None):
    """N of ``-jN`` in ``MAKEFLAGS``, or None. Make passes it next to the jobserver;
    no more than N tasks run at once."""
    if makeflags is None:
        makeflags = os.environ.get("MAKEFLAGS", "")
    limit = None
    for word in makeflags.split():
        if word.startswith("-j") and word[2:].isdigit():
            limit = int(word[2:])
    return limit


def _removeImplicitSlot(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def jobSlots():
    """``(fifo, implicitSlot)`` paths for ``runInJobSlot``, or None without a jobserver
    or inside a task that already holds a slot."""
    global _implicitSlot
    if os.name == "nt" or os.environ.get(_IN_SLOT):
        return None
    fifo = jobserverFifo()
    if fifo is None:
        return None
    if _implicitSlot is None:
        fd, _implicitSlot = tempfile.mkstemp(prefix="tensilelite-jobslot-")
        os.close(fd)
        atexit.register(_removeImplicitSlot, _implicitSlot)
    return fifo, _implicitSlot


def _acquire(fifoFd, implicitFd):
    """Wait for the implicit slot or a token from the jobserver. Returns the token,
    or None for the implicit slot."""
    import fcntl

    while True:
        try:
            fcntl.flock(implicitFd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return None
        except BlockingIOError:
            pass
        # Poll so a released implicit slot is noticed while no token comes.
        readable, _, _ = select.select([fifoFd], [], [], 0.1)
        if readable:
            try:
                token = os.read(fifoFd, 1)
            except BlockingIOError:
                continue  # another client took it first
            if token:
                return token


def runInJobSlot(slots, function, *args):
    """``function(*args)`` in a job slot of the jobserver described by ``slots`` (see
    ``jobSlots``); a plain call when ``slots`` is None."""
    if slots is None:
        return function(*args)
    import fcntl

    fifo, implicitSlot = slots
    fifoFd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
    implicitFd = os.open(implicitSlot, os.O_RDWR)
    try:
        token = _acquire(fifoFd, implicitFd)
        os.environ[_IN_SLOT] = "1"
        try:
            return function(*args)
        finally:
            del os.environ[_IN_SLOT]
            if token is None:
                fcntl.flock(implicitFd, fcntl.LOCK_UN)
            else:
                os.write(fifoFd, token)
    finally:
        os.close(implicitFd)
        os.close(fifoFd)


def inJobSlot(function, slots=None):
    """``function`` wrapped to run in a job slot; ``function`` itself without a
    jobserver. The wrapper pickles when ``function`` does."""
    if slots is None:
        slots = jobSlots()
    if slots is None:
        return function
    return functools.partial(runInJobSlot, slots, function)
