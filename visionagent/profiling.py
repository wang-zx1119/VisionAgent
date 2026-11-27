"""Accumulate per-node timings without synchronizing otherwise asynchronous work."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

PROFILE_TIMES = ContextVar("stage_times", default=None)


@contextmanager
def node_timings():
    values = defaultdict(float)
    token = PROFILE_TIMES.set(values)
    try:
        yield values
    finally:
        PROFILE_TIMES.reset(token)


@contextmanager
def measure(name):
    values = PROFILE_TIMES.get()
    if values is None:
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        values[name] += (perf_counter() - started)*1000
