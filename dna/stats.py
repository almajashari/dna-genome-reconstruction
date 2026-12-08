"""Timing and memory measurement helpers."""
import os
import sys
import time
from contextlib import contextmanager

try:
    import resource
except ImportError:  # Windows
    resource = None

try:
    import psutil
except ImportError:
    psutil = None


def peak_memory_mb():
    """Peak resident set size of this process in MB."""
    if resource is not None:
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024
    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().peak_wset / 2 ** 20
    return float("nan")


def current_memory_mb():
    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().rss / 2 ** 20
    return peak_memory_mb()


class StageTimer:
    def __init__(self, verbose=True):
        self.times = {}
        self.memory = {}
        self.verbose = verbose
        self.t0 = time.perf_counter()

    @contextmanager
    def stage(self, name):
        if self.verbose:
            print(f"[{time.perf_counter() - self.t0:8.2f}s] {name} ...", flush=True)
        t = time.perf_counter()
        yield
        self.times[name] = time.perf_counter() - t
        self.memory[name] = current_memory_mb()

    def total(self):
        return time.perf_counter() - self.t0
