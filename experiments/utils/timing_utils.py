"""
Shared timing/memory measurement.

Peak RSS via resource.getrusage(RUSAGE_SELF).ru_maxrss is cumulative for
the whole process, not a delta for one call - meaningful as "this unit's
peak memory" only when the unit runs in its own fresh, not-reused
process. The worker count is persisted alongside each measurement so a
reader can tell whether that held for a given number.
"""

import resource
import time


def measure(fn, *args, **kwargs):
    """Runs fn(*args, **kwargs), returns (result, elapsed_seconds,
    peak_rss_kb_after)."""
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result, elapsed, peak_rss_kb
