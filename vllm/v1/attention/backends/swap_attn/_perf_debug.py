# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Always-on phase timing for SwapAttention, gated by one env var.

The runtime's own ``*_us`` counters are gated on ``metrics_enabled``, and
``metrics_enabled`` costs ~2.7x end to end (round tracing, per-(request, layer)
CUDA event pairs). That gate makes the counters unusable for the question they
need to answer: where does decode time actually go, measured at production
settings.

This module accumulates plain ``perf_counter_ns`` deltas on the calling thread
-- one integer add and one dict lookup, no lock, no CUDA call -- and rewrites a
small table. It is inert unless ``SWAPATT_TIME_DEBUG=1``, in which case the
table lands in ``/tmp/swapatt_bench/time_debug.txt``.

Two accumulation modes, because the engine core is a separate process that
vLLM terminates by signal, so ``atexit`` never runs and the tail of a plain
accumulation never reaches disk:

* cumulative (default) -- rewrites the table every ``_DUMP_EVERY`` observations.
  Cheap, but the file can hold a snapshot from any earlier point, so it must
  not be compared against another run.
* windowed (``SWAPATT_TIME_DEBUG_RESET_AT=<phase>``) -- that phase closes a
  window; the completed window is dumped and the table cleared. The file then
  holds exactly one window, always complete. Persistent counters registered via
  :func:`bump` survive the clear so run structure stays visible.
"""

import os

ENABLED = os.environ.get("SWAPATT_TIME_DEBUG") == "1"

_DUMP_PATH = os.environ.get(
    "SWAPATT_TIME_DEBUG_PATH", "/tmp/swapatt_bench/time_debug.txt"
)
"""Observations between dumps in cumulative mode; 1 makes the file complete."""
_DUMP_EVERY = int(os.environ.get("SWAPATT_TIME_DEBUG_EVERY", "500"))
_ACC: dict[str, list[int]] = {}
# Per-phase extremes. A wide max/mean spread means the phase is bursty -- a few
# very expensive occurrences -- which a mean alone cannot distinguish from a
# uniformly slow phase.
_EXTREME: dict[str, list[int]] = {}

# A phase name: when it accumulates, the window it closes is dumped and reset.
# Empty means cumulative mode.
_RESET_AT = os.environ.get("SWAPATT_TIME_DEBUG_RESET_AT", "")

# Reset-surviving counters, so a run's structure -- how many engine steps per
# commit, how many resets -- stays readable in the final file.
_PERSIST: dict[str, list[int]] = {}


def bump(name: str, delta_ns: int = 0, n: int = 1) -> None:
    """Accumulate a reset-surviving counter (count and optional time).

    Deliberately does not dump: it is called per engine step, and the table is
    rewritten at every window close, which is frequent enough that the final
    file is current to within one window.
    """
    if not ENABLED:
        return
    entry = _PERSIST.get(name)
    if entry is None:
        _PERSIST[name] = [n, delta_ns]
    else:
        entry[0] += n
        entry[1] += delta_ns


def accumulate(name: str, delta_ns: int) -> None:
    """Add one observation. No-op unless SWAPATT_TIME_DEBUG=1."""
    if not ENABLED:
        return
    if _RESET_AT and name == _RESET_AT:
        _ACC[name] = [1, delta_ns]
        dump()
        _ACC.clear()
        return
    entry = _ACC.get(name)
    if entry is None:
        _ACC[name] = [1, delta_ns]
    else:
        entry[0] += 1
        entry[1] += delta_ns
    ex = _EXTREME.get(name)
    if ex is None:
        _EXTREME[name] = [delta_ns, delta_ns]
    else:
        if delta_ns > ex[0]:
            ex[0] = delta_ns
        if delta_ns < ex[1]:
            ex[1] = delta_ns
    # Pathological guard: EVERY=1 rewrites the table on every single
    # observation, which on a hot phase (cp_replay x24 per step) costs more
    # than the workload and depresses measured throughput (observed 2.6x).
    # Windowed mode already yields a complete table, so it needs no dumping.
    if not _RESET_AT and _DUMP_EVERY > 1:
        total = _ACC.get("__total__")
        if total is not None and total[0] % _DUMP_EVERY == 0:
            dump()


def dump() -> None:
    """Rewrite the phase table, widest total first, then the counters."""
    if not ENABLED:
        return
    with open(_DUMP_PATH, "w") as fh:
        for name, (count, total) in sorted(
            _ACC.items(), key=lambda kv: -kv[1][1]
        ):
            fh.write(
                "%-26s calls=%8d total_ms=%10.1f us/call=%9.1f\n"
                % (name, count, total / 1e6, total / 1e3 / max(1, count))
            )
        for name, (hi, lo) in sorted(
            _EXTREME.items(), key=lambda kv: -kv[1][0]
        ):
            fh.write(
                "__extreme__ %-16s min=%10.1fms max=%10.1fms\n"
                % (name, lo / 1e6, hi / 1e6)
            )
        for name, (count, total) in _PERSIST.items():
            fh.write(
                "__count__ %-16s calls=%8d total_ms=%10.1f\n"
                % (name, count, total / 1e6)
            )
