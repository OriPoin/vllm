# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preemption state classification used by the binary-search controller.

Provides a pure function that classifies a forced-preemption observation
into one of three states — ``too_small``, ``accepted``, or ``too_large`` —
so the controller knows which direction to move the block budget.
"""


def classify_preemption_observation(
    both_compressed: bool,
    restart_delta: int,
    b_advance: int,
    a_completed: bool,
    b_completed: bool,
) -> str:
    """Classify a forced-preemption observation.

    Args:
        both_compressed: Whether both requests A and B compressed their KV
            caches before any preemption restart occurred.
        restart_delta: Number of ``request_restarts`` observed since the
            start of the test (delta from baseline).
        b_advance: How many tokens request B generated between the
            both-compressed boundary and the first preemption restart.
        a_completed: Whether request A finished generating.
        b_completed: Whether request B finished generating.

    Returns:
        One of ``"too_small"``, ``"accepted"``, ``"too_large"``, or
        ``"probe_error"``.
    """
    if not both_compressed and restart_delta > 0:
        return "too_small"

    if (
        both_compressed
        and restart_delta >= 1
        and b_advance <= 64
        and a_completed
        and b_completed
    ):
        return "accepted"

    if both_compressed and (restart_delta == 0 or b_advance > 64):
        return "too_large"

    return "probe_error"
