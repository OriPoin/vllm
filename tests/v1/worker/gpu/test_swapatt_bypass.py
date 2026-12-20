# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the trigger-cold draft bypass gate (hysteresis).

After ENTER consecutive trigger-free FULL rounds a request skips proposal
for up to BURST rounds through the existing direct-tail path; any trigger
resets both. A bypassed round records nothing, so exhaustion forces a
mandatory full round that re-arms only if still clean. Thresholds come
from the environment so tests pin them deterministically.
"""

import types


def _stub_pair():
    from vllm.v1.worker.gpu.spec_decode.swapatt_self.speculator import (
        SwapAttentionSelfSpeculator,
    )

    stub = types.SimpleNamespace(
        _cold_streak={},
        _bypass_left={},
        swapatt_runtime=types.SimpleNamespace(
            increment_counter=lambda name, value=1: None,
        ),
    )
    return (
        SwapAttentionSelfSpeculator._record_round_trigger.__get__(stub),
        SwapAttentionSelfSpeculator._consume_bypass.__get__(stub),
    )


def test_bypass_fires_after_enter_clean_rounds(monkeypatch):
    monkeypatch.setenv("SWAPATT_BYPASS_ENTER", "3")
    monkeypatch.setenv("SWAPATT_BYPASS_BURST", "2")
    record, consume = _stub_pair()
    assert consume("r0") is False
    record("r0", triggered=False)
    assert consume("r0") is False
    record("r0", triggered=False)
    assert consume("r0") is False
    record("r0", triggered=False)  # arms BURST=2
    assert consume("r0") is True
    assert consume("r0") is True
    assert consume("r0") is False  # exhausted: mandatory full round
    record("r0", triggered=False)  # still clean -> re-arms
    assert consume("r0") is True


def test_bypass_resets_on_trigger(monkeypatch):
    monkeypatch.setenv("SWAPATT_BYPASS_ENTER", "2")
    monkeypatch.setenv("SWAPATT_BYPASS_BURST", "8")
    record, consume = _stub_pair()
    assert consume("r0") is False
    record("r0", triggered=False)
    assert consume("r0") is False
    record("r0", triggered=True)
    assert consume("r0") is False
    record("r0", triggered=False)
    assert consume("r0") is False
    record("r0", triggered=False)
    assert consume("r0") is True


def test_bypass_disabled_by_env(monkeypatch):
    monkeypatch.setenv("SWAPATT_BYPASS_ENTER", "1")
    monkeypatch.setenv("SWAPATT_BYPASS_BURST", "100")
    monkeypatch.setenv("SWAPATT_BYPASS_DISABLE", "1")
    record, consume = _stub_pair()
    assert consume("r0") is False
    record("r0", triggered=False)
    assert consume("r0") is False
    record("r0", triggered=False)
    assert consume("r0") is False
