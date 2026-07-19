from __future__ import annotations

import torch

from large_qat.jump_tracking import (
    _SampledLayer,
    _compare_layer,
    _new_transition_history,
)


def _snapshot(codes: list[int]) -> _SampledLayer:
    code = torch.tensor(codes, dtype=torch.int8)
    weight = code.to(torch.float32)
    ones = torch.ones_like(weight)
    return _SampledLayer(
        represented_numel=code.numel(),
        w_bits=4,
        weight_quantizer="lsq",
        weight=weight,
        alpha=ones,
        quantized_weight=weight,
        code=code,
        quantization_step=ones,
        boundary_distance=torch.zeros_like(weight),
    )


def test_direction_reversal_is_not_an_arbitrary_transition() -> None:
    history = _new_transition_history(3)
    baseline = _snapshot([0, 0, 0])
    first = _snapshot([1, 1, 0])
    second = _snapshot([0, 2, 0])

    first_raw, _ = _compare_layer(
        baseline,
        first,
        history,
        step=1,
        oscillation_ema_decay=0.99,
        oscillation_threshold=0.005,
    )
    assert first_raw["transitions"] == 2
    assert first_raw["direction_history_comparisons"] == 0
    assert first_raw["reversal_events"] == 0

    second_raw, _ = _compare_layer(
        first,
        second,
        history,
        step=2,
        oscillation_ema_decay=0.99,
        oscillation_threshold=0.005,
    )
    assert second_raw["transitions"] == 2
    assert second_raw["direction_history_comparisons"] == 2
    assert second_raw["reversal_events"] == 1
    assert second_raw["exact_flipback_events"] == 1
    assert second_raw["immediate_reversal_events"] == 1
    assert second_raw["history_weights_with_reversal"] == 1
    assert second_raw["oscillating_weights"] == 1


def test_reversal_uses_previous_nonzero_change_across_quiet_steps() -> None:
    history = _new_transition_history(1)
    zero = _snapshot([0])
    one = _snapshot([1])

    _compare_layer(
        zero,
        one,
        history,
        step=1,
        oscillation_ema_decay=0.99,
        oscillation_threshold=0.005,
    )
    quiet_raw, _ = _compare_layer(
        one,
        one,
        history,
        step=2,
        oscillation_ema_decay=0.99,
        oscillation_threshold=0.005,
    )
    assert quiet_raw["reversal_events"] == 0

    reversal_raw, _ = _compare_layer(
        one,
        zero,
        history,
        step=3,
        oscillation_ema_decay=0.99,
        oscillation_threshold=0.005,
    )
    assert reversal_raw["direction_history_comparisons"] == 1
    assert reversal_raw["reversal_events"] == 1
    assert reversal_raw["exact_flipback_events"] == 1
    assert reversal_raw["immediate_reversal_events"] == 0
    assert reversal_raw["steps_since_previous_transition"] == 2
