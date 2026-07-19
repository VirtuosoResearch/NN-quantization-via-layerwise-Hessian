import math

from large_qat.models.counterfactual_grid_phase import (
    grid_definition,
    zero_topology,
)


def test_w2_half_step_flips_zero_boundary_to_zero_center():
    definition = grid_definition(2, "stretched_elastic")
    assert zero_topology(definition, -0.5) == "zero_center"
    assert zero_topology(definition, 0.5) == "zero_center"
    assert definition.centers(-0.5) == (-1.0, -0.5, 0.0, 0.5)
    assert definition.centers(0.5) == (-0.5, 0.0, 0.5, 1.0)


def test_w4_plus_half_step_is_symmetric_zero_boundary_grid():
    definition = grid_definition(4, "lsq")
    assert zero_topology(definition, 0.5) == "zero_boundary"
    centers = definition.centers(0.5)
    assert len(centers) == 16
    assert math.isclose(centers[0], -7.5)
    assert math.isclose(centers[-1], 7.5)
    assert all(
        math.isclose(left, -right)
        for left, right in zip(centers, reversed(centers))
    )


def test_w1_and_ternary_mirror_phase_topologies():
    binary = grid_definition(1, "lsq")
    ternary = grid_definition(0, "stretched_elastic")
    for phase in (-0.5, 0.5):
        assert zero_topology(binary, phase) == "zero_center"
        assert zero_topology(ternary, phase) == "zero_boundary"
