"""Tests for ``pypft.bessel_zero.plan.BesselZeroPlan`` itself.

The transform numerics are covered in ``test_transform.py``; these tests cover what
the plan adds: its parameters, its layouts and its implementation choice.
"""

import numpy as np
import pytest

from pypft.bessel_zero import BesselZeroGrid, BesselZeroPlan, PFTImplementation

from ..strategies import over_strategies

_GRID = BesselZeroGrid(n_radial=16, n_angular=7, R=3.0)


def test_plan_is_hashable_on_its_parameters():
    """Equal grids and implementations give equal plans with equal hashes."""
    first = BesselZeroPlan(grid=_GRID)
    second = BesselZeroPlan(grid=BesselZeroGrid(n_radial=16, n_angular=7, R=3.0))
    assert first == second and hash(first) == hash(second)


def test_plan_rejects_a_grid_of_the_wrong_type():
    """``grid`` must be a ``BesselZeroGrid``."""
    with pytest.raises(TypeError):
        BesselZeroPlan(grid=(16, 7, 3.0))  # type: ignore[arg-type]


def test_plan_rejects_an_implementation_of_the_wrong_type():
    """``implementation`` must be a ``PFTImplementation`` member."""
    with pytest.raises(TypeError):
        BesselZeroPlan(grid=_GRID, implementation="stacked")  # type: ignore[arg-type]


def test_plan_layouts_are_the_grid_points_in_the_array_layout():
    """``image_layout``/``kspace_layout`` hold ``grid.r.T``/``grid.rho.T``."""
    plan = BesselZeroPlan(grid=_GRID)
    np.testing.assert_array_equal(plan.image_layout.radii, _GRID.r.T)
    np.testing.assert_array_equal(plan.kspace_layout.radii, _GRID.rho.T)
    np.testing.assert_array_equal(plan.image_layout.angles, _GRID.theta)


@over_strategies(PFTImplementation)
def test_every_implementation_matches_the_harmonic_loop(implementation):
    """The plan applies its own implementation, with the same result as the others."""
    rng = np.random.default_rng(3)
    values = rng.standard_normal((_GRID.n_radial, _GRID.n_angular))
    plan = BesselZeroPlan(grid=_GRID, implementation=implementation)
    reference = BesselZeroPlan(
        grid=_GRID, implementation=PFTImplementation.HARMONIC_LOOP
    )
    for method in ("kspace_from_image", "image_from_kspace"):
        np.testing.assert_allclose(
            getattr(plan, method)(values=values),
            getattr(reference, method)(values=values),
            rtol=1e-10,
            atol=1e-10,
        )
