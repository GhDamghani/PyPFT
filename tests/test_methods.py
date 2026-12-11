"""Tests for ``pypft.methods``: the sample layouts and the plan Protocol."""

import numpy as np
import pytest

from pypft.bessel_zero import BesselZeroGrid, BesselZeroPlan
from pypft.methods import (
    PixelGrid,
    PolarFourierPlan,
    PolarPoints,
    PolarSampleLayout,
    UniformPolarGrid,
)

# ======================================================================================
# UniformPolarGrid
# ======================================================================================


def test_uniform_polar_grid_radii_follow_cartesian_to_polar():
    """Radial sample ``k`` sits at ``k * radius / n_radial`` on every spoke."""
    layout = UniformPolarGrid(n_radial=4, n_angular=3, radius=2.0)
    expected = np.array([0.0, 0.5, 1.0, 1.5])
    assert layout.radii.shape == (4, 3)
    for spoke in range(3):
        np.testing.assert_array_equal(layout.radii[:, spoke], expected)


def test_uniform_polar_grid_angles_are_centered():
    """Spoke ``i`` sits at ``(i - n_angular // 2) * 2 pi / n_angular``."""
    layout = UniformPolarGrid(n_radial=2, n_angular=4, radius=1.0)
    np.testing.assert_allclose(layout.angles, np.array([-2, -1, 0, 1]) * np.pi / 2)


@pytest.mark.parametrize(
    argnames=("field", "value"),
    argvalues=[("n_radial", 0), ("n_angular", -1), ("radius", 0.0)],
)
def test_uniform_polar_grid_rejects_non_positive_fields(field, value):
    """Every field must be strictly positive."""
    fields = {"n_radial": 4, "n_angular": 3, "radius": 1.0} | {field: value}
    with pytest.raises(ValueError):
        UniformPolarGrid(**fields)


def test_uniform_polar_grid_is_hashable():
    """Equal parameters give equal, hashable layouts."""
    first = UniformPolarGrid(n_radial=4, n_angular=3, radius=1.0)
    second = UniformPolarGrid(n_radial=4, n_angular=3, radius=1.0)
    assert first == second and hash(first) == hash(second)


# ======================================================================================
# PolarPoints
# ======================================================================================


def test_polar_points_rejects_mismatched_angular_lengths():
    """``radii`` needs one column per angle."""
    with pytest.raises(ValueError):
        PolarPoints(radii=np.zeros((4, 3)), angles=np.zeros(2))


def test_polar_points_rejects_a_1d_radii_array():
    """``radii`` is a ``(radial, angular)`` array."""
    with pytest.raises(ValueError):
        PolarPoints(radii=np.zeros(4), angles=np.zeros(4))


# ======================================================================================
# PixelGrid
# ======================================================================================


def test_pixel_grid_coordinates_center_on_cartesian_to_polar_center():
    """Pixel ``(row, col)`` sits at ``((col - width / 2), (row - height / 2))``."""
    layout = PixelGrid(height=4, width=6, pixel_size=0.5)
    assert layout.shape == (4, 6)
    assert layout.x.shape == layout.y.shape == (4, 6)
    np.testing.assert_array_equal(layout.x[0], (np.arange(6) - 3.0) * 0.5)
    np.testing.assert_array_equal(layout.y[:, 0], (np.arange(4) - 2.0) * 0.5)
    assert layout.radii[2, 3] == 0.0


@pytest.mark.parametrize(
    argnames=("row", "col", "angle"),
    argvalues=[(2, 4, 0.0), (3, 3, np.pi / 2), (1, 3, -np.pi / 2), (2, 2, np.pi)],
)
def test_pixel_grid_angles_follow_the_image_convention(row, col, angle):
    """Rotating from ``+x`` toward increasing row is the positive direction."""
    layout = PixelGrid(height=4, width=6, pixel_size=1.0)
    assert layout.angles[row, col] == pytest.approx(angle)
    assert layout.radii[row, col] == pytest.approx(1.0)


@pytest.mark.parametrize(
    argnames=("field", "value"),
    argvalues=[("height", 0), ("width", -2), ("pixel_size", 0.0)],
)
def test_pixel_grid_rejects_non_positive_fields(field, value):
    """Every field must be strictly positive."""
    fields = {"height": 4, "width": 6, "pixel_size": 1.0} | {field: value}
    with pytest.raises(ValueError):
        PixelGrid(**fields)


def test_pixel_grid_rejects_a_float_pixel_count():
    """The pixel counts are integers."""
    with pytest.raises(TypeError):
        PixelGrid(height=4.0, width=6, pixel_size=1.0)  # type: ignore[arg-type]


def test_pixel_grid_is_hashable():
    """Equal parameters give equal, hashable grids."""
    first = PixelGrid(height=4, width=6, pixel_size=1.0)
    second = PixelGrid(height=4, width=6, pixel_size=1.0)
    assert first == second and hash(first) == hash(second)


# ======================================================================================
# The Protocols
# ======================================================================================


def test_every_layout_satisfies_the_layout_protocol():
    """Both layouts and a Bessel-zero grid's layouts are ``PolarSampleLayout``s."""
    grid = BesselZeroGrid(n_radial=8, n_angular=5, R=1.0)
    layouts = (
        UniformPolarGrid(n_radial=4, n_angular=3, radius=1.0),
        grid.space_layout,
        grid.frequency_layout,
    )
    assert all(isinstance(layout, PolarSampleLayout) for layout in layouts)


def test_bessel_zero_plan_satisfies_the_plan_protocol():
    """``BesselZeroPlan`` is a ``PolarFourierPlan`` without inheriting from it."""
    plan = BesselZeroPlan(grid=BesselZeroGrid(n_radial=8, n_angular=5, R=1.0))
    assert isinstance(plan, PolarFourierPlan)
    assert PolarFourierPlan not in type(plan).__mro__


# ======================================================================================
# The package facade
# ======================================================================================


def test_every_method_plan_is_reachable_from_the_top_level():
    """Each method's plan is a top-level name, the same object as in its package."""
    import pypft
    import pypft.bessel_zero
    import pypft.nufft
    import pypft.prolate

    assert pypft.BesselZeroPlan is pypft.bessel_zero.BesselZeroPlan
    assert pypft.ProlatePlan is pypft.prolate.ProlatePlan
    assert pypft.NufftPlan is pypft.nufft.NufftPlan
    for name in ("BesselZeroPlan", "ProlatePlan", "NufftPlan"):
        assert name in pypft.__all__
