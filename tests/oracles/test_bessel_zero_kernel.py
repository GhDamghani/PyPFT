"""Tests for the explicit, brute-force PFT kernel oracle (``bessel_zero_kernel``).

``kernel_matrix`` is built completely independently of ``kspace_from_image``/
``image_from_kspace``'s own FFT-plus-per-harmonic-Hankel composition -- straight
from Yao & Baddour's own combined-operator definition (PeerJ CS Part II,
Eqs. 1-3) -- so applying it and comparing to the composed pipeline is a
stronger check than the Gaussian oracle (``tests/test_transform.py``), which
only certifies *accuracy* against a known analytic answer, not that the
fast composition and the direct definition agree exactly.
"""

import numpy as np
import pytest

from pypft.axes import PolarAxis
from pypft.bessel_zero.grid import (
    BesselZeroGrid,
)
from pypft.bessel_zero.plan import (
    BesselZeroPlan,
)
from pypft.bessel_zero.transform import (
    Direction,
    PFTImplementation,
    scaled_hankel,
)
from pypft.dft import angular_dft, inverse_angular_dft

from ..fixture_store import decode_complex, load_fixture
from ..strategies import over_strategies
from .bessel_zero_kernel import kernel_matrix

#: Small enough that building the O(n_radial**2 * n_angular**3) matrix stays
#: fast, while still exercising several distinct harmonic orders.
_GRID_CASES = [
    (8, 5, 3.0),
    (10, 6, 5.0),  # even n_angular (Section 3.4's parity caveat)
]


@pytest.mark.parametrize("n_radial,n_angular,R", _GRID_CASES)
def test_forward_kernel_matrix_reproduces_forward_pft(n_radial, n_angular, R):
    """``kernel_matrix(..., FORWARD) @ f.ravel()`` matches ``kspace_from_image(f)``."""
    grid = BesselZeroGrid(n_radial=n_radial, n_angular=n_angular, R=R)
    rng = np.random.default_rng(0)
    f = rng.standard_normal((n_radial, n_angular))

    expected = BesselZeroPlan(grid=grid).kspace_from_image(values=f)
    operator = kernel_matrix(grid=grid, direction=Direction.FORWARD)
    actual = (operator @ f.ravel()).reshape(n_radial, n_angular)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("n_radial,n_angular,R", _GRID_CASES)
def test_inverse_kernel_matrix_reproduces_inverse_pft(n_radial, n_angular, R):
    """``kernel_matrix(..., INVERSE) @ F.ravel()`` matches ``image_from_kspace(F)``."""
    grid = BesselZeroGrid(n_radial=n_radial, n_angular=n_angular, R=R)
    rng = np.random.default_rng(1)
    F = rng.standard_normal((n_radial, n_angular)) + 1j * rng.standard_normal(
        (n_radial, n_angular)
    )

    expected = BesselZeroPlan(grid=grid).image_from_kspace(values=F)
    operator = kernel_matrix(grid=grid, direction=Direction.INVERSE)
    actual = (operator @ F.ravel()).reshape(n_radial, n_angular)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@over_strategies(PFTImplementation)
@pytest.mark.parametrize("direction", list(Direction))
@pytest.mark.parametrize("n_radial,n_angular,R", _GRID_CASES)
def test_kernel_matrix_reproduces_every_scaled_hankel_strategy(
    n_radial, n_angular, R, direction, implementation
):
    """The angular DFT around each ``scaled_hankel`` strategy matches the operator."""
    grid = BesselZeroGrid(n_radial=n_radial, n_angular=n_angular, R=R)
    rng = np.random.default_rng(2)
    values = rng.standard_normal((n_radial, n_angular)) + 1j * rng.standard_normal(
        (n_radial, n_angular)
    )

    harmonic = scaled_hankel(
        values=angular_dft(x=values, axis=PolarAxis.ANGULAR),
        grid=grid,
        direction=direction,
        axis=PolarAxis.RADIAL,
        angular_axis=PolarAxis.ANGULAR,
        implementation=implementation,
    )
    expected = inverse_angular_dft(X=harmonic, axis=PolarAxis.ANGULAR)
    operator = kernel_matrix(grid=grid, direction=direction)
    actual = (operator @ values.ravel()).reshape(n_radial, n_angular)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


#: The oracle applied to a seeded input on a larger grid, stored once by
#: ``scripts/make_regression_fixtures.py`` and rebuilt in the slow tier.
_STORED_ORACLE = load_fixture("kernel_oracle")


@over_strategies(PFTImplementation)
@pytest.mark.parametrize("direction", list(Direction))
def test_every_scaled_hankel_strategy_matches_the_stored_oracle_output(
    direction, implementation
):
    """The pipeline reproduces the stored oracle output on its larger grid."""
    grid = BesselZeroGrid(**_STORED_ORACLE["inputs"]["grid"])
    values = decode_complex(_STORED_ORACLE["inputs"]["values"])
    harmonic = scaled_hankel(
        values=angular_dft(x=values, axis=PolarAxis.ANGULAR),
        grid=grid,
        direction=direction,
        axis=PolarAxis.RADIAL,
        angular_axis=PolarAxis.ANGULAR,
        implementation=implementation,
    )
    actual = inverse_angular_dft(X=harmonic, axis=PolarAxis.ANGULAR)
    expected = decode_complex(_STORED_ORACLE["values"][direction.name.lower()])
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("direction", list(Direction))
def test_forward_and_inverse_pft_match_the_stored_oracle_output(direction):
    """``kspace_from_image``/``image_from_kspace`` reproduce the stored oracle output."""
    grid = BesselZeroGrid(**_STORED_ORACLE["inputs"]["grid"])
    values = decode_complex(_STORED_ORACLE["inputs"]["values"])
    if direction is Direction.FORWARD:
        actual = BesselZeroPlan(grid=grid).kspace_from_image(values=values)
    else:
        actual = BesselZeroPlan(grid=grid).image_from_kspace(values=values)
    expected = decode_complex(_STORED_ORACLE["values"][direction.name.lower()])
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_kernel_matrix_rejects_a_non_direction_member():
    """``kernel_matrix`` type-validates its ``direction`` argument."""
    grid = BesselZeroGrid(n_radial=8, n_angular=5, R=3.0)
    bad_direction: Direction = "forward"  # type: ignore[assignment]
    with pytest.raises(TypeError):
        kernel_matrix(grid=grid, direction=bad_direction)
