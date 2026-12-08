"""``scaled_hankel``'s array-API path, over every available array library.

``STACKED_KERNEL`` applies to an array of any array-API library, on that array's
own device; ``HARMONIC_LOOP`` is the NumPy reference it must match. A library
missing from the environment is skipped (``tests/backends.py``).
"""

import numpy as np
import pytest

from pypft import backend
from pypft.axes import PolarAxis
from pypft.bessel_zero.grid import BesselZeroGrid
from pypft.bessel_zero.transform import (
    ARRAY_API_PFT_IMPLEMENTATIONS,
    Direction,
    PFTImplementation,
    scaled_hankel,
)

from ..backends import NON_NUMPY_BACKENDS, over_backends, to_library, to_numpy

_GRID = BesselZeroGrid(n_radial=24, n_angular=9, R=2.0)

#: A layout unlike the polar one: ``(3, radial, 2, angular)``.
_FLEXIBLE_SHAPE = (3, _GRID.n_radial, 2, _GRID.n_angular)
_FLEXIBLE_RADIAL_AXIS = 1
_FLEXIBLE_ANGULAR_AXIS = -1

#: Agreement with the NumPy reference. Every library computes the same float64
#: products; only the summation order of its matmul may differ. Measured on CUDA
#: (PyTorch and CuPy, up to 383x15 with a batch of 8): at most 8.2e-16 relative to
#: the largest value.
_RTOL = 1e-12
_ATOL = 1e-12

_SHAPES_AND_AXES = [
    pytest.param(
        (_GRID.n_radial, _GRID.n_angular),
        PolarAxis.RADIAL,
        PolarAxis.ANGULAR,
        id="sample",
    ),
    pytest.param(
        (_GRID.n_radial, _GRID.n_angular, 5),
        PolarAxis.RADIAL,
        PolarAxis.ANGULAR,
        id="batch",
    ),
    pytest.param(
        _FLEXIBLE_SHAPE, _FLEXIBLE_RADIAL_AXIS, _FLEXIBLE_ANGULAR_AXIS, id="4-d"
    ),
]


def _random_complex(shape: tuple[int, ...], seed: int) -> np.ndarray:
    """A random complex array of ``shape``."""
    rng = np.random.default_rng(seed=seed)
    return rng.standard_normal(size=shape) + 1j * rng.standard_normal(size=shape)


@pytest.mark.parametrize(
    argnames=("shape", "axis", "angular_axis"), argvalues=_SHAPES_AND_AXES
)
@pytest.mark.parametrize(argnames="direction", argvalues=list(Direction))
@over_backends()
def test_stacked_kernel_matches_the_numpy_harmonic_loop(
    library, direction, shape, axis, angular_axis
):
    """Every library reproduces the NumPy reference, in any layout."""
    values = _random_complex(shape=shape, seed=31)

    result = scaled_hankel(
        values=to_library(values=values, library=library),
        grid=_GRID,
        direction=direction,
        axis=axis,
        angular_axis=angular_axis,
        implementation=PFTImplementation.STACKED_KERNEL,
    )
    reference = scaled_hankel(
        values=values,
        grid=_GRID,
        direction=direction,
        axis=axis,
        angular_axis=angular_axis,
        implementation=PFTImplementation.HARMONIC_LOOP,
    )

    np.testing.assert_allclose(
        to_numpy(values=result), reference, rtol=_RTOL, atol=_ATOL
    )


@over_backends()
def test_the_result_stays_in_the_inputs_library_and_device(library):
    """The transform never moves data to another library or device."""
    values = to_library(
        values=_random_complex(shape=(_GRID.n_radial, _GRID.n_angular), seed=32),
        library=library,
    )

    result = scaled_hankel(
        values=values,
        grid=_GRID,
        direction=Direction.FORWARD,
        axis=PolarAxis.RADIAL,
        angular_axis=PolarAxis.ANGULAR,
    )

    assert backend.array_namespace(value=result) is backend.array_namespace(
        value=values
    )
    assert backend.device(value=result) == backend.device(value=values)


@over_backends()
def test_a_real_input_gives_a_complex_result(library):
    """A real input is promoted to complex, as on NumPy."""
    values = to_library(
        values=np.random.default_rng(seed=33).standard_normal(
            size=(_GRID.n_radial, _GRID.n_angular)
        ),
        library=library,
    )

    result = scaled_hankel(
        values=values,
        grid=_GRID,
        direction=Direction.INVERSE,
        axis=PolarAxis.RADIAL,
        angular_axis=PolarAxis.ANGULAR,
    )

    assert np.iscomplexobj(to_numpy(values=result))


@pytest.mark.parametrize(
    argnames="implementation",
    argvalues=[
        pytest.param(member, id=member.name)
        for member in PFTImplementation
        if member not in ARRAY_API_PFT_IMPLEMENTATIONS
    ],
)
@over_backends(names=NON_NUMPY_BACKENDS)
def test_a_numpy_only_implementation_rejects_another_library(library, implementation):
    """``HARMONIC_LOOP`` names the implementation that does accept the array."""
    values = to_library(
        values=_random_complex(shape=(_GRID.n_radial, _GRID.n_angular), seed=35),
        library=library,
    )

    with pytest.raises(TypeError, match=PFTImplementation.STACKED_KERNEL.name):
        scaled_hankel(
            values=values,
            grid=_GRID,
            direction=Direction.FORWARD,
            axis=PolarAxis.RADIAL,
            angular_axis=PolarAxis.ANGULAR,
            implementation=implementation,
        )
