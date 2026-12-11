"""``ProlatePlan``'s array-API path, over every available array library.

``STACKED`` applies a plan to an array of any array-API library, on that array's
own device; NumPy is the reference it must match. A library missing from the
environment is skipped (``tests/backends.py``).
"""

import numpy as np
import pytest

from pypft import backend
from pypft.methods import UniformPolarGrid
from pypft.prolate import ApplyImplementation, ProlatePlan, ProlateSpectrum
from pypft.prolate._apply import ARRAY_API_APPLY_IMPLEMENTATIONS

from ..backends import NON_NUMPY_BACKENDS, over_backends, to_library, to_numpy

RINGS = 22
SPOKES = 31
K_MAX = 8.0
OBJECT_RADIUS = 2.0
EPSILON = 1e-6
BATCH = 3

#: Agreement with NumPy: the same float64 products, summed in another order.
_RTOL = 1e-12
_ATOL = 1e-12


def _plan(implementation: ApplyImplementation) -> ProlatePlan:
    return ProlatePlan(
        kspace_layout=UniformPolarGrid(
            n_radial=RINGS, n_angular=SPOKES, radius=K_MAX * RINGS / (RINGS - 1)
        ),
        object_radius=OBJECT_RADIUS,
        epsilon=EPSILON,
        n_max=(SPOKES - 1) // 2,
        implementation=implementation,
        cache=False,
    )


def _random(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    return rng.standard_normal(size=shape) + 1j * rng.standard_normal(size=shape)


@pytest.mark.parametrize("batch", [None, BATCH], ids=["sample", "batch"])
@over_backends()
def test_every_map_matches_numpy(library, batch):
    plan = _plan(ApplyImplementation.STACKED)
    tail = () if batch is None else (batch,)
    kspace = _random((RINGS, SPOKES) + tail)
    image_layout = plan.image_layout
    image = _random((image_layout.n_radial, image_layout.n_angular) + tail, seed=1)

    def both(method, values):
        expected = method(values)
        actual = method(to_library(values, library=library))
        return expected, actual

    for method, values in (
        (plan.image_from_kspace, kspace),
        (plan.kspace_from_image, image),
    ):
        expected, actual = both(method, values)
        assert backend.array_namespace(actual) is backend.array_namespace(
            to_library(values, library=library)
        )
        np.testing.assert_allclose(
            to_numpy(actual),
            expected,
            rtol=_RTOL,
            atol=_ATOL * float(np.max(np.abs(expected))),
        )
    expected, actual = both(plan.analyze, kspace)
    np.testing.assert_allclose(
        to_numpy(actual.coefficients), expected.coefficients, rtol=_RTOL, atol=_ATOL
    )


@over_backends()
def test_a_real_input_is_transformed_as_complex(library):
    plan = _plan(ApplyImplementation.STACKED)
    real = np.real(_random((RINGS, SPOKES)))
    np.testing.assert_allclose(
        to_numpy(plan.image_from_kspace(to_library(real, library=library))),
        plan.image_from_kspace(real),
        rtol=_RTOL,
        atol=_ATOL,
    )


@over_backends(names=NON_NUMPY_BACKENDS)
@pytest.mark.parametrize(
    "implementation",
    [m for m in ApplyImplementation if m not in ARRAY_API_APPLY_IMPLEMENTATIONS],
)
def test_numpy_only_strategies_refuse_other_arrays(library, implementation):
    plan = _plan(implementation)
    with pytest.raises(TypeError, match="numpy.ndarray only"):
        plan.analyze(to_library(_random((RINGS, SPOKES)), library=library))


@over_backends(names=NON_NUMPY_BACKENDS)
def test_non_finite_values_are_refused(library):
    plan = _plan(ApplyImplementation.STACKED)
    values = _random((RINGS, SPOKES))
    values[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        plan.analyze(to_library(values, library=library))
    with pytest.raises(ValueError, match="finite"):
        ProlateSpectrum(
            plan=plan,
            coefficients=to_library(
                np.full((plan.harmonics.size, int(np.max(plan.sizes))), np.nan),
                library=library,
            ),
        )


@over_backends(names=NON_NUMPY_BACKENDS)
def test_a_wrong_sample_shape_is_refused(library):
    plan = _plan(ApplyImplementation.STACKED)
    with pytest.raises(ValueError, match="sample shape"):
        plan.analyze(to_library(_random((RINGS, SPOKES + 1)), library=library))
