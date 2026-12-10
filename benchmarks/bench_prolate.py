"""pytest-benchmark suite comparing the prolate core's strategies.

Four algorithms, one group each: evaluating the Zernike radial basis, computing
``mu`` of the tridiagonal eigenvectors, computing the prolates of one order, and
applying a built plan (k-space to image, single sample and batch); the first three
timed uncached (``_PROLATES``'s classes directly), at the cardiac data's scale
``c = 500`` and the paper's ``c = 40``.

Not part of the package's test suite (outside ``testpaths``); run explicitly via
``run_prolate_benchmarks.py``.
"""

import warnings
from functools import lru_cache

import numpy as np
import pytest
from scipy.linalg import eigh_tridiagonal

from pypft.methods import UniformPolarGrid
from pypft.prolate import (
    _MU,
    _PROLATES,
    _ZERNIKE,
    ApplyImplementation,
    MuImplementation,
    ProlateAdequacyWarning,
    ProlateImplementation,
    ProlatePlan,
    ZernikeImplementation,
)
from pypft.prolate._prolates import zernike_terms
from pypft.prolate._zernike import jacobi_recurrence

ZERNIKE_ORDER = 20
ZERNIKE_SIZE = 260
ZERNIKE_POINTS = 512
SPACE_BANDWIDTHS = (40.0, 500.0)
PROLATE_ORDER = 10
EPSILON = 1e-12


@pytest.mark.parametrize("implementation", list(ZernikeImplementation))
def test_bench_zernike(benchmark, implementation):
    """``Q^n_m`` at many radii, as an image or k-space synthesis needs them."""
    u = np.linspace(start=0.0, stop=1.0, num=ZERNIKE_POINTS)
    benchmark(
        _ZERNIKE[implementation].evaluate, order=ZERNIKE_ORDER, size=ZERNIKE_SIZE, u=u
    )


@pytest.mark.parametrize("space_bandwidth", SPACE_BANDWIDTHS)
@pytest.mark.parametrize("implementation", list(MuImplementation))
def test_bench_mu(benchmark, implementation, space_bandwidth):
    """``mu`` of every eigenvector of the tridiagonal prolates of one order."""
    size = zernike_terms(order=PROLATE_ORDER, space_bandwidth=space_bandwidth)
    d, o = jacobi_recurrence(order=PROLATE_ORDER, size=size)
    degree = PROLATE_ORDER + 2 * np.arange(size, dtype=float)
    _, vectors = eigh_tridiagonal(
        d=degree * (degree + 2) + space_bandwidth**2 * (1 + d) / 2,
        e=space_bandwidth**2 * o / 2,
    )
    benchmark(
        _MU[implementation].compute,
        order=PROLATE_ORDER,
        space_bandwidth=space_bandwidth,
        zernike=vectors,
    )


@pytest.mark.parametrize(
    ("implementation", "space_bandwidth"),
    [
        (ProlateImplementation.NAIVE, 40.0),
        (ProlateImplementation.TRIDIAGONAL, 40.0),
        (ProlateImplementation.TRIDIAGONAL, 500.0),
    ],
)
def test_bench_prolates(benchmark, implementation, space_bandwidth):
    """One order's prolates, uncached, with the default ``mu``.

    ``NAIVE`` (Nystrom, fixed nodes) does not resolve ``c = 500``.
    """
    benchmark(
        _PROLATES[implementation].compute,
        order=PROLATE_ORDER,
        space_bandwidth=space_bandwidth,
        epsilon=EPSILON,
        mu=_MU[MuImplementation.NAIVE],
    )


#: The white paper's Gaussian plan: 40 rings x 128 spokes, ``c = 70.2``.
APPLY_RINGS = 40
APPLY_SPOKES = 128
APPLY_RADIUS = 8.0
APPLY_OBJECT_RADIUS = 9.0
APPLY_EPSILON = 1e-6
#: A single sample, and a batch the size of a multi-coil acquisition.
APPLY_BATCHES = (None, 16)


@lru_cache(maxsize=None)
def _apply_plan(implementation: ApplyImplementation) -> ProlatePlan:
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=ProlateAdequacyWarning)
        return ProlatePlan(
            kspace_layout=UniformPolarGrid(
                n_radial=APPLY_RINGS, n_angular=APPLY_SPOKES, radius=APPLY_RADIUS
            ),
            object_radius=APPLY_OBJECT_RADIUS,
            epsilon=APPLY_EPSILON,
            n_max=(APPLY_SPOKES - 1) // 2,
            implementation=implementation,
        )


@pytest.mark.parametrize("batch", APPLY_BATCHES)
@pytest.mark.parametrize("implementation", list(ApplyImplementation))
def test_bench_apply(benchmark, implementation, batch):
    """k-space to image (analysis, then image synthesis) with a built plan."""
    plan = _apply_plan(implementation=implementation)
    rng = np.random.default_rng(seed=0)
    shape = (APPLY_RINGS, APPLY_SPOKES) + (() if batch is None else (batch,))
    values = rng.standard_normal(size=shape) + 1j * rng.standard_normal(size=shape)
    plan.image_from_kspace(values)  # builds the stacks once, outside the timing
    benchmark(plan.image_from_kspace, values)
