"""pytest-benchmark suite comparing the prolate core's strategies.

Three algorithms, one group each: evaluating the Zernike radial basis, computing
``mu`` of the tridiagonal eigenvectors, and computing the prolates of one order,
timed uncached (``_PROLATES``'s classes directly), at the cardiac data's scale
``c = 500`` and the paper's ``c = 40``.

Not part of the package's test suite (outside ``testpaths``); run explicitly via
``run_prolate_benchmarks.py``.
"""

import numpy as np
import pytest
from scipy.linalg import eigh_tridiagonal

from pypft.prolate import (
    _MU,
    _PROLATES,
    _ZERNIKE,
    MuImplementation,
    ProlateImplementation,
    ZernikeImplementation,
)
from pypft.prolate._prolates import zernike_terms
from pypft.prolate._zernike import jacobi_recurrence

ZERNIKE_ORDER = 20
ZERNIKE_SIZE = 260
ZERNIKE_POINTS = 512
BANDWIDTHS = (40.0, 500.0)
PROLATE_ORDER = 10
EPSILON = 1e-12


@pytest.mark.parametrize("implementation", list(ZernikeImplementation))
def test_bench_zernike(benchmark, implementation):
    """``Q^n_m`` at many radii, as an image or k-space synthesis needs them."""
    u = np.linspace(start=0.0, stop=1.0, num=ZERNIKE_POINTS)
    benchmark(
        _ZERNIKE[implementation].evaluate, order=ZERNIKE_ORDER, size=ZERNIKE_SIZE, u=u
    )


@pytest.mark.parametrize("bandwidth", BANDWIDTHS)
@pytest.mark.parametrize("implementation", list(MuImplementation))
def test_bench_mu(benchmark, implementation, bandwidth):
    """``mu`` of every eigenvector of the tridiagonal prolates of one order."""
    size = zernike_terms(order=PROLATE_ORDER, bandwidth=bandwidth)
    d, o = jacobi_recurrence(order=PROLATE_ORDER, size=size)
    degree = PROLATE_ORDER + 2 * np.arange(size, dtype=float)
    _, vectors = eigh_tridiagonal(
        d=degree * (degree + 2) + bandwidth**2 * (1 + d) / 2, e=bandwidth**2 * o / 2
    )
    benchmark(
        _MU[implementation].compute,
        order=PROLATE_ORDER,
        bandwidth=bandwidth,
        zernike=vectors,
    )


@pytest.mark.parametrize(
    ("implementation", "bandwidth"),
    [
        (ProlateImplementation.NAIVE, 40.0),
        (ProlateImplementation.TRIDIAGONAL, 40.0),
        (ProlateImplementation.TRIDIAGONAL, 500.0),
    ],
)
def test_bench_prolates(benchmark, implementation, bandwidth):
    """One order's prolates, uncached, with the default ``mu``.

    ``NAIVE`` (Nystrom, fixed nodes) does not resolve ``c = 500``.
    """
    benchmark(
        _PROLATES[implementation].compute,
        order=PROLATE_ORDER,
        bandwidth=bandwidth,
        epsilon=EPSILON,
        mu=_MU[MuImplementation.NAIVE],
    )
