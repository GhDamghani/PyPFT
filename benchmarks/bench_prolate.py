"""pytest-benchmark suite comparing the prolate core's strategies.

Six algorithms, one group each: evaluating the Zernike radial basis, computing
``mu`` of the tridiagonal eigenvectors, computing the prolates of one order,
building a plan (cold, without the disk cache, and read back from it), and
applying a built plan (k-space to image, single sample and batch), and evaluating
the model image on a pixel grid; the first three
timed uncached (``_PROLATES``'s classes directly), at the cardiac data's scale
``c = 500`` and the paper's ``c = 40``.

Not part of the package's test suite (outside ``testpaths``); run explicitly via
``run_prolate_benchmarks.py``.
"""

import os
import warnings
from functools import lru_cache

import numpy as np
import pytest
from scipy.linalg import eigh_tridiagonal

from pypft.cache import CACHE_DIRECTORY_VARIABLE
from pypft.methods import UniformPolarGrid
from pypft.prolate import (
    _ZERNIKE,
    ApplyImplementation,
    BuildImplementation,
    ImageImplementation,
    MuImplementation,
    ProlateAdequacyWarning,
    ProlateImplementation,
    ProlatePlan,
    _ZernikeImplementation,
)
from pypft.prolate._prolates import _MU, _PROLATES, zernike_terms
from pypft.prolate._zernike import jacobi_recurrence

ZERNIKE_ORDER = 20
ZERNIKE_SIZE = 260
ZERNIKE_POINTS = 512
SPACE_BANDWIDTHS = (40.0, 500.0)
PROLATE_ORDER = 10
EPSILON = 1e-12


@pytest.mark.parametrize("implementation", list(_ZernikeImplementation))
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


#: The cardiac data's k-space (208 rings, 392 spokes, unit sample spacing), at
#: ``epsilon = 1e-3``, object radii giving these space-bandwidth numbers.
BUILD_RINGS = 208
BUILD_SPOKES = 392
BUILD_RADIUS = float(np.pi)
BUILD_EPSILON = 1e-3
BUILD_SPACE_BANDWIDTHS = (40.0, 128.0, 500.0)


def _build_plan(
    space_bandwidth: float, build: BuildImplementation, cache: bool
) -> ProlatePlan:
    layout = UniformPolarGrid(
        n_radial=BUILD_RINGS, n_angular=BUILD_SPOKES, radius=BUILD_RADIUS
    )
    k_max = BUILD_RADIUS * (BUILD_RINGS - 1) / BUILD_RINGS
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=UserWarning)
        return ProlatePlan(
            kspace_layout=layout,
            object_radius=space_bandwidth / k_max,
            epsilon=BUILD_EPSILON,
            build=build,
            cache=cache,
        )


def _clear_prolates() -> None:
    """Empty the in-memory prolate cache, so a build computes every order."""
    from pypft.prolate._prolates import _cached_prolates

    _cached_prolates.cache_clear()


@pytest.mark.parametrize("space_bandwidth", BUILD_SPACE_BANDWIDTHS)
@pytest.mark.parametrize("build", list(BuildImplementation))
def test_bench_build(benchmark, build, space_bandwidth):
    """A plan built from nothing: prolates, matrices and fits, no disk cache."""
    benchmark.pedantic(
        _build_plan,
        kwargs={"space_bandwidth": space_bandwidth, "build": build, "cache": False},
        setup=_clear_prolates,
        rounds=3,
    )


@pytest.mark.parametrize("space_bandwidth", BUILD_SPACE_BANDWIDTHS)
def test_bench_build_from_disk_cache(benchmark, space_bandwidth, monkeypatch, tmp_path):
    """The same plan read back from the disk cache, prolates not in memory."""
    from pypft.prolate import _build

    monkeypatch.setenv(CACHE_DIRECTORY_VARIABLE, str(tmp_path))
    monkeypatch.setattr(_build, "PLAN_DISK_CACHE_MINIMUM_DIMENSION", 0)
    _build_plan(
        space_bandwidth=space_bandwidth,
        build=BuildImplementation.THREADED,
        cache=True,
    )
    assert os.listdir(tmp_path)
    benchmark.pedantic(
        _build_plan,
        kwargs={
            "space_bandwidth": space_bandwidth,
            "build": BuildImplementation.THREADED,
            "cache": True,
        },
        setup=_clear_prolates,
        rounds=3,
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


#: Pixels per side of the image evaluated, over ``[-IMAGE_EXTENT, IMAGE_EXTENT]``
#: object radii: about ``pi / 4 / IMAGE_EXTENT^2`` of the pixels fall inside the
#: object disk.
IMAGE_PIXELS = 256
IMAGE_EXTENT = 1.0


@pytest.mark.parametrize("implementation", list(ImageImplementation))
def test_bench_evaluate_image(benchmark, implementation):
    """The model image at every pixel of a square grid, batch of one."""
    plan = _apply_plan(implementation=ApplyImplementation.STACKED)
    rng = np.random.default_rng(seed=0)
    shape = (APPLY_RINGS, APPLY_SPOKES)
    spectrum = plan.analyze(
        rng.standard_normal(size=shape) + 1j * rng.standard_normal(size=shape)
    )
    side = np.linspace(
        start=-IMAGE_EXTENT * APPLY_OBJECT_RADIUS,
        stop=IMAGE_EXTENT * APPLY_OBJECT_RADIUS,
        num=IMAGE_PIXELS,
    )
    x, y = np.meshgrid(side, side)
    radii, angles = np.hypot(x, y), np.arctan2(y, x)
    benchmark(
        plan.evaluate_image,
        spectrum,
        radii=radii,
        angles=angles,
        implementation=implementation,
    )
