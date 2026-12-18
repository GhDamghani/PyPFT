"""pytest-benchmark suite comparing the NUFFT operator's strategies.

Three groups, one per operation: the forward operator (type 2) and its adjoint
(type 1) on a 128 x 128 image and a 128-ring x 128-spoke uniform polar trajectory,
single sample and a batch of 8, and the exponential sum (type 3) at the same
number of scattered points. Every strategy runs at ``DEFAULT_TOLERANCE``;
``CUFINUFFT`` there takes NumPy arrays, so its times include the copies to the GPU
and back. A fourth group times a batch of 8 through the forward operator, the
adjoint and the least-squares inverse in each array library, waiting for the GPU
at the end of every call, so that the whole computation is timed, not its launch.

Not part of the package's test suite (outside ``testpaths``); run explicitly via
``run_nufft_benchmarks.py``.
"""

import importlib

import numpy as np
import pytest

from pypft.methods import PixelGrid, UniformPolarGrid
from pypft.nufft import (
    NufftImplementation,
    NufftInverse,
    NufftPlan,
    nufft_adjoint,
    nufft_exponential_sum,
    nufft_forward,
)

GRID = PixelGrid(height=128, width=128, pixel_size=1.0)
LAYOUT = UniformPolarGrid(n_radial=128, n_angular=128, radius=np.pi)
BATCHES = (1, 8)
GPU_BATCH = 8


def _cufinufft_usable() -> bool:
    """Tell whether ``cufinufft`` loads and CuPy sees a CUDA device."""
    try:
        importlib.import_module(name="cufinufft")
        cupy = importlib.import_module(name="cupy")
    except ImportError:
        return False
    try:
        return cupy.cuda.runtime.getDeviceCount() > 0
    except cupy.cuda.runtime.CUDARuntimeError:
        return False


_GPU = _cufinufft_usable()

#: Every strategy, ``CUFINUFFT`` skipped without a usable GPU.
STRATEGIES = [
    pytest.param(
        member,
        id=member.name,
        marks=pytest.mark.skipif(
            condition=member is NufftImplementation.CUFINUFFT and not _GPU,
            reason="cufinufft, CuPy or a CUDA device is missing",
        ),
    )
    for member in NufftImplementation
]


def _random(shape: tuple[int, ...]) -> np.ndarray:
    rng = np.random.default_rng(seed=0)
    return rng.standard_normal(size=shape) + 1j * rng.standard_normal(size=shape)


def _with_batch(shape: tuple[int, ...], batch: int) -> tuple[int, ...]:
    return shape if batch == 1 else shape + (batch,)


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("implementation", STRATEGIES)
def test_bench_forward(benchmark, implementation, batch):
    """``A f``: pixels to the trajectory."""
    image = _random(shape=_with_batch(shape=GRID.shape, batch=batch))
    benchmark(
        nufft_forward, image, grid=GRID, layout=LAYOUT, implementation=implementation
    )


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("implementation", STRATEGIES)
def test_bench_adjoint(benchmark, implementation, batch):
    """``A^H c``: the trajectory back onto the pixels."""
    values = _random(shape=_with_batch(shape=LAYOUT.radii.shape, batch=batch))
    benchmark(
        nufft_adjoint, values, layout=LAYOUT, grid=GRID, implementation=implementation
    )


@pytest.mark.parametrize("implementation", STRATEGIES)
def test_bench_exponential_sum(benchmark, implementation):
    """The exponential sum at as many scattered points as there are pixels."""
    rng = np.random.default_rng(seed=1)
    x = rng.uniform(low=-64.0, high=64.0, size=GRID.shape)
    y = rng.uniform(low=-64.0, high=64.0, size=GRID.shape)
    values = _random(shape=LAYOUT.radii.shape)
    benchmark(
        nufft_exponential_sum,
        values,
        layout=LAYOUT,
        x=x,
        y=y,
        implementation=implementation,
    )


# ======================================================================================
# A batch in each array library
# ======================================================================================

#: ``(library, strategy)`` pairs: the CPU reference, then the GPU from NumPy,
#: PyTorch and CuPy.
_LIBRARY_CASES = [
    pytest.param("numpy", NufftImplementation.FINUFFT, id="numpy-FINUFFT"),
    *(
        pytest.param(
            library,
            NufftImplementation.CUFINUFFT,
            id=f"{library}-CUFINUFFT",
            marks=pytest.mark.skipif(
                condition=not _GPU, reason="cufinufft, CuPy or a CUDA device is missing"
            ),
        )
        for library in ("numpy", "torch", "cupy")
    ),
]


def _to_library(values: np.ndarray, library: str):
    """Copy ``values`` into ``library``, on its CUDA device."""
    if library == "numpy":
        return values
    module = importlib.import_module(library)
    if library == "torch":
        return module.asarray(values, device="cuda")
    return module.asarray(values)


def _synchronizer(library: str):
    """A function waiting for ``library``'s device to finish its queued work."""
    if library == "torch":
        return importlib.import_module("torch").cuda.synchronize
    if library == "cupy":
        return importlib.import_module("cupy").cuda.Device().synchronize
    return lambda: None


@pytest.mark.parametrize("operation", ["forward", "adjoint", "least_squares"])
@pytest.mark.parametrize("library, implementation", _LIBRARY_CASES)
def test_bench_batch_by_library(benchmark, library, implementation, operation):
    """A batch of 8 through one operation of a ``NufftPlan``, in one library.

    The least-squares inverse runs 10 conjugate-gradient iterations.
    """
    inverse = (
        NufftInverse.LEAST_SQUARES
        if operation == "least_squares"
        else NufftInverse.DENSITY_COMPENSATED
    )
    plan = NufftPlan(
        kspace_layout=LAYOUT,
        image_grid=GRID,
        inverse=inverse,
        max_iterations=10,
        cg_tolerance=1e-30,
        implementation=implementation,
    )
    if operation == "forward":
        apply = plan.kspace_from_image
        shape = GRID.shape
    else:
        apply = plan.image_from_kspace
        shape = LAYOUT.radii.shape
    values = _to_library(values=_random(shape=shape + (GPU_BATCH,)), library=library)
    synchronize = _synchronizer(library=library)

    def run():
        apply(values)
        synchronize()

    if operation == "least_squares":
        with pytest.warns(Warning):
            run()
        benchmark.pedantic(_quietly, args=(run,), rounds=5, warmup_rounds=0)
    else:
        benchmark(run)


def _quietly(run) -> None:
    """Run ``run`` with the iteration cap's warning silenced."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore")
        run()
