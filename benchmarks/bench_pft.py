"""pytest-benchmark suite comparing ``PFTImplementation`` strategies.

``scaled_hankel``'s per-harmonic loop can be carried out two ways --
``HARMONIC_LOOP`` (one ``hankel_transform`` call per harmonic, Python-level)
or ``STACKED_KERNEL`` (every harmonic's kernel stacked into one array,
applied with a single batched ``matmul``). The batched scenario below (a
batch of samples ``(radial, angular, batch)``, PyPFT's own batching layout) is the
one that actually drives ``DEFAULT_PFT_IMPLEMENTATION``, since that is
exactly the regime a Python-level per-harmonic loop pays repeated call
overhead for and a single batched ``matmul`` does not.

Not part of the package's test suite (outside ``testpaths``); run explicitly
via ``run_pft_benchmarks.py``, which invokes this file directly with
``pytest``.
"""

import importlib
import importlib.util

import numpy as np
import pytest

from pypft.bessel_zero.grid import (
    BesselZeroGrid,
)
from pypft.bessel_zero.transform import (
    Direction,
    PFTImplementation,
    scaled_hankel,
)

#: A grid with enough harmonics to make the Python-level per-harmonic loop's
#: own call overhead visible against a single batched ``matmul``.
_GRID = BesselZeroGrid(n_radial=128, n_angular=31, R=1.0)

BATCH_SIZE = 64


def _random_values(rng: np.random.Generator, batch: int | None) -> np.ndarray:
    shape: tuple[int, ...] = (_GRID.n_radial, _GRID.n_angular)
    if batch is not None:
        shape += (batch,)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


@pytest.mark.parametrize("implementation", list(PFTImplementation))
def test_bench_scaled_hankel_repeated(benchmark, implementation):
    """The plain 2-D case, called repeatedly at a fixed grid size."""
    rng = np.random.default_rng(0)
    values = _random_values(rng, batch=None)
    benchmark(
        scaled_hankel,
        values=values,
        grid=_GRID,
        direction=Direction.FORWARD,
        axis=0,
        angular_axis=1,
        implementation=implementation,
    )


@pytest.mark.parametrize("implementation", list(PFTImplementation))
def test_bench_scaled_hankel_batched(benchmark, implementation):
    """A batch of samples ``(radial, angular, batch)``: what batching targets."""
    rng = np.random.default_rng(1)
    values = _random_values(rng, batch=BATCH_SIZE)
    benchmark(
        scaled_hankel,
        values=values,
        grid=_GRID,
        direction=Direction.FORWARD,
        axis=0,
        angular_axis=1,
        implementation=implementation,
    )


#: The array libraries ``STACKED_KERNEL``'s array-API path is timed on: NumPy (the
#: CPU path, unchanged by the seam), ``array_api_strict`` (the seam's overhead on
#: the CPU), and CuPy/PyTorch when installed.
#: PyTorch precedes CuPy: see ``tests/backends.py``'s ``BACKENDS``.
_LIBRARIES = ("numpy", "array_api_strict", "torch", "cupy")


def _to_library(values: np.ndarray, library: str):
    """Copy ``values`` into ``library``, on its default device."""
    if library == "numpy":
        return values
    module = importlib.import_module(library)
    if library == "torch":
        device = "cuda" if module.cuda.is_available() else "cpu"
        return module.asarray(values, device=device)
    return module.asarray(values)


def _synchronizer(library: str):
    """A function waiting for ``library``'s device to finish its queued work."""
    if library == "torch":
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            return torch.cuda.synchronize
    if library == "cupy":
        return importlib.import_module("cupy").cuda.Device().synchronize
    return lambda: None


@pytest.mark.parametrize(
    "library",
    [
        pytest.param(
            name,
            marks=pytest.mark.skipif(
                name != "numpy" and importlib.util.find_spec(name) is None,
                reason=f"{name} is not installed",
            ),
        )
        for name in _LIBRARIES
    ],
)
def test_bench_stacked_kernel_batched_by_library(benchmark, library):
    """``STACKED_KERNEL`` on a batch, in each array library.

    A GPU call returns before its kernels finish, so each timed call waits for
    the device: otherwise only the launch would be timed.
    """
    rng = np.random.default_rng(2)
    values = _to_library(_random_values(rng, batch=BATCH_SIZE), library=library)
    synchronize = _synchronizer(library)

    def apply():
        scaled_hankel(
            values=values,
            grid=_GRID,
            direction=Direction.FORWARD,
            axis=0,
            angular_axis=1,
            implementation=PFTImplementation.STACKED_KERNEL,
        )
        synchronize()

    benchmark(apply)
