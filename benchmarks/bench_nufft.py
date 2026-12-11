"""pytest-benchmark suite comparing the NUFFT operator's strategies.

Three groups, one per operation: the forward operator (type 2) and its adjoint
(type 1) on a 128 x 128 image and a 128-ring x 128-spoke uniform polar trajectory,
single sample and a batch of 8, and the exponential sum (type 3) at the same
number of scattered points. Every strategy runs at ``DEFAULT_TOLERANCE``.

Not part of the package's test suite (outside ``testpaths``); run explicitly via
``run_nufft_benchmarks.py``.
"""

import numpy as np
import pytest

from pypft.methods import PixelGrid, UniformPolarGrid
from pypft.nufft import (
    NufftImplementation,
    nufft_adjoint,
    nufft_exponential_sum,
    nufft_forward,
)

GRID = PixelGrid(height=128, width=128, pixel_size=1.0)
LAYOUT = UniformPolarGrid(n_radial=128, n_angular=128, radius=np.pi)
BATCHES = (1, 8)


def _random(shape: tuple[int, ...]) -> np.ndarray:
    rng = np.random.default_rng(seed=0)
    return rng.standard_normal(size=shape) + 1j * rng.standard_normal(size=shape)


def _with_batch(shape: tuple[int, ...], batch: int) -> tuple[int, ...]:
    return shape if batch == 1 else shape + (batch,)


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("implementation", list(NufftImplementation))
def test_bench_forward(benchmark, implementation, batch):
    """``A f``: pixels to the trajectory."""
    image = _random(shape=_with_batch(shape=GRID.shape, batch=batch))
    benchmark(
        nufft_forward, image, grid=GRID, layout=LAYOUT, implementation=implementation
    )


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("implementation", list(NufftImplementation))
def test_bench_adjoint(benchmark, implementation, batch):
    """``A^H c``: the trajectory back onto the pixels."""
    values = _random(shape=_with_batch(shape=LAYOUT.radii.shape, batch=batch))
    benchmark(
        nufft_adjoint, values, layout=LAYOUT, grid=GRID, implementation=implementation
    )


@pytest.mark.parametrize("implementation", list(NufftImplementation))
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
