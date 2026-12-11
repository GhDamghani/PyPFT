"""``CUFINUFFT`` on CuPy and PyTorch arrays: their own library, their own device.

Each array library's result is compared against ``FINUFFT`` on the same NumPy data.
Without ``cufinufft``, CuPy or a CUDA device every GPU test skips; the NumPy-only
strategies' refusal of other libraries runs everywhere on ``array_api_strict``.
"""

import sys

import numpy as np
import pytest

from pypft.methods import PixelGrid, UniformPolarGrid
from pypft.nufft import (
    NufftImplementation,
    NufftInverse,
    NufftPlan,
    NufftUnavailableError,
    PixelNyquistWarning,
    nufft_adjoint,
    nufft_exponential_sum,
    nufft_forward,
)

from ..backends import (
    ARRAY_API_STRICT,
    CUPY,
    TORCH,
    over_backends,
    to_library,
    to_numpy,
)
from .strategies import cufinufft_usable

needs_gpu = pytest.mark.skipif(
    condition=not cufinufft_usable(),
    reason="cufinufft, CuPy or a CUDA device is missing",
)

#: The GPU libraries ``CUFINUFFT`` takes.
GPU_LIBRARIES = (TORCH, CUPY)

GRID = PixelGrid(height=15, width=16, pixel_size=0.5)
LAYOUT = UniformPolarGrid(n_radial=10, n_angular=16, radius=6.0)
BATCH = 3
RTOL = 1e-10
GPU = NufftImplementation.CUFINUFFT
CPU = NufftImplementation.FINUFFT


def _random(shape: tuple[int, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    return rng.standard_normal(size=shape) + 1j * rng.standard_normal(size=shape)


def _on_gpu(values: np.ndarray, library: str):
    """Copy ``values`` into ``library``, skipping when it has no CUDA device."""
    moved = to_library(values=values, library=library)
    if library == TORCH and moved.device.type != "cuda":
        pytest.skip("PyTorch has no CUDA device")
    return moved


def _assert_same_library(result, values) -> None:
    assert type(result) is type(values)
    assert result.device == values.device


def _relative(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


# ======================================================================================
# The operator
# ======================================================================================


@needs_gpu
@over_backends(names=GPU_LIBRARIES)
def test_forward_on_the_gpu_matches_finufft(library):
    """``A f`` of a batch stays on the device and agrees with the CPU strategy."""
    image = _random(shape=GRID.shape + (BATCH,), seed=0)
    values = _on_gpu(values=image, library=library)
    result = nufft_forward(values, grid=GRID, layout=LAYOUT, implementation=GPU)
    _assert_same_library(result=result, values=values)
    expected = nufft_forward(image, grid=GRID, layout=LAYOUT, implementation=CPU)
    assert _relative(actual=to_numpy(values=result), expected=expected) < RTOL


@needs_gpu
@over_backends(names=GPU_LIBRARIES)
def test_adjoint_on_the_gpu_matches_finufft(library):
    """``A^H c`` of a single sample stays on the device and agrees with the CPU."""
    samples = _random(shape=LAYOUT.radii.shape, seed=1)
    values = _on_gpu(values=samples, library=library)
    result = nufft_adjoint(values, layout=LAYOUT, grid=GRID, implementation=GPU)
    _assert_same_library(result=result, values=values)
    expected = nufft_adjoint(samples, layout=LAYOUT, grid=GRID, implementation=CPU)
    assert _relative(actual=to_numpy(values=result), expected=expected) < RTOL


@needs_gpu
@over_backends(names=GPU_LIBRARIES)
def test_exponential_sum_on_the_gpu_matches_finufft(library):
    """The type-3 sum at scattered points agrees with the CPU strategy."""
    samples = _random(shape=LAYOUT.radii.shape + (BATCH,), seed=2)
    rng = np.random.default_rng(seed=3)
    x, y = rng.uniform(low=-4.0, high=4.0, size=(2, 7, 5))
    values = _on_gpu(values=samples, library=library)
    result = nufft_exponential_sum(values, layout=LAYOUT, x=x, y=y, implementation=GPU)
    _assert_same_library(result=result, values=values)
    assert result.shape == (7, 5, BATCH)
    expected = nufft_exponential_sum(
        samples, layout=LAYOUT, x=x, y=y, implementation=CPU
    )
    assert _relative(actual=to_numpy(values=result), expected=expected) < RTOL


@needs_gpu
def test_a_numpy_array_goes_through_the_gpu_and_comes_back():
    """``CUFINUFFT`` on NumPy input returns NumPy, equal to the CPU strategy."""
    image = _random(shape=GRID.shape, seed=4)
    result = nufft_forward(image, grid=GRID, layout=LAYOUT, implementation=GPU)
    assert isinstance(result, np.ndarray)
    expected = nufft_forward(image, grid=GRID, layout=LAYOUT, implementation=CPU)
    assert _relative(actual=result, expected=expected) < RTOL


@needs_gpu
def test_a_cpu_tensor_is_refused():
    """A PyTorch tensor on the CPU is not a GPU array."""
    torch = pytest.importorskip(modname="torch")
    image = torch.zeros(GRID.shape, dtype=torch.complex128)
    with pytest.raises(TypeError, match="CUDA"):
        nufft_forward(image, grid=GRID, layout=LAYOUT, implementation=GPU)


# ======================================================================================
# The plan
# ======================================================================================


@needs_gpu
@over_backends(names=GPU_LIBRARIES)
@pytest.mark.parametrize("inverse", list(NufftInverse), ids=lambda m: m.name)
def test_plan_on_the_gpu_matches_finufft(library, inverse):
    """Both maps, the conjugate gradients included, run on the device.

    The samples cover the pixels' whole frequency square, so the least-squares
    inverse converges.
    """
    grid = PixelGrid(height=6, width=6, pixel_size=1.0)
    with pytest.warns(PixelNyquistWarning):
        gpu_plan, cpu_plan = (
            NufftPlan(
                kspace_layout=UniformPolarGrid(n_radial=12, n_angular=24, radius=5.0),
                image_grid=grid,
                inverse=inverse,
                implementation=implementation,
            )
            for implementation in (GPU, CPU)
        )
    image = _random(shape=grid.shape + (BATCH,), seed=5)
    values = _on_gpu(values=image, library=library)
    kspace = gpu_plan.kspace_from_image(values)
    _assert_same_library(result=kspace, values=values)
    reconstruction = gpu_plan.image_from_kspace(kspace)
    _assert_same_library(result=reconstruction, values=values)
    expected = cpu_plan.image_from_kspace(cpu_plan.kspace_from_image(image))
    assert _relative(actual=to_numpy(values=reconstruction), expected=expected) < 1e-8


# ======================================================================================
# Libraries and strategies that do not mix
# ======================================================================================


@over_backends(names=(ARRAY_API_STRICT,))
@pytest.mark.parametrize(
    "implementation", [NufftImplementation.NAIVE, CPU], ids=lambda m: m.name
)
def test_numpy_only_strategies_refuse_other_libraries(library, implementation):
    """``NAIVE`` and ``FINUFFT`` take NumPy arrays only."""
    values = to_library(values=np.zeros(GRID.shape), library=library)
    with pytest.raises(TypeError, match="NumPy array"):
        nufft_forward(values, grid=GRID, layout=LAYOUT, implementation=implementation)


def test_cufinufft_missing_names_the_extra(monkeypatch):
    """Without ``cufinufft``, its strategy says how to install it."""
    monkeypatch.setitem(sys.modules, "cufinufft", None)
    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(NufftUnavailableError, match=r"pypft\[cuda12\]"):
        nufft_forward(
            np.zeros(GRID.shape), grid=GRID, layout=LAYOUT, implementation=GPU
        )
