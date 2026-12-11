"""Tests for the NUFFT operator: every strategy against the NUDFT matrix and the math."""

import importlib.util
import sys

import numpy as np
import pytest

from pypft.methods import PixelGrid, PolarPoints, UniformPolarGrid
from pypft.nufft import (
    DEFAULT_NUFFT_IMPLEMENTATION,
    NufftImplementation,
    NufftUnavailableError,
    kspace_points,
    nufft_adjoint,
    nufft_exponential_sum,
    nufft_forward,
)

from ..oracles.nudft import nudft_matrix
from ..strategies import IMPLEMENTATION_ARGNAME

#: Every strategy, ``FINUFFT`` skipped where ``finufft`` is not installed.
STRATEGIES = [
    pytest.param(
        member,
        id=member.name,
        marks=pytest.mark.skipif(
            member is NufftImplementation.FINUFFT
            and importlib.util.find_spec("finufft") is None,
            reason="finufft is not installed",
        ),
    )
    for member in NufftImplementation
]
over_nufft_strategies = pytest.mark.parametrize(
    argnames=IMPLEMENTATION_ARGNAME, argvalues=STRATEGIES
)

#: An even and an odd grid: the odd one's pixels sit half a pixel off the modes.
GRIDS = [
    pytest.param(PixelGrid(height=16, width=16, pixel_size=0.3), id="even"),
    pytest.param(PixelGrid(height=15, width=17, pixel_size=0.3), id="odd"),
]
#: Out to 14 rad/unit, past the pixels' Nyquist frequency pi / 0.3.
LAYOUT = UniformPolarGrid(n_radial=9, n_angular=12, radius=14.0)
BATCH = 3
RTOL = 1e-10


def _random(shape: tuple[int, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    return rng.standard_normal(size=shape) + 1j * rng.standard_normal(size=shape)


def _matrix(grid: PixelGrid) -> np.ndarray:
    return nudft_matrix(
        height=grid.height,
        width=grid.width,
        pixel_size=grid.pixel_size,
        radii=LAYOUT.radii,
        angles=LAYOUT.angles,
    )


def _relative(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


# ======================================================================================
# Against the NUDFT matrix
# ======================================================================================


@over_nufft_strategies
@pytest.mark.parametrize("grid", GRIDS)
def test_forward_matches_the_nudft_matrix(implementation, grid):
    """``A f`` equals the dense matrix applied to the raveled image, per sample."""
    image = _random(shape=grid.shape + (BATCH,), seed=0)
    samples = nufft_forward(
        image, grid=grid, layout=LAYOUT, implementation=implementation
    )
    expected = _matrix(grid=grid) @ image.reshape(-1, BATCH)
    assert samples.shape == LAYOUT.radii.shape + (BATCH,)
    assert _relative(samples.reshape(-1, BATCH), expected) < RTOL


@over_nufft_strategies
@pytest.mark.parametrize("grid", GRIDS)
def test_adjoint_matches_the_conjugate_transpose(implementation, grid):
    """``A^H c`` equals the dense matrix's conjugate transpose applied to ``c``."""
    values = _random(shape=LAYOUT.radii.shape + (BATCH,), seed=1)
    image = nufft_adjoint(
        values, layout=LAYOUT, grid=grid, implementation=implementation
    )
    expected = _matrix(grid=grid).conj().T @ values.reshape(-1, BATCH)
    assert image.shape == grid.shape + (BATCH,)
    assert _relative(image.reshape(-1, BATCH), expected) < RTOL


@over_nufft_strategies
@pytest.mark.parametrize("grid", GRIDS)
def test_exponential_sum_on_the_pixels_is_the_adjoint_over_the_pixel_area(
    implementation, grid
):
    """At a grid's own pixels, ``h^2`` times the exponential sum is ``A^H``."""
    values = _random(shape=LAYOUT.radii.shape, seed=2)
    sums = nufft_exponential_sum(
        values, layout=LAYOUT, x=grid.x, y=grid.y, implementation=implementation
    )
    adjoint = nufft_adjoint(
        values, layout=LAYOUT, grid=grid, implementation=NufftImplementation.NAIVE
    )
    assert _relative(grid.pixel_size**2 * sums, adjoint) < RTOL


# ======================================================================================
# Properties
# ======================================================================================


@over_nufft_strategies
def test_adjointness(implementation):
    """``<A f, c> = <f, A^H c>``."""
    grid = PixelGrid(height=12, width=10, pixel_size=0.5)
    image = _random(shape=grid.shape, seed=3)
    values = _random(shape=LAYOUT.radii.shape, seed=4)
    forward = nufft_forward(
        image, grid=grid, layout=LAYOUT, implementation=implementation
    )
    adjoint = nufft_adjoint(
        values, layout=LAYOUT, grid=grid, implementation=implementation
    )
    left = complex(np.vdot(values, forward))
    right = complex(np.vdot(adjoint, image))
    assert abs(left - right) < RTOL * abs(left)


@over_nufft_strategies
def test_linearity(implementation):
    """``A (a f + b g) = a A f + b A g``."""
    grid = PixelGrid(height=8, width=8, pixel_size=0.5)
    f = _random(shape=grid.shape, seed=5)
    g = _random(shape=grid.shape, seed=6)
    a, b = 2.0 - 1.0j, -0.5 + 3.0j

    def forward(image):
        return nufft_forward(
            image, grid=grid, layout=LAYOUT, implementation=implementation
        )

    assert _relative(forward(a * f + b * g), a * forward(f) + b * forward(g)) < RTOL


@over_nufft_strategies
def test_a_batch_is_its_samples_one_by_one(implementation):
    """Transforming a batch equals transforming each sample alone."""
    grid = PixelGrid(height=8, width=9, pixel_size=0.5)
    images = _random(shape=grid.shape + (BATCH,), seed=7)
    batch = nufft_forward(
        images, grid=grid, layout=LAYOUT, implementation=implementation
    )
    for index in range(BATCH):
        single = nufft_forward(
            images[..., index], grid=grid, layout=LAYOUT, implementation=implementation
        )
        assert _relative(batch[..., index], single) < RTOL


@over_nufft_strategies
def test_forward_of_an_off_center_gaussian(implementation):
    """Pixels of a narrow Gaussian transform to its analytic Fourier transform.

    ``f = exp(-|x - x0|^2 / (2 s^2))`` has ``F(k) = 2 pi s^2 exp(-s^2 |k|^2 / 2)
    exp(-i k . x0)``; ``x0`` has distinct, nonzero coordinates, so swapped axes or
    a flipped angle would show.
    """
    grid = PixelGrid(height=96, width=96, pixel_size=0.25)
    sigma, x0, y0 = 1.0, 1.5, -2.5
    image = np.exp(-((grid.x - x0) ** 2 + (grid.y - y0) ** 2) / (2.0 * sigma**2))
    layout = UniformPolarGrid(n_radial=16, n_angular=24, radius=6.0)
    kx, ky = kspace_points(layout=layout)
    expected = (
        2.0
        * np.pi
        * sigma**2
        * np.exp(-(sigma**2) * (kx**2 + ky**2) / 2.0)
        * np.exp(-1j * (kx * x0 + ky * y0))
    )
    samples = nufft_forward(
        image, grid=grid, layout=layout, implementation=implementation
    )
    assert _relative(samples, expected) < 1e-9


def test_finufft_meets_a_looser_tolerance():
    """At ``tolerance = 1e-6`` the approximation stays within it of the exact sum."""
    pytest.importorskip("finufft")
    grid = PixelGrid(height=32, width=32, pixel_size=0.2)
    image = _random(shape=grid.shape, seed=8)
    exact = nufft_forward(
        image, grid=grid, layout=LAYOUT, implementation=NufftImplementation.NAIVE
    )
    approximate = nufft_forward(
        image,
        grid=grid,
        layout=LAYOUT,
        tolerance=1e-6,
        implementation=NufftImplementation.FINUFFT,
    )
    assert 1e-12 < _relative(approximate, exact) < 1e-5


@over_nufft_strategies
def test_real_and_single_precision_images_are_accepted(implementation):
    """A real ``float32`` image transforms as its ``complex128`` copy."""
    grid = PixelGrid(height=8, width=8, pixel_size=0.5)
    image = np.random.default_rng(seed=9).standard_normal(size=grid.shape)
    single = nufft_forward(
        image.astype(np.float32),
        grid=grid,
        layout=LAYOUT,
        implementation=implementation,
    )
    double = nufft_forward(
        image.astype(np.float32).astype(complex),
        grid=grid,
        layout=LAYOUT,
        implementation=implementation,
    )
    assert single.dtype == np.complex128
    np.testing.assert_array_equal(single, double)


def test_any_polar_layout_is_a_trajectory():
    """``PolarPoints`` with per-spoke radii and arbitrary angles transform too."""
    grid = PixelGrid(height=8, width=8, pixel_size=0.5)
    rng = np.random.default_rng(seed=10)
    layout = PolarPoints(
        radii=rng.uniform(low=0.0, high=5.0, size=(5, 7)),
        angles=rng.uniform(low=-np.pi, high=np.pi, size=7),
    )
    image = _random(shape=grid.shape, seed=11)
    samples = nufft_forward(
        image, grid=grid, layout=layout, implementation=NufftImplementation.NAIVE
    )
    expected = (
        nudft_matrix(
            height=8, width=8, pixel_size=0.5, radii=layout.radii, angles=layout.angles
        )
        @ image.ravel()
    )
    assert _relative(samples.ravel(), expected) < RTOL


def test_kspace_points_measure_angles_on_image_coordinates():
    """A spoke at ``+pi/2`` points along ``+y``, down the image rows."""
    layout = PolarPoints(
        radii=np.array([[2.0, 2.0]]), angles=np.array([0.0, np.pi / 2])
    )
    kx, ky = kspace_points(layout=layout)
    np.testing.assert_allclose(kx, [[2.0, 0.0]], atol=1e-15)
    np.testing.assert_allclose(ky, [[0.0, 2.0]], atol=1e-15)


# ======================================================================================
# Validation and the optional dependency
# ======================================================================================

GRID = PixelGrid(height=4, width=4, pixel_size=1.0)
IMAGE = np.zeros(shape=GRID.shape)


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        pytest.param({"grid": "grid"}, TypeError, id="grid-type"),
        pytest.param({"layout": "layout"}, TypeError, id="layout-type"),
        pytest.param({"image": [[0.0]]}, TypeError, id="image-type"),
        pytest.param({"image": np.zeros((4, 5))}, ValueError, id="image-shape"),
        pytest.param({"image": np.zeros(4)}, ValueError, id="image-rank"),
        pytest.param({"image": np.full((4, 4), np.nan)}, ValueError, id="nan"),
        pytest.param({"batch_axis": 0}, ValueError, id="batch-on-a-sample"),
        pytest.param({"tolerance": 1}, TypeError, id="tolerance-type"),
        pytest.param({"tolerance": 0.0}, ValueError, id="tolerance-value"),
        pytest.param({"implementation": "NAIVE"}, TypeError, id="implementation"),
    ],
)
def test_forward_rejects_invalid_arguments(arguments, error):
    """Every argument is validated before any sum is computed."""
    call = {"image": IMAGE, "grid": GRID, "layout": LAYOUT} | arguments
    image = call.pop("image")
    with pytest.raises(error):
        nufft_forward(image, **call)


def test_a_batch_axis_must_follow_the_sample_axes():
    """A batch whose batch axis is not the third axis is rejected."""
    with pytest.raises(ValueError, match="batch_axis"):
        nufft_forward(np.zeros((4, 4, 2)), grid=GRID, layout=LAYOUT, batch_axis=0)


def test_adjoint_rejects_samples_off_the_layout():
    """The samples must have the layout's ``(n_radial, n_angular)`` shape."""
    with pytest.raises(ValueError, match="sample shape"):
        nufft_adjoint(np.zeros((3, 3)), layout=LAYOUT, grid=GRID)


def test_exponential_sum_needs_matching_coordinates():
    """``x`` and ``y`` must have one shape."""
    with pytest.raises(ValueError):
        nufft_exponential_sum(
            np.zeros(LAYOUT.radii.shape), layout=LAYOUT, x=np.zeros(3), y=np.zeros(4)
        )


def test_finufft_missing_names_the_extra(monkeypatch):
    """Without ``finufft``, its strategy says how to install it."""
    monkeypatch.setitem(sys.modules, "finufft", None)
    with pytest.raises(NufftUnavailableError, match=r"pypft\[nufft\]"):
        nufft_forward(
            IMAGE,
            grid=GRID,
            layout=LAYOUT,
            implementation=NufftImplementation.FINUFFT,
        )


def test_the_default_is_a_member():
    """The default strategy is one of the enum's members."""
    assert DEFAULT_NUFFT_IMPLEMENTATION in NufftImplementation
