"""Tests for ``NufftPlan``: its two inverses and its density compensation weights.

Neither inverse is exact, so no round trip certifies one; the exact properties are
checked instead (the DC-NUDFT against the matrix formula, the LS-NUDFT recovering
an image whose k-space is in its range), and the accuracy on the analytic Gaussian
against the stored regression fixture.
"""

import importlib.util
import warnings

import numpy as np
import pytest

from pypft.methods import PixelGrid, PolarFourierPlan, PolarPoints, UniformPolarGrid
from pypft.nufft import (
    DensityCompensation,
    NufftConvergenceWarning,
    NufftImplementation,
    NufftInverse,
    NufftPlan,
    PixelNyquistWarning,
    nufft_forward,
)
from pypft.nufft._density import cell_area_weights, voronoi_weights

from ..fixture_store import load_fixture, make_regression_fixtures
from ..oracles.nudft import nudft_matrix
from ..strategies import IMPLEMENTATION_ARGNAME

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

#: Inside the pixels' Nyquist frequency pi / 0.5.
LAYOUT = UniformPolarGrid(n_radial=10, n_angular=16, radius=6.0)
GRID = PixelGrid(height=10, width=10, pixel_size=0.5)
BATCH = 3


def _random(shape: tuple[int, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    return rng.standard_normal(size=shape) + 1j * rng.standard_normal(size=shape)


def _plan(**options) -> NufftPlan:
    return NufftPlan(kspace_layout=LAYOUT, image_grid=GRID, **options)


def _relative(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


# ======================================================================================
# The plan
# ======================================================================================


def test_plan_satisfies_the_protocol_and_hashes_on_its_parameters():
    plan = _plan()
    assert isinstance(plan, PolarFourierPlan)
    assert plan.image_layout is GRID
    assert plan == _plan() and hash(plan) == hash(_plan())
    assert plan != _plan(inverse=NufftInverse.LEAST_SQUARES)


@over_nufft_strategies
def test_kspace_from_image_is_the_operator(implementation):
    image = _random(shape=GRID.shape + (BATCH,), seed=0)
    plan = _plan(implementation=implementation)
    np.testing.assert_allclose(
        plan.kspace_from_image(image),
        nufft_forward(image, grid=GRID, layout=LAYOUT, implementation=implementation),
    )


@over_nufft_strategies
def test_density_compensated_image_is_the_weighted_adjoint_sum(implementation):
    values = _random(shape=LAYOUT.radii.shape, seed=1)
    plan = _plan(implementation=implementation)
    matrix = nudft_matrix(
        height=GRID.height,
        width=GRID.width,
        pixel_size=GRID.pixel_size,
        radii=LAYOUT.radii,
        angles=LAYOUT.angles,
    )
    weights = plan.density_weights.ravel() / (2.0 * np.pi) ** 2
    expected = (matrix.conj().T @ (weights * values.ravel())) / GRID.pixel_size**2
    np.testing.assert_allclose(
        plan.image_from_kspace(values).ravel(), expected, rtol=1e-10
    )


def _covering_plan(**options) -> NufftPlan:
    """A plan whose samples cover the pixels' whole frequency square, past its
    Nyquist frequency along the axes, so that ``A`` has full column rank."""
    with pytest.warns(PixelNyquistWarning):
        return NufftPlan(
            kspace_layout=UniformPolarGrid(n_radial=12, n_angular=24, radius=5.0),
            image_grid=PixelGrid(height=6, width=6, pixel_size=1.0),
            inverse=NufftInverse.LEAST_SQUARES,
            **options,
        )


@over_nufft_strategies
def test_least_squares_recovers_an_image_in_the_operators_range(implementation):
    plan = _covering_plan(implementation=implementation)
    image = _random(shape=plan.image_grid.shape, seed=2)
    recovered = plan.image_from_kspace(plan.kspace_from_image(image))
    assert _relative(recovered, image) < 1e-8


def test_regularization_shrinks_the_least_squares_image():
    values = _random(shape=(12, 24), seed=3)
    plain = _covering_plan()
    damped = _covering_plan(regularization=1.0)
    assert np.linalg.norm(damped.image_from_kspace(values)) < np.linalg.norm(
        plain.image_from_kspace(values)
    )


def test_least_squares_warns_at_its_iteration_cap():
    plan = _plan(inverse=NufftInverse.LEAST_SQUARES, max_iterations=1)
    with pytest.warns(NufftConvergenceWarning, match="after 1 iterations"):
        plan.image_from_kspace(_random(shape=LAYOUT.radii.shape, seed=4))


def test_zero_kspace_gives_a_zero_least_squares_image():
    plan = _plan(inverse=NufftInverse.LEAST_SQUARES)
    image = plan.image_from_kspace(np.zeros(LAYOUT.radii.shape))
    np.testing.assert_array_equal(image, 0.0)


@pytest.mark.parametrize("inverse", list(NufftInverse), ids=lambda m: m.name)
def test_a_batch_is_reconstructed_sample_by_sample(inverse):
    plan = _covering_plan() if inverse is NufftInverse.LEAST_SQUARES else _plan()
    shape = plan.kspace_layout.radii.shape
    batch = _random(shape=shape + (BATCH,), seed=5)
    together = plan.image_from_kspace(batch)
    for index in range(BATCH):
        np.testing.assert_allclose(
            together[..., index],
            plan.image_from_kspace(batch[..., index]),
            rtol=1e-9,
            atol=1e-12 * np.max(np.abs(together)),
        )


def test_single_precision_samples_are_reconstructed_in_double_precision():
    plan = _plan()
    values = _random(shape=LAYOUT.radii.shape, seed=6).astype(np.complex64)
    image = plan.image_from_kspace(values)
    assert image.dtype == np.complex128
    np.testing.assert_allclose(
        image, plan.image_from_kspace(values.astype(np.complex128)), rtol=1e-12
    )


def test_evaluate_image_on_the_pixels_is_the_density_compensated_image():
    plan = _plan()
    values = _random(shape=LAYOUT.radii.shape + (BATCH,), seed=7)
    np.testing.assert_allclose(
        plan.evaluate_image(values, x=GRID.x, y=GRID.y),
        plan.image_from_kspace(values),
        rtol=1e-10,
        atol=1e-12 * np.max(np.abs(values)),
    )


def test_evaluate_image_needs_the_density_compensated_inverse():
    plan = _plan(inverse=NufftInverse.LEAST_SQUARES)
    with pytest.raises(ValueError, match="DENSITY_COMPENSATED"):
        plan.evaluate_image(np.zeros(LAYOUT.radii.shape), x=GRID.x, y=GRID.y)


def test_samples_past_the_pixel_nyquist_frequency_warn():
    with pytest.warns(PixelNyquistWarning, match="Nyquist"):
        NufftPlan(
            kspace_layout=UniformPolarGrid(n_radial=10, n_angular=16, radius=7.0),
            image_grid=GRID,
        )


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"inverse": "LEAST_SQUARES"}, TypeError),
        ({"density": 1}, TypeError),
        ({"regularization": -1.0}, ValueError),
        ({"max_iterations": 0}, ValueError),
        ({"cg_tolerance": 0.0}, ValueError),
        ({"tolerance": -1e-9}, ValueError),
    ],
)
def test_invalid_parameters_raise(options, error):
    with pytest.raises(error):
        _plan(**options)


def test_wrong_shapes_raise():
    plan = _plan()
    with pytest.raises(ValueError, match="sample shape"):
        plan.image_from_kspace(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="sample shape"):
        plan.kspace_from_image(np.zeros((3, 3)))


# ======================================================================================
# Density compensation
# ======================================================================================


def test_cell_areas_tile_the_disk_and_match_the_annular_sectors():
    weights = cell_area_weights(radii=LAYOUT.radii, angles=LAYOUT.angles)
    step = LAYOUT.radius / LAYOUT.n_radial
    outer = LAYOUT.radii[-1, 0] + step / 2.0
    assert np.sum(weights) == pytest.approx(np.pi * outer**2, rel=1e-13)
    np.testing.assert_allclose(
        weights[0], np.pi * (step / 2.0) ** 2 / LAYOUT.n_angular, rtol=1e-13
    )
    ring = 4
    expected = (np.pi / LAYOUT.n_angular) * 2.0 * LAYOUT.radii[ring, 0] * step
    np.testing.assert_allclose(weights[ring], expected, rtol=1e-13)


def test_cell_areas_follow_unequal_spoke_gaps():
    angles = np.array([0.0, 0.5, 2.0, 4.0])
    radii = np.repeat(np.array([[1.0], [2.0]]), repeats=angles.size, axis=1)
    weights = cell_area_weights(radii=radii, angles=angles)
    widths = np.array([0.5 + (2 * np.pi - 4.0), 2.0, 3.5, 2 * np.pi - 2.0]) / 2.0
    np.testing.assert_allclose(weights[0] / weights[0, 0], widths / widths[0])


@pytest.mark.parametrize(
    "radii",
    [np.ones((1, 4)), np.ones((2, 4)), np.array([[-1.0] * 4, [1.0] * 4])],
    ids=["one-sample", "not-increasing", "negative"],
)
def test_cell_areas_reject_spokes_without_cells(radii):
    with pytest.raises(ValueError, match="CELL_AREA"):
        cell_area_weights(radii=radii, angles=np.arange(4.0))


def test_voronoi_cells_of_a_lattice_are_its_squares_and_shared_points_split():
    step = 0.25
    coordinates = (np.arange(9) - 4) * step
    kx, ky = np.meshgrid(coordinates, coordinates)
    weights = voronoi_weights(kx=kx, ky=ky)
    np.testing.assert_allclose(weights[1:-1, 1:-1], step**2, rtol=1e-9)
    doubled = voronoi_weights(
        kx=np.concatenate([kx.ravel(), [0.0]]), ky=np.concatenate([ky.ravel(), [0.0]])
    )
    assert doubled[-1] == pytest.approx(step**2 / 2.0, rel=1e-9)


def test_voronoi_needs_three_points():
    with pytest.raises(ValueError, match="three"):
        voronoi_weights(kx=np.zeros(5), ky=np.zeros(5))


@pytest.mark.parametrize("density", list(DensityCompensation), ids=lambda m: m.name)
def test_every_density_reads_scattered_points(density):
    rng = np.random.default_rng(seed=8)
    layout = PolarPoints(
        radii=rng.uniform(0.0, 6.0, size=(6, 9)).cumsum(axis=0) / 6,
        angles=np.sort(rng.uniform(-np.pi, np.pi, size=9)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter(action="error")
        plan = NufftPlan(kspace_layout=layout, image_grid=GRID, density=density)
    weights = plan.density_weights
    assert weights.shape == layout.radii.shape
    assert np.all(np.isfinite(weights)) and np.all(weights > 0.0)


# ======================================================================================
# Accuracy on the analytic Gaussian and the measured sample (stored fixtures)
# ======================================================================================


def test_gaussian_density_compensated_errors_match_the_stored_fixture():
    stored = load_fixture("nufft_gaussian")["values"]
    computed = make_regression_fixtures.nufft_gaussian_errors(
        inverse=NufftInverse.DENSITY_COMPENSATED
    )
    for density, error in computed.items():
        assert error == pytest.approx(stored["density_compensated"][density], rel=1e-6)


def test_gaussian_fixture_is_the_white_papers_where_the_methods_agree():
    stored = load_fixture("nufft_gaussian")["values"]
    assert stored["density_compensated"]["CELL_AREA"] == pytest.approx(1.1e-2, rel=0.05)
    assert stored["least_squares"]["CELL_AREA"] < 1e-5


def test_md_cnn_round_trip_fixture_is_the_white_papers():
    stored = load_fixture("nufft_md_cnn_round_trip")["values"]
    assert stored["round_trip"]["CELL_AREA"] == pytest.approx(0.102, abs=1e-3)
