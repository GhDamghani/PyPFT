"""Tests for the prolate plan: its maps, their exact properties, every strategy."""

import os
import warnings
from functools import lru_cache

import numpy as np
import pytest
from scipy.special import roots_legendre

from pypft.acquisition import RadialKSpace
from pypft.dft import angular_dft
from pypft.methods import PolarFourierPlan, UniformPolarGrid
from pypft.prolate import (
    CONDITION_LIMIT,
    AngularTruncationWarning,
    ApplyImplementation,
    ImageImplementation,
    ProlateAdequacyWarning,
    ProlatePlan,
    ProlateSpectrum,
    image_radius_factor,
    maximum_space_bandwidth,
    minimum_rings,
    minimum_spokes,
    prolates,
)

from ..fixture_store import decode_complex, load_fixture
from ..strategies import over_strategies

#: The small plan every property runs on: ``c = k_max R = 16``.
K_MAX = 8.0
OBJECT_RADIUS = 2.0
RINGS = 22
SPOKES = 63
EPSILON = 1e-6
BATCH = 3
#: The white paper's off-center Gaussian: 40 rings x 128 spokes of uniform k-space
#: out to data radius 8, ``R = 9``, ``epsilon = 1e-6`` (``c = 70.2``).
GAUSSIAN_CENTER = (1.5, -0.7)
GAUSSIAN_RADIUS = 8.0
GAUSSIAN_RINGS = 40
GAUSSIAN_SPOKES = 128
GAUSSIAN_OBJECT_RADIUS = 9.0
QUADRATURE_NODES = 120
QUADRATURE_ANGLES = 128


def _layout(rings: int = RINGS, spokes: int = SPOKES) -> UniformPolarGrid:
    """The uniform k-space grid whose last ring sits at ``K_MAX``."""
    return UniformPolarGrid(
        n_radial=rings, n_angular=spokes, radius=K_MAX * rings / (rings - 1)
    )


@lru_cache(maxsize=None)
def _plan(
    implementation: ApplyImplementation = ApplyImplementation.NAIVE,
) -> ProlatePlan:
    return ProlatePlan(
        kspace_layout=_layout(),
        object_radius=OBJECT_RADIUS,
        epsilon=EPSILON,
        implementation=implementation,
    )


def _spectrum(plan: ProlatePlan, *, seed: int = 0, batch: int | None = None):
    rng = np.random.default_rng(seed)
    shape = (plan.dimension,) if batch is None else (plan.dimension, batch)
    return ProlateSpectrum.from_flat(
        plan=plan, values=rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    )


def _random_samples(layout: UniformPolarGrid, *, seed: int = 1, batch=None):
    rng = np.random.default_rng(seed)
    shape = (layout.n_radial, layout.n_angular) + (() if batch is None else (batch,))
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _angles(layout: UniformPolarGrid) -> np.ndarray:
    return np.broadcast_to(layout.angles, layout.radii.shape).copy()


def _relative(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _gaussian_image(radii: np.ndarray, angles: np.ndarray) -> np.ndarray:
    x = radii * np.cos(angles) - GAUSSIAN_CENTER[0]
    y = radii * np.sin(angles) - GAUSSIAN_CENTER[1]
    return np.exp(-(x**2 + y**2) / 2.0)


def _gaussian_kspace(radii: np.ndarray, angles: np.ndarray) -> np.ndarray:
    kx, ky = radii * np.cos(angles), radii * np.sin(angles)
    return (
        2.0
        * np.pi
        * np.exp(-(kx**2 + ky**2) / 2.0)
        * np.exp(-1j * (kx * GAUSSIAN_CENTER[0] + ky * GAUSSIAN_CENTER[1]))
    )


@lru_cache(maxsize=None)
def _gaussian_plan() -> ProlatePlan:
    layout = UniformPolarGrid(
        n_radial=GAUSSIAN_RINGS, n_angular=GAUSSIAN_SPOKES, radius=GAUSSIAN_RADIUS
    )
    with warnings.catch_warnings():
        # 40 rings are fewer than the sampling law asks for at c = 70.2; the fit
        # is still accurate on this smooth object.
        warnings.simplefilter(action="ignore", category=ProlateAdequacyWarning)
        return ProlatePlan(
            kspace_layout=layout,
            object_radius=GAUSSIAN_OBJECT_RADIUS,
            epsilon=EPSILON,
            n_max=(GAUSSIAN_SPOKES - 1) // 2,
        )


# ======================================================================================
# Construction
# ======================================================================================


def test_plan_derives_the_model_disk_from_the_last_ring():
    plan = _plan()
    assert plan.k_max == pytest.approx(K_MAX)
    assert plan.space_bandwidth == pytest.approx(K_MAX * OBJECT_RADIUS)
    np.testing.assert_array_equal(plan.harmonics, np.arange(-plan.n_c, plan.n_c + 1))
    np.testing.assert_array_equal(plan.sizes, plan.sizes[::-1])
    assert plan.dimension == int(np.sum(plan.sizes))
    assert (
        plan.prolates_of(-3).size
        == prolates(3, plan.space_bandwidth, epsilon=EPSILON).size
    )


def test_plan_is_hashable_on_its_parameters():
    def build():
        return ProlatePlan(
            kspace_layout=_layout(), object_radius=OBJECT_RADIUS, epsilon=EPSILON
        )

    assert build() == build() and hash(build()) == hash(build())
    assert build() != _plan()  # another implementation


def test_plan_satisfies_the_method_protocol():
    assert isinstance(_plan(), PolarFourierPlan)


def test_default_image_grid_follows_the_object_radius_and_harmonics():
    plan = _plan()
    layout = plan.image_layout
    image_radius = image_radius_factor(epsilon=EPSILON) * OBJECT_RADIUS
    assert layout.n_angular == 2 * plan.n_c + 1
    assert layout.radii[-1, 0] == pytest.approx(image_radius)
    assert layout.n_radial >= np.ceil(K_MAX * image_radius / np.pi)
    assert np.max(plan.image_condition_numbers) <= CONDITION_LIMIT


def test_white_paper_gaussian_has_the_white_papers_image_grid():
    """47 rings x 127 spokes out to 2 R would do; the margin adds one ring."""
    layout = _gaussian_plan().image_layout
    assert (layout.n_radial, layout.n_angular) == (48, 127)


@pytest.mark.parametrize(
    ("epsilon", "factor"),
    [(1e-2, 1.5), (1e-3, 1.5), (1e-6, 2.0), (1e-9, 3.0), (1e-12, 4.0)],
)
def test_image_radius_factor(epsilon, factor):
    assert image_radius_factor(epsilon=epsilon) == pytest.approx(factor)


@pytest.mark.parametrize(
    ("space_bandwidth", "epsilon", "measured"),
    [
        (64.0, 1e-3, 33),
        (64.0, 1e-6, 56),
        (64.0, 1e-12, 106),
        (128.0, 1e-6, 107),
        (512.0, 1e-3, 244),
        (512.0, 1e-12, 779),
    ],
)
def test_minimum_rings_reproduces_the_measured_counts(
    space_bandwidth, epsilon, measured
):
    """The sampling law's line, fitted for ``c >= 64``, within two rings."""
    assert (
        abs(minimum_rings(space_bandwidth=space_bandwidth, epsilon=epsilon) - measured)
        <= 2
    )


def test_sampling_law_rings_are_well_conditioned():
    space_bandwidth = 64.0
    rings = minimum_rings(space_bandwidth=space_bandwidth, epsilon=EPSILON)
    plan = ProlatePlan(
        kspace_layout=UniformPolarGrid(
            n_radial=rings,
            n_angular=3,
            radius=(space_bandwidth / 4.0) * rings / (rings - 1),
        ),
        object_radius=4.0,
        epsilon=EPSILON,
        n_max=1,
    )
    assert np.max(plan.condition_numbers) <= CONDITION_LIMIT


def test_from_kspace_uses_the_samples_grid():
    values = _random_samples(layout=_layout(), batch=2)
    kspace = RadialKSpace(values=values, radius=_layout().radius)
    plan = ProlatePlan.from_kspace(kspace, object_radius=OBJECT_RADIUS, epsilon=EPSILON)
    assert plan.kspace_layout == _layout()
    assert plan.dimension == _plan().dimension


# ======================================================================================
# Validation and warnings
# ======================================================================================


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kspace_layout": (22, 63)},
        {"object_radius": 2},
        {"epsilon": 1},
        {"n_max": 2.0},
        {"image_grid": (10, 31)},
        {"implementation": "STACKED"},
        {"build": "THREADED"},
        {"cache": 1},
    ],
)
def test_plan_rejects_wrong_types(kwargs):
    arguments = {
        "kspace_layout": _layout(),
        "object_radius": OBJECT_RADIUS,
        "epsilon": EPSILON,
    } | kwargs
    with pytest.raises(TypeError):
        ProlatePlan(**arguments)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"object_radius": -1.0},
        {"epsilon": 0.0},
        {"n_max": -1},
        {"kspace_layout": UniformPolarGrid(n_radial=1, n_angular=63, radius=8.0)},
        # A plan whose every prolate falls below epsilon (|c mu| < 1 always).
        {"epsilon": 2.0},
        # Order 0 has more prolates than rings.
        {"kspace_layout": _layout(rings=6)},
        # The image grid cannot carry the harmonics.
        {"image_grid": UniformPolarGrid(n_radial=30, n_angular=11, radius=4.0)},
    ],
)
def test_plan_rejects_invalid_values(kwargs):
    arguments = {
        "kspace_layout": _layout(),
        "object_radius": OBJECT_RADIUS,
        "epsilon": EPSILON,
    } | kwargs
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=UserWarning)
        with pytest.raises(ValueError):
            ProlatePlan(**arguments)


def test_few_spokes_warn_angular_truncation_at_the_callers_line():
    with pytest.warns(AngularTruncationWarning, match="spokes resolve") as record:
        ProlatePlan(
            kspace_layout=_layout(spokes=21),
            object_radius=OBJECT_RADIUS,
            epsilon=EPSILON,
        )
    assert os.path.normcase(record[0].filename) == os.path.normcase(__file__)


def test_n_max_below_the_spokes_limit_cuts_harmonics_silently():
    plan = ProlatePlan(
        kspace_layout=_layout(spokes=21),
        object_radius=OBJECT_RADIUS,
        epsilon=EPSILON,
        n_max=10,
    )
    assert plan.n_c == 10


@pytest.mark.parametrize("epsilon", [1e-3, 1e-6, 1e-12])
@pytest.mark.parametrize("space_bandwidth", [16.0, 64.0, 512.0])
def test_maximum_space_bandwidth_inverts_the_sampling_law(space_bandwidth, epsilon):
    rings = minimum_rings(space_bandwidth=space_bandwidth, epsilon=epsilon)
    largest = maximum_space_bandwidth(n_radial=rings, epsilon=epsilon)
    assert minimum_rings(space_bandwidth=largest, epsilon=epsilon) == rings


def test_maximum_space_bandwidth_rejects_rings_supporting_no_object():
    with pytest.raises(ValueError, match="n_radial must exceed"):
        maximum_space_bandwidth(n_radial=3, epsilon=1e-3)


@pytest.mark.parametrize("epsilon", [1e-3, 1e-6])
@pytest.mark.parametrize("space_bandwidth", [4.0, 16.0, 40.0])
def test_minimum_spokes_resolve_the_last_order_with_a_prolate(space_bandwidth, epsilon):
    n_top = (minimum_spokes(space_bandwidth=space_bandwidth, epsilon=epsilon) - 1) // 2
    assert prolates(n_top, space_bandwidth, epsilon=epsilon).size > 0
    assert prolates(n_top + 1, space_bandwidth, epsilon=epsilon).size == 0


def test_minimum_spokes_cut_no_harmonic():
    spokes = minimum_spokes(space_bandwidth=K_MAX * OBJECT_RADIUS, epsilon=EPSILON)
    with warnings.catch_warnings():
        warnings.simplefilter(action="error", category=AngularTruncationWarning)
        plan = ProlatePlan(
            kspace_layout=_layout(spokes=spokes),
            object_radius=OBJECT_RADIUS,
            epsilon=EPSILON,
        )
    assert 2 * plan.n_c + 1 == spokes
    with pytest.warns(AngularTruncationWarning):
        ProlatePlan(
            kspace_layout=_layout(spokes=spokes - 2),
            object_radius=OBJECT_RADIUS,
            epsilon=EPSILON,
        )


def test_minimum_spokes_reject_a_space_bandwidth_without_prolates():
    with pytest.raises(ValueError, match="no prolate reaches"):
        minimum_spokes(space_bandwidth=1e-3, epsilon=0.5)


def test_too_few_rings_warn_inadequacy_at_the_callers_line():
    rings = prolates(0, K_MAX * OBJECT_RADIUS, epsilon=EPSILON).size + 1
    with pytest.warns(ProlateAdequacyWarning, match="ring fit") as record:
        ProlatePlan(
            kspace_layout=_layout(rings=rings),
            object_radius=OBJECT_RADIUS,
            epsilon=EPSILON,
        )
    assert os.path.normcase(record[0].filename) == os.path.normcase(__file__)
    largest = maximum_space_bandwidth(n_radial=rings, epsilon=EPSILON) / K_MAX
    assert f"object radius of at most {largest:.4g}" in str(record[0].message)


def test_an_image_grid_inside_the_object_warns_inadequacy():
    rings = 40
    with pytest.warns(ProlateAdequacyWarning, match="image fit"):
        ProlatePlan(
            kspace_layout=_layout(),
            object_radius=OBJECT_RADIUS,
            epsilon=EPSILON,
            image_grid=UniformPolarGrid(
                n_radial=rings,
                n_angular=SPOKES,
                radius=OBJECT_RADIUS * rings / (rings - 1),
            ),
        )


def test_maps_reject_samples_on_another_grid():
    plan = _plan()
    with pytest.raises(ValueError, match="sample shape"):
        plan.analyze(np.zeros((RINGS, SPOKES - 1)))
    with pytest.raises(ValueError, match="sample shape"):
        plan.analyze_image(np.zeros((RINGS, SPOKES)))
    with pytest.raises(ValueError):
        plan.analyze(np.full((RINGS, SPOKES), np.nan))
    with pytest.raises(ValueError):
        plan.analyze(np.zeros((RINGS, SPOKES, 2)), batch_axis=0)
    with pytest.raises(ValueError):
        plan.analyze(np.zeros((RINGS, SPOKES)), batch_axis=2)


def test_spectrum_validates_its_plan_and_shape():
    plan = _plan()
    with pytest.raises(TypeError):
        ProlateSpectrum(plan=None, coefficients=np.zeros(3))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ProlateSpectrum(plan=plan, coefficients=np.zeros((plan.harmonics.size, 1)))
    with pytest.raises(ValueError):
        ProlateSpectrum.from_flat(plan=plan, values=np.zeros(plan.dimension + 1))
    other = ProlatePlan(
        kspace_layout=_layout(rings=RINGS + 1),
        object_radius=OBJECT_RADIUS,
        epsilon=EPSILON,
    )
    with pytest.raises(ValueError, match="different plan"):
        other.synthesize_kspace(_spectrum(plan))
    with pytest.raises(TypeError):
        plan.synthesize_kspace(np.zeros(3))  # type: ignore[arg-type]


def test_spectrum_flat_and_harmonic_views():
    plan = _plan()
    spectrum = _spectrum(plan, batch=BATCH)
    flat = spectrum.flat()
    assert flat.shape == (plan.dimension, BATCH)
    np.testing.assert_array_equal(
        ProlateSpectrum.from_flat(plan=plan, values=flat).coefficients,
        spectrum.coefficients,
    )
    size = plan.prolates_of(-2).size
    np.testing.assert_array_equal(
        spectrum.harmonic(-2), spectrum.coefficients[plan.n_c - 2, :size]
    )
    with pytest.raises(ValueError):
        spectrum.harmonic(plan.n_c + 1)


# ======================================================================================
# Exact properties of the maps, every strategy
# ======================================================================================


@over_strategies(ApplyImplementation)
def test_analysis_inverts_synthesis(implementation):
    """``A S = I``: coefficients survive a trip through k-space samples."""
    plan = _plan(implementation)
    spectrum = _spectrum(plan, batch=BATCH)
    back = plan.analyze(plan.synthesize_kspace(spectrum))
    np.testing.assert_allclose(back.coefficients, spectrum.coefficients, atol=1e-12)


@over_strategies(ApplyImplementation)
def test_projection_is_idempotent_and_self_adjoint(implementation):
    """``Pi = S A``: ``Pi Pi = Pi`` and ``<Pi x, y>_W = <x, Pi y>_W``."""
    plan = _plan(implementation)
    x = _random_samples(layout=plan.kspace_layout, seed=1)
    y = _random_samples(layout=plan.kspace_layout, seed=2)

    def project(values):
        return plan.synthesize_kspace(plan.analyze(values))

    once = project(x)
    np.testing.assert_allclose(project(once), once, atol=1e-12)
    weights = plan._operators.ring_weights[:, None]
    left = np.sum(weights * np.conj(project(x)) * y)
    right = np.sum(weights * np.conj(x) * project(y))
    assert abs(left - right) <= 1e-13 * abs(left)


@over_strategies(ApplyImplementation)
def test_a_harmonics_coefficients_fill_only_its_dft_bin(implementation):
    plan = _plan(implementation)
    coefficients = np.zeros_like(_spectrum(plan).coefficients)
    harmonic = 4
    coefficients[harmonic + plan.n_c] = _spectrum(plan).coefficients[
        harmonic + plan.n_c
    ]
    samples = plan.synthesize_kspace(
        ProlateSpectrum(plan=plan, coefficients=coefficients)
    )
    bins = angular_dft(x=samples, axis=1)
    energy = np.linalg.norm(bins, axis=0)
    assert np.argmax(energy) == harmonic + SPOKES // 2
    assert np.max(np.delete(energy, harmonic + SPOKES // 2)) <= 1e-12 * np.max(energy)


@over_strategies(ApplyImplementation)
def test_image_fit_inverts_image_synthesis(implementation):
    """``G^+ G = I``."""
    plan = _plan(implementation)
    spectrum = _spectrum(plan, batch=BATCH)
    back = plan.analyze_image(plan.synthesize_image(spectrum))
    np.testing.assert_allclose(back.coefficients, spectrum.coefficients, atol=1e-12)


@over_strategies(ApplyImplementation)
def test_discrete_image_is_the_closed_form(implementation):
    plan = _plan(implementation)
    spectrum = _spectrum(plan)
    layout = plan.image_layout
    closed = plan.evaluate_image(spectrum, radii=layout.radii, angles=_angles(layout))
    assert _relative(plan.synthesize_image(spectrum), closed) <= 1e-14


@over_strategies(ImageImplementation)
def test_image_strategies_agree_inside_and_outside_the_object(implementation):
    plan = _plan()
    spectrum = _spectrum(plan, batch=BATCH)
    radii = np.linspace(start=0.0, stop=3.0 * OBJECT_RADIUS, num=31)[:, None]
    angles = np.linspace(start=-np.pi, stop=np.pi, num=5)[None, :]
    reference = plan.evaluate_image(
        spectrum,
        radii=radii,
        angles=angles,
        implementation=ImageImplementation.BESSEL_SERIES,
    )
    values = plan.evaluate_image(
        spectrum, radii=radii, angles=angles, implementation=implementation
    )
    assert values.shape == (31, 5, BATCH)
    assert _relative(values, reference) <= 1e-13


def test_image_implementation_is_validated():
    plan = _plan()
    with pytest.raises(TypeError):
        plan.evaluate_image(
            _spectrum(plan),
            radii=np.zeros(1),
            angles=np.zeros(1),
            implementation="DISK_PROLATES",  # type: ignore[arg-type]
        )


@over_strategies(ApplyImplementation)
def test_kspace_image_kspace_is_the_projection(implementation):
    plan = _plan(implementation)
    x = _random_samples(layout=plan.kspace_layout)
    round_trip = plan.kspace_from_image(plan.image_from_kspace(x))
    projected = plan.synthesize_kspace(plan.analyze(x))
    assert _relative(round_trip, projected) <= 1e-13


@over_strategies(ApplyImplementation)
def test_a_batch_is_transformed_sample_by_sample(implementation):
    plan = _plan(implementation)
    x = _random_samples(layout=plan.kspace_layout, batch=BATCH)
    batched = plan.image_from_kspace(x)
    for index in range(BATCH):
        np.testing.assert_allclose(
            batched[..., index], plan.image_from_kspace(x[..., index]), atol=1e-13
        )


@over_strategies(ApplyImplementation)
def test_strategies_agree_with_naive(implementation):
    x = _random_samples(layout=_layout(), batch=BATCH)
    image = _plan(implementation).image_from_kspace(x)
    reference = _plan(ApplyImplementation.NAIVE).image_from_kspace(x)
    assert _relative(image, reference) <= 1e-13


def test_maps_are_linear():
    plan = _plan()
    x, y = _random_samples(layout=_layout(), seed=3), _random_samples(
        layout=_layout(), seed=4
    )
    combined = plan.image_from_kspace(2.0 * x - 1j * y)
    separate = 2.0 * plan.image_from_kspace(x) - 1j * plan.image_from_kspace(y)
    assert _relative(combined, separate) <= 1e-14


# ======================================================================================
# The model anywhere
# ======================================================================================


def test_model_kspace_matches_the_synthesis_and_vanishes_past_the_disk():
    plan = _plan()
    spectrum = _spectrum(plan, batch=BATCH)
    layout = plan.kspace_layout
    on_rings = plan.evaluate_kspace(
        spectrum, radii=layout.radii, angles=_angles(layout)
    )
    assert _relative(on_rings, plan.synthesize_kspace(spectrum)) <= 1e-13
    outside = plan.evaluate_kspace(
        spectrum, radii=np.array([1.01 * K_MAX, 3 * K_MAX]), angles=np.zeros(2)
    )
    np.testing.assert_array_equal(outside, 0.0)
    with pytest.raises(ValueError):
        plan.evaluate_kspace(spectrum, radii=np.array([-1.0]), angles=np.zeros(1))


def test_closed_form_image_matches_brute_force_quadrature():
    """The image constant, ``i^|n|`` and the Bessel orders, against the definition."""
    stored = load_fixture("ppft_brute_force")
    inputs = stored["inputs"]
    plan = _plan()
    assert (plan.k_max, plan.object_radius, plan.epsilon) == pytest.approx(
        (inputs["k_max"], inputs["object_radius"], inputs["epsilon"])
    )
    rng = np.random.default_rng(seed=inputs["seed"])
    flat = rng.standard_normal(plan.dimension) + 1j * rng.standard_normal(
        plan.dimension
    )
    image = plan.evaluate_image(
        ProlateSpectrum.from_flat(plan=plan, values=flat),
        radii=np.asarray(inputs["radii"]),
        angles=np.asarray(inputs["angles"]),
    )
    expected = decode_complex(stored["values"]["image"])
    np.testing.assert_allclose(image, expected, atol=1e-12 * np.max(np.abs(expected)))


def _disk_quadrature(radius: float):
    x, w = roots_legendre(QUADRATURE_NODES)
    r = (x + 1.0) * radius / 2.0
    theta = np.arange(QUADRATURE_ANGLES) * 2.0 * np.pi / QUADRATURE_ANGLES
    weights = (w * radius / 2.0 * r)[:, None] * (2.0 * np.pi / QUADRATURE_ANGLES)
    radii, angles = np.meshgrid(r, theta, indexing="ij")
    return radii, angles, weights


def test_kspace_energy_is_the_coefficients_energy():
    """``int_disk |F|^2 d^2k = 2 pi k_max^2 sum |a|^2`` (prolates orthonormal)."""
    plan = _plan()
    spectrum = _spectrum(plan)
    radii, angles, weights = _disk_quadrature(radius=plan.k_max)
    values = plan.evaluate_kspace(spectrum, radii=radii, angles=angles)
    energy = np.sum(weights * np.abs(values) ** 2)
    expected = 2.0 * np.pi * plan.k_max**2 * np.sum(np.abs(spectrum.flat()) ** 2)
    assert energy == pytest.approx(expected, rel=1e-12)


def test_object_disk_energy_weights_the_coefficients_by_concentration():
    """``int_{r<=R} |f|^2 = k_max^2 / (2 pi) sum lambda |a|^2``."""
    plan = _plan()
    spectrum = _spectrum(plan)
    radii, angles, weights = _disk_quadrature(radius=plan.object_radius)
    values = plan.evaluate_image(spectrum, radii=radii, angles=angles)
    energy = np.sum(weights * np.abs(values) ** 2)
    concentration = np.concatenate(
        [plan.prolates_of(int(n)).concentration for n in plan.harmonics]
    )
    expected = (
        plan.k_max**2
        / (2.0 * np.pi)
        * np.sum(concentration * np.abs(spectrum.flat()) ** 2)
    )
    assert energy == pytest.approx(expected, rel=1e-11)


def test_rotating_the_spokes_rotates_the_image():
    plan = _plan()
    x = _random_samples(layout=plan.kspace_layout)
    step = 2.0 * np.pi / SPOKES
    rotated = plan.analyze(np.roll(x, shift=1, axis=1))
    original = plan.analyze(x)
    radii, angles = np.array([0.0, 0.7, 1.9, 3.0]), np.array([0.3, -1.1, 2.0, 0.0])
    np.testing.assert_allclose(
        plan.evaluate_image(rotated, radii=radii, angles=angles),
        plan.evaluate_image(original, radii=radii, angles=angles - step),
        atol=1e-12,
    )


# ======================================================================================
# Accuracy against the continuous transform
# ======================================================================================


def test_gaussian_image_from_uniform_kspace():
    """The white paper's off-center Gaussian: 4.5e-14 there, 3.6e-14 measured."""
    plan = _gaussian_plan()
    layout = plan.kspace_layout
    kspace = _gaussian_kspace(radii=layout.radii, angles=_angles(layout))
    image = plan.image_from_kspace(kspace)
    image_layout = plan.image_layout
    truth = _gaussian_image(radii=image_layout.radii, angles=_angles(image_layout))
    assert _relative(image, truth) <= 1e-13


def test_gaussian_kspace_from_its_image_samples():
    plan = _gaussian_plan()
    image_layout = plan.image_layout
    image = _gaussian_image(radii=image_layout.radii, angles=_angles(image_layout))
    kspace = plan.kspace_from_image(image)
    layout = plan.kspace_layout
    truth = _gaussian_kspace(radii=layout.radii, angles=_angles(layout))
    assert _relative(kspace, truth) <= 1e-12


def test_compact_projection_gives_the_coefficients():
    """``a_nk = 2 pi i^-|n| mu int_0^R f_n(r) phi(r / R) r dr`` for a compact image."""
    plan = _gaussian_plan()
    layout = plan.kspace_layout
    spectrum = plan.analyze(
        _gaussian_kspace(radii=layout.radii, angles=_angles(layout))
    )
    x, w = roots_legendre(QUADRATURE_NODES)
    r = (x + 1.0) * plan.object_radius / 2.0
    theta = np.arange(QUADRATURE_ANGLES) * 2.0 * np.pi / QUADRATURE_ANGLES
    image = _gaussian_image(radii=r[:, None], angles=theta[None, :])
    for harmonic in (0, 3, -7, 20):
        f_n = np.mean(image * np.exp(-1j * harmonic * theta)[None, :], axis=1)
        computed = plan.prolates_of(harmonic)
        phi = computed.evaluate(r / plan.object_radius)
        integral = (w * plan.object_radius / 2.0 * r * f_n) @ phi
        projected = 2.0 * np.pi * (1j ** -abs(harmonic)) * computed.mu * integral
        np.testing.assert_allclose(projected, spectrum.harmonic(harmonic), atol=1e-10)


def test_real_image_has_twisted_conjugate_coefficients():
    """A real image: ``F(-k) = conj F(k)``, so ``a_-n = (-1)^n conj(a_n)``."""
    plan = _gaussian_plan()
    layout = plan.kspace_layout
    spectrum = plan.analyze(
        _gaussian_kspace(radii=layout.radii, angles=_angles(layout))
    )
    scale = np.max(np.abs(spectrum.coefficients))
    for harmonic in range(1, plan.n_c + 1):
        np.testing.assert_allclose(
            spectrum.harmonic(-harmonic),
            (-1) ** harmonic * np.conj(spectrum.harmonic(harmonic)),
            atol=1e-12 * scale,
        )


def test_md_cnn_closure_fixture_is_the_white_papers():
    """The measured sample: closure 0.095, as in the white paper (recomputed in
    the slow tier by ``tests/test_regression_fixtures.py``)."""
    stored = load_fixture("prolate_md_cnn_closure")["values"]
    assert stored["closure"] == pytest.approx(0.095, abs=5e-4)


def test_single_precision_samples_are_transformed_in_double_precision():
    plan = _plan()
    x = _random_samples(layout=plan.kspace_layout)
    single = plan.analyze(x.astype(np.complex64))
    double = plan.analyze(x.astype(np.complex64).astype(np.complex128))
    np.testing.assert_array_equal(single.coefficients, double.coefficients)
    assert plan.closure(x.astype(np.complex64)) == plan.closure(
        x.astype(np.complex64).astype(np.complex128)
    )


def test_weighted_fit_falls_back_when_the_svd_does_not_converge(monkeypatch):
    from pypft.prolate import _build

    rng = np.random.default_rng(seed=0)
    matrix = rng.standard_normal(size=(12, 5))
    weights = rng.uniform(low=0.5, high=2.0, size=12)
    expected, condition = _build.weighted_fit(matrix=matrix, weights=weights)

    def failing_svd(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", failing_svd)
    fit, fallback_condition = _build.weighted_fit(matrix=matrix, weights=weights)
    np.testing.assert_allclose(fit, expected, rtol=1e-12, atol=1e-12)
    assert fallback_condition == pytest.approx(condition, rel=1e-12)
