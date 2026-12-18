"""The prolate plan's structural, energy and symmetry properties.

Gram matrices and the adjoint, discrete Parseval, reflection, the DC and center
values, the coefficient bound, the image's plane energy, noise, and accuracy on the
analytic Shepp-Logan phantom. The maps' exact identities (``A S = I``, the
projection, harmonic blocks) are in ``test_plan.py``.
"""

import warnings
from functools import lru_cache

import numpy as np
import pytest
from scipy.special import j1, roots_legendre

from pypft.methods import UniformPolarGrid
from pypft.prolate import (
    ApplyImplementation,
    ProlateAdequacyWarning,
    ProlatePlan,
    ProlateSpectrum,
    minimum_spokes,
    prolates,
)

from ..fixtures import _SHEPP_LOGAN_ELLIPSES
from ..strategies import over_strategies

#: The small plan most properties run on: ``c = k_max R = 16``.
K_MAX = 8.0
OBJECT_RADIUS = 2.0
RINGS = 22
SPOKES = 63
EPSILON = 1e-6
#: The white paper's off-center Gaussian (``c = 70.2``), as in ``test_plan.py``.
GAUSSIAN_CENTER = (1.5, -0.7)
GAUSSIAN_RADIUS = 8.0
GAUSSIAN_RINGS = 40
GAUSSIAN_SPOKES = 128
GAUSSIAN_OBJECT_RADIUS = 9.0
#: The Shepp-Logan phantom: support ``r <= 0.92``, ``c = 40``, four times the
#: ``c / pi`` Nyquist rings.
PHANTOM_RADIUS = 0.92
PHANTOM_SPACE_BANDWIDTH = 40.0
PHANTOM_RINGS = 51
#: Off-sample points where the phantom's model is compared with its k-space.
ACCURACY_RINGS = 101
ACCURACY_ANGLES = 257
QUADRATURE_NODES = 120
QUADRATURE_ANGLES = 128
#: Ring counts over which the Gram matrices approach the identity.
GRAM_RINGS = (64, 128, 256, 512)
NOISE_DRAWS = 100
#: Bounds smaller than this, relative to the largest coefficient, are below the
#: coefficients' own rounding error.
BOUND_FLOOR = 1e-10


def _layout(rings: int = RINGS, spokes: int = SPOKES) -> UniformPolarGrid:
    """The uniform k-space grid whose last ring sits at ``K_MAX``."""
    return UniformPolarGrid(
        n_radial=rings, n_angular=spokes, radius=K_MAX * rings / (rings - 1)
    )


@lru_cache(maxsize=None)
def _plan(
    implementation: ApplyImplementation = ApplyImplementation.NAIVE,
    spokes: int = SPOKES,
) -> ProlatePlan:
    return ProlatePlan(
        kspace_layout=_layout(spokes=spokes),
        object_radius=OBJECT_RADIUS,
        epsilon=EPSILON,
        implementation=implementation,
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


@lru_cache(maxsize=None)
def _phantom_plan(epsilon: float) -> ProlatePlan:
    k_max = PHANTOM_SPACE_BANDWIDTH / PHANTOM_RADIUS
    with warnings.catch_warnings():
        # Four times Nyquist is fewer rings than the sampling law asks for at
        # epsilon = 1e-12 (ring-fit condition 67); the phantom is still resolved.
        warnings.simplefilter(action="ignore", category=ProlateAdequacyWarning)
        return _phantom_plan_on(k_max=k_max, epsilon=epsilon)


def _phantom_plan_on(k_max: float, epsilon: float) -> ProlatePlan:
    return ProlatePlan(
        kspace_layout=UniformPolarGrid(
            n_radial=PHANTOM_RINGS,
            n_angular=minimum_spokes(
                space_bandwidth=PHANTOM_SPACE_BANDWIDTH, epsilon=epsilon
            ),
            radius=k_max * PHANTOM_RINGS / (PHANTOM_RINGS - 1),
        ),
        object_radius=PHANTOM_RADIUS,
        epsilon=epsilon,
    )


def _spectrum(plan: ProlatePlan, *, seed: int = 0) -> ProlateSpectrum:
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(plan.dimension) + 1j * rng.standard_normal(
        plan.dimension
    )
    return ProlateSpectrum.from_flat(plan=plan, values=values)


def _random_samples(layout: UniformPolarGrid, *, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shape = (layout.n_radial, layout.n_angular)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _angles(layout: UniformPolarGrid) -> np.ndarray:
    return np.broadcast_to(layout.angles, layout.radii.shape).copy()


def _relative(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _ring_weights(rings: int) -> np.ndarray:
    """Each ring's cell area in ``u du``, its edges halfway between rings."""
    nodes = np.arange(rings) / (rings - 1)
    edges = np.concatenate(([0.0], (nodes[1:] + nodes[:-1]) / 2.0, [1.0]))
    return (edges[1:] ** 2 - edges[:-1] ** 2) / 2.0


def _sample_weights(layout: UniformPolarGrid) -> np.ndarray:
    """The sample inner product's weights, ``w_j / N2`` on every spoke."""
    return np.broadcast_to(
        _ring_weights(rings=layout.n_radial)[:, None] / layout.n_angular,
        (layout.n_radial, layout.n_angular),
    )


def _gram(prolates_values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``Gamma_n = Phi^T W Phi`` for one harmonic's prolates on the rings."""
    return (prolates_values.T * weights) @ prolates_values


def _gram_matrices(plan: ProlatePlan) -> list[np.ndarray]:
    rings = plan.kspace_layout.n_radial
    nodes = np.arange(rings) / (rings - 1)
    weights = _ring_weights(rings=rings)
    return [
        _gram(plan.prolates_of(int(n)).evaluate(nodes), weights) for n in plan.harmonics
    ]


def _basis_samples(plan: ProlatePlan) -> np.ndarray:
    """``S``'s columns: the samples of every unit coefficient, ``(N, D)``."""
    unit = ProlateSpectrum.from_flat(plan=plan, values=np.eye(plan.dimension))
    return plan.synthesize_kspace(unit).reshape(-1, plan.dimension)


def _gaussian_kspace(radii: np.ndarray, angles: np.ndarray) -> np.ndarray:
    kx, ky = radii * np.cos(angles), radii * np.sin(angles)
    return (
        2.0
        * np.pi
        * np.exp(-(kx**2 + ky**2) / 2.0)
        * np.exp(-1j * (kx * GAUSSIAN_CENTER[0] + ky * GAUSSIAN_CENTER[1]))
    )


def _gaussian_image(radii: np.ndarray, angles: np.ndarray) -> np.ndarray:
    x = radii * np.cos(angles) - GAUSSIAN_CENTER[0]
    y = radii * np.sin(angles) - GAUSSIAN_CENTER[1]
    return np.exp(-(x**2 + y**2) / 2.0)


def _gaussian_spectrum() -> ProlateSpectrum:
    plan = _gaussian_plan()
    layout = plan.kspace_layout
    return plan.analyze(_gaussian_kspace(radii=layout.radii, angles=_angles(layout)))


def _phantom_kspace(radii: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """The analytic Shepp-Logan k-space: a scaled jinc per ellipse."""
    kx, ky = radii * np.cos(angles), radii * np.sin(angles)
    total = np.zeros(np.shape(radii), dtype=np.complex128)
    for amplitude, a, b, x0, y0, phi in _SHEPP_LOGAN_ELLIPSES:
        angle = np.deg2rad(phi)
        along = kx * np.cos(angle) + ky * np.sin(angle)
        across = ky * np.cos(angle) - kx * np.sin(angle)
        q = np.hypot(a * along, b * across)
        safe = np.where(q > 0.0, q, 1.0)
        jinc = np.where(q > 0.0, 2.0 * j1(safe) / safe, 1.0)
        total += amplitude * np.pi * a * b * jinc * np.exp(-1j * (kx * x0 + ky * y0))
    return total


def _phantom_spectrum(epsilon: float) -> ProlateSpectrum:
    plan = _phantom_plan(epsilon=epsilon)
    layout = plan.kspace_layout
    return plan.analyze(_phantom_kspace(radii=layout.radii, angles=_angles(layout)))


def _harmonic_slices(plan: ProlatePlan) -> list[slice]:
    edges = np.concatenate(([0], np.cumsum(plan.sizes)))
    return [slice(int(lo), int(hi)) for lo, hi in zip(edges[:-1], edges[1:])]


# ======================================================================================
# Gram matrices, the adjoint and discrete Parseval
# ======================================================================================


@over_strategies(ApplyImplementation)
def test_analysis_is_the_inverse_gram_matrix_times_the_adjoint(implementation):
    """``A = Gamma^-1 S^*``, ``Gamma = S^* S`` block diagonal, ``Gamma_n = Phi^T W
    Phi``."""
    plan = _plan(implementation)
    basis = _basis_samples(plan)
    weights = _sample_weights(plan.kspace_layout).reshape(-1, 1)
    gram = basis.conj().T @ (weights * basis)
    blocks = np.zeros_like(gram)
    for part, expected in zip(_harmonic_slices(plan), _gram_matrices(plan)):
        np.testing.assert_allclose(gram[part, part], expected, atol=1e-14)
        blocks[part, part] = gram[part, part]
    assert np.max(np.abs(gram - blocks)) <= 1e-14 * np.max(np.abs(gram))
    x = _random_samples(layout=plan.kspace_layout).reshape(-1)
    adjoint = basis.conj().T @ (weights[:, 0] * x)
    np.testing.assert_allclose(
        plan.analyze(x.reshape(RINGS, SPOKES)).flat(),
        np.linalg.solve(gram, adjoint),
        atol=1e-12,
    )


@over_strategies(ApplyImplementation)
def test_discrete_parseval_weights_the_coefficients_by_the_gram_matrix(
    implementation,
):
    """``||S a||_W^2 = sum_n a_n^H Gamma_n a_n``, between ``Gamma``'s extremes."""
    plan = _plan(implementation)
    spectrum = _spectrum(plan)
    samples = plan.synthesize_kspace(spectrum)
    energy = np.sum(_sample_weights(plan.kspace_layout) * np.abs(samples) ** 2)
    grams = _gram_matrices(plan)
    expected = sum(
        np.vdot(spectrum.harmonic(int(n)), gram @ spectrum.harmonic(int(n))).real
        for n, gram in zip(plan.harmonics, grams)
    )
    assert energy == pytest.approx(expected, rel=1e-13)
    eigenvalues = np.concatenate([np.linalg.eigvalsh(gram) for gram in grams])
    coefficients = np.sum(np.abs(spectrum.flat()) ** 2)
    assert np.min(eigenvalues) * coefficients <= energy
    assert energy <= np.max(eigenvalues) * coefficients


def test_gram_matrices_approach_the_identity_as_the_square_of_the_rings():
    """``max_n ||Gamma_n - I||_2 = O(N1^-2)``: the cell-area rule is second order."""
    space_bandwidth = K_MAX * OBJECT_RADIUS
    n_top = (minimum_spokes(space_bandwidth=space_bandwidth, epsilon=EPSILON) - 1) // 2
    each = [
        prolates(order, space_bandwidth, epsilon=EPSILON) for order in range(n_top + 1)
    ]
    distances = []
    for rings in GRAM_RINGS:
        nodes = np.arange(rings) / (rings - 1)
        weights = _ring_weights(rings=rings)
        distances.append(
            max(
                np.linalg.norm(
                    _gram(computed.evaluate(nodes), weights) - np.eye(computed.size),
                    ord=2,
                )
                for computed in each
            )
        )
    slope = np.polyfit(np.log(GRAM_RINGS), np.log(distances), deg=1)[0]
    assert -2.2 <= slope <= -1.8


# ======================================================================================
# Energy
# ======================================================================================


def test_image_energy_on_the_plane_is_the_coefficients_energy():
    """``int |f|^2 d^2x = k_max^2 / (2 pi) ||a||^2``: the Gaussian's is ``pi``."""
    plan = _gaussian_plan()
    energy = (
        plan.k_max**2 / (2.0 * np.pi) * np.sum(np.abs(_gaussian_spectrum().flat()) ** 2)
    )
    assert energy == pytest.approx(np.pi, rel=1e-12)


def test_coefficients_obey_the_concentration_bound():
    """``|a_nk| <= 2 pi sqrt(lambda_nk) ||f_n||_[0,R] / k_max`` for an object in
    ``r <= R``."""
    plan = _gaussian_plan()
    spectrum = _gaussian_spectrum()
    x, w = roots_legendre(QUADRATURE_NODES)
    r = (x + 1.0) * plan.object_radius / 2.0
    weights = w * plan.object_radius / 2.0 * r
    theta = np.arange(QUADRATURE_ANGLES) * 2.0 * np.pi / QUADRATURE_ANGLES
    image = _gaussian_image(radii=r[:, None], angles=theta[None, :])
    scale = np.max(np.abs(spectrum.coefficients))
    ratios = []
    for harmonic in plan.harmonics:
        f_n = np.mean(image * np.exp(-1j * harmonic * theta)[None, :], axis=1)
        norm = np.sqrt(np.sum(weights * np.abs(f_n) ** 2))
        computed = plan.prolates_of(int(harmonic))
        bound = 2.0 * np.pi * np.sqrt(computed.concentration) * norm / plan.k_max
        # Below the fit's rounding error a bound says nothing about the object.
        resolved = bound > BOUND_FLOOR * scale
        ratios.append(
            np.abs(spectrum.harmonic(int(harmonic)))[resolved] / bound[resolved]
        )
    assert np.max(np.concatenate(ratios)) <= 1.0


# ======================================================================================
# Symmetries
# ======================================================================================


@over_strategies(ApplyImplementation)
@pytest.mark.parametrize("spokes", [SPOKES, SPOKES + 1])
def test_reflection_swaps_opposite_harmonics(implementation, spokes):
    """``theta -> -theta`` maps ``a_nk`` to ``a_-n,k``, for either spoke parity."""
    plan = _plan(implementation, spokes=spokes)
    x = _random_samples(layout=plan.kspace_layout)
    # Centered spoke i is at angle (i - N2 // 2) * 2 pi / N2; its mirror is the
    # spoke at the opposite angle, modulo 2 pi.
    mirror = (2 * (spokes // 2) - np.arange(spokes)) % spokes
    reflected = plan.analyze(x[:, mirror])
    original = plan.analyze(x)
    scale = np.max(np.abs(original.coefficients))
    for harmonic in plan.harmonics:
        np.testing.assert_allclose(
            reflected.harmonic(int(harmonic)),
            original.harmonic(-int(harmonic)),
            atol=1e-13 * scale,
        )


def test_only_harmonic_zero_reaches_the_center():
    plan = _plan()
    for harmonic in range(1, plan.n_c + 1):
        np.testing.assert_array_equal(
            plan.prolates_of(harmonic).evaluate(np.zeros(1)), 0.0
        )


def test_dc_value_is_the_phantoms_integral():
    """``F(0) = sum_k a_0k phi_0k(0)``, the integral of the image: ``sum A pi a b``."""
    epsilon = 1e-12
    plan = _phantom_plan(epsilon=epsilon)
    spectrum = _phantom_spectrum(epsilon=epsilon)
    closed = spectrum.harmonic(0) @ plan.prolates_of(0).evaluate(np.zeros(1))[0]
    model = plan.evaluate_kspace(spectrum, radii=np.zeros(1), angles=np.zeros(1))[0]
    integral = sum(
        amplitude * np.pi * a * b for amplitude, a, b, *_ in _SHEPP_LOGAN_ELLIPSES
    )
    assert model == pytest.approx(closed, rel=1e-13)
    assert model == pytest.approx(integral, rel=1e-13)


def test_center_value_is_harmonic_zeros_mean():
    """``f(0) = k_max^2 / (2 pi) sum_k a_0k int_0^1 phi_0k u du``."""
    plan = _plan()
    spectrum = _spectrum(plan)
    x, w = roots_legendre(QUADRATURE_NODES)
    u = (x + 1.0) / 2.0
    means = (w / 2.0 * u) @ plan.prolates_of(0).evaluate(u)
    closed = plan.k_max**2 / (2.0 * np.pi) * (spectrum.harmonic(0) @ means)
    center = plan.evaluate_image(spectrum, radii=np.zeros(1), angles=np.zeros(1))[0]
    assert center == pytest.approx(closed, rel=1e-13)


# ======================================================================================
# Noise
# ======================================================================================


def _projection_matrix(plan: ProlatePlan) -> np.ndarray:
    """``Pi = S A`` on every sample, ``(N, N)``."""
    layout = plan.kspace_layout
    count = layout.n_radial * layout.n_angular
    unit = np.eye(count).reshape(layout.n_radial, layout.n_angular, count)
    return plan.synthesize_kspace(plan.analyze(unit)).reshape(count, count)


def _ring_fits(plan: ProlatePlan) -> list[np.ndarray]:
    """``A_n = Gamma_n^-1 Phi^T W`` per harmonic."""
    rings = plan.kspace_layout.n_radial
    nodes = np.arange(rings) / (rings - 1)
    weights = _ring_weights(rings=rings)
    fits = []
    for n in plan.harmonics:
        values = plan.prolates_of(int(n)).evaluate(nodes)
        fits.append(np.linalg.solve(_gram(values, weights), values.T * weights))
    return fits


def test_projection_has_trace_d_and_the_noise_closure_norm():
    """``tr Pi = D`` and ``||I - Pi||_F^2 = N - 2 D + ||Pi||_F^2 >= N - D``."""
    plan = _plan()
    projection = _projection_matrix(plan)
    count = projection.shape[0]
    frobenius = np.linalg.norm(projection) ** 2
    assert np.trace(projection) == pytest.approx(plan.dimension, rel=1e-12)
    assert np.linalg.norm(np.eye(count) - projection) ** 2 == pytest.approx(
        count - 2 * plan.dimension + frobenius, rel=1e-12
    )
    assert frobenius >= plan.dimension * (1.0 - 1e-12)
    per_harmonic = sum(
        np.linalg.norm(
            plan.prolates_of(int(n)).evaluate(np.arange(RINGS) / (RINGS - 1)) @ fit
        )
        ** 2
        for n, fit in zip(plan.harmonics, _ring_fits(plan))
    )
    assert frobenius == pytest.approx(per_harmonic, rel=1e-12)


def test_noise_covariance_of_the_coefficients():
    """``Cov(a_n) = nu^2 / N2 A_n A_n^T``, uncorrelated across harmonics."""
    plan = _plan()
    layout = plan.kspace_layout
    count = layout.n_radial * layout.n_angular
    unit = np.eye(count).reshape(layout.n_radial, layout.n_angular, count)
    analysis = plan.analyze(unit).flat()
    covariance = analysis @ analysis.conj().T
    expected = np.zeros_like(covariance)
    for part, fit in zip(_harmonic_slices(plan), _ring_fits(plan)):
        expected[part, part] = fit @ fit.T / layout.n_angular
    np.testing.assert_allclose(
        covariance, expected, atol=1e-12 * np.max(np.abs(expected))
    )


def test_noise_closure_and_coefficient_noise_match_monte_carlo():
    """The phantom setting at ``epsilon = 1e-6``: closure ``sqrt((N - 2 D +
    ||Pi||_F^2) / N)`` and coefficient noise ``sum ||A_n||_F^2 / N2``, against
    ``NOISE_DRAWS`` draws of unit complex noise."""
    plan = _phantom_plan(epsilon=1e-6)
    layout = plan.kspace_layout
    count = layout.n_radial * layout.n_angular
    rings = layout.n_radial
    nodes = np.arange(rings) / (rings - 1)
    fits = _ring_fits(plan)
    frobenius = sum(
        np.linalg.norm(plan.prolates_of(int(n)).evaluate(nodes) @ fit) ** 2
        for n, fit in zip(plan.harmonics, fits)
    )
    predicted_closure = np.sqrt((count - 2 * plan.dimension + frobenius) / count)
    predicted_noise = sum(np.linalg.norm(fit) ** 2 for fit in fits) / layout.n_angular
    rng = np.random.default_rng(seed=0)
    shape = (rings, layout.n_angular, NOISE_DRAWS)
    noise = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    spectrum = plan.analyze(noise)
    residual = plan.synthesize_kspace(spectrum) - noise
    closure = np.sqrt(np.mean(np.sum(np.abs(residual) ** 2, axis=(0, 1))) / count)
    coefficient_noise = np.mean(np.sum(np.abs(spectrum.flat()) ** 2, axis=0))
    assert closure == pytest.approx(predicted_closure, rel=2e-3)
    assert coefficient_noise == pytest.approx(predicted_noise, rel=0.03)


# ======================================================================================
# Accuracy on the Shepp-Logan phantom
# ======================================================================================


@pytest.mark.parametrize(("epsilon", "accuracy"), [(1e-6, 1e-7), (1e-12, 1e-12)])
def test_phantom_model_matches_its_kspace_between_the_samples(epsilon, accuracy):
    """Area-weighted relative error on points that are not samples: 6.8e-8 and
    3.8e-13 measured at four times Nyquist."""
    plan = _phantom_plan(epsilon=epsilon)
    spectrum = _phantom_spectrum(epsilon=epsilon)
    radii = (np.arange(ACCURACY_RINGS) + 0.5) / ACCURACY_RINGS * plan.k_max
    angles = (np.arange(ACCURACY_ANGLES) + 0.5) * 2.0 * np.pi / ACCURACY_ANGLES
    grid_radii, grid_angles = np.meshgrid(radii, angles, indexing="ij")
    model = plan.evaluate_kspace(spectrum, radii=grid_radii, angles=grid_angles)
    truth = _phantom_kspace(radii=grid_radii, angles=grid_angles)
    area = np.sqrt(grid_radii)
    assert _relative(area * model, area * truth) <= accuracy
