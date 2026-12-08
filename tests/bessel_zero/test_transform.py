"""Tests for the full PFT/IPFT pipeline (``pypft.bessel_zero.transform``).

Ports Yao & Baddour's own verified MATLAB appendix (PeerJ CS Part II,
Appendix A-5/A-6) through ``pypft.bessel_zero.BesselZeroGrid`` and
``pypft.bessel_zero.kspace_from_image``/``image_from_kspace``, reproducing that paper's own
published dB-error figures bit-for-bit (up to floating-point noise) and its
own accuracy trade-off across grid sizes -- mirrored here as several
``(n_angular, n_radial)`` combinations rather than one flat threshold.
``E_max`` legitimately occurs at the grid's central gap and can even turn
positive at an inadequate grid size, so every gate below checks the
*average* dB error, never the max (PeerJ CS Part II).
"""

import numpy as np
import pytest

from pypft.axes import PolarAxis
from pypft.bessel_zero.grid import (
    BesselZeroGrid,
)
from pypft.bessel_zero.plan import (
    BesselZeroPlan,
)
from pypft.bessel_zero.resample import (
    sample_cartesian,
)
from pypft.bessel_zero.transform import (
    Direction,
    PFTImplementation,
    scaled_hankel,
)
from pypft.dft import angular_dft, inverse_angular_dft

from ..fixture_store import load_fixture, make_regression_fixtures
from ..fixtures import gaussian_F, gaussian_f, shepp_logan_phantom
from ..strategies import over_strategies

_R = 40.0

#: Yao & Baddour Part II's own published forward figures at ``N1=383``
#: (``n_radial=382``): ``(n_angular, E_avg dB, E_max dB)``.
_PUBLISHED_FORWARD = [(15, -63.80, -8.38), (16, -62.39, -7.72), (17, -61.92, -7.15)]

#: The stored forward dB errors (``tests/regression/forward_errors.json``) extend
#: the published rows across grid sizes to show the N1-must-grow-with-N2
#: trade-off. Rows this cheap are recomputed here; every row is recomputed in the
#: slow tier (``tests/test_regression_fixtures.py``).
_STORED_FORWARD = load_fixture("forward_errors")["values"]
_CHEAP_FORWARD = [
    row for row in _STORED_FORWARD if row["n_radial"] <= 382 and row["n_angular"] <= 32
]


def _forward_error_db(n_angular: int, n_radial: int) -> tuple[float, float]:
    """Compute the forward-PFT dB error of the Gaussian oracle.

    :param n_angular: The number of angular samples.
    :type n_angular: int
    :param n_radial: The number of radial samples.
    :type n_radial: int
    :returns: The mean and max dB error against the analytic oracle.
    :rtype: tuple[float, float]

    """
    return make_regression_fixtures.forward_error_db(
        n_angular=n_angular, n_radial=n_radial
    )


@pytest.mark.parametrize(
    ("n_angular", "expected_avg", "expected_max"), _PUBLISHED_FORWARD
)
def test_stored_forward_errors_reproduce_the_published_figures(
    n_angular, expected_avg, expected_max
):
    """The stored errors at ``N1=383`` are Yao & Baddour Part II's own figures."""
    (row,) = [
        row
        for row in _STORED_FORWARD
        if row["n_angular"] == n_angular and row["n_radial"] == 382
    ]
    assert row["average_db"] == pytest.approx(expected_avg, abs=0.01)
    assert row["max_db"] == pytest.approx(expected_max, abs=0.01)


@pytest.mark.parametrize(
    "row", _CHEAP_FORWARD, ids=lambda row: f"{row['n_angular']}x{row['n_radial']}"
)
def test_forward_pft_matches_the_stored_error(row):
    """``kspace_from_image`` reproduces the stored average/max dB error of a cheap grid."""
    avg_db, max_db = _forward_error_db(
        n_angular=row["n_angular"], n_radial=row["n_radial"]
    )
    assert avg_db == pytest.approx(row["average_db"], abs=1e-6)
    assert max_db == pytest.approx(row["max_db"], abs=1e-6)


def test_stored_forward_errors_improve_with_n_radial_and_worsen_with_n_angular():
    """Doubling ``n_radial`` lowers ``E_avg``; doubling ``n_angular`` raises it."""
    average = {
        (row["n_angular"], row["n_radial"]): row["average_db"]
        for row in _STORED_FORWARD
    }
    for n_angular in (15, 32, 64):
        assert average[(n_angular, 766)] < average[(n_angular, 382)]
    for n_radial in (382, 766):
        assert (
            average[(15, n_radial)] < average[(32, n_radial)] < average[(64, n_radial)]
        )


def test_forward_pft_meets_the_accuracy_gate_at_the_papers_own_parameters():
    """The phase's own acceptance gate: ``E_avg < -60`` dB at N2=15, N1=383."""
    avg_db, _ = _forward_error_db(n_angular=15, n_radial=382)
    assert avg_db < -60.0


def test_forward_pft_meets_the_accuracy_gate_for_an_even_n_angular():
    """The same gate holds for an even ``n_angular`` (N2=16)."""
    avg_db, _ = _forward_error_db(n_angular=16, n_radial=382)
    assert avg_db < -60.0


def test_forward_pft_error_interleaves_between_odd_neighbours():
    """N2=16's error sits strictly between N2=15's and N2=17's, at N1=383.

    Machine-checks the even-N2 Nyquist caveat through the *full* PFT
    pipeline, complementing ``tests/dft/test_oracle.py``'s own check of the
    angular DFT composed directly with the DHT (without ``BesselZeroGrid``/
    ``pypft.bessel_zero.transform``): if a future change mishandled the unpaired
    Nyquist harmonic, N2=16 would jump out of this interleaved ordering.
    """
    avg_15, _ = _forward_error_db(n_angular=15, n_radial=382)
    avg_16, _ = _forward_error_db(n_angular=16, n_radial=382)
    avg_17, _ = _forward_error_db(n_angular=17, n_radial=382)
    assert avg_15 < avg_16 < avg_17


def test_inverse_pft_matches_the_papers_own_measured_error():
    """``image_from_kspace`` reproduces Yao & Baddour Part II's own inverse figures."""
    grid = BesselZeroGrid(n_radial=382, n_angular=15, R=_R)
    F = gaussian_F(grid.rho.T)
    f = BesselZeroPlan(grid=grid).image_from_kspace(values=F)
    expected = gaussian_f(grid.r.T)
    err_db = 20 * np.log10(np.abs(expected - f) / np.max(np.abs(f)))
    assert float(err_db.mean()) == pytest.approx(-98.03, abs=0.1)
    assert float(err_db.max()) == pytest.approx(-12.26, abs=0.1)
    assert float(err_db.mean()) < -95.0


def test_round_trip_recovers_a_sampled_phantom_as_a_regression_only():
    """Round trip stays near machine precision -- a regression check only.

    Per PeerJ CS Part II (and this package's own angular-DFT measurements),
    the DHT's self-inverse kernel and the forward/inverse scale factors
    cancel exactly across a forward/inverse pair regardless of whether the
    forward transform is itself numerically accurate at these parameters --
    a round trip can never certify accuracy, only catch a regression in the
    composition. The Shepp-Logan phantom is used here specifically because
    it is *not* circularly symmetric, unlike the Gaussian oracle above.
    """
    grid = BesselZeroGrid(n_radial=64, n_angular=17, R=50.0)
    phantom = shepp_logan_phantom(128)
    sampled = sample_cartesian(
        image=phantom, grid=grid
    ).T  # (angular,radial)->(radial,angular)
    reconstructed = BesselZeroPlan(grid=grid).image_from_kspace(
        values=BesselZeroPlan(grid=grid).kspace_from_image(values=sampled)
    )
    np.testing.assert_allclose(reconstructed, sampled, rtol=1e-6, atol=1e-6)


def test_forward_pft_rejects_a_shape_mismatched_with_the_grid():
    """``kspace_from_image`` validates ``f``'s shape against the grid up front."""
    grid = BesselZeroGrid(n_radial=382, n_angular=15, R=_R)
    wrong = np.zeros((382, 16))
    with pytest.raises(ValueError):
        BesselZeroPlan(grid=grid).kspace_from_image(values=wrong)


def test_scaled_hankel_rejects_a_non_direction_member():
    """``scaled_hankel`` type-validates its ``direction`` argument."""
    grid = BesselZeroGrid(n_radial=382, n_angular=15, R=_R)
    values = np.zeros((382, 15))
    bad_direction: Direction = "forward"  # type: ignore[assignment]
    with pytest.raises(TypeError):
        scaled_hankel(
            values=values, grid=grid, direction=bad_direction, axis=0, angular_axis=1
        )


def test_scaled_hankel_agrees_between_axis_placements():
    """Transposing ``values`` and ``axis`` together leaves the result unchanged."""
    grid = BesselZeroGrid(n_radial=382, n_angular=15, R=_R)
    rng = np.random.default_rng(0)
    values = rng.standard_normal((382, 15)) + 1j * rng.standard_normal((382, 15))

    radial_first = scaled_hankel(
        values=values, grid=grid, direction=Direction.FORWARD, axis=0, angular_axis=1
    )
    angular_first = scaled_hankel(
        values=values.T, grid=grid, direction=Direction.FORWARD, axis=1, angular_axis=0
    )
    np.testing.assert_allclose(radial_first, angular_first.T, rtol=1e-12, atol=1e-12)


# ======================================================================================
# Batches of samples
# ======================================================================================

_BATCH_GRID = BesselZeroGrid(n_radial=40, n_angular=15, R=_R)
_BATCH_SIZE = 4


def _random_batch(rng: np.random.Generator, batch: int) -> np.ndarray:
    """A ``(n_radial, n_angular, batch)`` array of independent random signals."""
    shape = (_BATCH_GRID.n_radial, _BATCH_GRID.n_angular, batch)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def test_forward_pft_of_a_batch_matches_looping_over_its_samples():
    """A batched ``kspace_from_image`` call matches transforming each slice on its own."""
    rng = np.random.default_rng(10)
    f = _random_batch(rng, _BATCH_SIZE)

    batched = BesselZeroPlan(grid=_BATCH_GRID).kspace_from_image(values=f)

    looped = np.stack(
        [
            BesselZeroPlan(grid=_BATCH_GRID).kspace_from_image(values=f[..., b])
            for b in range(_BATCH_SIZE)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(batched, looped, rtol=1e-10, atol=1e-10)


def test_inverse_pft_of_a_batch_matches_looping_over_its_samples():
    """A batched ``image_from_kspace`` call matches transforming each slice on its own."""
    rng = np.random.default_rng(11)
    F = _random_batch(rng, _BATCH_SIZE)

    batched = BesselZeroPlan(grid=_BATCH_GRID).image_from_kspace(values=F)

    looped = np.stack(
        [
            BesselZeroPlan(grid=_BATCH_GRID).image_from_kspace(values=F[..., b])
            for b in range(_BATCH_SIZE)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(batched, looped, rtol=1e-10, atol=1e-10)


def test_forward_pft_batch_of_one_matches_the_single_sample_result():
    """A length-1 batch axis reproduces the single-sample result exactly."""
    rng = np.random.default_rng(12)
    f = rng.standard_normal((_BATCH_GRID.n_radial, _BATCH_GRID.n_angular))

    plain = BesselZeroPlan(grid=_BATCH_GRID).kspace_from_image(values=f)
    batched = BesselZeroPlan(grid=_BATCH_GRID).kspace_from_image(
        values=f[..., np.newaxis]
    )

    np.testing.assert_allclose(batched[..., 0], plain, rtol=1e-12, atol=1e-12)


def test_forward_pft_rejects_a_batch_axis_on_a_single_sample():
    """A single sample has no batch axis to place -- passing one is a caller error."""
    f = np.zeros((_BATCH_GRID.n_radial, _BATCH_GRID.n_angular))
    with pytest.raises(ValueError):
        BesselZeroPlan(grid=_BATCH_GRID).kspace_from_image(values=f, batch_axis=0)


def test_forward_pft_rejects_a_batch_axis_that_is_not_last():
    """PyPFT's own layout always places the batch axis after the sample axes."""
    f = np.zeros((_BATCH_GRID.n_radial, _BATCH_GRID.n_angular, _BATCH_SIZE))
    with pytest.raises(ValueError, match="after the sample axes"):
        BesselZeroPlan(grid=_BATCH_GRID).kspace_from_image(values=f, batch_axis=0)


def test_a_batch_round_trips():
    """``image_from_kspace(kspace_from_image(f))`` returns every sample of a batch."""
    rng = np.random.default_rng(15)
    f = _random_batch(rng, _BATCH_SIZE)

    round_tripped = BesselZeroPlan(grid=_BATCH_GRID).image_from_kspace(
        values=BesselZeroPlan(grid=_BATCH_GRID).kspace_from_image(values=f)
    )

    # The DHT's own self-inverse residual grows with order (tests/dht/tolerance.py);
    # the highest harmonic order here is n_angular // 2 == 7.
    np.testing.assert_allclose(round_tripped, f, rtol=1e-4, atol=1e-4)


#: Neither a single sample nor a batch: a bare radial line, and a batch with one
#: extra axis.
_WRONG_RANK_SHAPES = [
    (_BATCH_GRID.n_radial,),
    (_BATCH_GRID.n_radial, _BATCH_GRID.n_angular, _BATCH_SIZE, 2),
]

#: What every polar entry point says when given any other rank.
_WRONG_RANK_MESSAGE = (
    r"a single sample \(radial, angular\) or a batch \(radial, angular, batch\)"
)


@pytest.mark.parametrize(argnames="shape", argvalues=_WRONG_RANK_SHAPES)
@pytest.mark.parametrize(
    argnames="method", argvalues=["kspace_from_image", "image_from_kspace"]
)
def test_any_other_rank_raises_naming_sample_and_batch(method, shape):
    """A 4-D (or 1-D) array is neither a sample nor a batch, and says so."""
    transform = getattr(BesselZeroPlan(grid=_BATCH_GRID), method)
    with pytest.raises(ValueError, match=_WRONG_RANK_MESSAGE):
        transform(values=np.zeros(shape=shape))


@over_strategies(PFTImplementation)
def test_scaled_hankel_implementations_agree_on_a_single_sample(implementation):
    """``HARMONIC_LOOP`` and ``STACKED_KERNEL`` compute the exact same result."""
    rng = np.random.default_rng(13)
    values = rng.standard_normal(
        (_BATCH_GRID.n_radial, _BATCH_GRID.n_angular)
    ) + 1j * rng.standard_normal((_BATCH_GRID.n_radial, _BATCH_GRID.n_angular))

    result = scaled_hankel(
        values=values,
        grid=_BATCH_GRID,
        direction=Direction.FORWARD,
        axis=PolarAxis.RADIAL,
        angular_axis=PolarAxis.ANGULAR,
        implementation=implementation,
    )
    reference = scaled_hankel(
        values=values,
        grid=_BATCH_GRID,
        direction=Direction.FORWARD,
        axis=PolarAxis.RADIAL,
        angular_axis=PolarAxis.ANGULAR,
        implementation=PFTImplementation.HARMONIC_LOOP,
    )
    np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-10)


@over_strategies(PFTImplementation)
def test_scaled_hankel_implementations_agree_on_a_batch(implementation):
    """The two implementations also agree on a batch of samples."""
    rng = np.random.default_rng(14)
    values = _random_batch(rng, _BATCH_SIZE)

    result = scaled_hankel(
        values=values,
        grid=_BATCH_GRID,
        direction=Direction.INVERSE,
        axis=PolarAxis.RADIAL,
        angular_axis=PolarAxis.ANGULAR,
        implementation=implementation,
    )
    reference = scaled_hankel(
        values=values,
        grid=_BATCH_GRID,
        direction=Direction.INVERSE,
        axis=PolarAxis.RADIAL,
        angular_axis=PolarAxis.ANGULAR,
        implementation=PFTImplementation.HARMONIC_LOOP,
    )
    np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-10)


# ======================================================================================
# Axis flexibility of the steps under kspace_from_image/image_from_kspace
# ======================================================================================

#: Where the radial and angular axes sit in a 4-D layout unlike the polar one: the
#: harmonic axis last, the radial axis second, two other axes around them.
_FLEXIBLE_RADIAL_AXIS = 1
_FLEXIBLE_ANGULAR_AXIS = 3
_FLEXIBLE_EXTRA_SHAPE = (3, 2)


def _flexible_layout(values: np.ndarray) -> np.ndarray:
    """Lay a ``(radial, angular, 3, 2)`` array out as ``(3, radial, 2, angular)``."""
    return np.moveaxis(
        a=values,
        source=(PolarAxis.RADIAL, PolarAxis.ANGULAR, 2, 3),
        destination=(_FLEXIBLE_RADIAL_AXIS, _FLEXIBLE_ANGULAR_AXIS, 0, 2),
    )


def _random_flexible_values(rng: np.random.Generator) -> np.ndarray:
    """A random complex ``(radial, angular, 3, 2)`` array on ``_BATCH_GRID``."""
    shape = (_BATCH_GRID.n_radial, _BATCH_GRID.n_angular) + _FLEXIBLE_EXTRA_SHAPE
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


@pytest.mark.parametrize("direction", list(Direction))
@over_strategies(PFTImplementation)
def test_scaled_hankel_gives_the_same_result_in_any_axis_layout(
    implementation, direction
):
    """Moving the radial/harmonic axes elsewhere in an N-D array moves the result."""
    rng = np.random.default_rng(16)
    values = _random_flexible_values(rng)

    polar = scaled_hankel(
        values=values,
        grid=_BATCH_GRID,
        direction=direction,
        axis=PolarAxis.RADIAL,
        angular_axis=PolarAxis.ANGULAR,
        implementation=implementation,
    )
    flexible = scaled_hankel(
        values=_flexible_layout(values=values),
        grid=_BATCH_GRID,
        direction=direction,
        axis=_FLEXIBLE_RADIAL_AXIS,
        angular_axis=_FLEXIBLE_ANGULAR_AXIS,
        implementation=implementation,
    )
    np.testing.assert_allclose(
        flexible, _flexible_layout(values=polar), rtol=1e-12, atol=1e-12
    )


def test_scaled_hankel_on_n_d_input_matches_looping_over_the_other_axes():
    """Every axis but the radial and harmonic ones is carried along unchanged."""
    rng = np.random.default_rng(17)
    values = _random_flexible_values(rng)

    batched = scaled_hankel(
        values=values,
        grid=_BATCH_GRID,
        direction=Direction.FORWARD,
        axis=PolarAxis.RADIAL,
        angular_axis=PolarAxis.ANGULAR,
    )
    for i, j in np.ndindex(*_FLEXIBLE_EXTRA_SHAPE):
        single = scaled_hankel(
            values=values[:, :, i, j],
            grid=_BATCH_GRID,
            direction=Direction.FORWARD,
            axis=PolarAxis.RADIAL,
            angular_axis=PolarAxis.ANGULAR,
        )
        np.testing.assert_allclose(batched[:, :, i, j], single, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    argnames=("transform", "argument"),
    argvalues=[(angular_dft, "x"), (inverse_angular_dft, "X")],
)
def test_the_angular_dft_gives_the_same_result_in_any_axis_layout(transform, argument):
    """The angular DFT/IDFT follow their angular axis wherever it sits."""
    rng = np.random.default_rng(18)
    values = _random_flexible_values(rng)

    polar = transform(**{argument: values}, axis=PolarAxis.ANGULAR)
    flexible = transform(
        **{argument: _flexible_layout(values=values)}, axis=_FLEXIBLE_ANGULAR_AXIS
    )

    np.testing.assert_allclose(
        flexible, _flexible_layout(values=polar), rtol=1e-12, atol=1e-12
    )
