"""Tests for the disk prolate families, over every strategy."""

import numpy as np
import pytest
from scipy.special import jv, roots_legendre

from pypft.prolate import FamilyImplementation, MuImplementation, prolate_family

from ..fixture_store import load_fixture
from ..strategies import over_strategies, strategy_params

_NYSTROM = load_fixture("prolate_nystrom")
#: A bandwidth small enough that ``NAIVE``'s (Nystrom) eigenvectors are unique:
#: no two concentrations agree to rounding.
SMALL_BANDWIDTH = 10.0
#: Image amplitudes ``|c mu|`` kept in the strategy comparisons.
EPSILON = 1e-6
SMALL_ORDERS = (0, 3, 8)
QUADRATURE_NODES = 400


def _quadrature() -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and ``u du`` weights on ``[0, 1]``."""
    x, w = roots_legendre(QUADRATURE_NODES)
    u = (x + 1.0) / 2.0
    return u, w / 2.0 * u


@over_strategies(FamilyImplementation)
@pytest.mark.parametrize("order", SMALL_ORDERS)
def test_prolates_are_orthonormal(order, implementation):
    """``int_0^1 phi_j phi_k u du = delta_jk``."""
    family = prolate_family(
        order, SMALL_BANDWIDTH, epsilon=EPSILON, implementation=implementation
    )
    u, w = _quadrature()
    phi = family.evaluate(u)
    np.testing.assert_allclose((phi.T * w) @ phi, np.eye(family.size), atol=1e-12)


@over_strategies(FamilyImplementation)
@pytest.mark.parametrize("mu", strategy_params(MuImplementation))
@pytest.mark.parametrize("order", SMALL_ORDERS)
def test_prolates_solve_the_eigen_equation(order, mu, implementation):
    """``int_0^1 J_n(c x u) phi_k(u) u du = mu_k phi_k(x)`` at sampled ``x``."""
    family = prolate_family(
        order,
        SMALL_BANDWIDTH,
        epsilon=EPSILON,
        implementation=implementation,
        mu=mu,
    )
    u, w = _quadrature()
    x = np.linspace(start=0.05, stop=1.0, num=9)
    lhs = (jv(order, SMALL_BANDWIDTH * np.outer(x, u)) * w) @ family.evaluate(u)
    np.testing.assert_allclose(lhs, family.evaluate(x) * family.mu, atol=1e-12)


@pytest.mark.parametrize("order", SMALL_ORDERS)
def test_family_strategies_agree(order):
    """``TRIDIAGONAL`` reproduces the Nystrom prolates where they are unique."""
    naive, tridiagonal = (
        prolate_family(order, SMALL_BANDWIDTH, epsilon=EPSILON, implementation=s)
        for s in (FamilyImplementation.NAIVE, FamilyImplementation.TRIDIAGONAL)
    )
    assert naive.size == tridiagonal.size
    np.testing.assert_allclose(tridiagonal.mu, naive.mu, atol=1e-14)
    np.testing.assert_allclose(tridiagonal.zernike, naive.zernike, atol=1e-7)


@pytest.mark.parametrize("mu", strategy_params(MuImplementation))
@pytest.mark.parametrize("order", _NYSTROM["inputs"]["orders"])
def test_singular_values_match_the_stored_nystrom_reference(order, mu):
    """``|c mu|`` matches the independent Nystrom values above their floor."""
    bandwidth = _NYSTROM["inputs"]["bandwidth"]
    expected = np.array(_NYSTROM["values"][str(order)])
    family = prolate_family(
        order, bandwidth, epsilon=_NYSTROM["inputs"]["floor"] / 10, mu=mu
    )
    actual = np.sort(np.abs(bandwidth * family.mu))[::-1][: expected.size]
    atol = 2e-9 if mu is MuImplementation.ORIGIN_RATIO else 1e-13
    np.testing.assert_allclose(actual, expected, atol=atol)


def test_shannon_count():
    """``sum_n #{lambda >= 1/2}`` over every harmonic is about ``c^2 / 4``."""
    bandwidth = 40.0
    count = 0
    for order in range(-60, 61):
        concentration = prolate_family(order, bandwidth, epsilon=1e-3).concentration
        count += int(np.count_nonzero(concentration >= 0.5))
    assert count == 401


def test_concentration_decreases():
    """Kept prolates are ordered by decreasing concentration."""
    concentration = prolate_family(5, 30.0, epsilon=1e-9).concentration
    assert np.all(np.diff(concentration) <= 1e-14)


def test_family_is_empty_past_the_top_harmonic():
    """No order-``n`` prolate reaches ``epsilon`` once ``n`` is far past ``c``."""
    assert prolate_family(60, 10.0, epsilon=1e-6).size == 0


def test_negative_order_uses_the_absolute_order():
    """Orders ``n`` and ``-n`` share a family (the same cached object)."""
    assert prolate_family(-4, 12.0) is prolate_family(4, 12.0)


def test_prolate_family_rejects_an_integer_bandwidth():
    """``bandwidth`` is a ``float``."""
    with pytest.raises(TypeError):
        prolate_family(0, 10)  # type: ignore[arg-type]


def test_prolate_family_rejects_a_non_positive_epsilon():
    """``epsilon`` must be positive."""
    with pytest.raises(ValueError):
        prolate_family(0, 10.0, epsilon=0.0)
