"""Tests for the disk prolates, over every strategy."""

import numpy as np
import pytest
from scipy.special import jv, roots_legendre

from pypft.prolate import MuImplementation, ProlateImplementation, prolates

from ..fixture_store import load_fixture
from ..strategies import over_strategies, strategy_params

_NYSTROM = load_fixture("prolate_nystrom")
#: A space-bandwidth number small enough that ``NAIVE``'s (Nystrom) eigenvectors are unique:
#: no two concentrations agree to rounding.
SMALL_SPACE_BANDWIDTH = 10.0
#: Image amplitudes ``|c mu|`` kept in the strategy comparisons.
EPSILON = 1e-6
SMALL_ORDERS = (0, 3, 8)
QUADRATURE_NODES = 400


def _quadrature() -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and ``u du`` weights on ``[0, 1]``."""
    x, w = roots_legendre(QUADRATURE_NODES)
    u = (x + 1.0) / 2.0
    return u, w / 2.0 * u


@over_strategies(ProlateImplementation)
@pytest.mark.parametrize("order", SMALL_ORDERS)
def test_prolates_are_orthonormal(order, implementation):
    """``int_0^1 phi_j phi_k u du = delta_jk``."""
    computed = prolates(
        order, SMALL_SPACE_BANDWIDTH, epsilon=EPSILON, implementation=implementation
    )
    u, w = _quadrature()
    phi = computed.evaluate(u)
    np.testing.assert_allclose((phi.T * w) @ phi, np.eye(computed.size), atol=1e-12)


@over_strategies(ProlateImplementation)
@pytest.mark.parametrize("mu", strategy_params(MuImplementation))
@pytest.mark.parametrize("order", SMALL_ORDERS)
def test_prolates_solve_the_eigen_equation(order, mu, implementation):
    """``int_0^1 J_n(c x u) phi_k(u) u du = mu_k phi_k(x)`` at sampled ``x``."""
    computed = prolates(
        order,
        SMALL_SPACE_BANDWIDTH,
        epsilon=EPSILON,
        implementation=implementation,
        mu=mu,
    )
    u, w = _quadrature()
    x = np.linspace(start=0.05, stop=1.0, num=9)
    lhs = (jv(order, SMALL_SPACE_BANDWIDTH * np.outer(x, u)) * w) @ computed.evaluate(u)
    np.testing.assert_allclose(lhs, computed.evaluate(x) * computed.mu, atol=1e-12)


@pytest.mark.parametrize("order", SMALL_ORDERS)
def test_prolate_strategies_agree(order):
    """``TRIDIAGONAL`` reproduces the Nystrom prolates where they are unique."""
    naive, tridiagonal = (
        prolates(order, SMALL_SPACE_BANDWIDTH, epsilon=EPSILON, implementation=s)
        for s in (ProlateImplementation.NAIVE, ProlateImplementation.TRIDIAGONAL)
    )
    assert naive.size == tridiagonal.size
    np.testing.assert_allclose(tridiagonal.mu, naive.mu, atol=1e-14)
    np.testing.assert_allclose(tridiagonal.zernike, naive.zernike, atol=1e-7)


#: Orders at which each ``mu`` strategy is checked against the Nystrom values.
#: ``ORIGIN_RATIO``'s leading-coefficient sum cancels at high order (``|c mu|`` off
#: by 5e-10 to 4.6e-7 at ``n = 30``, depending on the platform's BLAS), so it is
#: checked only where it is stable.
_NYSTROM_CASES = [
    pytest.param(order, mu, id=f"{order}-{mu.name}")
    for mu in MuImplementation
    for order in _NYSTROM["inputs"]["orders"]
    if mu is not MuImplementation.ORIGIN_RATIO or order <= 10
]


@pytest.mark.parametrize(("order", "mu"), _NYSTROM_CASES)
def test_singular_values_match_the_stored_nystrom_reference(order, mu):
    """``|c mu|`` matches the independent Nystrom values above their floor."""
    space_bandwidth = _NYSTROM["inputs"]["space_bandwidth"]
    expected = np.array(_NYSTROM["values"][str(order)])
    computed = prolates(
        order, space_bandwidth, epsilon=_NYSTROM["inputs"]["floor"] / 10, mu=mu
    )
    actual = np.sort(np.abs(space_bandwidth * computed.mu))[::-1][: expected.size]
    np.testing.assert_allclose(actual, expected, atol=1e-13)
