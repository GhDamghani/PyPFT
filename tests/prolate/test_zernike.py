"""Tests for the Zernike radial basis, over every ``ZernikeImplementation``."""

import numpy as np
import pytest
from scipy.special import jv, roots_jacobi

from pypft.prolate import ZernikeImplementation, noll_vector, zernike_radial

from ..strategies import over_strategies

ORDERS = (0, 1, 5, 30)
SIZE = 40
#: Gauss-Jacobi nodes: exact for every product of two of the ``SIZE`` terms.
QUADRATURE_NODES = 2 * SIZE + 2


def _gauss_disk(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes ``u`` and weights for ``int_0^1 u^(2n) p(u^2) u du``, ``p`` polynomial.

    With ``x = 2u^2 - 1``, ``u^(2n) u du = ((1 + x) / 2)^n dx / 4``; the weights
    absorb ``u^(2n)``, so the caller divides it out of ``Q^n_m``.
    """
    x, w = roots_jacobi(QUADRATURE_NODES, 0.0, float(order))
    return np.sqrt((x + 1.0) / 2.0), w / 2.0 ** (order + 2)


@over_strategies(ZernikeImplementation)
@pytest.mark.parametrize("order", ORDERS)
def test_zernike_radial_is_orthonormal(order, implementation):
    """``int_0^1 Q^n_j Q^n_m u du = delta_jm`` by Gauss-Jacobi quadrature."""
    u, w = _gauss_disk(order=order)
    q = zernike_radial(order, SIZE, u, implementation=implementation) / u**order
    gram = (q * w) @ q.T
    np.testing.assert_allclose(gram, np.eye(SIZE), atol=1e-12)


@pytest.mark.parametrize("order", ORDERS)
def test_zernike_strategies_agree(order):
    """``RECURRENCE`` reproduces ``NAIVE``'s explicit Jacobi polynomials."""
    u = np.linspace(start=0.0, stop=1.0, num=101)
    naive = zernike_radial(order, SIZE, u, implementation=ZernikeImplementation.NAIVE)
    recurrence = zernike_radial(
        order, SIZE, u, implementation=ZernikeImplementation.RECURRENCE
    )
    np.testing.assert_allclose(recurrence, naive, rtol=1e-11, atol=1e-11)


@over_strategies(ZernikeImplementation)
def test_zernike_radial_is_one_scaled_at_the_rim(implementation):
    """``R^n_{n+2m}(1) = 1``, so ``Q^n_m(1) = sqrt(2(n + 2m + 1))``."""
    values = zernike_radial(7, SIZE, np.array([1.0]), implementation=implementation)
    expected = np.sqrt(2.0 * (7 + 2 * np.arange(SIZE) + 1))
    np.testing.assert_allclose(values[:, 0], expected, rtol=1e-12)


def test_zernike_radial_uses_the_absolute_order():
    """A negative order evaluates the ``|n|`` basis."""
    u = np.linspace(start=0.0, stop=1.0, num=11)
    np.testing.assert_array_equal(zernike_radial(-3, 5, u), zernike_radial(3, 5, u))


@pytest.mark.parametrize("order", (0, 4))
def test_noll_identity(order):
    """``int Q^n_m J_n(x u) u du = noll_m J_{n+2m+1}(x) / x`` at one ``x``."""
    x = 7.3
    # J_n(x u) is not polynomial: many Gauss-Legendre nodes instead of Gauss-Jacobi.
    nodes, weights = np.polynomial.legendre.leggauss(400)
    u = (nodes + 1.0) / 2.0
    size = 6
    integral = (zernike_radial(order, size, u) * jv(order, x * u) * u) @ weights / 2.0
    expected = noll_vector(order, size) * jv(order + 2 * np.arange(size) + 1, x) / x
    np.testing.assert_allclose(integral, expected, atol=1e-14)


def test_zernike_radial_rejects_a_negative_size():
    """``size`` must be non-negative."""
    with pytest.raises(ValueError):
        zernike_radial(0, -1, np.zeros(3))


def test_zernike_radial_rejects_an_unknown_implementation():
    """``implementation`` must be a ``ZernikeImplementation``."""
    with pytest.raises(TypeError):
        zernike_radial(0, 3, np.zeros(3), implementation="NAIVE")  # type: ignore[arg-type]
