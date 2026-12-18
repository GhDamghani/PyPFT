"""The orthonormal Zernike radial basis of the unit disk.

``Q^n_m(u) = sqrt(2(n + 2m + 1)) R^n_{n+2m}(u)``, ``m = 0, 1, ...``, is orthonormal
in ``L2(u du)`` on ``[0, 1]``, with ``R^n_{n+2m}(u) = u^n P^(0, n)_m(2u^2 - 1)`` the
Zernike radial polynomial (``P^(0, n)_m`` a Jacobi polynomial, ``R(1) = 1``). Two
strategies evaluate it: ``NAIVE`` calls ``scipy.special.eval_jacobi`` per term, and
``RECURRENCE`` runs the orthonormal Jacobi three-term recurrence in ``x = 2u^2 - 1``
(a polynomial recurrence, stable, unlike a Bessel order recurrence).

Noll's identity gives the finite Hankel transform of every term in closed form:
``int_0^1 Q^n_m(u) J_n(x u) u du = sqrt(2(n + 2m + 1)) (-1)^m J_{n+2m+1}(x) / x``;
``noll_vector`` holds the factor ``sqrt(2(n + 2m + 1)) (-1)^m``.
"""

from abc import ABC, abstractmethod

import numpy as np
from scipy.special import eval_jacobi


def _degrees(order: int, size: int) -> np.ndarray:
    """Return the degrees ``n + 2m`` of the first ``size`` order-``n`` terms."""
    return order + 2 * np.arange(size)


def jacobi_recurrence(order: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the orthonormal ``P^(0, n)`` recurrence coefficients.

    ``x p_m = o_m p_{m+1} + d_m p_m + o_{m-1} p_{m-1}``, which is also the Jacobi
    matrix of multiplication by ``x = 2u^2 - 1`` in the ``Q^n_m`` basis.

    :param order: The Zernike order ``n >= 0``.
    :type order: int
    :param size: The number of terms.
    :type size: int
    :returns: The diagonal ``d`` (length ``size``) and the off-diagonal ``o``
        (length ``size - 1``).
    :rtype: tuple[np.ndarray, np.ndarray]

    """
    degree = _degrees(order=order, size=size).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        diagonal = np.where(degree == 0, 0.0, order * order / (degree * (degree + 2.0)))
    m = np.arange(1, size, dtype=float)
    degree_next = degree[1:]
    off_diagonal = (
        2.0 * m * (m + order) / (degree_next * np.sqrt(degree_next * degree_next - 1.0))
    )
    return diagonal, off_diagonal


def noll_vector(order: int, size: int) -> np.ndarray:
    """Noll's factor ``sqrt(2(n + 2m + 1)) (-1)^m`` of the first ``size`` terms.

    :param order: The Zernike order ``n >= 0``.
    :type order: int
    :param size: The number of terms.
    :type size: int
    :returns: The factors, length ``size``.
    :rtype: np.ndarray

    """
    degree = _degrees(order=order, size=size)
    return np.sqrt(2.0 * (degree + 1)) * (-1.0) ** np.arange(size)


class BaseZernike(ABC):
    """A strategy evaluating ``Q^n_m``; classmethods only, never instantiated."""

    @classmethod
    @abstractmethod
    def evaluate(cls, order: int, size: int, u: np.ndarray) -> np.ndarray:
        """``Q^n_m(u)`` for ``m = 0 .. size - 1``, shape ``(size,) + u.shape``.

        :param order: The Zernike order ``n >= 0``.
        :type order: int
        :param size: The number of terms.
        :type size: int
        :param u: Radii in ``[0, 1]``.
        :type u: np.ndarray
        :returns: The basis values.
        :rtype: np.ndarray

        """


class NaiveZernike(BaseZernike):
    """``sqrt(2(n + 2m + 1)) u^n P^(0, n)_m(2u^2 - 1)`` by ``eval_jacobi``."""

    @classmethod
    def evaluate(cls, order: int, size: int, u: np.ndarray) -> np.ndarray:
        """See ``BaseZernike.evaluate``."""
        m = np.arange(size).reshape((size,) + (1,) * u.ndim)
        degree = order + 2 * m
        jacobi = eval_jacobi(m, 0.0, float(order), 2.0 * u * u - 1.0)
        return np.sqrt(2.0 * (degree + 1)) * u**order * jacobi


class RecurrenceZernike(BaseZernike):
    """The orthonormal Jacobi three-term recurrence in ``x = 2u^2 - 1``."""

    @classmethod
    def evaluate(cls, order: int, size: int, u: np.ndarray) -> np.ndarray:
        """See ``BaseZernike.evaluate``."""
        diagonal, off_diagonal = jacobi_recurrence(order=order, size=size)
        x = 2.0 * u * u - 1.0
        values = np.empty((size,) + u.shape)
        if size == 0:
            return values
        values[0] = np.sqrt(2.0 * (order + 1)) * u**order
        if size > 1:
            values[1] = (x - diagonal[0]) * values[0] / off_diagonal[0]
        for m in range(1, size - 1):
            values[m + 1] = (
                (x - diagonal[m]) * values[m] - off_diagonal[m - 1] * values[m - 1]
            ) / off_diagonal[m]
        return values
