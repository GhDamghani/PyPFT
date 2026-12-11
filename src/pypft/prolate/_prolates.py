"""The disk prolates of one harmonic order, as Zernike series.

The order-``n`` prolates for space-bandwidth number ``c`` are the eigenfunctions
``phi_nk`` of the finite Hankel operator
``(H phi)(x) = int_0^1 J_n(c x u) phi(u) u du = mu phi(x)``,
orthonormal in ``L2(u du)`` on ``[0, 1]``; ``lambda_nk = c^2 mu_nk^2`` is the
fraction of the image function's energy inside the object disk. Each ``phi_nk`` is
stored as its coefficients in the orthonormal Zernike radial basis ``Q^n_m``.

Prolate strategies:

- ``TRIDIAGONAL``: Slepian's commuting differential operator is tridiagonal in the
  ``Q^n_m`` basis, so its eigenvectors (``scipy.linalg.eigh_tridiagonal``) are the
  prolates, every one to rounding however small its ``mu``.
- ``NAIVE``: a Nystrom discretization of ``H`` on Gauss-Legendre nodes and ``eigh``,
  then a quadrature projection onto ``Q^n_m``. Prolates whose ``|c mu|`` falls near
  rounding are lost, so it is accurate only for small ``c`` and a loose
  ``epsilon``; it is the most literal transcription and the reference for the
  others, never the default.

``mu`` strategies, for the tridiagonal prolates (the Nystrom prolates have ``mu`` as its
eigenvalues):

- ``NAIVE``: the least-squares ratio of ``H phi_k`` (Noll's identity) to
  ``phi_k`` at ``MU_FIT_POINTS`` radii in ``[MU_FIT_START, 1]``.
- ``ORIGIN_RATIO``: the ratio of the two sides' leading ``x^n`` coefficients at
  ``x = 0``, in closed form: only the ``m = 0`` Bessel term of ``H phi_k`` reaches
  ``x^n``.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.special import gammaln, jv, roots_legendre

from pypft.utils.validators import EnumValidator, FloatValidator, IntValidator

from ._zernike import RecurrenceZernike, jacobi_recurrence, noll_vector

#: Zernike terms kept beyond the transition degree ``c``: a band-limited
#: function's Zernike coefficients fall super-exponentially past it.
ZERNIKE_MARGIN = 40
#: The prolates may use at most this many fewer terms than it computed, so that every
#: kept prolate is resolved by at least this many terms beyond it.
ZERNIKE_RESERVE = ZERNIKE_MARGIN // 2
#: Radii of ``mu``'s least-squares fit: ``MU_FIT_POINTS`` from ``MU_FIT_START``
#: to 1, away from the origin where both sides vanish like ``x^n``.
MU_FIT_START = 0.3
MU_FIT_POINTS = 15
#: Gauss-Legendre nodes of the Nystrom discretization.
NYSTROM_NODES = 240
#: Nystrom prolates with ``|c mu|`` above this are ordered by their sign changes.
NYSTROM_ORDER_BY_ZEROS = 1e-3
#: Values below this fraction of the largest are ignored when counting sign changes.
SIGN_FLOOR = 1e-8


@dataclass(frozen=True, eq=False)
class Prolates:
    """The order-``n`` disk prolates for space-bandwidth number ``c``, in Zernike terms.

    :ivar order: The harmonic order ``n >= 0``.
    :ivar space_bandwidth: The space-bandwidth number ``c > 0``.
    :ivar zernike: ``(M, K)``; column ``k`` holds ``phi_nk``'s coefficients in
        ``Q^n_0 .. Q^n_{M-1}``, its largest-magnitude entry positive.
    :ivar mu: ``(K,)``, the eigenvalues of the finite Hankel operator, in
        decreasing magnitude.
    """

    order: int
    space_bandwidth: float
    zernike: np.ndarray
    mu: np.ndarray

    @property
    def size(self) -> int:
        """The number of prolates ``K``.

        :rtype: int
        """
        return self.zernike.shape[1]

    @property
    def concentration(self) -> np.ndarray:
        """``lambda_k = c^2 mu_k^2``, the energy fraction inside the object disk.

        :rtype: np.ndarray
        """
        return self.space_bandwidth**2 * self.mu**2

    def evaluate(self, u: np.ndarray) -> np.ndarray:
        """``phi_nk(u)`` for ``0 <= u <= 1``, shape ``u.shape + (K,)``.

        :param u: Radii in ``[0, 1]``.
        :type u: np.ndarray
        :returns: The prolate values.
        :rtype: np.ndarray

        """
        basis = RecurrenceZernike.evaluate(
            order=self.order, size=self.zernike.shape[0], u=u
        )
        return np.moveaxis(np.tensordot(self.zernike, basis, axes=(0, 0)), 0, -1)


def zernike_terms(order: int, space_bandwidth: float) -> int:
    """Count the Zernike terms ``M`` of the order-``n`` prolates (degree past ``c``).

    :param order: The harmonic order ``n >= 0``.
    :type order: int
    :param space_bandwidth: The space-bandwidth number ``c``.
    :type space_bandwidth: float
    :returns: ``max(ZERNIKE_MARGIN, ceil((c - n) / 2) + ZERNIKE_MARGIN)``.
    :rtype: int

    """
    return max(
        ZERNIKE_MARGIN, int(np.ceil((space_bandwidth - order) / 2)) + ZERNIKE_MARGIN
    )


def _positive_largest(vectors: np.ndarray) -> np.ndarray:
    """Flip each column so its largest-magnitude entry is positive."""
    columns = np.arange(vectors.shape[1])
    largest = vectors[np.argmax(np.abs(vectors), axis=0), columns]
    return vectors * np.sign(largest)[None, :]


def _sign_changes(values: np.ndarray) -> int:
    """Count the sign changes of ``values``, ignoring negligible entries.

    Entries below ``SIGN_FLOOR`` of the largest magnitude are ignored.
    """
    significant = values[np.abs(values) > SIGN_FLOOR * np.max(np.abs(values))]
    return int(np.count_nonzero(np.diff(np.sign(significant))))


def _kept(mu: np.ndarray, space_bandwidth: float, epsilon: float) -> int:
    """Count the prolates before the first ``|c mu|`` below ``epsilon``."""
    below = np.flatnonzero(np.abs(space_bandwidth * mu) < epsilon)
    return int(below[0]) if below.size else mu.size


# ==================================================================================
# mu strategies
# ==================================================================================


class BaseMu(ABC):
    """A strategy computing ``mu`` of tridiagonal eigenvectors."""

    @classmethod
    @abstractmethod
    def compute(
        cls, order: int, space_bandwidth: float, zernike: np.ndarray
    ) -> np.ndarray:
        """``mu_k`` of the prolates whose Zernike coefficients are ``zernike``.

        :param order: The harmonic order ``n >= 0``.
        :type order: int
        :param space_bandwidth: The space-bandwidth number ``c``.
        :type space_bandwidth: float
        :param zernike: ``(M, K)`` Zernike coefficients, one prolate per column.
        :type zernike: np.ndarray
        :returns: ``(K,)`` eigenvalues of the finite Hankel operator.
        :rtype: np.ndarray

        """


class LeastSquaresMu(BaseMu):
    """The least-squares ratio of ``H phi_k`` to ``phi_k`` at fixed radii."""

    @classmethod
    def compute(
        cls, order: int, space_bandwidth: float, zernike: np.ndarray
    ) -> np.ndarray:
        """See ``BaseMu.compute``."""
        size = zernike.shape[0]
        x = np.linspace(start=MU_FIT_START, stop=1.0, num=MU_FIT_POINTS)
        degree = order + 2 * np.arange(size)
        cx = space_bandwidth * x[None, :]
        hankel_basis = (
            noll_vector(order=order, size=size)[:, None]
            * jv(degree[:, None] + 1, cx)
            / cx
        )
        hankel = zernike.T @ hankel_basis
        prolate = zernike.T @ RecurrenceZernike.evaluate(order=order, size=size, u=x)
        return (hankel * prolate).sum(axis=1) / (prolate * prolate).sum(axis=1)


class OriginRatioMu(BaseMu):
    """The ratio of ``H phi_k``'s and ``phi_k``'s ``x^n`` coefficients."""

    @classmethod
    def compute(
        cls, order: int, space_bandwidth: float, zernike: np.ndarray
    ) -> np.ndarray:
        """See ``BaseMu.compute``."""
        size = zernike.shape[0]
        m = np.arange(size)
        # x^n coefficient of Q^n_m: sqrt(2(n+2m+1)) (-1)^m binom(n+m, m).
        lowest = noll_vector(order=order, size=size) * np.exp(
            gammaln(order + m + 1) - gammaln(m + 1) - gammaln(order + 1)
        )
        # x^n coefficient of J_{n+1}(c x) / (c x): (c/2)^(n+1) / (c (n+1)!).
        bessel = np.exp(
            (order + 1) * np.log(space_bandwidth / 2)
            - np.log(space_bandwidth)
            - gammaln(order + 2)
        )
        hankel = noll_vector(order=order, size=1)[0] * bessel * zernike[0]
        return hankel / (lowest @ zernike)


# ==================================================================================
# Prolate strategies
# ==================================================================================


class BaseProlates(ABC):
    """A strategy computing one order's prolates; classmethods only."""

    @classmethod
    @abstractmethod
    def compute(
        cls, order: int, space_bandwidth: float, epsilon: float, mu: type[BaseMu]
    ) -> Prolates:
        """Compute the order-``n`` prolates with ``|c mu| >= epsilon``.

        :param order: The harmonic order ``n >= 0``.
        :type order: int
        :param space_bandwidth: The space-bandwidth number ``c > 0``.
        :type space_bandwidth: float
        :param epsilon: The smallest image amplitude ``sqrt(lambda)`` kept.
        :type epsilon: float
        :param mu: The ``mu`` strategy, where the strategy uses one.
        :type mu: type[BaseMu]
        :returns: The prolates.
        :rtype: Prolates
        :raises ValueError: If the kept prolates need more Zernike terms.

        """


def _check_resolved(order: int, space_bandwidth: float, kept: int, size: int) -> None:
    """Raise unless ``kept`` prolates leave ``ZERNIKE_RESERVE`` spare terms."""
    if kept > size - ZERNIKE_RESERVE:
        raise ValueError(
            f"order {order}, space-bandwidth number {space_bandwidth}: {kept} "
            f"prolates need more than "
            f"{size} Zernike terms"
        )


class TridiagonalProlates(BaseProlates):
    """Eigenvectors of Slepian's differential operator in the Zernike basis.

    ``-D = diag(l(l + 2)) + c^2 (I + J) / 2``, ``l = n + 2m`` and ``J`` the Jacobi
    matrix of ``2u^2 - 1``; ascending eigenvalues are decreasing concentration.
    """

    @classmethod
    def compute(
        cls, order: int, space_bandwidth: float, epsilon: float, mu: type[BaseMu]
    ) -> Prolates:
        """See ``BaseProlates.compute``."""
        size = zernike_terms(order=order, space_bandwidth=space_bandwidth)
        diagonal, off_diagonal = jacobi_recurrence(order=order, size=size)
        degree = order + 2 * np.arange(size, dtype=float)
        c2 = space_bandwidth * space_bandwidth
        _, vectors = eigh_tridiagonal(
            d=degree * (degree + 2.0) + c2 * (1.0 + diagonal) / 2.0,
            e=c2 * off_diagonal / 2.0,
        )
        vectors = _positive_largest(vectors=vectors)
        values = mu.compute(
            order=order, space_bandwidth=space_bandwidth, zernike=vectors
        )
        kept = _kept(mu=values, space_bandwidth=space_bandwidth, epsilon=epsilon)
        _check_resolved(
            order=order, space_bandwidth=space_bandwidth, kept=kept, size=size
        )
        return Prolates(
            order=order,
            space_bandwidth=space_bandwidth,
            zernike=vectors[:, :kept],
            mu=values[:kept],
        )


class NystromProlates(BaseProlates):
    """``eigh`` of the finite Hankel operator on Gauss-Legendre nodes."""

    @classmethod
    def compute(
        cls, order: int, space_bandwidth: float, epsilon: float, mu: type[BaseMu]
    ) -> Prolates:
        """See ``BaseProlates.compute``; ``mu`` is unused (the eigenvalues are)."""
        nodes, weights = roots_legendre(NYSTROM_NODES)
        u = (nodes + 1.0) / 2.0
        root = np.sqrt(weights / 2.0 * u)
        kernel = (
            root[:, None] * jv(order, space_bandwidth * np.outer(u, u)) * root[None, :]
        )
        values, vectors = eigh(kernel)
        size = zernike_terms(order=order, space_bandwidth=space_bandwidth)
        basis = RecurrenceZernike.evaluate(order=order, size=size, u=u)
        # phi(u_j) = v_j / root_j, projected with weights root_j^2.
        zernike = _positive_largest(vectors=(basis * root[None, :]) @ vectors)
        # phi_nk has k sign changes in (0, 1) (Sturm-Liouville), which orders the
        # concentrated prolates whose |mu| agree to rounding; magnitude orders
        # the rest, whose sign changes the discretization no longer resolves.
        rank = np.full(values.shape, float(NYSTROM_NODES)) - np.abs(values)
        resolved = np.abs(space_bandwidth * values) > NYSTROM_ORDER_BY_ZEROS
        rank[resolved] = [
            _sign_changes(values=column) for column in (zernike[:, resolved].T @ basis)
        ]
        by_rank = np.argsort(rank, kind="stable")
        values, zernike = values[by_rank], zernike[:, by_rank]
        kept = _kept(mu=values, space_bandwidth=space_bandwidth, epsilon=epsilon)
        _check_resolved(
            order=order, space_bandwidth=space_bandwidth, kept=kept, size=size
        )
        return Prolates(
            order=order,
            space_bandwidth=space_bandwidth,
            zernike=zernike[:, :kept],
            mu=values[:kept],
        )


#: Prolates whose image amplitude ``sqrt(lambda) = |c mu|`` falls below this are
#: dropped: an object inside the disk has ``|a_nk| <= sqrt(lambda_nk) ||f||``.
DEFAULT_EPSILON = 1e-12
#: Results kept by ``prolates``'s cache, keyed by all its arguments.
PROLATE_CACHE_MAXSIZE = 4096


class ProlateImplementation(Enum):
    """Selectable strategies for computing one order's prolates."""

    NAIVE = auto()
    TRIDIAGONAL = auto()


class MuImplementation(Enum):
    """Selectable strategies for the finite Hankel eigenvalues ``mu``."""

    NAIVE = auto()
    ORIGIN_RATIO = auto()


_PROLATES: dict[ProlateImplementation, type[BaseProlates]] = {
    ProlateImplementation.NAIVE: NystromProlates,
    ProlateImplementation.TRIDIAGONAL: TridiagonalProlates,
}
_MU: dict[MuImplementation, type[BaseMu]] = {
    MuImplementation.NAIVE: LeastSquaresMu,
    MuImplementation.ORIGIN_RATIO: OriginRatioMu,
}

DEFAULT_PROLATE_IMPLEMENTATION = ProlateImplementation.TRIDIAGONAL
"""The only strategy accurate for every prolate kept, and the fastest: order 10 at
``c = 40`` takes 1.4 ms against ``NAIVE``'s 52 ms (``c = 500``: 18 ms, which
``NAIVE``'s fixed nodes do not resolve). ``NAIVE`` (Nystrom) loses the prolates
whose ``|c mu|`` nears rounding, and its eigenvectors are not unique where
concentrations agree to rounding (``c = 40``, ``n = 0``); it is the reference."""

DEFAULT_MU_IMPLEMENTATION = MuImplementation.NAIVE
"""The least-squares ratio, picked for accuracy.

``ORIGIN_RATIO`` loses accuracy at high order: ``|c mu|`` is off by up to 4.6e-7
at ``n = 30, c = 40`` against the Nystrom reference, depending on the platform's
BLAS, where the least-squares ratio agrees to 2.8e-14, because the ``x^n``
coefficient of ``phi`` is an alternating sum of growing binomials. It is 50-130
times faster (order 10: 24 us vs 1.2 ms at ``c = 40``, 0.11 ms vs 15 ms at
``c = 500``), a small share of computing the prolates."""


@lru_cache(maxsize=PROLATE_CACHE_MAXSIZE)
def _cached_prolates(
    order: int,
    space_bandwidth: float,
    epsilon: float,
    implementation: ProlateImplementation,
    mu: MuImplementation,
) -> Prolates:
    return _PROLATES[implementation].compute(
        order=order, space_bandwidth=space_bandwidth, epsilon=epsilon, mu=_MU[mu]
    )


def prolates(
    order: int,
    space_bandwidth: float,
    *,
    epsilon: float = DEFAULT_EPSILON,
    implementation: ProlateImplementation = DEFAULT_PROLATE_IMPLEMENTATION,
    mu: MuImplementation = DEFAULT_MU_IMPLEMENTATION,
) -> Prolates:
    """Compute the order-``|n|`` disk prolates with ``|c mu| >= epsilon``.

    Cached by every argument: the result depends on nothing else.

    :param order: The harmonic order ``n`` (its absolute value is used).
    :type order: int
    :param space_bandwidth: The space-bandwidth number ``c > 0`` (k-space disk
        radius times object radius, in radians).
    :type space_bandwidth: float
    :param epsilon: The smallest image amplitude ``sqrt(lambda)`` kept.
    :type epsilon: float
    :param implementation: The prolate strategy.
    :type implementation: ProlateImplementation
    :param mu: The ``mu`` strategy of the tridiagonal prolates.
    :type mu: MuImplementation
    :returns: The prolates; empty (``size == 0``) when no prolate reaches
        ``epsilon``.
    :rtype: Prolates
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument has an invalid value, or the kept
        prolates need more Zernike terms than computed.

    """
    IntValidator.type_is_int(value=order)
    FloatValidator.type_is_float(value=space_bandwidth)
    FloatValidator.value_is_positive(value=space_bandwidth)
    FloatValidator.type_is_float(value=epsilon)
    FloatValidator.value_is_positive(value=epsilon)
    EnumValidator.type_is_enum(value=implementation)
    EnumValidator.value_is_enum_member(
        value=implementation, enum_class=ProlateImplementation
    )
    EnumValidator.type_is_enum(value=mu)
    EnumValidator.value_is_enum_member(value=mu, enum_class=MuImplementation)
    return _cached_prolates(
        order=abs(order),
        space_bandwidth=float(space_bandwidth),
        epsilon=float(epsilon),
        implementation=implementation,
        mu=mu,
    )
