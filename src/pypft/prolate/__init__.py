"""The prolate method's core: Zernike radials and disk prolate families.

The prolate polar Fourier transform expands uniform polar k-space in Slepian's
generalized prolate spheroidal functions of the disk. This package holds its
building blocks: the orthonormal Zernike radial basis (``zernike_radial``) and the
prolates of one harmonic order (``prolate_family``), each with selectable
strategies (``ZernikeImplementation``, ``FamilyImplementation``,
``MuImplementation``).
"""

from enum import Enum, auto
from functools import lru_cache

import numpy as np

from pypft.utils.validators import (
    EnumValidator,
    FloatValidator,
    IntValidator,
    NumpyValidator,
)

from ._family import (
    BaseFamily,
    BaseMu,
    LeastSquaresMu,
    NystromFamily,
    OriginRatioMu,
    ProlateFamily,
    TridiagonalFamily,
    zernike_terms,
)
from ._zernike import BaseZernike, NaiveZernike, RecurrenceZernike, noll_vector

__all__ = [
    "DEFAULT_EPSILON",
    "DEFAULT_FAMILY_IMPLEMENTATION",
    "DEFAULT_MU_IMPLEMENTATION",
    "DEFAULT_ZERNIKE_IMPLEMENTATION",
    "FAMILY_CACHE_MAXSIZE",
    "FamilyImplementation",
    "MuImplementation",
    "ProlateFamily",
    "ZernikeImplementation",
    "noll_vector",
    "prolate_family",
    "zernike_radial",
    "zernike_terms",
]

#: Prolates whose image amplitude ``sqrt(lambda) = |c mu|`` falls below this are
#: dropped: an object inside the disk has ``|a_nk| <= sqrt(lambda_nk) ||f||``.
DEFAULT_EPSILON = 1e-12
#: Families kept by ``prolate_family``'s cache, keyed by all its arguments.
FAMILY_CACHE_MAXSIZE = 4096


class ZernikeImplementation(Enum):
    """Selectable strategies for evaluating the Zernike radial basis."""

    NAIVE = auto()
    RECURRENCE = auto()


class FamilyImplementation(Enum):
    """Selectable strategies for computing one order's prolates."""

    NAIVE = auto()
    TRIDIAGONAL = auto()


class MuImplementation(Enum):
    """Selectable strategies for the finite Hankel eigenvalues ``mu``."""

    NAIVE = auto()
    ORIGIN_RATIO = auto()


_ZERNIKE: dict[ZernikeImplementation, type[BaseZernike]] = {
    ZernikeImplementation.NAIVE: NaiveZernike,
    ZernikeImplementation.RECURRENCE: RecurrenceZernike,
}
_FAMILY: dict[FamilyImplementation, type[BaseFamily]] = {
    FamilyImplementation.NAIVE: NystromFamily,
    FamilyImplementation.TRIDIAGONAL: TridiagonalFamily,
}
_MU: dict[MuImplementation, type[BaseMu]] = {
    MuImplementation.NAIVE: LeastSquaresMu,
    MuImplementation.ORIGIN_RATIO: OriginRatioMu,
}

DEFAULT_ZERNIKE_IMPLEMENTATION = ZernikeImplementation.RECURRENCE
"""Picked by ``benchmarks/run_prolate_benchmarks.py``: 260 terms of order 20 at 512
radii take 1.2 ms against ``NAIVE``'s 75 ms, agreeing to 1e-11."""

DEFAULT_FAMILY_IMPLEMENTATION = FamilyImplementation.TRIDIAGONAL
"""The only strategy accurate for every prolate kept, and the fastest: order 10 at
``c = 40`` takes 1.4 ms against ``NAIVE``'s 52 ms (``c = 500``: 18 ms, which
``NAIVE``'s fixed nodes do not resolve). ``NAIVE`` (Nystrom) loses the prolates
whose ``|c mu|`` nears rounding, and its eigenvectors are not unique where
concentrations agree to rounding (``c = 40``, ``n = 0``); it is the reference."""

DEFAULT_MU_IMPLEMENTATION = MuImplementation.NAIVE
"""The least-squares ratio: ``ORIGIN_RATIO`` is faster but loses accuracy at high
order (``|c mu|`` off by 1.1e-9 at ``n = 40, c = 40`` against the Nystrom
reference, where the least-squares ratio agrees to 2.8e-14), because the ``x^n``
coefficient of ``phi`` is an alternating sum of growing binomials. It is 50-130
times faster (order 10: 24 us vs 1.2 ms at ``c = 40``, 0.11 ms vs 15 ms at
``c = 500``), a small share of a family, so accuracy decides."""


def zernike_radial(
    order: int,
    size: int,
    u: np.ndarray,
    *,
    implementation: ZernikeImplementation = DEFAULT_ZERNIKE_IMPLEMENTATION,
) -> np.ndarray:
    """Evaluate ``Q^n_m(u)``, ``m = 0 .. size - 1``, orthonormal in ``L2(u du)``.

    :param order: The Zernike order ``n`` (its absolute value is used).
    :type order: int
    :param size: The number of terms.
    :type size: int
    :param u: Radii in ``[0, 1]``.
    :type u: np.ndarray
    :param implementation: The evaluation strategy.
    :type implementation: ZernikeImplementation
    :returns: The values, shape ``(size,) + u.shape``.
    :rtype: np.ndarray
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument has an invalid value.

    """
    IntValidator.type_is_int(value=order)
    IntValidator.type_is_int(value=size)
    IntValidator.value_is_non_negative(value=size)
    NumpyValidator.type_is_ndarray(value=u)
    EnumValidator.type_is_enum(value=implementation)
    EnumValidator.value_is_enum_member(
        value=implementation, enum_class=ZernikeImplementation
    )
    return _ZERNIKE[implementation].evaluate(
        order=abs(order), size=size, u=u.astype(float)
    )


@lru_cache(maxsize=FAMILY_CACHE_MAXSIZE)
def _cached_family(
    order: int,
    bandwidth: float,
    epsilon: float,
    implementation: FamilyImplementation,
    mu: MuImplementation,
) -> ProlateFamily:
    return _FAMILY[implementation].compute(
        order=order, bandwidth=bandwidth, epsilon=epsilon, mu=_MU[mu]
    )


def prolate_family(
    order: int,
    bandwidth: float,
    *,
    epsilon: float = DEFAULT_EPSILON,
    implementation: FamilyImplementation = DEFAULT_FAMILY_IMPLEMENTATION,
    mu: MuImplementation = DEFAULT_MU_IMPLEMENTATION,
) -> ProlateFamily:
    """Compute the order-``|n|`` disk prolates with ``|c mu| >= epsilon``.

    Cached by every argument: a family depends on nothing else.

    :param order: The harmonic order ``n`` (its absolute value is used).
    :type order: int
    :param bandwidth: The bandwidth ``c > 0`` (k-space disk radius times object
        radius, in radians).
    :type bandwidth: float
    :param epsilon: The smallest image amplitude ``sqrt(lambda)`` kept.
    :type epsilon: float
    :param implementation: The family strategy.
    :type implementation: FamilyImplementation
    :param mu: The ``mu`` strategy of the tridiagonal family.
    :type mu: MuImplementation
    :returns: The family; empty (``size == 0``) when no prolate reaches
        ``epsilon``.
    :rtype: ProlateFamily
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument has an invalid value, or the kept
        prolates need more Zernike terms than computed.

    """
    IntValidator.type_is_int(value=order)
    FloatValidator.type_is_float(value=bandwidth)
    FloatValidator.value_is_positive(value=bandwidth)
    FloatValidator.type_is_float(value=epsilon)
    FloatValidator.value_is_positive(value=epsilon)
    EnumValidator.type_is_enum(value=implementation)
    EnumValidator.value_is_enum_member(
        value=implementation, enum_class=FamilyImplementation
    )
    EnumValidator.type_is_enum(value=mu)
    EnumValidator.value_is_enum_member(value=mu, enum_class=MuImplementation)
    return _cached_family(
        order=abs(order),
        bandwidth=float(bandwidth),
        epsilon=float(epsilon),
        implementation=implementation,
        mu=mu,
    )
