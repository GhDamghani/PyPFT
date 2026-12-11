"""The prolate method: the prolate polar Fourier transform (PPFT).

The PPFT expands uniform polar k-space in Slepian's generalized prolate spheroidal
functions of the disk. ``ProlatePlan`` is the transform between uniform polar
k-space and a uniform polar image grid, through the prolate coefficients
(``ProlateSpectrum``), with the image also in closed form at any point; it applies
its per-harmonic matrices by a selectable strategy (``ApplyImplementation``) and
builds them by another (``BuildImplementation``), keeping large plans in the disk
cache (``pypft.cache``). Its building blocks are the orthonormal Zernike radial basis
(``zernike_radial``) and the prolates of one harmonic order (``prolates``), each with
selectable strategies (``ZernikeImplementation``, ``ProlateImplementation``,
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

from ._apply import DEFAULT_APPLY_IMPLEMENTATION, ApplyImplementation
from ._build import DEFAULT_BUILD_IMPLEMENTATION, BuildImplementation
from ._plan import (
    CONDITION_LIMIT,
    DEFAULT_IMAGE_IMPLEMENTATION,
    AngularTruncationWarning,
    ImageImplementation,
    ProlateAdequacyWarning,
    ProlatePlan,
    ProlateSpectrum,
    image_radius_factor,
    maximum_space_bandwidth,
    minimum_rings,
    minimum_spokes,
)
from ._prolates import (
    BaseMu,
    BaseProlates,
    LeastSquaresMu,
    NystromProlates,
    OriginRatioMu,
    Prolates,
    TridiagonalProlates,
    zernike_terms,
)
from ._zernike import BaseZernike, NaiveZernike, RecurrenceZernike, noll_vector

__all__ = [
    "CONDITION_LIMIT",
    "DEFAULT_APPLY_IMPLEMENTATION",
    "DEFAULT_BUILD_IMPLEMENTATION",
    "DEFAULT_IMAGE_IMPLEMENTATION",
    "DEFAULT_EPSILON",
    "DEFAULT_PROLATE_IMPLEMENTATION",
    "DEFAULT_MU_IMPLEMENTATION",
    "DEFAULT_ZERNIKE_IMPLEMENTATION",
    "PROLATE_CACHE_MAXSIZE",
    "AngularTruncationWarning",
    "ApplyImplementation",
    "BuildImplementation",
    "ImageImplementation",
    "ProlateImplementation",
    "MuImplementation",
    "ProlateAdequacyWarning",
    "ProlatePlan",
    "ProlateSpectrum",
    "Prolates",
    "ZernikeImplementation",
    "image_radius_factor",
    "maximum_space_bandwidth",
    "minimum_rings",
    "minimum_spokes",
    "noll_vector",
    "prolates",
    "zernike_radial",
    "zernike_terms",
]

#: Prolates whose image amplitude ``sqrt(lambda) = |c mu|`` falls below this are
#: dropped: an object inside the disk has ``|a_nk| <= sqrt(lambda_nk) ||f||``.
DEFAULT_EPSILON = 1e-12
#: Results kept by ``prolates``'s cache, keyed by all its arguments.
PROLATE_CACHE_MAXSIZE = 4096


class ZernikeImplementation(Enum):
    """Selectable strategies for evaluating the Zernike radial basis."""

    NAIVE = auto()
    RECURRENCE = auto()


class ProlateImplementation(Enum):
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
_PROLATES: dict[ProlateImplementation, type[BaseProlates]] = {
    ProlateImplementation.NAIVE: NystromProlates,
    ProlateImplementation.TRIDIAGONAL: TridiagonalProlates,
}
_MU: dict[MuImplementation, type[BaseMu]] = {
    MuImplementation.NAIVE: LeastSquaresMu,
    MuImplementation.ORIGIN_RATIO: OriginRatioMu,
}

DEFAULT_ZERNIKE_IMPLEMENTATION = ZernikeImplementation.RECURRENCE
"""Picked by ``benchmarks/run_prolate_benchmarks.py``: 260 terms of order 20 at 512
radii take 1.2 ms against ``NAIVE``'s 75 ms, agreeing to 1e-11."""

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
