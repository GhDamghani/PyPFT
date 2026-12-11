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

import numpy as np

from pypft.utils.validators import (
    EnumValidator,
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
    DEFAULT_EPSILON,
    DEFAULT_MU_IMPLEMENTATION,
    DEFAULT_PROLATE_IMPLEMENTATION,
    PROLATE_CACHE_MAXSIZE,
    MuImplementation,
    ProlateImplementation,
    Prolates,
    prolates,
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


class ZernikeImplementation(Enum):
    """Selectable strategies for evaluating the Zernike radial basis."""

    NAIVE = auto()
    RECURRENCE = auto()


_ZERNIKE: dict[ZernikeImplementation, type[BaseZernike]] = {
    ZernikeImplementation.NAIVE: NaiveZernike,
    ZernikeImplementation.RECURRENCE: RecurrenceZernike,
}
DEFAULT_ZERNIKE_IMPLEMENTATION = ZernikeImplementation.RECURRENCE
"""Picked by ``benchmarks/run_prolate_benchmarks.py``: 260 terms of order 20 at 512
radii take 1.2 ms against ``NAIVE``'s 75 ms, agreeing to 1e-11."""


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
