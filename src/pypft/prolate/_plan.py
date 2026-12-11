"""The prolate polar Fourier transform: its plan and its coefficients.

A ``ProlatePlan`` fixes uniform polar k-space samples (``UniformPolarGrid``: ``N1``
rings, ``N2`` spokes), an object radius ``R`` and a truncation ``epsilon``. The model
disk is the closed disk the rings cover, ``k_max = (N1 - 1) * radius / N1``, so ring
``j`` sits at ``u_j = j / (N1 - 1)`` of it; the space-bandwidth number is
``c = k_max * R``. Harmonic ``n`` of the k-space is modelled as
``sum_k a_nk phi_|n|k(u)``, the order-``|n|`` prolates with ``|c mu| >= epsilon``,
for ``|n| <= n_c``:

- ``n_c = min(n_top, n_max, (N2 - 1) // 2)``, ``n_top`` the last order with a
  prolate;
- k-space to coefficients (analysis ``A``, ``analyze``): an angular DFT over the
  spokes, then per harmonic the weighted least-squares ring fit (weights: the
  rings' cells in ``u du``); exact on the span;
- coefficients to k-space (k-space synthesis ``S``, ``synthesize_kspace``):
  ``Phi_n a_n`` on the rings, then the inverse DFT;
- coefficients to image (image synthesis ``S'``, ``synthesize_image``), in closed
  form at any point (Noll's identity):
  ``f(r, theta) = k_max^2 / (2 pi) sum_n i^|n| e^{i n theta} sum_m xi_nm
  J_{|n|+2m+1}(k_max r) / (k_max r)``, ``xi_nm = sqrt(2(l_m + 1)) (-1)^m sum_k
  V_mk a_nk``, the exact inverse Fourier transform of the model k-space (zero past
  ``k_max``), with ``F(k) = int f(x) e^{-i k.x} dx``;
- the image on a uniform polar image grid (``N1'`` rings out to ``r_img``, ``N2' >= 2
  n_c + 1`` spokes) and back by the weighted image fit (image analysis ``A'``,
  ``analyze_image``; weights: the radii, the area element ``r dr``), exact on the
  span.

Harmonic ``n`` keeps ``K_n`` prolates; ``D = sum_n K_n`` is the model's dimension.

``kspace_from_image``/``image_from_kspace`` chain these maps, which makes the plan a
``pypft.methods.PolarFourierPlan`` between its two uniform polar grids.
"""

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import svd
from scipy.special import jv

from pypft.acquisition import RadialKSpace
from pypft.axes import (
    DEFAULT_BATCH_AXIS,
    POLAR_SAMPLE_NDIM,
    PolarAxis,
    _validate_batch_axis,
)
from pypft.dft import angular_dft, inverse_angular_dft
from pypft.methods import UniformPolarGrid
from pypft.utils.validators import (
    EnumValidator,
    FloatValidator,
    IntValidator,
    NumpyValidator,
)

from ._apply import (
    APPLY_IMPLEMENTATIONS,
    DEFAULT_APPLY_IMPLEMENTATION,
    ApplyImplementation,
    Operators,
    Side,
)
from ._prolates import Prolates
from ._zernike import noll_vector

#: A fit whose condition number exceeds this is reported as inadequate: the
#: sampling law is fitted to it.
CONDITION_LIMIT = 10.0
#: The default image grid reaches a multiple of the object radius: the poorly
#: concentrated prolates live outside it, and the image fit needs them; the smaller
#: ``epsilon``, the farther. Measured (image fit condition <= 10): 1.5 at
#: ``epsilon = 1e-3`` (at most 3.1 for ``c`` = 40 to 500), 2 at ``1e-6``, 4 at
#: ``1e-12``, linear in ``log10(epsilon)`` between, held beyond.
IMAGE_RADIUS_LOG_EPSILON = (-12.0, -6.0, -3.0)
IMAGE_RADIUS_FACTOR = (4.0, 2.0, 1.5)
#: The default image grid has this multiple of the image Nyquist count of rings
#: ``k_max r_img / pi``, and at least ``IMAGE_RING_MARGIN`` rings more than it.
IMAGE_RING_OVERSAMPLING = 1.05
IMAGE_RING_MARGIN = 3
#: The sampling law ``N1_min ~ alpha(epsilon) c / pi + beta(epsilon)``, measured at
#: these ``log10(epsilon)``, linear in ``log10(epsilon)`` between them.
SAMPLING_LAW_LOG_EPSILON = (-12.0, -6.0, -3.0)
SAMPLING_LAW_SLOPE = (4.72, 2.52, 1.48)
SAMPLING_LAW_OFFSET = (10.0, 5.0, 3.0)
#: Arguments below this use ``J_l(x) / x``'s limit at 0 (1/2 for ``l = 1``, else 0).
BESSEL_ORIGIN = 1e-12
#: Relative tolerance of the disk's edge: the last ring is inside the disk
#: however its radius rounds.
DISK_EDGE_TOLERANCE = 1e-12
#: The LAPACK SVD driver used when the default one does not converge.
SVD_FALLBACK_DRIVER = "gesvd"
#: Fewest rings and image rings: both ends of the disk must be sampled.
MINIMUM_RINGS = 2


class ProlateAdequacyWarning(UserWarning):
    """A plan's ring fit or image fit is poorly conditioned."""


class AngularTruncationWarning(UserWarning):
    """The spokes resolve fewer harmonics than the prolates need."""


# ======================================================================================
# Sampling
# ======================================================================================


def minimum_rings(space_bandwidth: float, epsilon: float) -> int:
    """Estimate the fewest rings whose every ring fit has condition at most 10.

    The sampling law ``alpha(epsilon) c / pi + beta(epsilon)``, measured for
    ``epsilon`` = 1e-3, 1e-6, 1e-12 and interpolated in ``log10(epsilon)`` between
    them (held constant beyond them).

    :param space_bandwidth: The space-bandwidth number ``c = k_max R``.
    :type space_bandwidth: float
    :param epsilon: The truncation level.
    :type epsilon: float
    :returns: The estimated ring count.
    :rtype: int
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument is not strictly positive.

    """
    FloatValidator.type_is_float(value=space_bandwidth)
    FloatValidator.value_is_positive(value=space_bandwidth)
    FloatValidator.type_is_float(value=epsilon)
    FloatValidator.value_is_positive(value=epsilon)
    slope, offset = _sampling_law(epsilon=epsilon)
    return int(np.round(slope * space_bandwidth / np.pi + offset))


def _sampling_law(epsilon: float) -> tuple[float, float]:
    """Return the sampling law's ``(alpha(epsilon), beta(epsilon))``."""
    log_epsilon = float(np.log10(epsilon))
    slope = np.interp(log_epsilon, SAMPLING_LAW_LOG_EPSILON, SAMPLING_LAW_SLOPE)
    offset = np.interp(log_epsilon, SAMPLING_LAW_LOG_EPSILON, SAMPLING_LAW_OFFSET)
    return float(slope), float(offset)


def maximum_space_bandwidth(n_radial: int, epsilon: float) -> float:
    """Return the largest space-bandwidth number ``n_radial`` rings support.

    The sampling law of ``minimum_rings`` solved for ``c``:
    ``(n_radial - beta(epsilon)) pi / alpha(epsilon)``. Divided by ``k_max``, it is
    the largest object radius the rings support.

    :param n_radial: The ring count.
    :type n_radial: int
    :param epsilon: The truncation level.
    :type epsilon: float
    :returns: The largest space-bandwidth number.
    :rtype: float
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``epsilon`` is not strictly positive, or ``n_radial``
        is not more than ``beta(epsilon)``, which supports no object.

    """
    IntValidator.type_is_int(value=n_radial)
    FloatValidator.type_is_float(value=epsilon)
    FloatValidator.value_is_positive(value=epsilon)
    slope, offset = _sampling_law(epsilon=epsilon)
    if n_radial <= offset:
        raise ValueError(
            f"n_radial must exceed {offset:.3g} at epsilon {epsilon:g}, got {n_radial}"
        )
    return float((n_radial - offset) * np.pi / slope)


def minimum_spokes(space_bandwidth: float, epsilon: float) -> int:
    """Return the fewest spokes resolving every harmonic the prolates have.

    ``2 n_top + 1``, ``n_top`` the highest order with a prolate of ``|c mu| >=
    epsilon``, found by bisection over the order.

    :param space_bandwidth: The space-bandwidth number ``c = k_max R``.
    :type space_bandwidth: float
    :param epsilon: The truncation level.
    :type epsilon: float
    :returns: The spoke count.
    :rtype: int
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument is not strictly positive, or no prolate
        reaches ``epsilon``.

    """
    from . import prolates

    FloatValidator.type_is_float(value=space_bandwidth)
    FloatValidator.value_is_positive(value=space_bandwidth)
    FloatValidator.type_is_float(value=epsilon)
    FloatValidator.value_is_positive(value=epsilon)

    def has_prolates(order: int) -> bool:
        return prolates(order, space_bandwidth, epsilon=epsilon).size > 0

    if not has_prolates(order=0):
        raise ValueError(
            f"no prolate reaches epsilon={epsilon} at space-bandwidth number "
            f"{space_bandwidth}"
        )
    low, high = 0, max(1, int(np.ceil(space_bandwidth)))
    while has_prolates(order=high):
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        if has_prolates(order=middle):
            low = middle
        else:
            high = middle
    return 2 * low + 1


def image_radius_factor(epsilon: float) -> float:
    """Return the default image grid's radius as a multiple of the object radius.

    :param epsilon: The truncation level.
    :type epsilon: float
    :returns: 1.5 at ``epsilon >= 1e-3``, 2 at ``1e-6``, 4 at ``epsilon <=
        1e-12``, linear in ``log10(epsilon)`` between.
    :rtype: float
    :raises TypeError: If ``epsilon`` is not a float.
    :raises ValueError: If ``epsilon`` is not strictly positive.

    """
    FloatValidator.type_is_float(value=epsilon)
    FloatValidator.value_is_positive(value=epsilon)
    return float(
        np.interp(np.log10(epsilon), IMAGE_RADIUS_LOG_EPSILON, IMAGE_RADIUS_FACTOR)
    )


def _ring_nodes(n_radial: int) -> np.ndarray:
    """Return the rings on the unit model disk, ``j / (n_radial - 1)``."""
    return np.arange(n_radial) / (n_radial - 1)


def _ring_weights(n_radial: int) -> np.ndarray:
    """Return each ring's cell area in ``u du``, its edges the midpoints."""
    nodes = _ring_nodes(n_radial=n_radial)
    edges = np.concatenate(([0.0], (nodes[1:] + nodes[:-1]) / 2.0, [1.0]))
    return (edges[1:] ** 2 - edges[:-1] ** 2) / 2.0


def _bessel_over_argument(orders: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Return ``J_l(x) / x``, ``(len(orders), len(x))``, a direct ``jv`` per order."""
    small = x < BESSEL_ORIGIN
    safe = np.where(small, 1.0, x)
    table = jv(orders[:, None], safe[None, :]) / safe[None, :]
    table[:, small] = np.where(orders == 1, 0.5, 0.0)[:, None]
    return table


def _column_indices(harmonic_range: np.ndarray, n_angular: int) -> np.ndarray:
    """Return the centered DFT bin of each harmonic over ``n_angular`` spokes."""
    return harmonic_range + n_angular // 2


def _weighted_fit(matrix: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ``(M^H W M)^-1 M^H W`` and the condition of ``sqrt(W) M``.

    One thin SVD ``sqrt(W) M = U S V^H`` gives both: the fit is ``V S^-1 U^H
    sqrt(W)`` and the condition ``S_0 / S_-1``. LAPACK's divide-and-conquer SVD
    (``gesdd``) can fail to converge on some builds; the slower ``gesvd`` takes over
    then.
    """
    root = np.sqrt(weights)
    weighted = root[:, None] * matrix
    try:
        left, singular, right = np.linalg.svd(weighted, full_matrices=False)
    except np.linalg.LinAlgError:
        left, singular, right = svd(
            weighted, full_matrices=False, lapack_driver=SVD_FALLBACK_DRIVER
        )
    fit = (right.conj().T / singular[None, :]) @ (left.conj().T * root[None, :])
    return fit, float(singular[0] / singular[-1])


def _type_is_uniform_polar_grid(value: UniformPolarGrid) -> None:
    """Type-validator for ``UniformPolarGrid``."""
    if not isinstance(value, UniformPolarGrid):
        raise TypeError(
            f"value must be {UniformPolarGrid.__name__}, got {type(value).__name__}"
        )


# ======================================================================================
# The plan
# ======================================================================================


@dataclass(frozen=True)
class ProlatePlan:
    """The prolate polar Fourier transform between two uniform polar grids.

    Frozen and hashable on its parameters; every derived array is built once, on
    construction. Construction warns ``AngularTruncationWarning`` when the spokes
    cut harmonics the prolates have (unless ``n_max`` already does), and
    ``ProlateAdequacyWarning`` when a ring fit or an image fit has a condition
    number above ``CONDITION_LIMIT``.

    :param kspace_layout: The uniform polar k-space samples; its ``radius`` is the
        data radius, one ring spacing past the last ring, in radians per length
        unit.
    :type kspace_layout: pypft.methods.UniformPolarGrid
    :param object_radius: ``R``: the object vanishes past it.
    :type object_radius: float
    :param epsilon: The smallest image amplitude ``sqrt(lambda) = |c mu|`` kept.
    :type epsilon: float
    :param n_max: An optional cap on the harmonics used.
    :type n_max: int | None
    :param image_grid: The image samples; by default ``2 n_c + 1`` spokes and
        ``max(ceil(IMAGE_RING_OVERSAMPLING q), ceil(q) + IMAGE_RING_MARGIN)``
        rings, ``q = k_max r_img / pi`` the image Nyquist count, out to ``r_img =
        image_radius_factor(epsilon) * R``, the last ring at ``r_img``.
    :type image_grid: pypft.methods.UniformPolarGrid | None
    :param implementation: The strategy applying the per-harmonic matrices.
    :type implementation: ApplyImplementation
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If any argument has an invalid value, no prolate reaches
        ``epsilon``, a harmonic has more prolates than rings or image rings, or the
        image grid has fewer than ``2 n_c + 1`` spokes.

    """

    kspace_layout: UniformPolarGrid
    object_radius: float
    epsilon: float
    n_max: int | None = None
    image_grid: UniformPolarGrid | None = None
    implementation: ApplyImplementation = DEFAULT_APPLY_IMPLEMENTATION
    _prolates: tuple[Prolates, ...] = field(
        init=False, repr=False, compare=False, default=()
    )
    _image_layout: Any = field(init=False, repr=False, compare=False, default=None)
    _operators: Any = field(init=False, repr=False, compare=False, default=None)
    _conditions: Any = field(init=False, repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        """Validate the parameters, then build every per-harmonic matrix."""
        _type_is_uniform_polar_grid(value=self.kspace_layout)
        IntValidator.value1_is_less_than_value2(
            value1=MINIMUM_RINGS - 1, value2=self.kspace_layout.n_radial
        )
        FloatValidator.type_is_float(value=self.object_radius)
        FloatValidator.value_is_positive(value=self.object_radius)
        FloatValidator.type_is_float(value=self.epsilon)
        FloatValidator.value_is_positive(value=self.epsilon)
        if self.n_max is not None:
            IntValidator.type_is_int(value=self.n_max)
            IntValidator.value_is_non_negative(value=self.n_max)
        if self.image_grid is not None:
            _type_is_uniform_polar_grid(value=self.image_grid)
            IntValidator.value1_is_less_than_value2(
                value1=MINIMUM_RINGS - 1, value2=self.image_grid.n_radial
            )
        EnumValidator.type_is_enum(value=self.implementation)
        EnumValidator.value_is_enum_member(
            value=self.implementation, enum_class=ApplyImplementation
        )
        orders = self._compute_prolates()
        object.__setattr__(self, "_prolates", orders)
        object.__setattr__(self, "_image_layout", self._resolve_image_layout())
        self._build_operators()

    # ----------------------------------------------------------------------------------
    # Construction
    # ----------------------------------------------------------------------------------

    def _compute_prolates(self) -> tuple[Prolates, ...]:
        """Compute the prolates of every order ``0 .. n_c``; warn on truncation."""
        from . import prolates

        resolved = (self.kspace_layout.n_angular - 1) // 2
        cap = resolved if self.n_max is None else min(self.n_max, resolved)
        orders: list[Prolates] = []
        for order in range(cap + 1):
            computed = prolates(order, self.space_bandwidth, epsilon=self.epsilon)
            if computed.size == 0:
                break
            orders.append(computed)
        if not orders:
            raise ValueError(
                f"no prolate reaches epsilon={self.epsilon} at space-bandwidth number "
                f"{self.space_bandwidth}"
            )
        cut_by_spokes = self.n_max is None or self.n_max > resolved
        if (
            len(orders) == resolved + 1
            and cut_by_spokes
            and prolates(resolved + 1, self.space_bandwidth, epsilon=self.epsilon).size
        ):
            warnings.warn(
                f"{self.kspace_layout.n_angular} spokes resolve harmonics up to "
                f"{resolved}, but the prolates reach higher orders; the harmonics "
                "past it are cut (pass n_max to cut them deliberately)",
                AngularTruncationWarning,
                stacklevel=4,
            )
        return tuple(orders)

    def _resolve_image_layout(self) -> UniformPolarGrid:
        """Return the image grid: given, validated against ``n_c``, or the default."""
        needed = 2 * self.n_c + 1
        if self.image_grid is not None:
            if self.image_grid.n_angular < needed:
                raise ValueError(
                    f"the image grid needs at least {needed} spokes for harmonics "
                    f"up to {self.n_c}, got {self.image_grid.n_angular}"
                )
            return self.image_grid
        image_radius = image_radius_factor(epsilon=self.epsilon) * self.object_radius
        nyquist = self.k_max * image_radius / np.pi
        rings = max(
            MINIMUM_RINGS,
            int(np.ceil(IMAGE_RING_OVERSAMPLING * nyquist)),
            int(np.ceil(nyquist)) + IMAGE_RING_MARGIN,
        )
        return UniformPolarGrid(
            n_radial=rings,
            n_angular=needed,
            radius=image_radius * rings / (rings - 1),
        )

    def _build_operators(self) -> None:
        """Build every per-harmonic matrix, check ranks and conditions."""
        n_radial = self.kspace_layout.n_radial
        nodes = _ring_nodes(n_radial=n_radial)
        ring_weights = _ring_weights(n_radial=n_radial)
        image_radii = self.image_layout.radii[:, 0]
        image_rings = image_radii.size
        largest_degree = max(
            computed.order + 2 * computed.zernike.shape[0]
            for computed in self._prolates
        )
        table = _bessel_over_argument(
            orders=np.arange(largest_degree + 2), x=self.k_max * image_radii
        )
        constant = self.k_max**2 / (2.0 * np.pi)
        per_order: list[tuple[np.ndarray, ...]] = []
        ring_conditions: list[float] = []
        image_conditions: list[float] = []
        for computed in self._prolates:
            if computed.size > n_radial or computed.size > image_rings:
                raise ValueError(
                    f"harmonic {computed.order} has {computed.size} prolates but "
                    f"{n_radial} rings and {image_rings} image rings; it needs at "
                    f"least {computed.size} of each"
                )
            terms = computed.zernike.shape[0]
            ring_matrix = computed.evaluate(nodes)
            degrees = computed.order + 2 * np.arange(terms) + 1
            image_matrix = (
                (1j**computed.order)
                * constant
                * (
                    table[degrees].T
                    @ (
                        noll_vector(order=computed.order, size=terms)[:, None]
                        * computed.zernike
                    )
                )
            )
            ring_fit, ring_condition = _weighted_fit(
                matrix=ring_matrix, weights=ring_weights
            )
            image_fit, image_condition = _weighted_fit(
                matrix=image_matrix, weights=image_radii
            )
            per_order.append((ring_matrix, ring_fit, image_matrix, image_fit))
            ring_conditions.append(ring_condition)
            image_conditions.append(image_condition)
        orders = np.abs(self.harmonics)
        object.__setattr__(
            self,
            "_operators",
            Operators(
                sizes=np.array([self._prolates[o].size for o in orders]),
                ring_matrices=tuple(per_order[o][0] for o in orders),
                ring_weights=ring_weights,
                ring_fits=tuple(per_order[o][1] for o in orders),
                image_matrices=tuple(per_order[o][2] for o in orders),
                image_weights=image_radii,
                image_fits=tuple(per_order[o][3] for o in orders),
            ),
        )
        object.__setattr__(
            self,
            "_conditions",
            (
                np.array([ring_conditions[o] for o in orders]),
                np.array([image_conditions[o] for o in orders]),
            ),
        )
        self._warn_if_inadequate()

    def _warn_if_inadequate(self) -> None:
        """Warn ``ProlateAdequacyWarning`` when either fit is poorly conditioned."""
        ring = float(np.max(self.condition_numbers))
        if ring > CONDITION_LIMIT:
            needed = minimum_rings(
                space_bandwidth=self.space_bandwidth, epsilon=self.epsilon
            )
            supported = ""
            n_radial = self.kspace_layout.n_radial
            if n_radial > _sampling_law(epsilon=self.epsilon)[1]:
                largest = maximum_space_bandwidth(
                    n_radial=n_radial, epsilon=self.epsilon
                )
                supported = (
                    f", or an object radius of at most {largest / self.k_max:.4g}"
                )
            warnings.warn(
                f"the worst ring fit has condition {ring:.3g} > {CONDITION_LIMIT:g}: "
                f"{self.kspace_layout.n_radial} rings for space-bandwidth number "
                f"{self.space_bandwidth:.4g} and epsilon {self.epsilon:g}; the "
                f"sampling law asks for about {needed}{supported}",
                ProlateAdequacyWarning,
                stacklevel=5,
            )
        image = float(np.max(self.image_condition_numbers))
        if image > CONDITION_LIMIT:
            warnings.warn(
                f"the worst image fit has condition {image:.3g} > "
                f"{CONDITION_LIMIT:g}: give the image grid a larger radius or "
                "more rings",
                ProlateAdequacyWarning,
                stacklevel=5,
            )

    @classmethod
    def from_kspace(
        cls,
        kspace: RadialKSpace,
        *,
        object_radius: float,
        epsilon: float,
        n_max: int | None = None,
        image_grid: UniformPolarGrid | None = None,
        implementation: ApplyImplementation = DEFAULT_APPLY_IMPLEMENTATION,
    ) -> "ProlatePlan":
        """Build the plan for a ``RadialKSpace``'s samples.

        :param kspace: The measured k-space; its ``radius`` is the data radius.
        :type kspace: pypft.acquisition.RadialKSpace
        :param object_radius: See ``ProlatePlan``.
        :type object_radius: float
        :param epsilon: See ``ProlatePlan``.
        :type epsilon: float
        :param n_max: See ``ProlatePlan``.
        :type n_max: int | None
        :param image_grid: See ``ProlatePlan``.
        :type image_grid: pypft.methods.UniformPolarGrid | None
        :param implementation: See ``ProlatePlan``.
        :type implementation: ApplyImplementation
        :returns: The plan, its ``kspace_layout`` the samples' grid.
        :rtype: ProlatePlan
        :raises TypeError: If any argument has the wrong type.
        :raises ValueError: See ``ProlatePlan``.

        """
        if not isinstance(kspace, RadialKSpace):
            raise TypeError(
                f"kspace must be {RadialKSpace.__name__}, got {type(kspace).__name__}"
            )
        n_radial, n_angular = kspace.values.shape[:POLAR_SAMPLE_NDIM]
        return cls(
            kspace_layout=UniformPolarGrid(
                n_radial=n_radial, n_angular=n_angular, radius=float(kspace.radius)
            ),
            object_radius=object_radius,
            epsilon=epsilon,
            n_max=n_max,
            image_grid=image_grid,
            implementation=implementation,
        )

    # ----------------------------------------------------------------------------------
    # Derived quantities
    # ----------------------------------------------------------------------------------

    @property
    def k_max(self) -> float:
        """The model disk's radius, the last ring's frequency.

        :rtype: float
        """
        n_radial = self.kspace_layout.n_radial
        return self.kspace_layout.radius * (n_radial - 1) / n_radial

    @property
    def space_bandwidth(self) -> float:
        """The space-bandwidth number ``c = k_max R``.

        :rtype: float
        """
        return self.k_max * self.object_radius

    @property
    def n_c(self) -> int:
        """The highest harmonic used.

        :rtype: int
        """
        return len(self._prolates) - 1

    @property
    def harmonics(self) -> np.ndarray:
        """The harmonics used, ``-n_c .. n_c``.

        :rtype: np.ndarray
        """
        return np.arange(-self.n_c, self.n_c + 1)

    @property
    def sizes(self) -> np.ndarray:
        """The prolates ``K_n`` of every harmonic, aligned with ``harmonics``.

        :rtype: np.ndarray
        """
        return self._operators.sizes.copy()

    @property
    def dimension(self) -> int:
        """The total number of coefficients ``D``.

        :rtype: int
        """
        return int(np.sum(self._operators.sizes))

    @property
    def condition_numbers(self) -> np.ndarray:
        """Every harmonic's ring-fit condition number, aligned with ``harmonics``.

        :rtype: np.ndarray
        """
        return self._conditions[0].copy()

    @property
    def image_condition_numbers(self) -> np.ndarray:
        """Every harmonic's image-fit condition number, aligned with ``harmonics``.

        :rtype: np.ndarray
        """
        return self._conditions[1].copy()

    @property
    def image_layout(self) -> UniformPolarGrid:
        """The image samples' grid.

        :rtype: pypft.methods.UniformPolarGrid
        """
        return self._image_layout

    def prolates_of(self, harmonic: int) -> Prolates:
        """Return the prolates of a harmonic used.

        :param harmonic: The signed harmonic ``n``, ``|n| <= n_c``.
        :type harmonic: int
        :returns: The order-``|n|`` prolates.
        :rtype: Prolates
        :raises TypeError: If ``harmonic`` is not an int.
        :raises ValueError: If ``|harmonic| > n_c``.

        """
        IntValidator.type_is_int(value=harmonic)
        IntValidator.value1_is_less_than_value2(
            value1=abs(harmonic), value2=self.n_c + 1
        )
        return self._prolates[abs(harmonic)]

    # ----------------------------------------------------------------------------------
    # Samples <-> per-harmonic columns
    # ----------------------------------------------------------------------------------

    def _layout(self, side: Side) -> UniformPolarGrid:
        return self.kspace_layout if side is Side.KSPACE else self.image_layout

    def _columns(
        self, values: np.ndarray, side: Side, batch_axis: int
    ) -> tuple[np.ndarray, bool]:
        """Validate samples; return ``(samples, H, batch)`` columns, batch flag."""
        _validate_batch_axis(values=values, batch_axis=batch_axis)
        layout = self._layout(side=side)
        expected = (layout.n_radial, layout.n_angular)
        if values.shape[:POLAR_SAMPLE_NDIM] != expected:
            raise ValueError(
                f"values must have sample shape {expected}, got "
                f"{values.shape[:POLAR_SAMPLE_NDIM]}"
            )
        NumpyValidator.value_is_finite(value=values)
        batched = values.ndim > POLAR_SAMPLE_NDIM
        # Double precision throughout, whatever the input's precision.
        stacked = (values if batched else values[..., np.newaxis]).astype(np.complex128)
        spectrum = angular_dft(x=stacked, axis=PolarAxis.ANGULAR) / layout.n_angular
        columns = _column_indices(
            harmonic_range=self.harmonics, n_angular=layout.n_angular
        )
        return spectrum[:, columns, :], batched

    def _samples(self, columns: np.ndarray, side: Side, batched: bool) -> np.ndarray:
        """Place ``(samples, H, batch)`` columns on their bins, inverse DFT."""
        layout = self._layout(side=side)
        bins = np.zeros(
            shape=(columns.shape[0], layout.n_angular, columns.shape[-1]),
            dtype=complex,
        )
        bins[
            :,
            _column_indices(harmonic_range=self.harmonics, n_angular=layout.n_angular),
            :,
        ] = columns
        values = inverse_angular_dft(X=bins, axis=PolarAxis.ANGULAR) * layout.n_angular
        return values if batched else values[..., 0]

    def _apply(self) -> Any:
        return APPLY_IMPLEMENTATIONS[self.implementation]

    def _fit(
        self, values: np.ndarray, side: Side, batch_axis: int
    ) -> "ProlateSpectrum":
        columns, batched = self._columns(
            values=values, side=side, batch_axis=batch_axis
        )
        coefficients = self._apply().fit(
            operators=self._operators, side=side, columns=columns
        )
        return ProlateSpectrum(
            plan=self, coefficients=coefficients if batched else coefficients[..., 0]
        )

    def _synthesize(self, spectrum: "ProlateSpectrum", side: Side) -> np.ndarray:
        _validate_spectrum(spectrum=spectrum, plan=self)
        batched = spectrum.coefficients.ndim > POLAR_SAMPLE_NDIM
        coefficients = (
            spectrum.coefficients if batched else spectrum.coefficients[..., None]
        )
        columns = self._apply().synthesize(
            operators=self._operators, side=side, coefficients=coefficients
        )
        return self._samples(columns=columns, side=side, batched=batched)

    # ----------------------------------------------------------------------------------
    # The four maps
    # ----------------------------------------------------------------------------------

    def analyze(
        self, values: np.ndarray, *, batch_axis: int = DEFAULT_BATCH_AXIS
    ) -> "ProlateSpectrum":
        """Fit k-space samples: the prolate coefficients (analysis).

        :param values: ``(radial, angular[, batch])`` on ``kspace_layout``.
        :type values: np.ndarray
        :param batch_axis: The batch axis, after the sample axes.
        :type batch_axis: int
        :returns: The coefficients.
        :rtype: ProlateSpectrum
        :raises TypeError: If any argument has the wrong type.
        :raises ValueError: If ``values`` does not match ``kspace_layout``, is not
            finite, or ``batch_axis`` is invalid.

        """
        return self._fit(values=values, side=Side.KSPACE, batch_axis=batch_axis)

    def synthesize_kspace(self, spectrum: "ProlateSpectrum") -> np.ndarray:
        """Synthesize the model k-space on ``kspace_layout``.

        :param spectrum: Coefficients of this plan.
        :type spectrum: ProlateSpectrum
        :returns: ``(radial, angular[, batch])``, complex.
        :rtype: np.ndarray
        :raises TypeError: If ``spectrum`` is not a ``ProlateSpectrum``.
        :raises ValueError: If ``spectrum`` belongs to another plan.

        """
        return self._synthesize(spectrum=spectrum, side=Side.KSPACE)

    def analyze_image(
        self, values: np.ndarray, *, batch_axis: int = DEFAULT_BATCH_AXIS
    ) -> "ProlateSpectrum":
        """Fit image samples: the prolate coefficients (image fit).

        :param values: ``(radial, angular[, batch])`` on ``image_layout``.
        :type values: np.ndarray
        :param batch_axis: The batch axis, after the sample axes.
        :type batch_axis: int
        :returns: The coefficients.
        :rtype: ProlateSpectrum
        :raises TypeError: If any argument has the wrong type.
        :raises ValueError: If ``values`` does not match ``image_layout``, is not
            finite, or ``batch_axis`` is invalid.

        """
        return self._fit(values=values, side=Side.IMAGE, batch_axis=batch_axis)

    def synthesize_image(self, spectrum: "ProlateSpectrum") -> np.ndarray:
        """Synthesize the model image on ``image_layout``.

        :param spectrum: Coefficients of this plan.
        :type spectrum: ProlateSpectrum
        :returns: ``(radial, angular[, batch])``, complex.
        :rtype: np.ndarray
        :raises TypeError: If ``spectrum`` is not a ``ProlateSpectrum``.
        :raises ValueError: If ``spectrum`` belongs to another plan.

        """
        return self._synthesize(spectrum=spectrum, side=Side.IMAGE)

    def image_from_kspace(
        self, values: np.ndarray, *, batch_axis: int = DEFAULT_BATCH_AXIS
    ) -> np.ndarray:
        """Transform k-space samples into image samples (inverse PPFT).

        :param values: ``(radial, angular[, batch])`` on ``kspace_layout``.
        :type values: np.ndarray
        :param batch_axis: The batch axis, after the sample axes.
        :type batch_axis: int
        :returns: ``(radial, angular[, batch])`` on ``image_layout``.
        :rtype: np.ndarray
        :raises TypeError: If any argument has the wrong type.
        :raises ValueError: See ``analyze``.

        """
        return self.synthesize_image(
            spectrum=self.analyze(values=values, batch_axis=batch_axis)
        )

    def kspace_from_image(
        self, values: np.ndarray, *, batch_axis: int = DEFAULT_BATCH_AXIS
    ) -> np.ndarray:
        """Transform image samples into k-space samples (forward PPFT).

        :param values: ``(radial, angular[, batch])`` on ``image_layout``.
        :type values: np.ndarray
        :param batch_axis: The batch axis, after the sample axes.
        :type batch_axis: int
        :returns: ``(radial, angular[, batch])`` on ``kspace_layout``.
        :rtype: np.ndarray
        :raises TypeError: If any argument has the wrong type.
        :raises ValueError: See ``analyze_image``.

        """
        return self.synthesize_kspace(
            spectrum=self.analyze_image(values=values, batch_axis=batch_axis)
        )

    def closure(
        self, values: np.ndarray, *, batch_axis: int = DEFAULT_BATCH_AXIS
    ) -> float:
        """Measure the relative L2 distance of k-space samples from their model.

        Zero exactly when the samples are in the span. Closure is not accuracy: it
        says how well the model fits the samples, not how close it is to the
        continuous transform.

        :param values: ``(radial, angular[, batch])`` on ``kspace_layout``.
        :type values: np.ndarray
        :param batch_axis: The batch axis, after the sample axes.
        :type batch_axis: int
        :returns: ``||S A x - x|| / ||x||`` over every sample.
        :rtype: float
        :raises TypeError: If any argument has the wrong type.
        :raises ValueError: See ``analyze``.

        """
        model = self.synthesize_kspace(
            spectrum=self.analyze(values=values, batch_axis=batch_axis)
        )
        # Double precision, so a single-precision input's norm does not depend on
        # how the platform accumulates it.
        samples = values.astype(np.complex128)
        return float(np.linalg.norm(model - samples) / np.linalg.norm(samples))

    # ----------------------------------------------------------------------------------
    # The model anywhere
    # ----------------------------------------------------------------------------------

    def evaluate_kspace(
        self, spectrum: "ProlateSpectrum", *, radii: np.ndarray, angles: np.ndarray
    ) -> np.ndarray:
        """Evaluate the model k-space at any points; zero past ``k_max``.

        :param spectrum: Coefficients of this plan.
        :type spectrum: ProlateSpectrum
        :param radii: Frequencies, radians per length unit; broadcast with
            ``angles``.
        :type radii: np.ndarray
        :param angles: Angles, ``pypft.geometry``'s convention.
        :type angles: np.ndarray
        :returns: The values, the broadcast shape followed by the batch axis.
        :rtype: np.ndarray
        :raises TypeError: If any argument has the wrong type.
        :raises ValueError: If ``spectrum`` belongs to another plan or a radius is
            negative or not finite.

        """
        radius, angle, batch = _points(
            spectrum=spectrum, plan=self, radii=radii, angles=angles
        )
        inside = radius <= self.k_max * (1.0 + DISK_EDGE_TOLERANCE)
        u = np.where(inside, np.minimum(radius / self.k_max, 1.0), 0.0)
        out = np.zeros(shape=radius.shape + batch, dtype=complex)
        for index, harmonic in enumerate(self.harmonics):
            computed = self._prolates[abs(int(harmonic))]
            radial = np.tensordot(
                computed.evaluate(u),
                spectrum.coefficients[index, : computed.size],
                axes=([-1], [0]),
            )
            phase = np.exp(1j * harmonic * angle)
            out += radial * phase.reshape(phase.shape + (1,) * len(batch))
        return out * inside.reshape(inside.shape + (1,) * len(batch))

    def evaluate_image(
        self, spectrum: "ProlateSpectrum", *, radii: np.ndarray, angles: np.ndarray
    ) -> np.ndarray:
        """Evaluate the model image at any points, in closed form.

        The exact inverse Fourier transform of the model k-space, zero past
        ``k_max``: one Bessel value per order and distinct radius.

        :param spectrum: Coefficients of this plan.
        :type spectrum: ProlateSpectrum
        :param radii: Radii, in the object radius's length unit; broadcast with
            ``angles``.
        :type radii: np.ndarray
        :param angles: Angles, ``pypft.geometry``'s convention.
        :type angles: np.ndarray
        :returns: The values, the broadcast shape followed by the batch axis.
        :rtype: np.ndarray
        :raises TypeError: If any argument has the wrong type.
        :raises ValueError: If ``spectrum`` belongs to another plan or a radius is
            negative or not finite.

        """
        radius, angle, batch = _points(
            spectrum=spectrum, plan=self, radii=radii, angles=angles
        )
        distinct, inverse = np.unique(radius.ravel(), return_inverse=True)
        largest_degree = max(
            computed.order + 2 * computed.zernike.shape[0]
            for computed in self._prolates
        )
        table = _bessel_over_argument(
            orders=np.arange(largest_degree + 2), x=self.k_max * distinct
        )
        flat_angle = angle.ravel()
        out = np.zeros(shape=(radius.size,) + batch, dtype=complex)
        for index, harmonic in enumerate(self.harmonics):
            computed = self._prolates[abs(int(harmonic))]
            terms = computed.zernike.shape[0]
            xi = np.tensordot(
                noll_vector(order=computed.order, size=terms)[:, None]
                * computed.zernike,
                spectrum.coefficients[index, : computed.size],
                axes=(1, 0),
            )
            degrees = computed.order + 2 * np.arange(terms) + 1
            radial = np.tensordot(table[degrees].T, xi, axes=(1, 0))[inverse]
            phase = (1j**computed.order) * np.exp(1j * harmonic * flat_angle)
            out += radial * phase.reshape(phase.shape + (1,) * len(batch))
        out *= self.k_max**2 / (2.0 * np.pi)
        return out.reshape(radius.shape + batch)


# ======================================================================================
# The coefficients
# ======================================================================================


@dataclass(frozen=True, eq=False)
class ProlateSpectrum:
    """The prolate coefficients ``a_nk`` of a plan.

    ``coefficients[h, k]`` is ``a_nk`` for harmonic ``n = plan.harmonics[h]``, zero
    for ``k >= K_n``; a trailing batch axis is optional. Not comparable with ``==``
    (``eq=False``), since its ``coefficients`` is an array.

    :param plan: The plan the coefficients belong to.
    :type plan: ProlatePlan
    :param coefficients: ``(H, K_max[, batch])``.
    :type coefficients: np.ndarray
    :raises TypeError: If any field has the wrong type.
    :raises ValueError: If ``coefficients`` has the wrong shape or is not finite.

    """

    plan: ProlatePlan
    coefficients: np.ndarray

    def __post_init__(self) -> None:
        """Validate both fields once, right after construction."""
        if not isinstance(self.plan, ProlatePlan):
            raise TypeError(
                f"plan must be {ProlatePlan.__name__}, got {type(self.plan).__name__}"
            )
        NumpyValidator.type_is_ndarray(value=self.coefficients)
        NumpyValidator.value_has_ndim_in(
            value=self.coefficients, ndims=(POLAR_SAMPLE_NDIM, POLAR_SAMPLE_NDIM + 1)
        )
        expected = (self.plan.harmonics.size, int(np.max(self.plan.sizes)))
        if self.coefficients.shape[:POLAR_SAMPLE_NDIM] != expected:
            raise ValueError(
                f"coefficients must have shape {expected}[+ (batch,)], got "
                f"{self.coefficients.shape}"
            )
        NumpyValidator.value_is_finite(value=self.coefficients)

    @classmethod
    def from_flat(cls, plan: ProlatePlan, values: np.ndarray) -> "ProlateSpectrum":
        """Coefficients from their flat vector, ordered by harmonic then ``k``.

        :param plan: The plan.
        :type plan: ProlatePlan
        :param values: ``(D[, batch])``.
        :type values: np.ndarray
        :returns: The coefficients.
        :rtype: ProlateSpectrum
        :raises TypeError: If any argument has the wrong type.
        :raises ValueError: If ``values`` does not have ``plan.dimension`` rows.

        """
        NumpyValidator.type_is_ndarray(value=values)
        NumpyValidator.value_has_ndim_in(value=values, ndims=(1, 2))
        sizes = plan.sizes
        if values.shape[0] != int(np.sum(sizes)):
            raise ValueError(
                f"values must have {int(np.sum(sizes))} rows, got {values.shape[0]}"
            )
        out = np.zeros(
            shape=(sizes.size, int(np.max(sizes))) + values.shape[1:], dtype=complex
        )
        starts = np.concatenate(([0], np.cumsum(sizes)))
        for index, size in enumerate(sizes):
            start = starts[index]
            out[index, :size] = values[slice(start, start + size)]
        return cls(plan=plan, coefficients=out)

    def flat(self) -> np.ndarray:
        """Return the coefficients as one vector, ordered by harmonic then ``k``.

        :returns: ``(D[, batch])``.
        :rtype: np.ndarray

        """
        return np.concatenate(
            [
                self.coefficients[index, :size]
                for index, size in enumerate(self.plan.sizes)
            ]
        )

    def harmonic(self, harmonic: int) -> np.ndarray:
        """Return the coefficients of one harmonic.

        :param harmonic: The signed harmonic ``n``, ``|n| <= n_c``.
        :type harmonic: int
        :returns: ``(K_n[, batch])``.
        :rtype: np.ndarray
        :raises TypeError: If ``harmonic`` is not an int.
        :raises ValueError: If ``|harmonic| > n_c``.

        """
        size = self.plan.prolates_of(harmonic=harmonic).size
        return self.coefficients[harmonic + self.plan.n_c, :size]


def _validate_spectrum(spectrum: ProlateSpectrum, plan: ProlatePlan) -> None:
    """Raise unless ``spectrum`` is a ``ProlateSpectrum`` of ``plan``."""
    if not isinstance(spectrum, ProlateSpectrum):
        raise TypeError(
            f"spectrum must be {ProlateSpectrum.__name__}, got "
            f"{type(spectrum).__name__}"
        )
    if spectrum.plan != plan:
        raise ValueError("spectrum belongs to a different plan")


def _points(
    spectrum: ProlateSpectrum,
    plan: ProlatePlan,
    radii: np.ndarray,
    angles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Validate evaluation points, broadcast them, and return the batch shape."""
    _validate_spectrum(spectrum=spectrum, plan=plan)
    NumpyValidator.type_is_ndarray(value=radii)
    NumpyValidator.type_is_ndarray(value=angles)
    NumpyValidator.value_is_finite(value=radii)
    NumpyValidator.value_is_finite(value=angles)
    if np.any(radii < 0):
        raise ValueError("radii must be non-negative")
    radius, angle = np.broadcast_arrays(radii.astype(float), angles.astype(float))
    return radius, angle, spectrum.coefficients.shape[POLAR_SAMPLE_NDIM:]
