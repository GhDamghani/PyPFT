"""The per-harmonic scaled Hankel transform of the Bessel-zero method.

``scaled_hankel`` is the radial step of ``pypft.bessel_zero.plan.BesselZeroPlan``:
one ``R``-scaled discrete Hankel transform (``pypft.dht``) per angular harmonic,
ported from Yao & Baddour's own verified MATLAB appendix (PeerJ CS Part II, Appendix
A-5/A-6). Two facts from the appendix carry over unchanged (see ``scaled_hankel``'s
own docstring for the derivation):

- A negative harmonic order ``n`` never needs its own Hankel-transform
  kernel: ``Y^{(-n)N} = (-1)^n Y^{nN}`` exactly, so ``scaled_hankel`` always
  calls the DHT with ``abs(n)`` and folds the sign in as a scalar.
- The forward step's extra scale factor is ``2*pi * i**(-n)`` on top of
  ``hankel_transform``'s own ``R**2/j_nN``; the inverse step's is
  ``i**n / (2*pi)`` on top of ``inverse_hankel_transform``'s own
  ``j_nN/R**2``.

``scaled_hankel`` takes its radial and harmonic axes explicitly and accepts any
rank, so a layer with a different layout can apply the same step on whichever axes
it names; the plan fixes PyPFT's own ``(radial, angular[, batch])`` layout.
"""

from collections.abc import Hashable
from enum import Enum, auto
from functools import lru_cache
from types import ModuleType
from typing import Any, Callable

import numpy as np

from pypft import backend
from pypft.axes import (
    DEFAULT_BATCH_AXIS,
    POLAR_SAMPLE_NDIM,
    PolarAxis,
    _value_is_polar_sample_or_batch,
)
from pypft.bessel_zero.grid import BesselZeroGrid, _type_is_bessel_zero_grid
from pypft.dht import hankel_transform, inverse_hankel_transform
from pypft.dht._cached import CachedBesselDHT
from pypft.utils.validators import EnumValidator, IntValidator, NumpyValidator

# ======================================================================================
# The per-harmonic scaled Hankel transform
# ======================================================================================


class Direction(Enum):
    """Which of the DHT's two, oppositely-scaled forms ``scaled_hankel`` applies."""

    FORWARD = auto()
    INVERSE = auto()


class PFTImplementation(Enum):
    """Selectable strategies for ``scaled_hankel``'s per-harmonic application.

    They differ only in how the harmonic loop itself is carried out -- see
    ``_scaled_hankel_harmonic_loop``/``_scaled_hankel_stacked_kernel`` for the
    two algorithms. ``STACKED_KERNEL`` is written against the array API
    (``pypft.backend``), so it also applies to a CuPy, PyTorch or other
    array-API input on that input's own device; ``HARMONIC_LOOP`` is NumPy only.
    """

    HARMONIC_LOOP = auto()
    STACKED_KERNEL = auto()


def _harmonic_sign(n: int) -> float:
    """Compute the sign folded into a negative-order harmonic's transform.

    ``Y^{(-n)N} = (-1)^n Y^{nN}`` exactly -- the denominator's squared Bessel
    term is unchanged because ``J_{n-1}(j_nk) = -J_{n+1}(j_nk)`` at a zero of
    ``J_n`` -- so a negative order never needs its own kernel: the DHT is
    always called with ``abs(n)``, and this sign is multiplied in afterwards.

    :param n: The (possibly negative) harmonic order.
    :type n: int
    :returns: ``(-1) ** abs(n)`` if ``n`` is negative, else ``1.0``.
    :rtype: float

    """
    return (-1.0) ** abs(n) if n < 0 else 1.0


def _scaled_hankel_harmonic_loop(
    values: np.ndarray,
    grid: BesselZeroGrid,
    *,
    direction: Direction,
    axis: int,
    angular_axis: int,
) -> np.ndarray:
    """Apply ``scaled_hankel`` one ``hankel_transform`` call per harmonic.

    The straightforward algorithm: for each harmonic row, slice it out along
    ``angular_axis`` (collapsing that axis by one), then delegate to
    ``hankel_transform``/``inverse_hankel_transform`` -- which are themselves
    already N-D-capable along ``axis``, so every other axis (a batch axis, for
    instance) rides along for free via their own ``matmul`` broadcasting.

    :param values: An array of rank 2 or more; see ``scaled_hankel``.
    :type values: np.ndarray
    :param grid: The grid whose harmonics, order, and space limit drive the
        per-harmonic transform.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param direction: Whether to apply the forward or the inverse scaled
        Hankel transform.
    :type direction: Direction
    :param axis: The (already-validated) axis of ``values`` holding the
        radial samples.
    :type axis: int
    :param angular_axis: The (already-validated) axis of ``values`` holding
        the harmonic samples.
    :type angular_axis: int
    :returns: ``values`` with the scaled Hankel transform applied along
        ``axis``, one harmonic order at a time.
    :rtype: np.ndarray

    """
    radial_axis = axis % values.ndim
    angular_axis = angular_axis % values.ndim
    result = np.empty(values.shape, dtype=complex)
    for row, harmonic in enumerate(grid.harmonics):
        n = int(harmonic)
        order = abs(n)
        sign = _harmonic_sign(n)
        # Every harmonic's own kernel differs only in `order`, so each row
        # (a single radial line, or radial-by-batch plane) needs its own
        # hankel_transform call -- they cannot be batched together the way a
        # same-order stack can be.
        index: list[slice | int] = [slice(None)] * values.ndim
        index[angular_axis] = row
        index_tuple = tuple(index)
        line = values[index_tuple]
        # Collapsing angular_axis (an integer index) removes that axis, so
        # every axis after it -- radial included, if it comes later -- shifts
        # down by one position in `line`.
        line_axis = radial_axis if radial_axis < angular_axis else radial_axis - 1
        if direction is Direction.FORWARD:
            factor = sign * (2.0 * np.pi) * (1j ** (-n))
            result[index_tuple] = factor * hankel_transform(
                f=line, n=order, R=grid.R, axis=line_axis
            )
        else:
            factor = sign * (1j**n) / (2.0 * np.pi)
            result[index_tuple] = factor * inverse_hankel_transform(
                F=line, n=order, R=grid.R, axis=line_axis
            )
    return result


#: Where ``_scaled_hankel_stacked_kernel`` moves the harmonic and radial axes, so
#: they line up with the kernel stack's own ``(n_angular, n_radial, n_radial)``
#: layout, and how many leading axes that layout fixes before the one flattened
#: column axis.
_STACK_HARMONIC_AXIS = 0
_STACK_RADIAL_AXIS = 1
_STACK_NDIM = 2

#: Maximum number of distinct ``(grid, direction)`` kernel stacks kept alive at
#: once -- mirrors ``pypft.dht._cached.KERNEL_CACHE_MAXSIZE``'s own reasoning:
#: a stack is ``n_angular`` times one DHT kernel's own size, so an unbounded
#: cache risks unbounded growth across a long-running process cycling through
#: many grids.
STACKED_KERNEL_CACHE_MAXSIZE = 32


@lru_cache(maxsize=STACKED_KERNEL_CACHE_MAXSIZE)
def _stacked_kernel_and_factors(
    grid: BesselZeroGrid, direction: Direction
) -> tuple[np.ndarray, np.ndarray]:
    """Build one ``(n_angular, n_radial, n_radial)`` kernel stack, plus its factors.

    Every harmonic's radial sample count is the same (``grid.n_radial``), so
    every harmonic's kernel shares one ``(n_radial, n_radial)`` shape and can
    be stacked along a new leading axis -- reusing ``CachedBesselDHT``'s own
    ``(n, size)`` LRU cache directly, bypassing ``hankel_transform``'s public
    dispatch and per-call validation, since ``STACKED_KERNEL`` exists
    specifically to remove Python-level per-harmonic overhead. ``BesselZeroGrid``
    is itself frozen and hashable, so this whole stack -- not just the
    individual per-harmonic kernels -- is cached keyed on ``(grid,
    direction)``, the same "many calls share one discretization" usage
    pattern that justifies ``CachedBesselDHT``'s own cache: without this,
    ``STACKED_KERNEL`` measured *slower* than ``HARMONIC_LOOP`` even on a
    batched workload, because rebuilding and copying the whole stack on every
    call dominated the batched ``matmul``'s own saving.

    :param grid: The grid whose harmonics, order, and space limit drive the
        per-harmonic transform.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param direction: Whether to apply the forward or the inverse scaled
        Hankel transform.
    :type direction: Direction
    :returns: The stacked kernel (real-valued, one ``(n_radial, n_radial)``
        Bessel kernel per harmonic) and the complex per-harmonic scale
        factor (sign, ``i**(+-n)``, ``2*pi``, and the physical ``R**2/j_nN``
        or ``j_nN/R**2`` term), each indexed the same way as ``grid.harmonics``,
        both marked read-only since they are shared across every caller.
    :rtype: tuple[np.ndarray, np.ndarray]

    """
    size = grid.n_radial
    kernels = np.empty((grid.n_angular, size, size))
    factors = np.empty(grid.n_angular, dtype=complex)
    for row, harmonic in enumerate(grid.harmonics):
        n = int(harmonic)
        order = abs(n)
        sign = _harmonic_sign(n)
        kernel, zeros = CachedBesselDHT._bessel_kernel(n=order, size=size)
        j_nN = zeros[-1]
        kernels[row] = kernel
        if direction is Direction.FORWARD:
            factors[row] = sign * (2.0 * np.pi) * (1j ** (-n)) * (grid.R**2 / j_nN)
        else:
            factors[row] = sign * (1j**n) / (2.0 * np.pi) * (j_nN / grid.R**2)
    kernels.setflags(write=False)
    factors.setflags(write=False)
    return kernels, factors


@lru_cache(maxsize=STACKED_KERNEL_CACHE_MAXSIZE)
def _stacked_kernel_and_factors_on(
    grid: BesselZeroGrid,
    direction: Direction,
    namespace: ModuleType,
    device: Hashable,
) -> tuple[Any, Any]:
    """Copy ``_stacked_kernel_and_factors``'s stack into a non-NumPy namespace.

    The stack is built once on the CPU and copied to each ``(namespace,
    device)`` it is applied on, cached like the NumPy stack itself. Both arrays
    are copied as the namespace's ``complex128``: a library such as PyTorch
    multiplies only matching dtypes, and the product is complex either way.

    :param grid: The grid the stack is built on.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param direction: Whether the stack applies the forward or the inverse
        scaled Hankel transform.
    :type direction: Direction
    :param namespace: The target array namespace, from
        ``pypft.backend.array_namespace``.
    :type namespace: ModuleType
    :param device: The target device, from ``pypft.backend.device``.
    :type device: Hashable
    :returns: The kernel stack and the per-harmonic factors, in ``namespace``
        on ``device``.
    :rtype: tuple[Any, Any]

    """
    kernels, factors = _stacked_kernel_and_factors(grid=grid, direction=direction)
    return (
        backend.from_numpy(
            value=kernels,
            namespace=namespace,
            device=device,
            dtype=namespace.complex128,
        ),
        backend.from_numpy(
            value=factors,
            namespace=namespace,
            device=device,
            dtype=namespace.complex128,
        ),
    )


def _scaled_hankel_stacked_kernel(
    values: Any,
    grid: BesselZeroGrid,
    *,
    direction: Direction,
    axis: int,
    angular_axis: int,
) -> np.ndarray:
    """Apply ``scaled_hankel`` via a single batched ``matmul`` across every harmonic.

    Stacks every harmonic's kernel into one ``(n_angular, n_radial,
    n_radial)`` array (``_stacked_kernel_and_factors``), moves ``values`` so
    the harmonic axis leads and the radial axis follows (every remaining axis
    trails in its original order -- ``numpy.moveaxis`` with paired ``source``/
    ``destination`` sequences does this for any rank in one call), flattens
    those remaining axes into one, and applies the whole stack with one
    ``numpy.matmul`` call -- a single batched BLAS ``gemm`` over every harmonic
    (and every remaining element) at once, instead of
    ``_scaled_hankel_harmonic_loop``'s one Python-level call per harmonic.

    Every operation on ``values`` goes through its own array namespace
    (``pypft.backend.array_namespace``): a NumPy input uses the NumPy stack as
    is, any other input the stack copied to its namespace and device.

    :param values: An array of rank 2 or more, of any array-API library; see
        ``scaled_hankel``.
    :type values: Any
    :param grid: The grid whose harmonics, order, and space limit drive the
        per-harmonic transform.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param direction: Whether to apply the forward or the inverse scaled
        Hankel transform.
    :type direction: Direction
    :param axis: The (already-validated) axis of ``values`` holding the
        radial samples.
    :type axis: int
    :param angular_axis: The (already-validated) axis of ``values`` holding
        the harmonic samples.
    :type angular_axis: int
    :returns: ``values`` with the scaled Hankel transform applied along
        ``axis``, every harmonic order at once, in ``values``' own namespace and
        on its device.
    :rtype: Any

    """
    xp = backend.array_namespace(value=values)
    if xp is np:
        kernels, factors = _stacked_kernel_and_factors(grid=grid, direction=direction)
    else:
        kernels, factors = _stacked_kernel_and_factors_on(
            grid=grid,
            direction=direction,
            namespace=xp,
            device=backend.device(value=values),
        )
        values = xp.astype(values, xp.complex128)
    # Normalized first: the array API's moveaxis takes non-negative axes only on
    # some libraries.
    harmonic_axis = angular_axis % values.ndim
    radial_axis = axis % values.ndim
    moved = xp.moveaxis(
        values,
        (harmonic_axis, radial_axis),
        (_STACK_HARMONIC_AXIS, _STACK_RADIAL_AXIS),
    )
    # Every remaining axis becomes one trailing column axis -- of length 1 when
    # there is none -- so a single matmul serves any rank.
    moved_shape = tuple(moved.shape)
    columns = xp.reshape(moved, moved_shape[:_STACK_NDIM] + (-1,))
    # (n_angular, n_radial, n_radial) @ (n_angular, n_radial, columns)
    applied = (kernels @ columns) * factors[:, None, None]
    applied = xp.reshape(applied, moved_shape)
    return xp.moveaxis(
        applied,
        (_STACK_HARMONIC_AXIS, _STACK_RADIAL_AXIS),
        (harmonic_axis, radial_axis),
    )


_PFT_IMPLEMENTATIONS: dict[PFTImplementation, Callable[..., np.ndarray]] = {
    PFTImplementation.HARMONIC_LOOP: _scaled_hankel_harmonic_loop,
    PFTImplementation.STACKED_KERNEL: _scaled_hankel_stacked_kernel,
}

#: The implementations written against the array API (``pypft.backend``), which
#: accept an array of any array-API library rather than NumPy only.
ARRAY_API_PFT_IMPLEMENTATIONS: frozenset[PFTImplementation] = frozenset(
    {PFTImplementation.STACKED_KERNEL}
)

DEFAULT_PFT_IMPLEMENTATION: PFTImplementation = PFTImplementation.STACKED_KERNEL
"""The implementation used when ``implementation`` is not given explicitly.

Hardcoded to the fastest implementation found by
``benchmarks/run_pft_benchmarks.py`` for the batched ``(radial, angular,
batch)`` scenario this default exists for: ``STACKED_KERNEL`` at ~4.7ms vs.
``HARMONIC_LOOP``'s ~5.2-6.2ms at ``n_angular=31, n_radial=128, batch=64``.
``HARMONIC_LOOP`` remains faster on a single, unbatched sample (~2.7ms vs.
~3.6ms) -- a single batched ``matmul`` has nothing to amortize its own
per-call overhead against there -- but batching is exactly the scenario this
default is chosen for. See ``DESIGN_NOTES.md``, "PFT: ``STACKED_KERNEL`` has
no separate ``PARALLEL`` strategy," for why. See
``pypft.dht``'s own ``DEFAULT_IMPLEMENTATION`` docstring for a related,
similarly-measured case (``VectorizedDHT``) that was kept despite losing on
every benchmark, rather than removed.
"""


def _validate_scaled_hankel_axes(values: Any, axis: int, angular_axis: int) -> None:
    """Validate ``scaled_hankel``'s two axis arguments together.

    :param values: The array ``axis``/``angular_axis`` index into.
    :type values: Any
    :param axis: The radial axis.
    :type axis: int
    :param angular_axis: The angular (harmonic) axis.
    :type angular_axis: int
    :raises TypeError: If either axis argument is not an int.
    :raises ValueError: If either axis is out of bounds, or if they name the
        same axis.

    """
    IntValidator.type_is_int(value=axis)
    IntValidator.type_is_int(value=angular_axis)
    NumpyValidator.value_has_axis(value=values, axis=axis)
    NumpyValidator.value_has_axis(value=values, axis=angular_axis)
    if axis % values.ndim == angular_axis % values.ndim:
        raise ValueError(
            f"axis and angular_axis must name different axes of a "
            f"{values.ndim}-D value, both got {axis} and {angular_axis}"
        )


def scaled_hankel(
    values: Any,
    grid: BesselZeroGrid,
    *,
    direction: Direction,
    axis: int,
    angular_axis: int,
    implementation: PFTImplementation = DEFAULT_PFT_IMPLEMENTATION,
) -> np.ndarray:
    """Apply ``grid``'s per-harmonic, sign- and scale-corrected Hankel transform.

    Loops over ``grid.harmonics`` -- one Hankel transform per harmonic, since
    each order needs its own kernel -- along ``axis``, applying
    ``hankel_transform``/``inverse_hankel_transform`` at that harmonic's
    ``abs(n)`` and folding in ``_harmonic_sign(n)`` plus the direction's own
    scale factor (forward: ``2*pi * i**(-n)``; inverse: ``i**n / (2*pi)`` --
    PeerJ CS Part II, Appendix A-5/A-6). ``implementation`` selects *how* that
    per-harmonic loop is carried out (``PFTImplementation``); which harmonic
    gets which order and scale factor is identical either way.

    This is the single place in ``src/`` that names the radial axis:
    ``BesselZeroPlan`` always passes ``PolarAxis.RADIAL``/
    ``PolarAxis.ANGULAR`` explicitly rather than relying on a default, since
    ``hankel_transform`` itself defaults its own ``axis`` to ``-1`` for an
    unrelated, purely conventional reason (see ``pypft.axes``'s axis-default
    tiering). Neither axis is tied to a position or to a rank: every other axis
    of ``values`` is carried along unchanged, so the same step serves a polar
    batch and any other layout that names its own radial and harmonic axes.

    :param values: An array of rank 2 or more with one axis of length
        ``grid.n_radial`` (the radial axis, named by ``axis``) and another of
        length ``grid.n_angular`` (named by ``angular_axis``); every other axis
        is carried along unchanged. A NumPy array for either implementation;
        with ``STACKED_KERNEL``, an array of any array-API library
        (``pypft.backend``), transformed in that library on its own device.
    :type values: Any
    :param grid: The grid whose harmonics, order, and space limit drive the
        per-harmonic transform.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param direction: Whether to apply the forward or the inverse scaled
        Hankel transform.
    :type direction: Direction
    :param axis: The axis of ``values`` holding the radial samples.
    :type axis: int
    :param angular_axis: The axis of ``values`` holding the harmonic samples.
    :type angular_axis: int
    :param implementation: The strategy used to carry out the per-harmonic loop.
    :type implementation: PFTImplementation
    :returns: ``values`` with the scaled Hankel transform applied along
        ``axis``, one harmonic order at a time, in ``values``' own array library.
    :rtype: Any
    :raises TypeError: If any argument has the wrong type, including a
        non-NumPy array with ``HARMONIC_LOOP``.
    :raises ValueError: If any argument has an invalid value -- including a rank
        below 2, since ``axis`` and ``angular_axis`` must name different axes.
    :raises pypft.backend.BackendUnavailableError: If ``values`` is not a NumPy
        array and ``array-api-compat`` is not installed.

    """
    backend.type_is_array(value=values)
    NumpyValidator.value_is_at_least_1d(value=values)
    _type_is_bessel_zero_grid(value=grid)
    EnumValidator.type_is_enum(value=direction)
    EnumValidator.value_is_enum_member(value=direction, enum_class=Direction)
    EnumValidator.type_is_enum(value=implementation)
    EnumValidator.value_is_enum_member(
        value=implementation, enum_class=PFTImplementation
    )
    if (
        not backend.is_numpy_array(value=values)
        and implementation not in ARRAY_API_PFT_IMPLEMENTATIONS
    ):
        raise TypeError(
            f"{implementation.name} accepts a numpy.ndarray only, got "
            f"{type(values).__name__}; "
            f"{', '.join(member.name for member in ARRAY_API_PFT_IMPLEMENTATIONS)} "
            "accepts any array-API array"
        )
    _validate_scaled_hankel_axes(values=values, axis=axis, angular_axis=angular_axis)
    NumpyValidator.value1_axis_length_matches_value2(
        value1=values, axis1=angular_axis, value2=grid.harmonics, axis2=0
    )
    radial_reference = np.empty(grid.n_radial)
    NumpyValidator.value1_axis_length_matches_value2(
        value1=values, axis1=axis, value2=radial_reference, axis2=0
    )

    return _PFT_IMPLEMENTATIONS[implementation](
        values=values,
        grid=grid,
        direction=direction,
        axis=axis,
        angular_axis=angular_axis,
    )


# ======================================================================================
# Input validation shared by the plan and the domain chain
# ======================================================================================


def _validate_batch_axis(values: np.ndarray, batch_axis: int) -> None:
    """Validate a polar array's rank and its ``batch_axis`` argument.

    Shared by ``_validate_pft_input`` and every function that takes a polar array
    whose shape is not tied to a grid (``pypft.ring.inverse_pft_ring``'s uniform
    input).

    :param values: The polar array.
    :type values: np.ndarray
    :param batch_axis: The axis of ``values`` holding the batch dimension, if
        any -- meaningful only when ``values`` is a batch.
    :type batch_axis: int
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``values`` is neither a single sample ``(radial,
        angular)`` nor a batch ``(radial, angular, batch)``, ``batch_axis`` is given
        on a single sample, or ``batch_axis`` does not name the axis after a batch's
        sample axes.

    """
    NumpyValidator.type_is_ndarray(value=values)
    _value_is_polar_sample_or_batch(value=values)
    IntValidator.type_is_int(value=batch_axis)
    if values.ndim == POLAR_SAMPLE_NDIM:
        if batch_axis != DEFAULT_BATCH_AXIS:
            raise ValueError(
                f"batch_axis={batch_axis} was given, but values is a single sample "
                "(radial, angular) and has no batch axis"
            )
        return
    NumpyValidator.value_has_axis(value=values, axis=batch_axis)
    # The batch axis is the axis after the sample axes.
    if batch_axis % values.ndim != POLAR_SAMPLE_NDIM:
        raise ValueError(
            f"batch_axis={batch_axis} does not name the batch axis of a batch "
            "(radial, angular, batch); PyPFT's own layout always places the "
            "batch axis after the sample axes"
        )


def _validate_pft_input(
    values: np.ndarray, grid: BesselZeroGrid, batch_axis: int
) -> None:
    """Validate a polar array against the grid it is defined on.

    :param values: The polar array to be transformed.
    :type values: np.ndarray
    :param grid: The sampling grid ``values`` is defined on.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param batch_axis: The axis of ``values`` holding the batch dimension, if
        any -- meaningful only when ``values`` is a batch.
    :type batch_axis: int
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``values`` is neither a single sample ``(radial,
        angular)`` nor a batch ``(radial, angular, batch)``, its radial/angular
        axes do not match ``grid``, ``batch_axis`` is given on a single sample,
        or ``batch_axis`` does not name the axis after a batch's sample axes.

    """
    _validate_batch_axis(values=values, batch_axis=batch_axis)
    _type_is_bessel_zero_grid(value=grid)
    if values.ndim == POLAR_SAMPLE_NDIM:
        reference = np.empty((grid.n_radial, grid.n_angular))
        NumpyValidator.value1_shape_matches_value2(value1=values, value2=reference)
    else:
        NumpyValidator.value1_axis_length_matches_value2(
            value1=values,
            axis1=PolarAxis.RADIAL,
            value2=np.empty(grid.n_radial),
            axis2=0,
        )
        NumpyValidator.value1_axis_length_matches_value2(
            value1=values,
            axis1=PolarAxis.ANGULAR,
            value2=np.empty(grid.n_angular),
            axis2=0,
        )
