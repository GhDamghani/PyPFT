"""Building a ``ProlatePlan``'s per-order prolates and fits, and their disk cache.

Every order ``0 .. cap`` is built by one call of ``build_order``, independent of the
others; the build stops at the first order without a prolate. ``build_orders`` reads
the orders from the disk cache (``pypft.cache``) or runs a strategy and stores them.
Strategies:

- ``SerialBuild`` (``NAIVE``): the orders one after another, the reference.
- ``ThreadedBuild`` (``THREADED``): one order per CPU at a time, on a thread
  pool; LAPACK's SVD and SciPy's eigensolvers and Bessel functions release the GIL.
  The orders past the first empty one in its batch are discarded.
"""

import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from enum import Enum, auto
from functools import partial
from typing import NamedTuple, TypeVar

import numpy as np
from scipy.linalg import svd

from pypft.cache import load_arrays, store_arrays

from ._prolates import Prolates, prolates
from ._zernike import noll_vector

#: Fallback worker count when ``os.cpu_count()`` cannot tell.
DEFAULT_WORKERS = 4
#: The LAPACK SVD driver used when the default one does not converge.
SVD_FALLBACK_DRIVER = "gesvd"
#: The disk cache's subdirectory for built plans (``pypft.cache``).
PLAN_DISK_CACHE_NAMESPACE = "prolate_plan"
#: Plans with at least this many coefficients are kept in the disk cache. Reading
#: one back takes about half its build (208 rings x 392 spokes, ``epsilon = 1e-3``:
#: 77 ms vs 35 ms at ``c = 40``, 686 coefficients; 2.7 s vs 1.0 s at ``c = 500``,
#: 46 861), so below this the time saved is not worth a file.
PLAN_DISK_CACHE_MINIMUM_DIMENSION = 1000
#: Names of the arrays a cached plan stores; the per-order ones end in the order.
_ZERNIKE = "zernike_"
_MU = "mu_"
_RING_FIT = "ring_fit_"
_IMAGE_FIT = "image_fit_"
_RING_CONDITIONS = "ring_conditions"
_IMAGE_CONDITIONS = "image_conditions"
_TRUNCATED = "truncated"


def _workers() -> int:
    """Return the thread count: one per CPU."""
    return os.cpu_count() or DEFAULT_WORKERS


# flake8-docstrings cannot parse type parameter lists, so the methods below keep a
# TypeVar, and this function shares it.
Built = TypeVar("Built")


def _until_empty(  # noqa: UP047
    results: Iterable[Built], is_empty: Callable[[Built], bool]
) -> list[Built]:
    """Return ``results`` up to, not including, the first empty one."""
    kept: list[Built] = []
    for result in results:
        if is_empty(result):
            break
        kept.append(result)
    return kept


class BaseBuild(ABC):
    """A strategy running a per-order build over orders ``0 .. cap``."""

    @classmethod
    @abstractmethod
    def run(
        cls,
        build: Callable[[int], Built],
        is_empty: Callable[[Built], bool],
        cap: int,
    ) -> list[Built]:
        """Build orders ``0, 1, ...`` up to ``cap``, before the first empty one.

        :param build: Builds one order.
        :type build: Callable[[int], Built]
        :param is_empty: Whether an order's result has no prolate.
        :type is_empty: Callable[[Built], bool]
        :param cap: The last order to build.
        :type cap: int
        :returns: The results of orders ``0 .. K - 1``, order ``K`` the first
            empty one (or ``cap + 1``).
        :rtype: list[Built]

        """


class SerialBuild(BaseBuild):
    """Build the orders one after another."""

    @classmethod
    def run(
        cls,
        build: Callable[[int], Built],
        is_empty: Callable[[Built], bool],
        cap: int,
    ) -> list[Built]:
        """See ``BaseBuild.run``."""
        return _until_empty(
            results=(build(order) for order in range(cap + 1)), is_empty=is_empty
        )


class ThreadedBuild(BaseBuild):
    """Build the orders in batches of one per CPU, on a thread pool."""

    @classmethod
    def run(
        cls,
        build: Callable[[int], Built],
        is_empty: Callable[[Built], bool],
        cap: int,
    ) -> list[Built]:
        """See ``BaseBuild.run``."""
        workers = _workers()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Each batch is built whole before it is read; none past the first
            # empty order is started.
            batches = (
                list(pool.map(build, range(start, min(start + workers, cap + 1))))
                for start in range(0, cap + 1, workers)
            )
            return _until_empty(
                results=(result for batch in batches for result in batch),
                is_empty=is_empty,
            )


class BuildImplementation(Enum):
    """Selectable strategies for building a ``ProlatePlan``'s orders."""

    NAIVE = auto()
    THREADED = auto()


BUILD_IMPLEMENTATIONS: dict[BuildImplementation, type[BaseBuild]] = {
    BuildImplementation.NAIVE: SerialBuild,
    BuildImplementation.THREADED: ThreadedBuild,
}

DEFAULT_BUILD_IMPLEMENTATION = BuildImplementation.THREADED
"""Picked by ``benchmarks/run_prolate_benchmarks.py``'s plan-build group, a cold
build (no cache) on the cardiac data's 208 rings x 392 spokes at ``epsilon =
1e-3``, 16 threads: ``c = 500`` takes 2.7 s against ``NAIVE``'s 12.7 s, ``c = 128``
0.33 s against 0.63 s, and ``c = 40`` ties (91 ms against 95 ms). Both give the
same plan, bit for bit."""


# ======================================================================================
# One order
# ======================================================================================


class OrderContext(NamedTuple):
    """What building any order of a plan needs."""

    space_bandwidth: float
    epsilon: float
    nodes: np.ndarray
    ring_weights: np.ndarray
    image_radii: np.ndarray
    table: np.ndarray
    constant: float


class Order(NamedTuple):
    """One order's prolates, matrices, fits and conditions.

    ``image_matrix`` and ``image_fit`` are real: harmonic ``n``'s are ``i^|n|``
    and ``i^-|n|`` times them.
    """

    prolates: Prolates
    ring_matrix: np.ndarray
    ring_fit: np.ndarray
    image_matrix: np.ndarray
    image_fit: np.ndarray
    ring_condition: float
    image_condition: float


def weighted_fit(matrix: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float]:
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


def _order_matrices(
    computed: Prolates, context: OrderContext
) -> tuple[np.ndarray, np.ndarray]:
    """Return an order's ring matrix ``Phi_n`` and real image matrix."""
    terms = computed.zernike.shape[0]
    degrees = computed.order + 2 * np.arange(terms) + 1
    image_matrix = context.constant * (
        context.table[degrees].T
        @ (noll_vector(order=computed.order, size=terms)[:, None] * computed.zernike)
    )
    return computed.evaluate(context.nodes), image_matrix


def build_order(order: int, context: OrderContext) -> Order | None:
    """Build one order: its prolates, matrices and fits; ``None`` without prolates.

    :raises ValueError: If the order has more prolates than rings or image rings.
    """
    computed = prolates(order, context.space_bandwidth, epsilon=context.epsilon)
    if computed.size == 0:
        return None
    n_radial = context.nodes.size
    image_rings = context.image_radii.size
    if computed.size > n_radial or computed.size > image_rings:
        raise ValueError(
            f"harmonic {computed.order} has {computed.size} prolates but "
            f"{n_radial} rings and {image_rings} image rings; it needs at "
            f"least {computed.size} of each"
        )
    ring_matrix, image_matrix = _order_matrices(computed=computed, context=context)
    ring_fit, ring_condition = weighted_fit(
        matrix=ring_matrix, weights=context.ring_weights
    )
    image_fit, image_condition = weighted_fit(
        matrix=image_matrix, weights=context.image_radii
    )
    return Order(
        prolates=computed,
        ring_matrix=ring_matrix,
        ring_fit=ring_fit,
        image_matrix=image_matrix,
        image_fit=image_fit,
        ring_condition=ring_condition,
        image_condition=image_condition,
    )


def _is_empty(order: Order | None) -> bool:
    """Whether a built order has no prolate."""
    return order is None


# ======================================================================================
# Every order, through the disk cache
# ======================================================================================


def _orders_to_arrays(orders: list[Order], truncated: bool) -> dict[str, np.ndarray]:
    """Return the arrays the disk cache stores for built orders."""
    arrays = {
        _RING_CONDITIONS: np.array([order.ring_condition for order in orders]),
        _IMAGE_CONDITIONS: np.array([order.image_condition for order in orders]),
        _TRUNCATED: np.array(truncated),
    }
    for index, order in enumerate(orders):
        arrays[f"{_ZERNIKE}{index}"] = order.prolates.zernike
        arrays[f"{_MU}{index}"] = order.prolates.mu
        arrays[f"{_RING_FIT}{index}"] = order.ring_fit
        arrays[f"{_IMAGE_FIT}{index}"] = order.image_fit
    return arrays


def _orders_from_arrays(
    stored: dict[str, np.ndarray], context: OrderContext
) -> list[Order]:
    """Rebuild the orders the disk cache stored; only the matrices are computed."""
    orders: list[Order] = []
    for index in range(stored[_RING_CONDITIONS].size):
        computed = Prolates(
            order=index,
            space_bandwidth=context.space_bandwidth,
            zernike=stored[f"{_ZERNIKE}{index}"],
            mu=stored[f"{_MU}{index}"],
        )
        ring_matrix, image_matrix = _order_matrices(computed=computed, context=context)
        orders.append(
            Order(
                prolates=computed,
                ring_matrix=ring_matrix,
                ring_fit=stored[f"{_RING_FIT}{index}"],
                image_matrix=image_matrix,
                image_fit=stored[f"{_IMAGE_FIT}{index}"],
                ring_condition=float(stored[_RING_CONDITIONS][index]),
                image_condition=float(stored[_IMAGE_CONDITIONS][index]),
            )
        )
    return orders


def build_orders(
    context: OrderContext,
    cap: int,
    *,
    build: BuildImplementation,
    cache: bool,
    key: tuple[object, ...],
    is_truncated: Callable[[list[Order]], bool],
) -> tuple[list[Order], bool]:
    """Build, or read from the disk cache, every order ``0 .. cap`` with a prolate.

    :param context: What building any order needs.
    :type context: OrderContext
    :param cap: The last order to build.
    :type cap: int
    :param build: The strategy running the per-order builds.
    :type build: BuildImplementation
    :param cache: Whether to read from, and store in, the disk cache; fewer than
        ``PLAN_DISK_CACHE_MINIMUM_DIMENSION`` coefficients are never stored.
    :type cache: bool
    :param key: The parameters the orders depend on, the disk cache's key.
    :type key: tuple[object, ...]
    :param is_truncated: Whether built orders stop short of the prolates' own last
        order; stored with them.
    :type is_truncated: Callable[[list[Order]], bool]
    :returns: The orders, and ``is_truncated``'s answer for them.
    :rtype: tuple[list[Order], bool]
    :raises ValueError: If no prolate reaches ``context.epsilon``, or an order has
        more prolates than rings or image rings.
    """
    if cache:
        stored = load_arrays(namespace=PLAN_DISK_CACHE_NAMESPACE, key=key)
        if stored is not None:
            orders = _orders_from_arrays(stored=stored, context=context)
            return orders, bool(stored[_TRUNCATED])
    built = BUILD_IMPLEMENTATIONS[build].run(
        build=partial(build_order, context=context), is_empty=_is_empty, cap=cap
    )
    orders = [order for order in built if order is not None]
    if not orders:
        raise ValueError(
            f"no prolate reaches epsilon={context.epsilon} at space-bandwidth number "
            f"{context.space_bandwidth}"
        )
    truncated = is_truncated(orders)
    dimension = sum(order.prolates.size for order in orders)
    if cache and dimension >= PLAN_DISK_CACHE_MINIMUM_DIMENSION:
        store_arrays(
            namespace=PLAN_DISK_CACHE_NAMESPACE,
            key=key,
            arrays=_orders_to_arrays(orders=orders, truncated=truncated),
        )
    return orders, truncated
