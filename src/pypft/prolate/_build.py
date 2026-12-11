"""Strategies for building a ``ProlatePlan``'s per-order prolates and fits.

Every order ``0 .. cap`` is built by one call of a per-order function, independent
of the others; the build stops at the first order without a prolate. Strategies:

- ``SerialBuild`` (``NAIVE``): the orders one after another, the reference.
- ``ThreadedBuild`` (``THREADED``): one order per CPU at a time, on a thread
  pool; LAPACK's SVD and SciPy's eigensolvers and Bessel functions release the GIL.
  The orders past the first empty one in its batch are discarded.
"""

import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from enum import Enum, auto
from typing import TypeVar

#: Fallback worker count when ``os.cpu_count()`` cannot tell.
DEFAULT_WORKERS = 4

Built = TypeVar("Built")


def _workers() -> int:
    """Return the thread count: one per CPU."""
    return os.cpu_count() or DEFAULT_WORKERS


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
        results: list[Built] = []
        for order in range(cap + 1):
            result = build(order)
            if is_empty(result):
                break
            results.append(result)
        return results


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
        results: list[Built] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, cap + 1, workers):
                batch = list(
                    pool.map(build, range(start, min(start + workers, cap + 1)))
                )
                for result in batch:
                    if is_empty(result):
                        return results
                    results.append(result)
        return results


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
