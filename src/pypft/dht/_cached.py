"""DHT implementation with an LRU-cached Bessel kernel lookup.

The ``Y^{nN}`` kernel (baddour2019.md, Eq. 39) depends only on the transform's
order ``n`` and size, never on the signal being transformed. Caching it keyed on
``(n, size)`` therefore reuses work across every call at the same order/size,
unlike caching individual ``scipy.special.jv`` evaluations (which take array
arguments and so are unhashable, and would have a low hit rate regardless). Kernels
of at least ``KERNEL_DISK_CACHE_MINIMUM_SIZE`` are also kept in the disk cache
(``pypft.cache``), so another process reads them back instead of rebuilding them.
"""

from functools import lru_cache

import numpy as np

from pypft.cache import load_arrays, store_arrays

from ._naive import NaiveDHT

#: Maximum number of distinct ``(n, size)`` kernels kept alive at once. Each
#: kernel is a ``(size, size)`` ``complex128`` array (~17 MB at ``size=1024``,
#: per the plan's memory estimate), so an unbounded cache risks unbounded
#: growth across a long-running process cycling through many orders/sizes.
KERNEL_CACHE_MAXSIZE = 128
#: Kernels at least this size are also kept in the disk cache (``pypft.cache``):
#: building one costs ``size**2`` Bessel values, reading it back a roughly fixed
#: cost (at 128 reading > building by ~1.2×, at 576 by ~18×). Smaller kernels are
#: faster to rebuild than to read.
KERNEL_DISK_CACHE_MINIMUM_SIZE = 128
#: The disk cache's subdirectory for these kernels.
KERNEL_DISK_CACHE_NAMESPACE = "dht_kernel"


@lru_cache(maxsize=KERNEL_CACHE_MAXSIZE)
def _cached_naive_kernel(n: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Cache ``NaiveDHT._bessel_kernel`` by ``(n, size)``.

    :param n: The order of the discrete Hankel transform.
    :type n: int
    :param size: The length of the vectors the kernel transforms.
    :type size: int
    :returns: The kernel matrix and the Bessel zeros it was built from, both
        marked read-only since they are shared across every caller.
    :rtype: tuple[np.ndarray, np.ndarray]

    """
    kernel, zeros = _disk_cached_naive_kernel(n=n, size=size)
    kernel.setflags(write=False)
    zeros.setflags(write=False)
    return kernel, zeros


def _disk_cached_naive_kernel(n: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Read ``NaiveDHT._bessel_kernel(n, size)`` from the disk cache, or build it.

    Kernels smaller than ``KERNEL_DISK_CACHE_MINIMUM_SIZE`` are always built.
    """
    if size < KERNEL_DISK_CACHE_MINIMUM_SIZE:
        return NaiveDHT._bessel_kernel(n=n, size=size)
    key = (n, size)
    stored = load_arrays(namespace=KERNEL_DISK_CACHE_NAMESPACE, key=key)
    if stored is not None:
        return stored["kernel"], stored["zeros"]
    kernel, zeros = NaiveDHT._bessel_kernel(n=n, size=size)
    store_arrays(
        namespace=KERNEL_DISK_CACHE_NAMESPACE,
        key=key,
        arrays={"kernel": kernel, "zeros": zeros},
    )
    return kernel, zeros


class CachedBesselDHT(NaiveDHT):
    """DHT using the naive kernel construction, memoized on ``(n, size)``."""

    @staticmethod
    def _bessel_kernel(n: int, size: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the LRU-cached kernel and zeros for ``(n, size)``.

        :param n: The order of the discrete Hankel transform.
        :type n: int
        :param size: The length of the vectors the kernel transforms.
        :type size: int
        :returns: The kernel matrix and the Bessel zeros it was built from.
        :rtype: tuple[np.ndarray, np.ndarray]

        """
        return _cached_naive_kernel(n, size)
