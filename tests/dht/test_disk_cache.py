"""Tests for the disk cache of the cached strategies' Bessel kernels."""

from pathlib import Path

import numpy as np
import pytest

from pypft.cache import CACHE_DIRECTORY_VARIABLE
from pypft.dht import _cached
from pypft.dht._naive import NaiveDHT

ORDER = 3
SIZE = _cached.KERNEL_DISK_CACHE_MINIMUM_SIZE


@pytest.fixture
def cache_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(CACHE_DIRECTORY_VARIABLE, str(tmp_path))
    return tmp_path


def _files(directory: Path) -> list[Path]:
    return list((directory / _cached.KERNEL_DISK_CACHE_NAMESPACE).glob("*.npz"))


def test_a_stored_kernel_reads_back_identical(cache_directory, monkeypatch):
    kernel, zeros = _cached._disk_cached_naive_kernel(n=ORDER, size=SIZE)
    assert len(_files(cache_directory)) == 1

    def fail(*args, **kwargs):
        raise AssertionError("the cached kernel was rebuilt")

    monkeypatch.setattr(NaiveDHT, "_bessel_kernel", staticmethod(fail))
    read_kernel, read_zeros = _cached._disk_cached_naive_kernel(n=ORDER, size=SIZE)
    np.testing.assert_array_equal(read_kernel, kernel)
    np.testing.assert_array_equal(read_zeros, zeros)


def test_the_stored_kernel_is_the_naive_kernel(cache_directory):
    _cached._disk_cached_naive_kernel(n=ORDER, size=SIZE)
    kernel, zeros = _cached._disk_cached_naive_kernel(n=ORDER, size=SIZE)
    expected_kernel, expected_zeros = NaiveDHT._bessel_kernel(n=ORDER, size=SIZE)
    np.testing.assert_array_equal(kernel, expected_kernel)
    np.testing.assert_array_equal(zeros, expected_zeros)


def test_small_kernels_are_not_stored(cache_directory):
    _cached._disk_cached_naive_kernel(n=ORDER, size=SIZE - 1)
    assert not _files(cache_directory)
