"""Tests for building a prolate plan: every build strategy and the disk cache."""

import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from pypft.cache import CACHE_DIRECTORY_VARIABLE
from pypft.methods import UniformPolarGrid
from pypft.prolate import (
    AngularTruncationWarning,
    BuildImplementation,
    ProlateAdequacyWarning,
    ProlatePlan,
)
from pypft.prolate import _build as build_module
from pypft.prolate import (
    prolates,
)

from ..strategies import over_strategies

#: A small plan, ``c = k_max R = 16``.
K_MAX = 8.0
OBJECT_RADIUS = 2.0
RINGS = 22
SPOKES = 63
EPSILON = 1e-6


def _layout(rings: int = RINGS, spokes: int = SPOKES) -> UniformPolarGrid:
    return UniformPolarGrid(
        n_radial=rings, n_angular=spokes, radius=K_MAX * rings / (rings - 1)
    )


def _operators(plan: ProlatePlan) -> list[np.ndarray]:
    """Every matrix the plan applies, in a fixed order."""
    operators = plan._operators
    return [
        *operators.ring_matrices,
        *operators.ring_fits,
        *operators.image_matrices,
        *operators.image_fits,
        operators.ring_weights,
        operators.image_weights,
        plan.condition_numbers,
        plan.image_condition_numbers,
    ]


@pytest.fixture
def cache_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh, empty disk cache that stores every plan, however small."""
    monkeypatch.setenv(CACHE_DIRECTORY_VARIABLE, str(tmp_path))
    monkeypatch.setattr(build_module, "PLAN_DISK_CACHE_MINIMUM_DIMENSION", 0)
    return tmp_path


def _cached_files(directory: Path) -> list[Path]:
    return list((directory / build_module.PLAN_DISK_CACHE_NAMESPACE).glob("*.npz"))


# ======================================================================================
# Build strategies
# ======================================================================================


@over_strategies(BuildImplementation)
def test_every_build_gives_the_reference_plan(implementation):
    reference = ProlatePlan(
        kspace_layout=_layout(),
        object_radius=OBJECT_RADIUS,
        epsilon=EPSILON,
        build=BuildImplementation.NAIVE,
        cache=False,
    )
    plan = ProlatePlan(
        kspace_layout=_layout(),
        object_radius=OBJECT_RADIUS,
        epsilon=EPSILON,
        build=implementation,
        cache=False,
    )
    assert plan == reference
    assert plan.n_c == reference.n_c
    np.testing.assert_array_equal(plan.sizes, reference.sizes)
    for built, expected in zip(_operators(plan), _operators(reference), strict=True):
        np.testing.assert_array_equal(built, expected)


@over_strategies(BuildImplementation)
def test_every_build_stops_at_the_last_order_with_a_prolate(implementation):
    # Many more spokes than harmonics with prolates: the build must stop early.
    plan = ProlatePlan(
        kspace_layout=_layout(spokes=301),
        object_radius=OBJECT_RADIUS,
        epsilon=EPSILON,
        build=implementation,
        cache=False,
    )
    assert prolates(plan.n_c, K_MAX * OBJECT_RADIUS, epsilon=EPSILON).size > 0
    assert prolates(plan.n_c + 1, K_MAX * OBJECT_RADIUS, epsilon=EPSILON).size == 0


# ======================================================================================
# The disk cache
# ======================================================================================


def test_a_cached_plan_reads_back_identical(cache_directory):
    built = ProlatePlan(
        kspace_layout=_layout(), object_radius=OBJECT_RADIUS, epsilon=EPSILON
    )
    assert len(_cached_files(cache_directory)) == 1
    read = ProlatePlan(
        kspace_layout=_layout(), object_radius=OBJECT_RADIUS, epsilon=EPSILON
    )
    assert read == built
    for order in range(built.n_c + 1):
        np.testing.assert_array_equal(
            read.prolates_of(order).zernike, built.prolates_of(order).zernike
        )
        np.testing.assert_array_equal(
            read.prolates_of(order).mu, built.prolates_of(order).mu
        )
    for value, expected in zip(_operators(read), _operators(built), strict=True):
        np.testing.assert_array_equal(value, expected)


def test_a_cached_plan_is_not_rebuilt(cache_directory, monkeypatch):
    ProlatePlan(kspace_layout=_layout(), object_radius=OBJECT_RADIUS, epsilon=EPSILON)

    def fail(*args, **kwargs):
        raise AssertionError("the cached plan was rebuilt")

    monkeypatch.setattr(build_module, "build_order", fail)
    ProlatePlan(kspace_layout=_layout(), object_radius=OBJECT_RADIUS, epsilon=EPSILON)


def test_other_parameters_are_cached_apart(cache_directory):
    ProlatePlan(kspace_layout=_layout(), object_radius=OBJECT_RADIUS, epsilon=EPSILON)
    ProlatePlan(kspace_layout=_layout(), object_radius=OBJECT_RADIUS, epsilon=1e-3)
    ProlatePlan(kspace_layout=_layout(), object_radius=1.5, epsilon=EPSILON)
    assert len(_cached_files(cache_directory)) == 3


def test_without_cache_nothing_is_stored(cache_directory):
    ProlatePlan(
        kspace_layout=_layout(),
        object_radius=OBJECT_RADIUS,
        epsilon=EPSILON,
        cache=False,
    )
    assert not _cached_files(cache_directory)


def test_small_plans_are_not_stored(tmp_path, monkeypatch):
    monkeypatch.setenv(CACHE_DIRECTORY_VARIABLE, str(tmp_path))
    plan = ProlatePlan(
        kspace_layout=_layout(), object_radius=OBJECT_RADIUS, epsilon=EPSILON
    )
    assert plan.dimension < build_module.PLAN_DISK_CACHE_MINIMUM_DIMENSION
    assert not _cached_files(tmp_path)


def test_a_cached_plan_warns_truncation_at_the_callers_line(cache_directory):
    for _ in range(2):
        with pytest.warns(AngularTruncationWarning) as record:
            ProlatePlan(
                kspace_layout=_layout(spokes=21),
                object_radius=OBJECT_RADIUS,
                epsilon=EPSILON,
            )
        assert os.path.normcase(record[0].filename) == os.path.normcase(__file__)
    assert len(_cached_files(cache_directory)) == 1


def test_a_cached_plan_warns_inadequacy_at_the_callers_line(cache_directory):
    rings = prolates(0, K_MAX * OBJECT_RADIUS, epsilon=EPSILON).size + 1
    for _ in range(2):
        with pytest.warns(ProlateAdequacyWarning, match="ring fit") as record:
            ProlatePlan(
                kspace_layout=_layout(rings=rings),
                object_radius=OBJECT_RADIUS,
                epsilon=EPSILON,
            )
        assert os.path.normcase(record[0].filename) == os.path.normcase(__file__)
    assert len(_cached_files(cache_directory)) == 1


def test_a_silent_plan_stays_silent_when_cached(cache_directory):
    for _ in range(2):
        with warnings.catch_warnings():
            warnings.simplefilter(action="error")
            ProlatePlan(
                kspace_layout=_layout(), object_radius=OBJECT_RADIUS, epsilon=EPSILON
            )
