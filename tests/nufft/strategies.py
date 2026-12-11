"""Parametrization over every NUFFT strategy, each skipped where it cannot run."""

import importlib
import importlib.util

import pytest

from pypft.nufft import NufftImplementation

from ..strategies import IMPLEMENTATION_ARGNAME


def cufinufft_usable() -> bool:
    """Tell whether ``cufinufft`` loads and CuPy sees a CUDA device."""
    try:
        importlib.import_module(name="cufinufft")
        cupy = importlib.import_module(name="cupy")
    except ImportError:
        return False
    try:
        return cupy.cuda.runtime.getDeviceCount() > 0
    except cupy.cuda.runtime.CUDARuntimeError:
        return False


#: Why each strategy may be unable to run, and whether it can here.
_SKIPS = {
    NufftImplementation.FINUFFT: (
        importlib.util.find_spec("finufft") is None,
        "finufft is not installed",
    ),
    NufftImplementation.CUFINUFFT: (
        not cufinufft_usable(),
        "cufinufft, CuPy or a CUDA device is missing",
    ),
}

#: Every strategy, each skipped where it cannot run.
STRATEGIES = [
    pytest.param(
        member,
        id=member.name,
        marks=pytest.mark.skipif(
            condition=_SKIPS.get(member, (False, ""))[0],
            reason=_SKIPS.get(member, (False, ""))[1],
        ),
    )
    for member in NufftImplementation
]
over_nufft_strategies = pytest.mark.parametrize(
    argnames=IMPLEMENTATION_ARGNAME, argvalues=STRATEGIES
)
