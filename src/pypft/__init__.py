"""PyPFT: a polar Fourier transform toolkit for polar-coordinate MR images.

Methods are peers, each a plan satisfying ``PolarFourierPlan``: the Bessel-zero
method (``BesselZeroPlan``), the prolate method (``ProlatePlan``) and the NUFFT method
(``NufftPlan``); each method's own package holds the rest of its names. Built plans
are kept in a disk cache (``pypft.cache``): ``cache_directory`` says where,
``clear_cache`` deletes it.
"""

from .axes import DEFAULT_BATCH_AXIS, POLAR_SAMPLE_NDIM, PolarAxis
from .bessel_zero import (
    BaseSignal,
    BesselZeroGrid,
    BesselZeroPlan,
    LimitKind,
    PFTTrace,
    PolarDomain,
    PolarFrequencyAngularSignal,
    PolarFrequencyHarmonicSignal,
    PolarSpatialAngularSignal,
    PolarSpatialHarmonicSignal,
    plot_signal,
    render_signal,
    resample_uniform_polar,
    resample_uniform_polar_frequency,
    sample_cartesian,
    trace_image_from_kspace,
    trace_kspace_from_image,
)
from .cache import cache_directory, clear_cache
from .dht import (
    DHTImplementation,
    hankel_transform,
    inverse_hankel_transform,
    sample_points,
)
from .geometry import cartesian_to_polar, polar_to_cartesian
from .methods import (
    PixelGrid,
    PolarFourierPlan,
    PolarPoints,
    PolarSampleLayout,
    UniformPolarGrid,
)
from .nufft import NufftPlan
from .prolate import ProlatePlan
from .viz import plot_polar, render_cartesian

__all__ = [
    "DEFAULT_BATCH_AXIS",
    "POLAR_SAMPLE_NDIM",
    "BaseSignal",
    "BesselZeroGrid",
    "BesselZeroPlan",
    "DHTImplementation",
    "LimitKind",
    "NufftPlan",
    "PFTTrace",
    "PixelGrid",
    "PolarAxis",
    "PolarDomain",
    "PolarFourierPlan",
    "PolarFrequencyAngularSignal",
    "PolarFrequencyHarmonicSignal",
    "PolarPoints",
    "PolarSampleLayout",
    "PolarSpatialAngularSignal",
    "PolarSpatialHarmonicSignal",
    "ProlatePlan",
    "UniformPolarGrid",
    "cache_directory",
    "cartesian_to_polar",
    "clear_cache",
    "hankel_transform",
    "inverse_hankel_transform",
    "plot_polar",
    "plot_signal",
    "polar_to_cartesian",
    "render_cartesian",
    "render_signal",
    "resample_uniform_polar",
    "resample_uniform_polar_frequency",
    "sample_cartesian",
    "sample_points",
    "trace_image_from_kspace",
    "trace_kspace_from_image",
]
