"""PyPFT: a polar Fourier transform toolkit for polar-coordinate MR images.

Methods are peers, each a plan satisfying ``PolarFourierPlan``: so far the
Bessel-zero method (``pypft.bessel_zero``).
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
from .dht import (
    DHTImplementation,
    hankel_transform,
    inverse_hankel_transform,
    sample_points,
)
from .geometry import cartesian_to_polar, polar_to_cartesian
from .methods import PolarFourierPlan, PolarPoints, PolarSampleLayout, UniformPolarGrid
from .ring import (
    evaluate_frequency,
    evaluate_space,
    forward_pft_ring,
    inverse_pft_ring,
    sample_harmonics_cartesian,
    sample_harmonics_uniform_polar,
)
from .viz import plot_polar, render_cartesian

__all__ = [
    "BaseSignal",
    "BesselZeroGrid",
    "BesselZeroPlan",
    "DEFAULT_BATCH_AXIS",
    "DHTImplementation",
    "LimitKind",
    "PFTTrace",
    "POLAR_SAMPLE_NDIM",
    "PolarAxis",
    "PolarDomain",
    "PolarFourierPlan",
    "PolarFrequencyAngularSignal",
    "PolarFrequencyHarmonicSignal",
    "PolarPoints",
    "PolarSampleLayout",
    "PolarSpatialAngularSignal",
    "PolarSpatialHarmonicSignal",
    "UniformPolarGrid",
    "cartesian_to_polar",
    "evaluate_frequency",
    "evaluate_space",
    "forward_pft_ring",
    "hankel_transform",
    "inverse_hankel_transform",
    "inverse_pft_ring",
    "plot_polar",
    "plot_signal",
    "polar_to_cartesian",
    "render_cartesian",
    "render_signal",
    "resample_uniform_polar",
    "resample_uniform_polar_frequency",
    "sample_cartesian",
    "sample_harmonics_cartesian",
    "sample_harmonics_uniform_polar",
    "sample_points",
    "trace_image_from_kspace",
    "trace_kspace_from_image",
]
