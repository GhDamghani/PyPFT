"""The Bessel-zero method: Baddour's DHT on an order-dependent Bessel-zero grid.

A ``BesselZeroGrid`` (PeerJ CS Part II, Eqs. 14-17) and a ``BesselZeroPlan`` on it
give a discrete polar Fourier transform that is exactly invertible on that grid. Data
reaches the grid through ``sample_cartesian`` (an ordinary image) or
``resample_uniform_polar``/``resample_uniform_polar_frequency`` (uniform polar
arrays). The domain signals (``PolarSpatialAngularSignal``, ...) walk the same chain
one verified step at a time.
"""

from .domains import (
    BaseSignal,
    PolarDomain,
    PolarFrequencyAngularSignal,
    PolarFrequencyHarmonicSignal,
    PolarSpatialAngularSignal,
    PolarSpatialHarmonicSignal,
)
from .grid import AdequacyWarning, BesselZeroGrid, LimitKind, NyquistWarning
from .plan import BesselZeroPlan
from .resample import (
    AngularUpsamplingWarning,
    RadiusCoverageError,
    resample_uniform_polar,
    resample_uniform_polar_frequency,
    sample_cartesian,
)
from .transform import (
    DEFAULT_PFT_IMPLEMENTATION,
    Direction,
    PFTImplementation,
    scaled_hankel,
)
from .viz import (
    PFTTrace,
    plot_signal,
    render_signal,
    trace_image_from_kspace,
    trace_kspace_from_image,
)

__all__ = [
    "DEFAULT_PFT_IMPLEMENTATION",
    "AdequacyWarning",
    "AngularUpsamplingWarning",
    "BaseSignal",
    "BesselZeroGrid",
    "BesselZeroPlan",
    "Direction",
    "LimitKind",
    "NyquistWarning",
    "PFTImplementation",
    "PFTTrace",
    "PolarDomain",
    "PolarFrequencyAngularSignal",
    "PolarFrequencyHarmonicSignal",
    "PolarSpatialAngularSignal",
    "PolarSpatialHarmonicSignal",
    "RadiusCoverageError",
    "plot_signal",
    "render_signal",
    "resample_uniform_polar",
    "resample_uniform_polar_frequency",
    "sample_cartesian",
    "scaled_hankel",
    "trace_image_from_kspace",
    "trace_kspace_from_image",
]
