"""The Bessel-zero method's plan: the full PFT/IPFT pipeline on a ``BesselZeroGrid``.

``BesselZeroPlan.kspace_from_image`` chains the angular DFT (``pypft.dft``), a
per-harmonic, ``R``-scaled discrete Hankel transform (``scaled_hankel``) and an
angular IDFT, exactly as ``README.md``'s own diagram: ``f(r, theta) --DFT_theta-->
f_n(r) --H_n--> F_n(rho) --IDFT_phi--> F(rho, phi)``; ``image_from_kspace``
retraces the same three steps in the opposite direction. This ports Yao & Baddour's
own verified MATLAB appendix (PeerJ CS Part II, Appendix A-5/A-6) onto ``pypft.dft``'s
and ``pypft.dht``'s separately verified entry points.

Both directions follow PyPFT's own ``(radial, angular[, batch])`` layout
(``pypft.axes.PolarAxis``) -- **not** ``BesselZeroGrid.r``'s or
``pypft.bessel_zero.resample.sample_cartesian``'s ``(angular, radial)`` layout, the
natural shape for *building* the grid. Transpose a ``sample_cartesian`` result before
passing it to ``kspace_from_image``.

As a discrete transform, the two directions apply to any ``(n_radial, n_angular)``
array and invert each other to rounding error. As an approximation of the continuous
2-D Fourier transform, the input must be samples at the grid's own
``(r_pk, theta_p)`` -- a uniform polar array must first be interpolated along each
spoke onto ``BesselZeroGrid.r`` (``pypft.bessel_zero.resample.resample_uniform_polar``)
-- and the output then approximates the transform at ``(rho_qm, psi_q)``. Even on the
grid, that approximation carries the error of identifying a spoke's angular sample
index with a harmonic order, measured by the relative L2 error rather than by the
average dB error; see ``DESIGN_NOTES.md``, "Grid: the spatial row index is a spoke,
and the transform identifies it with a harmonic."
"""

from dataclasses import dataclass

import numpy as np

from pypft.axes import DEFAULT_BATCH_AXIS, PolarAxis
from pypft.bessel_zero.grid import BesselZeroGrid, _type_is_bessel_zero_grid
from pypft.bessel_zero.transform import (
    DEFAULT_PFT_IMPLEMENTATION,
    Direction,
    PFTImplementation,
    _validate_pft_input,
    scaled_hankel,
)
from pypft.dft import angular_dft, inverse_angular_dft
from pypft.methods import PolarPoints
from pypft.utils.validators import EnumValidator


@dataclass(frozen=True)
class BesselZeroPlan:
    """The Bessel-zero polar Fourier transform on one ``BesselZeroGrid``.

    Satisfies ``pypft.methods.PolarFourierPlan``. Frozen and hashable on its two
    parameters; the kernels it applies are cached by ``scaled_hankel`` itself.

    :param grid: The grid both sides of the transform are sampled on.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param implementation: How ``scaled_hankel`` applies the per-harmonic kernels.
    :type implementation: pypft.bessel_zero.transform.PFTImplementation
    :raises TypeError: If any field has the wrong type.
    :raises ValueError: If ``implementation`` is not a ``PFTImplementation`` member.

    """

    grid: BesselZeroGrid
    implementation: PFTImplementation = DEFAULT_PFT_IMPLEMENTATION

    def __post_init__(self) -> None:
        """Validate every field once, right after construction."""
        _type_is_bessel_zero_grid(value=self.grid)
        EnumValidator.type_is_enum(value=self.implementation)
        EnumValidator.value_is_enum_member(
            value=self.implementation, enum_class=PFTImplementation
        )

    @property
    def image_layout(self) -> PolarPoints:
        """The image-side sample points, ``grid.space_layout``."""
        return self.grid.space_layout

    @property
    def kspace_layout(self) -> PolarPoints:
        """The k-space-side sample points, ``grid.frequency_layout``."""
        return self.grid.frequency_layout

    def _apply(
        self, values: np.ndarray, *, direction: Direction, batch_axis: int
    ) -> np.ndarray:
        """Run the angular DFT, the scaled Hankel step and the angular IDFT.

        :param values: The samples to transform.
        :type values: np.ndarray
        :param direction: Which way the Hankel step goes.
        :type direction: pypft.bessel_zero.transform.Direction
        :param batch_axis: The batch axis, if ``values`` is a batch.
        :type batch_axis: int
        :returns: The transformed samples, on the same layout.
        :rtype: np.ndarray

        """
        _validate_pft_input(values=values, grid=self.grid, batch_axis=batch_axis)
        harmonic = angular_dft(x=values, axis=PolarAxis.ANGULAR)
        transformed = scaled_hankel(
            values=harmonic,
            grid=self.grid,
            direction=direction,
            axis=PolarAxis.RADIAL,
            angular_axis=PolarAxis.ANGULAR,
            implementation=self.implementation,
        )
        return inverse_angular_dft(X=transformed, axis=PolarAxis.ANGULAR)

    def kspace_from_image(
        self, values: np.ndarray, *, batch_axis: int = DEFAULT_BATCH_AXIS
    ) -> np.ndarray:
        """Compute the forward polar Fourier transform (PFT).

        The result is exactly invertible by ``image_from_kspace`` for any input. It
        approximates the continuous 2-D Fourier transform at ``grid.rho.T``,
        ``grid.psi`` only when ``values`` holds samples at ``grid.r.T``,
        ``grid.theta``, and even then with the spoke-to-harmonic identification
        error described in this module's docstring.

        :param values: The space-domain samples ``f(r, theta)``: a single sample on
            the grid's ``(n_radial, n_angular)`` layout, or a batch
            ``(n_radial, n_angular, batch)`` of them.
        :type values: np.ndarray
        :param batch_axis: The axis of ``values`` holding the batch dimension, only
            meaningful for a batch -- the only accepted value is
            ``pypft.axes.DEFAULT_BATCH_AXIS``.
        :type batch_axis: int
        :returns: The frequency-domain samples ``F(rho, phi)``, on the same layout.
        :rtype: np.ndarray
        :raises TypeError: If any argument has the wrong type.
        :raises ValueError: If ``values`` is neither a single sample nor a batch, or
            its shape does not match the grid.

        """
        return self._apply(
            values=values, direction=Direction.FORWARD, batch_axis=batch_axis
        )

    def image_from_kspace(
        self, values: np.ndarray, *, batch_axis: int = DEFAULT_BATCH_AXIS
    ) -> np.ndarray:
        """Compute the inverse polar Fourier transform (IPFT).

        The exact mirror of ``kspace_from_image``: ``F(rho, phi) --DFT_phi-->
        F_n(rho) --H_n--> f_n(r) --IDFT_theta--> f(r, theta)``. A round trip returns
        its input to rounding error for any input, which certifies invertibility,
        never accuracy.

        :param values: The frequency-domain samples ``F(rho, phi)``: a single sample
            on the grid's ``(n_radial, n_angular)`` layout, or a batch
            ``(n_radial, n_angular, batch)`` of them.
        :type values: np.ndarray
        :param batch_axis: The axis of ``values`` holding the batch dimension, only
            meaningful for a batch -- the only accepted value is
            ``pypft.axes.DEFAULT_BATCH_AXIS``.
        :type batch_axis: int
        :returns: The space-domain samples ``f(r, theta)``, on the same layout.
        :rtype: np.ndarray
        :raises TypeError: If any argument has the wrong type.
        :raises ValueError: If ``values`` is neither a single sample nor a batch, or
            its shape does not match the grid.

        """
        return self._apply(
            values=values, direction=Direction.INVERSE, batch_axis=batch_axis
        )
