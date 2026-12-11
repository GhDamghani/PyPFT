"""Strategies computing the non-uniform discrete Fourier operator of a pixel image.

The operator ``A`` maps an image on a ``PixelGrid`` to its Fourier transform at
arbitrary k-space points, in PyPFT's convention (no ``2 pi`` in the exponent, ``k``
in radians per length unit)::

    (A f)(k_j) = h^2 sum_q f(x_q) exp(-i k_j . x_q),

``h`` the pixel size, ``x_q`` the pixel centers. Three operations share it: the
forward ``A``, its adjoint ``A^H c (x_q) = h^2 sum_j c_j exp(+i k_j . x_q)`` on the
same pixels, and the exponential sum ``sum_j c_j exp(+i k_j . x)`` at arbitrary
points ``x`` (no ``h^2``: a weighted inverse supplies its own scale).

Every strategy takes and returns two-dimensional arrays: points first, then one
batch axis; images flattened in C order are ``(height * width, batch)`` and
k-space samples ``(points, batch)``. The public functions in ``pypft.nufft`` do the
reshaping and validation.
"""

from types import ModuleType

import numpy as np

from pypft.methods import PixelGrid

#: The optional extra that installs ``finufft``.
NUFFT_EXTRA = "nufft"

#: Exponential rows held in memory at once by the direct sums.
NAIVE_CHUNK = 1024


class NufftUnavailableError(ImportError):
    """Raised when a strategy needs ``finufft`` and it is not installed."""


def _finufft() -> ModuleType:
    """Import ``finufft``, or explain how to install it.

    :returns: The ``finufft`` module.
    :rtype: ModuleType
    :raises NufftUnavailableError: If ``finufft`` is not installed.

    """
    try:
        import finufft
    except ImportError as error:
        raise NufftUnavailableError(
            "this NUFFT implementation needs the optional finufft package: "
            f'install it with pip install "pypft[{NUFFT_EXTRA}]"'
        ) from error
    return finufft


class BaseNufft:
    """The three operations every strategy computes, as class methods."""

    @classmethod
    def forward(
        cls,
        image: np.ndarray,
        grid: PixelGrid,
        kx: np.ndarray,
        ky: np.ndarray,
        tolerance: float,
    ) -> np.ndarray:
        """Compute ``A f`` at the points ``(kx, ky)``.

        :param image: The image, ``(height * width, batch)``, complex.
        :type image: np.ndarray
        :param grid: The image's pixel grid.
        :type grid: pypft.methods.PixelGrid
        :param kx: The points' ``x`` frequencies, ``(points,)``.
        :type kx: np.ndarray
        :param ky: The points' ``y`` frequencies, ``(points,)``.
        :type ky: np.ndarray
        :param tolerance: The relative accuracy requested of an approximation.
        :type tolerance: float
        :returns: The samples, ``(points, batch)``.
        :rtype: np.ndarray

        """
        raise NotImplementedError

    @classmethod
    def adjoint(
        cls,
        values: np.ndarray,
        grid: PixelGrid,
        kx: np.ndarray,
        ky: np.ndarray,
        tolerance: float,
    ) -> np.ndarray:
        """``A^H c`` on the pixels of ``grid``.

        :param values: The samples, ``(points, batch)``, complex.
        :type values: np.ndarray
        :param grid: The image's pixel grid.
        :type grid: pypft.methods.PixelGrid
        :param kx: The points' ``x`` frequencies, ``(points,)``.
        :type kx: np.ndarray
        :param ky: The points' ``y`` frequencies, ``(points,)``.
        :type ky: np.ndarray
        :param tolerance: The relative accuracy requested of an approximation.
        :type tolerance: float
        :returns: The image, ``(height * width, batch)``.
        :rtype: np.ndarray

        """
        raise NotImplementedError

    @classmethod
    def exponential_sum(
        cls,
        values: np.ndarray,
        kx: np.ndarray,
        ky: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        tolerance: float,
    ) -> np.ndarray:
        """``sum_j c_j exp(+i k_j . x)`` at the points ``(x, y)``.

        :param values: The samples ``c_j``, ``(points, batch)``, complex.
        :type values: np.ndarray
        :param kx: The samples' ``x`` frequencies, ``(points,)``.
        :type kx: np.ndarray
        :param ky: The samples' ``y`` frequencies, ``(points,)``.
        :type ky: np.ndarray
        :param x: The targets' ``x`` coordinates, ``(targets,)``.
        :type x: np.ndarray
        :param y: The targets' ``y`` coordinates, ``(targets,)``.
        :type y: np.ndarray
        :param tolerance: The relative accuracy requested of an approximation.
        :type tolerance: float
        :returns: The sums, ``(targets, batch)``.
        :rtype: np.ndarray

        """
        raise NotImplementedError


# ======================================================================================
# NAIVE: the direct sums
# ======================================================================================


class NaiveNufft(BaseNufft):
    """The sums as written: one exponential per (point, pixel) pair, in chunks.

    Exact up to rounding, whatever ``tolerance`` says, and ``O(points * pixels)``.
    """

    @staticmethod
    def _sum(
        values: np.ndarray,
        source_x: np.ndarray,
        source_y: np.ndarray,
        target_x: np.ndarray,
        target_y: np.ndarray,
        sign: float,
    ) -> np.ndarray:
        """``out_t = sum_s values_s exp(sign i (sx_s tx_t + sy_s ty_t))``."""
        out = np.empty(shape=(target_x.size, values.shape[1]), dtype=complex)
        for start in range(0, target_x.size, NAIVE_CHUNK):
            stop = start + NAIVE_CHUNK
            phase = np.outer(target_x[start:stop], source_x) + np.outer(
                target_y[start:stop], source_y
            )
            out[start:stop] = np.exp(sign * 1j * phase) @ values
        return out

    @classmethod
    def forward(
        cls,
        image: np.ndarray,
        grid: PixelGrid,
        kx: np.ndarray,
        ky: np.ndarray,
        tolerance: float,
    ) -> np.ndarray:
        """Compute ``A f`` by the direct sum; see ``BaseNufft.forward``."""
        area = grid.pixel_size**2
        return area * cls._sum(
            values=image,
            source_x=grid.x.ravel(),
            source_y=grid.y.ravel(),
            target_x=kx,
            target_y=ky,
            sign=-1.0,
        )

    @classmethod
    def adjoint(
        cls,
        values: np.ndarray,
        grid: PixelGrid,
        kx: np.ndarray,
        ky: np.ndarray,
        tolerance: float,
    ) -> np.ndarray:
        """``A^H c`` by the direct sum; see ``BaseNufft.adjoint``."""
        area = grid.pixel_size**2
        return area * cls.exponential_sum(
            values=values,
            kx=kx,
            ky=ky,
            x=grid.x.ravel(),
            y=grid.y.ravel(),
            tolerance=tolerance,
        )

    @classmethod
    def exponential_sum(
        cls,
        values: np.ndarray,
        kx: np.ndarray,
        ky: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        tolerance: float,
    ) -> np.ndarray:
        """Compute the exponential sum directly; see ``BaseNufft.exponential_sum``."""
        return cls._sum(
            values=values, source_x=kx, source_y=ky, target_x=x, target_y=y, sign=1.0
        )


# ======================================================================================
# FINUFFT: the Flatiron NUFFT library on the CPU
# ======================================================================================


def _mode_offset(size: int) -> float:
    """Return the pixel coordinate of mode index 0, in pixels.

    ``PixelGrid`` puts pixel ``p`` at ``p - size / 2``; ``finufft``'s mode ``m`` runs
    over ``-floor(size / 2) .. ``, so pixel ``p`` is mode ``m = p - floor(size / 2)``
    at coordinate ``m + offset``: ``0`` for an even size, ``-1/2`` for an odd one.
    """
    return size // 2 - size / 2.0


def _wrap(angle: np.ndarray) -> np.ndarray:
    """Fold radians per sample into ``[-pi, pi)``, exact for integer modes."""
    return np.mod(angle + np.pi, 2.0 * np.pi) - np.pi


class FinufftNufft(BaseNufft):
    """``finufft``'s types 2 (forward), 1 (adjoint) and 3 (exponential sum).

    Modes are pixel indices, so frequencies become radians per pixel
    (``k * pixel_size``), folded into ``[-pi, pi)``; the half-pixel offset of an odd
    grid is a per-point phase. The first ``finufft`` dimension is the image's rows
    (``y``), the second its columns (``x``). Batches are ``finufft``'s ``n_trans``.
    """

    @staticmethod
    def _offset_phase(grid: PixelGrid, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
        """``exp(-i k . offset)``: the pixel grid's shift from the mode lattice."""
        shift_x = _mode_offset(size=grid.width) * grid.pixel_size
        shift_y = _mode_offset(size=grid.height) * grid.pixel_size
        return np.exp(-1j * (kx * shift_x + ky * shift_y))

    @classmethod
    def forward(
        cls,
        image: np.ndarray,
        grid: PixelGrid,
        kx: np.ndarray,
        ky: np.ndarray,
        tolerance: float,
    ) -> np.ndarray:
        """Compute ``A f`` by a type-2 NUFFT; see ``BaseNufft.forward``."""
        batch = image.shape[1]
        modes = np.ascontiguousarray(
            image.T.reshape((batch,) + grid.shape), dtype=complex
        )
        samples = (
            _finufft()
            .nufft2d2(
                _wrap(angle=ky * grid.pixel_size),
                _wrap(angle=kx * grid.pixel_size),
                modes,
                eps=tolerance,
                isign=-1,
            )
            .reshape(batch, kx.size)
        )
        phase = cls._offset_phase(grid=grid, kx=kx, ky=ky)
        return grid.pixel_size**2 * (phase[:, np.newaxis] * samples.T)

    @classmethod
    def adjoint(
        cls,
        values: np.ndarray,
        grid: PixelGrid,
        kx: np.ndarray,
        ky: np.ndarray,
        tolerance: float,
    ) -> np.ndarray:
        """``A^H c`` by a type-1 NUFFT; see ``BaseNufft.adjoint``."""
        batch = values.shape[1]
        phase = cls._offset_phase(grid=grid, kx=kx, ky=ky)
        strengths = np.ascontiguousarray((np.conj(phase)[:, np.newaxis] * values).T)
        image = (
            _finufft()
            .nufft2d1(
                _wrap(angle=ky * grid.pixel_size),
                _wrap(angle=kx * grid.pixel_size),
                strengths,
                n_modes=grid.shape,
                eps=tolerance,
                isign=1,
            )
            .reshape(batch, grid.height * grid.width)
        )
        return grid.pixel_size**2 * image.T

    @classmethod
    def exponential_sum(
        cls,
        values: np.ndarray,
        kx: np.ndarray,
        ky: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        tolerance: float,
    ) -> np.ndarray:
        """Compute the exponential sum by a type-3 NUFFT."""
        batch = values.shape[1]
        sums = (
            _finufft()
            .nufft2d3(
                kx,
                ky,
                np.ascontiguousarray(values.T, dtype=complex),
                x,
                y,
                eps=tolerance,
                isign=1,
            )
            .reshape(batch, x.size)
        )
        return sums.T
