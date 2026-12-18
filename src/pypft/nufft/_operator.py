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

import functools
import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np

from pypft.backend import (
    Array,
    ArrayNamespace,
    Device,
    array_namespace,
    device,
    from_numpy,
    is_numpy_array,
)
from pypft.methods import PixelGrid

#: The optional extra that installs ``finufft``.
NUFFT_EXTRA = "nufft"

#: The optional extra that installs ``cufinufft`` with CuPy, for CUDA 12.
CUFINUFFT_EXTRA = "cuda12"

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


def _cufinufft() -> ModuleType:
    """Import ``cufinufft``, or explain how to install it.

    :returns: The ``cufinufft`` module.
    :rtype: ModuleType
    :raises NufftUnavailableError: If ``cufinufft`` is not installed, or its library
        cannot load (it needs the CUDA 12 runtime and cuFFT).

    """
    try:
        cufinufft = importlib.import_module(name="cufinufft")
    except ImportError as error:
        raise NufftUnavailableError(
            "this NUFFT implementation needs the optional cufinufft package and the "
            f'CUDA 12 runtime: install it with pip install "pypft[{CUFINUFFT_EXTRA}]"'
        ) from error
    return cufinufft


class BaseNufft:
    """The three operations every strategy computes, as class methods."""

    #: Whether the strategy takes arrays of libraries other than NumPy.
    takes_array_api: bool = False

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


# ======================================================================================
# CUFINUFFT: the Flatiron NUFFT library on a CUDA GPU
# ======================================================================================


def _cupy() -> ModuleType:
    """Import CuPy, which carries a NumPy array to the GPU and back.

    :returns: The ``cupy`` module.
    :rtype: ModuleType
    :raises NufftUnavailableError: If CuPy is not installed.

    """
    try:
        cupy = importlib.import_module(name="cupy")
    except ImportError as error:
        raise NufftUnavailableError(
            "CUFINUFFT on a NumPy array needs CuPy to reach the GPU: install it "
            f'with pip install "pypft[{CUFINUFFT_EXTRA}]", or pass a CuPy or '
            "PyTorch CUDA array"
        ) from error
    return cupy


def _contiguous(value: Any) -> Any:
    """Return a C-contiguous CuPy array or PyTorch tensor, copying only if needed."""
    if hasattr(value, "contiguous"):  # PyTorch
        return value.contiguous()
    return _cupy().ascontiguousarray(value)


#: The NUFFT type whose plan takes the dimension instead of the mode counts.
TYPE_3 = 3

#: ``cufinufft``'s spreading method for types 1 and 2: driven by the nonuniform
#: points (``1``). A polar trajectory crowds its points near the k-space center,
#: where the default shared-memory method (``2``) contends: type 1 from a
#: 128-ring x 128-spoke trajectory onto 128 x 128 modes, batch 8, ``eps=1e-12``,
#: ``1`` > ``2`` by ~2.7×.
CUFINUFFT_GPU_METHOD = 1

#: ``cufinufft`` plans kept, each with its points on its device.
CUFINUFFT_PLAN_CACHE_MAXSIZE = 32


@dataclass(frozen=True)
class _Points:
    """Coordinate arrays as a hashable cache key: their ``float64`` bytes."""

    data: bytes
    count: int

    @classmethod
    def of(cls, *coordinates: np.ndarray) -> "_Points":
        """Stack and freeze equally sized coordinate arrays."""
        stacked = np.stack([np.asarray(c, dtype=np.float64) for c in coordinates])
        return cls(data=stacked.tobytes(), count=len(coordinates))

    def arrays(self) -> np.ndarray:
        """Return the coordinates, ``(count, points)``."""
        return np.frombuffer(self.data, dtype=np.float64).reshape(self.count, -1)


def _device_index(where: Device) -> int:
    """Return the CUDA device index of a CuPy or PyTorch device."""
    index = getattr(where.native, "index", None)
    if index is None:
        index = getattr(where.native, "id", 0)
    return int(index or 0)


@functools.lru_cache(maxsize=CUFINUFFT_PLAN_CACHE_MAXSIZE)
def _cufinufft_plan(
    nufft_type: int,
    n_modes: tuple[int, ...],
    n_trans: int,
    tolerance: float,
    isign: int,
    sources: _Points,
    targets: _Points | None,
    namespace: ArrayNamespace,
    where: Device,
) -> Any:
    """Build a ``cufinufft`` plan and set its points on ``where``, once.

    Setting the points sorts them on the GPU and planning the FFT costs more than
    a transform at the sizes PyPFT meets, so a plan is reused by every call with
    the same points, shape, batch, library and device.
    """
    plan = _cufinufft().Plan(
        nufft_type,
        n_modes[0] if nufft_type == TYPE_3 else n_modes,
        n_trans=n_trans,
        eps=tolerance,
        isign=isign,
        dtype="complex128",
        gpu_device_id=_device_index(where=where),
        **({} if nufft_type == TYPE_3 else {"gpu_method": CUFINUFFT_GPU_METHOD}),
    )

    def on_device(coordinates: np.ndarray) -> list[Array]:
        return [
            from_numpy(
                value=np.ascontiguousarray(row),
                namespace=namespace,
                device=where,
                dtype=namespace.float64,
            )
            for row in coordinates
        ]

    first, second = on_device(coordinates=sources.arrays())
    if targets is None:
        plan.setpts(first, second)
    else:
        target_x, target_y = on_device(coordinates=targets.arrays())
        plan.setpts(first, second, s=target_x, t=target_y)
    return plan


class CufinufftNufft(BaseNufft):
    """``cufinufft``'s types 2, 1 and 3, on the input's own CUDA device.

    The same mapping as ``FinufftNufft`` (radians per pixel, rows first, the odd
    grid's offset phase), computed on the GPU. A CuPy array or a PyTorch CUDA tensor
    stays on its device and in its library; a NumPy array is copied to the current
    CUDA device through CuPy and back. The points are geometry, NumPy; each set of
    points is copied to a device once, inside a cached ``cufinufft`` plan
    (``CUFINUFFT_PLAN_CACHE_MAXSIZE``).
    """

    takes_array_api = True

    @staticmethod
    def _on_gpu(values: Any) -> tuple[Any, bool]:
        """Move ``values`` to the GPU if it is a NumPy array.

        :returns: The GPU array, and whether it came from NumPy.
        :raises TypeError: If ``values`` is not a NumPy array, a CuPy array or a
            PyTorch tensor on a CUDA device.

        """
        if is_numpy_array(value=values):
            return _cupy().asarray(values), True
        native = device(value=values).native
        on_cuda = getattr(native, "type", None) == "cuda" or (
            type(native).__module__.startswith("cupy")
        )
        if not on_cuda:
            raise TypeError(
                "CUFINUFFT takes a NumPy array, a CuPy array or a PyTorch tensor on "
                f"a CUDA device, got {type(values).__name__} on {native}"
            )
        return values, False

    @staticmethod
    def _execute(
        values: Any,
        nufft_type: int,
        n_modes: tuple[int, ...],
        isign: int,
        tolerance: float,
        sources: _Points,
        targets: _Points | None = None,
    ) -> Any:
        """Run the cached plan for ``values``' batch, library and device."""
        plan = _cufinufft_plan(
            nufft_type=nufft_type,
            n_modes=n_modes,
            n_trans=int(values.shape[0]),
            tolerance=tolerance,
            isign=isign,
            sources=sources,
            targets=targets,
            namespace=array_namespace(value=values),
            where=device(value=values),
        )
        return plan.execute(_contiguous(value=values))

    @staticmethod
    def _phase(values: Any, grid: PixelGrid, kx: np.ndarray, ky: np.ndarray) -> Any:
        """``FinufftNufft``'s offset phase, as a ``(points, 1)`` column on the GPU."""
        xp = array_namespace(value=values)
        phase = FinufftNufft._offset_phase(grid=grid, kx=kx, ky=ky)
        return from_numpy(
            value=phase.reshape(-1, 1),
            namespace=xp,
            device=device(value=values),
            dtype=xp.complex128,
        )

    @staticmethod
    def _mode_points(grid: PixelGrid, kx: np.ndarray, ky: np.ndarray) -> _Points:
        """Return the points in radians per pixel, rows first."""
        return _Points.of(
            _wrap(angle=ky * grid.pixel_size), _wrap(angle=kx * grid.pixel_size)
        )

    @staticmethod
    def _back(values: Any, from_cpu: bool) -> Any:
        """Copy a result back to NumPy if its input came from NumPy."""
        return values.get() if from_cpu else values

    @classmethod
    def forward(
        cls,
        image: Any,
        grid: PixelGrid,
        kx: np.ndarray,
        ky: np.ndarray,
        tolerance: float,
    ) -> Any:
        """Compute ``A f`` by a type-2 NUFFT on the GPU; see ``BaseNufft.forward``."""
        image, from_cpu = cls._on_gpu(values=image)
        xp = array_namespace(value=image)
        batch = image.shape[1]
        modes = xp.reshape(
            xp.astype(xp.permute_dims(image, (1, 0)), xp.complex128),
            (batch,) + grid.shape,
        )
        samples = cls._execute(
            values=modes,
            nufft_type=2,
            n_modes=grid.shape,
            isign=-1,
            tolerance=tolerance,
            sources=cls._mode_points(grid=grid, kx=kx, ky=ky),
        )
        samples = xp.permute_dims(xp.reshape(samples, (batch, kx.size)), (1, 0))
        phase = cls._phase(values=image, grid=grid, kx=kx, ky=ky)
        return cls._back(
            values=grid.pixel_size**2 * (phase * samples), from_cpu=from_cpu
        )

    @classmethod
    def adjoint(
        cls,
        values: Any,
        grid: PixelGrid,
        kx: np.ndarray,
        ky: np.ndarray,
        tolerance: float,
    ) -> Any:
        """``A^H c`` by a type-1 NUFFT on the GPU; see ``BaseNufft.adjoint``."""
        values, from_cpu = cls._on_gpu(values=values)
        xp = array_namespace(value=values)
        batch = values.shape[1]
        phase = cls._phase(values=values, grid=grid, kx=kx, ky=ky)
        strengths = xp.permute_dims(
            xp.conj(phase) * xp.astype(values, xp.complex128), (1, 0)
        )
        image = cls._execute(
            values=strengths,
            nufft_type=1,
            n_modes=grid.shape,
            isign=1,
            tolerance=tolerance,
            sources=cls._mode_points(grid=grid, kx=kx, ky=ky),
        )
        image = xp.reshape(image, (batch, grid.height * grid.width))
        return cls._back(
            values=grid.pixel_size**2 * xp.permute_dims(image, (1, 0)),
            from_cpu=from_cpu,
        )

    @classmethod
    def exponential_sum(
        cls,
        values: Any,
        kx: np.ndarray,
        ky: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        tolerance: float,
    ) -> Any:
        """Compute the exponential sum by a type-3 NUFFT on the GPU."""
        values, from_cpu = cls._on_gpu(values=values)
        xp = array_namespace(value=values)
        batch = values.shape[1]
        strengths = xp.permute_dims(xp.astype(values, xp.complex128), (1, 0))
        sums = cls._execute(
            values=strengths,
            nufft_type=TYPE_3,
            n_modes=(2,),
            isign=1,
            tolerance=tolerance,
            sources=_Points.of(kx, ky),
            targets=_Points.of(x, y),
        )
        sums = xp.reshape(sums, (batch, x.size))
        return cls._back(values=xp.permute_dims(sums, (1, 0)), from_cpu=from_cpu)
