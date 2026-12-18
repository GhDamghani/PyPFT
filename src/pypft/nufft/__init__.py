"""The NUFFT method: pixel images reconstructed from k-space samples on any trajectory.

MR reconstructions built on the non-uniform FFT model the image as pixels on a
``pypft.methods.PixelGrid`` and its k-space as that image's Fourier transform at
the measured points, any trajectory::

    (A f)(k_j) = h^2 sum_q f(x_q) exp(-i k_j . x_q),

PyPFT's convention (no ``2 pi`` in the exponent, ``k`` in radians per length unit,
angles measured on image coordinates as ``pypft.geometry`` does), ``h`` the pixel
size. ``nufft_forward`` computes ``A``, ``nufft_adjoint`` its adjoint ``A^H`` on the
same pixels, and ``nufft_exponential_sum`` the sum ``sum_j c_j exp(+i k_j . x)`` at
any points. Every implementation (``NufftImplementation``) computes the same sums,
``NAIVE`` exactly and ``FINUFFT`` to the relative ``tolerance`` asked for: a
tolerance bounds the distance to the discrete sum, never to the continuous Fourier
transform the pixels approximate.

``NufftPlan`` is the method's ``pypft.methods.PolarFourierPlan``: ``A`` forward,
and one of two inverses (``NufftInverse``), the density-compensated adjoint
(DC-NUDFT) or the least-squares pixel image (LS-NUDFT), with the samples weighted
by a ``DensityCompensation``. Neither inverse is exact.

``FINUFFT`` needs the optional ``finufft`` package (``pip install "pypft[nufft]"``);
``CUFINUFFT``, the same sums on a CUDA GPU, needs ``cufinufft`` and the CUDA 12
runtime (``pip install "pypft[cuda12]"``) and takes CuPy arrays and PyTorch CUDA
tensors as well as NumPy arrays, returning the input's own library on its own
device, through the operator and both ``NufftPlan`` maps. Without its package a
strategy raises ``NufftUnavailableError``.
"""

from ._density import DensityCompensation
from ._functions import (
    DEFAULT_NUFFT_IMPLEMENTATION,
    DEFAULT_TOLERANCE,
    NufftImplementation,
    kspace_points,
    nufft_adjoint,
    nufft_exponential_sum,
    nufft_forward,
)
from ._operator import CUFINUFFT_EXTRA, NUFFT_EXTRA, NufftUnavailableError
from ._plan import (
    DEFAULT_CG_TOLERANCE,
    DEFAULT_MAX_ITERATIONS,
    NufftConvergenceWarning,
    NufftInverse,
    NufftPlan,
    PixelNyquistWarning,
)

__all__ = [
    "CUFINUFFT_EXTRA",
    "DEFAULT_CG_TOLERANCE",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_NUFFT_IMPLEMENTATION",
    "DEFAULT_TOLERANCE",
    "NUFFT_EXTRA",
    "DensityCompensation",
    "NufftConvergenceWarning",
    "NufftImplementation",
    "NufftInverse",
    "NufftPlan",
    "NufftUnavailableError",
    "PixelNyquistWarning",
    "kspace_points",
    "nufft_adjoint",
    "nufft_exponential_sum",
    "nufft_forward",
]
