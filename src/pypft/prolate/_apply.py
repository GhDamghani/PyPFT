"""The per-harmonic matrices of a prolate plan, and the strategies applying them.

Every map of the prolate transform is block diagonal after an angular DFT: harmonic
``n``'s column of samples goes through one small matrix of its own. On the k-space
side the matrices are the ring matrix ``Phi_n`` (coefficients to rings) and its
weighted left inverse, the ring fit ``P_n = (Phi^T W Phi)^-1 Phi^T W``; on the image
side the image matrix ``G_n`` and the image fit ``G_n^+``. ``Operators`` holds them,
one entry per signed harmonic (harmonics ``n`` and ``-n`` share the arrays).

Strategies (``ApplyImplementation``):

- ``NAIVE``: a weighted ``numpy.linalg.lstsq`` per harmonic and per call for every
  fit, a per-harmonic loop of matrix products for every synthesis; the most literal
  transcription and the reference.
- ``PRECOMPUTED``: the same loop with the fits precomputed once per plan.
- ``STACKED``: every harmonic's matrix zero-padded into one ``(harmonics, rows,
  columns)`` stack, applied by one batched ``numpy.matmul`` over harmonics and batch.
- ``NUMBA``: the same stacks, applied by ``numba``-parallel loops over harmonics and
  rows that skip each harmonic's zero padding.

Columns go in and out as ``(samples, harmonics, batch)``, coefficients as
``(harmonics, K_max, batch)``, zero past each harmonic's own ``K_n``.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto
from functools import cached_property

import numpy as np
from numba import njit, prange


class ApplyImplementation(Enum):
    """Selectable strategies for applying a prolate plan's per-harmonic matrices."""

    NAIVE = auto()
    PRECOMPUTED = auto()
    STACKED = auto()
    NUMBA = auto()


class Side(Enum):
    """The two sample domains of a prolate plan."""

    KSPACE = auto()
    IMAGE = auto()


@dataclass(frozen=True, eq=False)
class Operators:
    """The per-harmonic matrices of one plan, indexed by signed harmonic.

    :ivar sizes: ``(H,)``, the prolates ``K_n`` of every harmonic.
    :ivar ring_matrices: ``Phi_n``, ``(n_radial, K_n)``, real.
    :ivar ring_weights: ``(n_radial,)``, the ring cells' areas in ``u du``.
    :ivar ring_fits: ``P_n``, ``(K_n, n_radial)``, real.
    :ivar image_matrices: ``G_n``, ``(n_image_radial, K_n)``, complex.
    :ivar image_weights: ``(n_image_radial,)``, the image rings' radii.
    :ivar image_fits: ``G_n^+``, ``(K_n, n_image_radial)``, complex.
    """

    sizes: np.ndarray
    ring_matrices: tuple[np.ndarray, ...]
    ring_weights: np.ndarray
    ring_fits: tuple[np.ndarray, ...]
    image_matrices: tuple[np.ndarray, ...]
    image_weights: np.ndarray
    image_fits: tuple[np.ndarray, ...]

    @property
    def largest_size(self) -> int:
        """The most prolates of any harmonic, ``K_max``.

        :rtype: int
        """
        return int(np.max(self.sizes))

    def matrices(self, side: Side) -> tuple[np.ndarray, ...]:
        """Return the synthesis matrices of ``side``.

        :param side: The sample domain.
        :type side: Side
        :rtype: tuple[np.ndarray, ...]
        """
        return self.ring_matrices if side is Side.KSPACE else self.image_matrices

    def fits(self, side: Side) -> tuple[np.ndarray, ...]:
        """Return the precomputed fits of ``side``.

        :param side: The sample domain.
        :type side: Side
        :rtype: tuple[np.ndarray, ...]
        """
        return self.ring_fits if side is Side.KSPACE else self.image_fits

    def weights(self, side: Side) -> np.ndarray:
        """Return the least-squares row weights of ``side``.

        :param side: The sample domain.
        :type side: Side
        :rtype: np.ndarray
        """
        return self.ring_weights if side is Side.KSPACE else self.image_weights

    def stacked_matrices(self, side: Side) -> np.ndarray:
        """Return the synthesis matrices of ``side``, stacked.

        :param side: The sample domain.
        :type side: Side
        :rtype: np.ndarray
        """
        return (
            self.stacked_ring_matrices
            if side is Side.KSPACE
            else self.stacked_image_matrices
        )

    def stacked_fits(self, side: Side) -> np.ndarray:
        """Return the precomputed fits of ``side``, stacked.

        :param side: The sample domain.
        :type side: Side
        :rtype: np.ndarray
        """
        return (
            self.stacked_ring_fits if side is Side.KSPACE else self.stacked_image_fits
        )

    def _stack(self, blocks: tuple[np.ndarray, ...], *, transpose: bool) -> np.ndarray:
        """Zero-pad ``blocks`` into one ``(H, rows, columns)`` complex stack."""
        rows = blocks[0].shape[1] if transpose else blocks[0].shape[0]
        shape = (
            (len(blocks), self.largest_size, rows)
            if transpose
            else (len(blocks), rows, self.largest_size)
        )
        stack = np.zeros(shape=shape, dtype=complex)
        for index, block in enumerate(blocks):
            if transpose:
                stack[index, : block.shape[0], :] = block
            else:
                stack[index, :, : block.shape[1]] = block
        return stack

    @cached_property
    def stacked_ring_matrices(self) -> np.ndarray:
        """``Phi_n`` stacked, ``(H, n_radial, K_max)``.

        :rtype: np.ndarray
        """
        return self._stack(blocks=self.ring_matrices, transpose=False)

    @cached_property
    def stacked_ring_fits(self) -> np.ndarray:
        """``P_n`` stacked, ``(H, K_max, n_radial)``.

        :rtype: np.ndarray
        """
        return self._stack(blocks=self.ring_fits, transpose=True)

    @cached_property
    def stacked_image_matrices(self) -> np.ndarray:
        """``G_n`` stacked, ``(H, n_image_radial, K_max)``.

        :rtype: np.ndarray
        """
        return self._stack(blocks=self.image_matrices, transpose=False)

    @cached_property
    def stacked_image_fits(self) -> np.ndarray:
        """``G_n^+`` stacked, ``(H, K_max, n_image_radial)``.

        :rtype: np.ndarray
        """
        return self._stack(blocks=self.image_fits, transpose=True)


class BaseApply(ABC):
    """A strategy applying a plan's per-harmonic matrices; classmethods only."""

    @classmethod
    @abstractmethod
    def fit(cls, operators: Operators, side: Side, columns: np.ndarray) -> np.ndarray:
        """Fit every harmonic's column: samples to coefficients.

        :param operators: The plan's matrices.
        :type operators: Operators
        :param side: The domain the columns sample.
        :type side: Side
        :param columns: ``(samples, H, batch)``, each harmonic's samples.
        :type columns: np.ndarray
        :returns: ``(H, K_max, batch)``, zero past each ``K_n``.
        :rtype: np.ndarray

        """

    @classmethod
    @abstractmethod
    def synthesize(
        cls, operators: Operators, side: Side, coefficients: np.ndarray
    ) -> np.ndarray:
        """Synthesize every harmonic's column: coefficients to samples.

        :param operators: The plan's matrices.
        :type operators: Operators
        :param side: The domain to sample.
        :type side: Side
        :param coefficients: ``(H, K_max, batch)``.
        :type coefficients: np.ndarray
        :returns: ``(samples, H, batch)``.
        :rtype: np.ndarray

        """


def _zero_coefficients(operators: Operators, batch: int) -> np.ndarray:
    """Return ``(H, K_max, batch)`` complex zeros, the fits' output."""
    return np.zeros(
        shape=(operators.sizes.size, operators.largest_size, batch), dtype=complex
    )


def _synthesize_per_harmonic(
    operators: Operators, side: Side, coefficients: np.ndarray
) -> np.ndarray:
    """One matrix product per harmonic, ``M_n a_n``."""
    matrices = operators.matrices(side=side)
    out = np.empty(
        shape=(matrices[0].shape[0], len(matrices), coefficients.shape[-1]),
        dtype=complex,
    )
    for index, matrix in enumerate(matrices):
        out[:, index, :] = matrix @ coefficients[index, : matrix.shape[1], :]
    return out


class NaiveApply(BaseApply):
    """A weighted least-squares solve per harmonic and per call."""

    @classmethod
    def fit(cls, operators: Operators, side: Side, columns: np.ndarray) -> np.ndarray:
        """See ``BaseApply.fit``."""
        root = np.sqrt(operators.weights(side=side))[:, None]
        matrices = operators.matrices(side=side)
        out = _zero_coefficients(operators=operators, batch=columns.shape[-1])
        for index, matrix in enumerate(matrices):
            out[index, : matrix.shape[1], :] = np.linalg.lstsq(
                root * matrix, root * columns[:, index, :], rcond=None
            )[0]
        return out

    @classmethod
    def synthesize(
        cls, operators: Operators, side: Side, coefficients: np.ndarray
    ) -> np.ndarray:
        """See ``BaseApply.synthesize``."""
        return _synthesize_per_harmonic(
            operators=operators, side=side, coefficients=coefficients
        )


class PrecomputedApply(BaseApply):
    """The precomputed fits, one matrix product per harmonic."""

    @classmethod
    def fit(cls, operators: Operators, side: Side, columns: np.ndarray) -> np.ndarray:
        """See ``BaseApply.fit``."""
        fits = operators.fits(side=side)
        out = _zero_coefficients(operators=operators, batch=columns.shape[-1])
        for index, fit in enumerate(fits):
            out[index, : fit.shape[0], :] = fit @ columns[:, index, :]
        return out

    @classmethod
    def synthesize(
        cls, operators: Operators, side: Side, coefficients: np.ndarray
    ) -> np.ndarray:
        """See ``BaseApply.synthesize``."""
        return _synthesize_per_harmonic(
            operators=operators, side=side, coefficients=coefficients
        )


class StackedApply(BaseApply):
    """Zero-padded stacks, one batched ``numpy.matmul`` over every harmonic."""

    @classmethod
    def fit(cls, operators: Operators, side: Side, columns: np.ndarray) -> np.ndarray:
        """See ``BaseApply.fit``."""
        stack = operators.stacked_fits(side=side)
        return np.matmul(stack, np.moveaxis(columns, source=1, destination=0))

    @classmethod
    def synthesize(
        cls, operators: Operators, side: Side, coefficients: np.ndarray
    ) -> np.ndarray:
        """See ``BaseApply.synthesize``."""
        stack = operators.stacked_matrices(side=side)
        return np.moveaxis(np.matmul(stack, coefficients), source=0, destination=1)


@njit(parallel=True, cache=True)
def _stacked_product(
    stack: np.ndarray, columns: np.ndarray, rows: np.ndarray, inner: np.ndarray
) -> np.ndarray:
    """``stack[h] @ columns[h]`` for every harmonic ``h``, skipping zero padding.

    Harmonic ``h`` uses only its first ``rows[h]`` rows and ``inner[h]`` columns
    of ``stack[h]``; its other output rows are zero.
    """
    harmonics, height, _ = stack.shape
    batch = columns.shape[2]
    out = np.zeros((harmonics, height, batch), dtype=np.complex128)
    for flat in prange(harmonics * height):
        h = flat // height
        i = flat % height
        if i >= rows[h]:
            continue
        for b in range(batch):
            acc = 0.0 + 0.0j
            for j in range(inner[h]):
                acc += stack[h, i, j] * columns[h, j, b]
            out[h, i, b] = acc
    return out


class NumbaApply(BaseApply):
    """The zero-padded stacks, applied by ``numba``-parallel loops."""

    @classmethod
    def fit(cls, operators: Operators, side: Side, columns: np.ndarray) -> np.ndarray:
        """See ``BaseApply.fit``."""
        stack = operators.stacked_fits(side=side)
        full = np.full(shape=operators.sizes.shape, fill_value=stack.shape[2])
        return _stacked_product(
            stack,
            np.ascontiguousarray(np.moveaxis(columns, source=1, destination=0)),
            operators.sizes,
            full,
        )

    @classmethod
    def synthesize(
        cls, operators: Operators, side: Side, coefficients: np.ndarray
    ) -> np.ndarray:
        """See ``BaseApply.synthesize``."""
        stack = operators.stacked_matrices(side=side)
        full = np.full(shape=operators.sizes.shape, fill_value=stack.shape[1])
        product = _stacked_product(
            stack,
            np.ascontiguousarray(coefficients, dtype=np.complex128),
            full,
            operators.sizes,
        )
        return np.moveaxis(product, source=0, destination=1)


APPLY_IMPLEMENTATIONS: dict[ApplyImplementation, type[BaseApply]] = {
    ApplyImplementation.NAIVE: NaiveApply,
    ApplyImplementation.PRECOMPUTED: PrecomputedApply,
    ApplyImplementation.STACKED: StackedApply,
    ApplyImplementation.NUMBA: NumbaApply,
}

#: The strategies that also apply a plan to an array of any array-API library
#: (``pypft.backend``), on that array's own device.
ARRAY_API_APPLY_IMPLEMENTATIONS: frozenset[ApplyImplementation] = frozenset(
    {ApplyImplementation.STACKED}
)

DEFAULT_APPLY_IMPLEMENTATION = ApplyImplementation.STACKED
"""Picked by ``benchmarks/run_prolate_benchmarks.py``: k-space to image on the
white paper's Gaussian plan (40 rings x 128 spokes, ``c = 70.2``, ``D = 2076``)
for a single sample: ``STACKED`` > ``NUMBA`` (~1.3×) > ``PRECOMPUTED`` (~2.6×) >
``NAIVE`` (~19×), each ratio against ``STACKED``; for a batch of 16: ``STACKED`` >
``PRECOMPUTED`` (~1.1×) > ``NUMBA`` (~1.2×) > ``NAIVE`` (~2.3×); all four agree to
1e-13. ``NUMBA``'s loops skip the zero padding but lose to BLAS's batched
products at these sizes."""
