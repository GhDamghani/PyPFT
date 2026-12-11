"""An independent reference for the NUFFT operator: the full NUDFT matrix.

Builds ``A`` itself, ``A[j, q] = h^2 exp(-i (kx_j x_q + ky_j y_q))``, from
coordinates computed here from the grid's three numbers: pixel ``(row, col)`` at
``((col - width / 2) h, (row - height / 2) h)``, ``y`` growing by row, and sample
``(k, i)`` at ``r_ki (cos a_i, sin a_i)``. Its conjugate transpose is the adjoint.
It imports nothing from ``pypft``, so a sign, axis or offset error shared by every
strategy cannot cancel against it. Small sizes only: the matrix is dense.
"""

import numpy as np


def pixel_coordinates(
    height: int, width: int, pixel_size: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(x, y)`` of every pixel, raveled in C (row-major) order."""
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    x = (cols - width / 2.0) * pixel_size
    y = (rows - height / 2.0) * pixel_size
    return x.ravel(), y.ravel()


def nudft_matrix(
    *,
    height: int,
    width: int,
    pixel_size: float,
    radii: np.ndarray,
    angles: np.ndarray,
) -> np.ndarray:
    """The operator ``A``, ``(n_radial * n_angular, height * width)``.

    :param height: Pixel rows.
    :param width: Pixel columns.
    :param pixel_size: The pixel side ``h``.
    :param radii: Sample radii, ``(n_radial, n_angular)``.
    :param angles: Spoke angles, ``(n_angular,)``.
    :returns: Rows in the samples' C order, columns in the pixels' C order.
    """
    x, y = pixel_coordinates(height=height, width=width, pixel_size=pixel_size)
    kx = (radii * np.cos(angles)[np.newaxis, :]).ravel()
    ky = (radii * np.sin(angles)[np.newaxis, :]).ravel()
    return pixel_size**2 * np.exp(-1j * (np.outer(kx, x) + np.outer(ky, y)))
