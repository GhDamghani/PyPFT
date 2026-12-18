"""Density compensation weights of k-space samples.

A density-compensated reconstruction weights every sample by the k-space area it
stands for, so that ``(2 pi)^-2 sum_j w_j F(k_j) exp(i k_j . x)`` approximates the
inverse Fourier integral. Three choices of ``w_j``, each in squared radians per
squared length unit:

- ``CELL_AREA``: the polar cell of each sample, an annular sector between the
  midpoints to its radial neighbors on its spoke and half-way to the neighboring
  spokes' angles; a spoke's first sample at the origin gets a sector of the disk
  of radius half the first step. Exact bookkeeping for rings times spokes.
- ``VORONOI``: the area of each sample's Voronoi cell in the k-space plane, any
  trajectory; coincident samples share their cell, and a ring of guard points
  past the outermost sample bounds the outer cells.
- ``PIPE_MENON``: the fixed point of ``w <- w / (K w)``, Pipe and Menon's
  iteration, with the convolution ``K`` computed through the NUFFT operator: the
  density-compensated image of ``w`` on the pixel grid, times a Gaussian window,
  taken back to the samples. The window makes the kernel positive (the bare
  operator's is a Dirichlet kernel, whose negative lobes make the iteration
  oscillate); its width is ``PIPE_MENON_WINDOW_FRACTION`` of the grid's smaller
  side, so the kernel is as narrow as the grid allows.
"""

from enum import Enum, auto

import numpy as np
from scipy.spatial import Voronoi

from pypft.methods import PixelGrid

from ._operator import BaseNufft

#: The number of ``PIPE_MENON`` iterations.
PIPE_MENON_ITERATIONS = 20
#: The Gaussian window's standard deviation, as a fraction of the grid's smaller side.
PIPE_MENON_WINDOW_FRACTION = 0.25
#: Coordinates closer than this fraction of the largest radius are one point.
VORONOI_MERGE_TOLERANCE = 1e-9


class DensityCompensation(Enum):
    """How the samples of a density-compensated reconstruction are weighted."""

    CELL_AREA = auto()
    VORONOI = auto()
    PIPE_MENON = auto()


def _angular_widths(angles: np.ndarray) -> np.ndarray:
    """Return each spoke's angular width: half the gap to each neighbor."""
    order = np.argsort(angles)
    ordered = angles[order]
    gaps = np.diff(np.concatenate([ordered, [ordered[0] + 2.0 * np.pi]]))
    widths = np.empty_like(angles)
    widths[order] = (gaps + np.roll(gaps, shift=1)) / 2.0
    return widths


def cell_area_weights(radii: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Compute every sample's polar cell area.

    :param radii: The radius of every sample, ``(n_radial, n_angular)``, at least two
        per spoke, strictly increasing along each spoke and non-negative.
    :type radii: np.ndarray
    :param angles: The angle of every spoke, ``(n_angular,)``, distinct modulo
        ``2 pi``.
    :type angles: np.ndarray
    :returns: The weights, ``(n_radial, n_angular)``.
    :rtype: np.ndarray
    :raises ValueError: If a spoke has fewer than two samples, its radii do not
        increase, or a radius is negative.

    """
    if radii.shape[0] < 2:
        raise ValueError("CELL_AREA needs at least two samples per spoke")
    if np.any(radii < 0.0) or np.any(np.diff(radii, axis=0) <= 0.0):
        raise ValueError(
            "CELL_AREA needs non-negative radii increasing along every spoke"
        )
    middles = (radii[1:] + radii[:-1]) / 2.0
    inner = np.maximum(radii[0] - (radii[1] - radii[0]) / 2.0, 0.0)
    outer = radii[-1] + (radii[-1] - radii[-2]) / 2.0
    edges = np.concatenate([inner[np.newaxis], middles, outer[np.newaxis]])
    widths = _angular_widths(angles=np.mod(angles, 2.0 * np.pi))
    return widths[np.newaxis, :] / 2.0 * (edges[1:] ** 2 - edges[:-1] ** 2)


def _convex_polygon_area(corners: np.ndarray) -> float:
    """Return the area of a convex polygon given by its corners in any order."""
    offsets = corners - np.mean(corners, axis=0)
    ordered = offsets[np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))]
    following = np.roll(ordered, shift=-1, axis=0)
    cross = ordered[:, 0] * following[:, 1] - ordered[:, 1] * following[:, 0]
    return float(np.abs(np.sum(cross)) / 2.0)


def voronoi_weights(kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    """Compute every sample's Voronoi cell area in the k-space plane.

    :param kx: The samples' ``x`` frequencies, any shape.
    :type kx: np.ndarray
    :param ky: The samples' ``y`` frequencies, ``kx``'s shape.
    :type ky: np.ndarray
    :returns: The weights, ``kx``'s shape; coincident samples split their cell.
    :rtype: np.ndarray
    :raises ValueError: If fewer than three distinct points are given.

    """
    points = np.stack([kx.ravel(), ky.ravel()], axis=1)
    extent = float(np.max(np.hypot(points[:, 0], points[:, 1])))
    scale = VORONOI_MERGE_TOLERANCE * max(extent, 1.0)
    _, first, inverse, counts = np.unique(
        np.round(points / scale),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    if first.shape[0] < 3:
        raise ValueError("VORONOI needs at least three distinct k-space points")
    distinct = points[first]
    # Guard points one typical spacing past the outermost sample close every cell.
    spacing = np.sqrt(np.pi * extent**2 / first.shape[0])
    guard_radius = extent + spacing
    n_guard = max(int(np.ceil(2.0 * np.pi * guard_radius / spacing)), 8)
    guard_angles = np.arange(n_guard) * (2.0 * np.pi / n_guard)
    guard = guard_radius * np.stack([np.cos(guard_angles), np.sin(guard_angles)], 1)
    diagram = Voronoi(points=np.concatenate([distinct, guard]))
    areas = np.empty(first.shape[0])
    for index in range(first.shape[0]):
        corners = diagram.vertices[diagram.regions[diagram.point_region[index]]]
        areas[index] = _convex_polygon_area(corners=corners)
    return (areas / counts)[inverse.ravel()].reshape(kx.shape)


def pipe_menon_weights(
    *,
    strategy: type[BaseNufft],
    grid: PixelGrid,
    kx: np.ndarray,
    ky: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    """Iterate Pipe and Menon's density fixed point through the NUFFT operator.

    ``K w = A G A^H w / (h^2 (2 pi)^2)``, ``G`` the Gaussian window, is ``w``
    convolved with the window's Fourier transform, a positive kernel of unit
    integral: ``1`` at every sample for ideal weights.

    :param strategy: The operator's strategy.
    :type strategy: type[BaseNufft]
    :param grid: The pixel grid of the reconstruction.
    :type grid: pypft.methods.PixelGrid
    :param kx: The samples' ``x`` frequencies, flat.
    :type kx: np.ndarray
    :param ky: The samples' ``y`` frequencies, flat.
    :type ky: np.ndarray
    :param tolerance: The operator's relative accuracy.
    :type tolerance: float
    :returns: The weights, flat.
    :rtype: np.ndarray

    """
    scale = 1.0 / (grid.pixel_size**2 * (2.0 * np.pi) ** 2)
    width = PIPE_MENON_WINDOW_FRACTION * min(grid.shape) * grid.pixel_size
    window = np.exp(-(grid.radii**2) / (2.0 * width**2)).reshape(-1, 1)
    weights = np.ones(kx.shape[0])
    for _ in range(PIPE_MENON_ITERATIONS):
        image = strategy.adjoint(
            values=weights[:, np.newaxis].astype(complex),
            grid=grid,
            kx=kx,
            ky=ky,
            tolerance=tolerance,
        )
        response = strategy.forward(
            image=window * image, grid=grid, kx=kx, ky=ky, tolerance=tolerance
        )[:, 0]
        weights = weights / np.abs(scale * response)
    return weights
