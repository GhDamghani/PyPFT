"""An independent reference for the prolate transform's closed-form image.

Evaluates the inverse Fourier transform of a k-space function supported in the disk
``|k| <= k_max`` by direct 2-D quadrature,
``f(x) = (2 pi)^-2 int_{|k| <= k_max} F(k) e^{i k.x} d^2k``, with ``F(k) = int f(x)
e^{-i k.x} d^2x`` (PyPFT's convention): Gauss-Legendre nodes in the radius, equally
spaced angles (exact for the trigonometric polynomials a band-limited angular
dependence is). It imports nothing from ``pypft``: it checks the closed form's image
constant, its ``i^|n|`` factors and its Bessel orders against the definition.
"""

from collections.abc import Callable

import numpy as np
from scipy.special import roots_legendre

#: Gauss-Legendre nodes along the radius.
RADIAL_NODES = 200
#: Equally spaced angles.
ANGULAR_NODES = 256


def image_by_quadrature(
    kspace: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    k_max: float,
    radii: np.ndarray,
    angles: np.ndarray,
    radial_nodes: int = RADIAL_NODES,
    angular_nodes: int = ANGULAR_NODES,
) -> np.ndarray:
    """Return the inverse Fourier transform of ``kspace`` on ``|k| <= k_max``.

    :param kspace: ``F(rho, psi)`` at frequencies ``rho`` (radians per length
        unit) and angles ``psi``, broadcast arrays of equal shape.
    :type kspace: collections.abc.Callable
    :param k_max: The disk's radius.
    :type k_max: float
    :param radii: The image points' radii, 1-D.
    :type radii: numpy.ndarray
    :param angles: The image points' angles, 1-D, the same length.
    :type angles: numpy.ndarray
    :param radial_nodes: Gauss-Legendre nodes along the radius.
    :type radial_nodes: int
    :param angular_nodes: Equally spaced angles.
    :type angular_nodes: int
    :returns: ``f`` at the points, complex.
    :rtype: numpy.ndarray

    """
    x, w = roots_legendre(radial_nodes)
    rho = (x + 1.0) * k_max / 2.0
    radial_weights = w * k_max / 2.0 * rho
    psi = np.arange(angular_nodes) * (2.0 * np.pi / angular_nodes)
    angular_weight = 2.0 * np.pi / angular_nodes
    nodes_rho, nodes_psi = np.meshgrid(rho, psi, indexing="ij")
    weighted = kspace(nodes_rho, nodes_psi) * radial_weights[:, None] * angular_weight
    kx = nodes_rho * np.cos(nodes_psi)
    ky = nodes_rho * np.sin(nodes_psi)
    out = np.empty(radii.shape, dtype=complex)
    for index, (radius, angle) in enumerate(zip(radii, angles)):
        phase = kx * radius * np.cos(angle) + ky * radius * np.sin(angle)
        out[index] = np.sum(weighted * np.exp(1j * phase))
    return out / (2.0 * np.pi) ** 2
