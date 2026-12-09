"""An independent reference for the disk prolates' singular values.

Discretizes the finite Hankel operator ``(H phi)(x) = int_0^1 J_n(c x u) phi(u) u du``
on Gauss-Legendre nodes (Nystrom) and returns ``|c mu|``, the image amplitudes
``sqrt(lambda)``, in decreasing order. It imports nothing from ``pypft``: the
eigenvalues of the symmetrized kernel are accurate to rounding in absolute terms,
which is what the family strategies are checked against.
"""

import numpy as np
from scipy.special import jv, roots_legendre

#: Gauss-Legendre nodes of the discretization.
NODES = 240


def singular_values(order: int, bandwidth: float, *, nodes: int = NODES) -> np.ndarray:
    """``|c mu_k|`` of the order-``n`` finite Hankel operator, decreasing.

    :param order: The harmonic order ``n >= 0``.
    :type order: int
    :param bandwidth: The bandwidth ``c > 0``.
    :type bandwidth: float
    :param nodes: The number of Gauss-Legendre nodes.
    :type nodes: int
    :returns: ``nodes`` values, decreasing.
    :rtype: numpy.ndarray

    """
    x, w = roots_legendre(nodes)
    u = (x + 1.0) / 2.0
    root = np.sqrt(w / 2.0 * u)
    kernel = root[:, None] * jv(order, bandwidth * np.outer(u, u)) * root[None, :]
    return np.sort(np.abs(bandwidth * np.linalg.eigvalsh(kernel)))[::-1]
