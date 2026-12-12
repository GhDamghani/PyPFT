"""SymPy building blocks shared by the claim modules: Bessel power series, the constant
term of a Laurent polynomial (an angular integral over a full turn), the plane wave's
angular expansion and the Zernike radial functions with their operator and recurrence.

Notation follows the paper's §0: ``Omega = 2 pi rho_max R`` is the space-bandwidth
number, ``rho_hat = rho / rho_max`` the normalized frequency radius.
"""

from functools import cache

import sympy as sp

I = sp.I

ZERNIKE_COUNT = 5  # Q^n_0 .. Q^n_4 per order in ``zernike_table``

# ======================================================================================
# Bessel functions and angular integrals
# ======================================================================================


def series_J(n: int, z, terms: int):
    """J_n(z) for any integer ``n``, as its power series to ``terms`` terms, using
    J_{-m} = (-1)^m J_m for a negative order."""
    m = abs(n)
    series = sum(
        (-1) ** k / (sp.factorial(k) * sp.factorial(k + m)) * (z / 2) ** (2 * k + m)
        for k in range(terms)
    )
    return series if n >= 0 else (-1) ** m * series


def constant_term(expression, variable):
    """The term of a Laurent polynomial in ``variable`` that does not contain it.

    With ``variable = e^{i a}``, this is ``(1 / 2 pi)`` times the integral over a full
    turn in ``a``: every other power integrates to zero.
    """
    return sp.Add(
        *[
            term
            for term in sp.Add.make_args(sp.expand(expression))
            if not term.has(variable)
        ]
    )


def plane_wave(z, u, v, order: int):
    """``exp(-i z cos(a - b))`` to ``z^order``, with ``u = e^{i a}`` and ``v = e^{i
    b}``,
    as a Laurent polynomial in ``u`` and ``v``."""
    return sum(
        (-I * z) ** k * ((u / v + v / u) / 2) ** k / sp.factorial(k)
        for k in range(order + 1)
    )


# ======================================================================================
# Zernike radial functions
# ======================================================================================


def zernike_polynomials(count: int, n):
    """Orthonormal ``Q^n_m`` (``m < count``) for ``int_0^1 . . rho drho``.

    Gram-Schmidt on ``rho^(n + 2j)``, with ``n`` symbolic or an integer; each is
    returned as the coefficient list, in ``t = rho^2``, of the factor multiplying
    ``rho^n``.
    """

    def inner(a, b):  # <rho^n t^a, rho^n t^b> = 1 / (2n + 2(a+b) + 2)
        return sp.Rational(1) / (2 * n + 2 * (a + b) + 2)

    def pair(p, q):
        return sum(
            pc * qc * inner(i, j) for i, pc in enumerate(p) for j, qc in enumerate(q)
        )

    basis = []
    for m in range(count):
        poly = [sp.Integer(0)] * m + [sp.Integer(1)]
        for q in basis:
            overlap = pair(poly, q)
            width = max(len(poly), len(q))
            poly = [
                sp.simplify(
                    (poly[i] if i < len(poly) else 0)
                    - overlap * (q[i] if i < len(q) else 0)
                )
                for i in range(width)
            ]
        norm = sp.sqrt(sp.simplify(pair(poly, poly)))
        basis.append([sp.simplify(c / norm) for c in poly])
    return basis


@cache
def zernike_table(order: int) -> list:
    """``zernike_polynomials(ZERNIKE_COUNT, n=order)`` for an integer ``order``."""
    return zernike_polynomials(ZERNIKE_COUNT, n=sp.Integer(order))


def as_expression(poly, n, variable):
    """``variable^n * poly(variable^2)`` as an expression."""
    return variable**n * sum(c * variable ** (2 * i) for i, c in enumerate(poly))


def zernike(order: int, m: int, variable):
    """``Q^order_m(variable)`` as an expression, for an integer ``order >= 0``."""
    return as_expression(
        zernike_table(order)[m], n=sp.Integer(order), variable=variable
    )


def polynomial_value(poly, variable):
    """``poly(variable)`` for a coefficient list ``poly``."""
    return sum(c * variable**i for i, c in enumerate(poly))


def slepian_operator(expression, variable, order, omega):
    """Slepian's operator ``L`` of §4.2 in ``variable``:
    ``(1/x) d/dx (x (1 - x^2) d/dx) - order^2 / x^2 - Omega^2 x^2``."""
    return (
        sp.diff(variable * (1 - variable**2) * sp.diff(expression, variable), variable)
        / variable
        - order**2 / variable**2 * expression
        - omega**2 * variable**2 * expression
    )


def recurrence_coefficients(m, n):
    """``(Delta_m, o_m)`` of the Zernike three-term recurrence (§4.3) for ``Q^n_m``."""
    degree = n + 2 * m
    delta = sp.Integer(0) if degree == 0 else n**2 / (degree * (degree + 2))
    following = n + 2 * (m + 1)
    off = 2 * (m + 1) * (m + 1 + n) / (following * sp.sqrt(following**2 - 1))
    return delta, off
