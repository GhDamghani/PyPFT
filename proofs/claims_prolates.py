"""Proofs of §4-§5: Slepian's operator, the Zernike radial functions and their
recurrence, the tridiagonal matrix, Noll's identity and the compact projection.

Styles: symbolic (the operator, with Bessel recurrences), exact over a finite range
(the Zernike facts and the tridiagonal action, order by order) and term by term
(Noll's identity, the compact projection).
"""

import sympy as sp
from registry import Style, claim
from sympy_helpers import (
    I,
    polynomial_value,
    recurrence_coefficients,
    series_J,
    slepian_operator,
    zernike,
    zernike_polynomials,
    zernike_table,
)

ZERNIKE_ORDERS = range(0, 7)  # n = 0..6 in the Zernike claims

n_sym, omega = sp.symbols("n Omega", positive=True)
rho, r, t = sp.symbols("rho r t", positive=True)  # t = rho^2

# ======================================================================================
# §4.2 A differential operator with the same eigenfunctions
# ======================================================================================


def _reduce_orders(expression, z):
    """Express ``J_{n-2}`` .. ``J_{n+3}`` of ``z`` through ``J_n`` and ``J_{n+1}``."""
    j0, j1 = sp.besselj(n_sym, z), sp.besselj(n_sym + 1, z)
    rules = {
        sp.besselj(n_sym - 1, z): 2 * n_sym / z * j0 - j1,
        sp.besselj(n_sym + 2, z): 2 * (n_sym + 1) / z * j1 - j0,
    }
    rules[sp.besselj(n_sym - 2, z)] = (
        2 * (n_sym - 1) / z * rules[sp.besselj(n_sym - 1, z)] - j0
    )
    rules[sp.besselj(n_sym + 3, z)] = (
        2 * (n_sym + 2) / z * rules[sp.besselj(n_sym + 2, z)] - j1
    )
    return expression.subs(rules)


def _kernel_difference(potential_sign: int) -> bool:
    """Whether ``L_rho K = L_r K`` for ``K = J_n(Omega r rho)``, the potential term of
    ``L`` taken with ``potential_sign`` (``-1`` is Slepian's operator)."""
    z = omega * r * rho
    kernel = sp.besselj(n_sym, z)

    def operator(variable):
        return (
            sp.diff(variable * (1 - variable**2) * sp.diff(kernel, variable), variable)
            / variable
            - n_sym**2 / variable**2 * kernel
            + potential_sign * omega**2 * variable**2 * kernel
        )

    difference = sp.expand_func(operator(rho) - operator(r))
    difference = _reduce_orders(sp.expand(difference), z)
    return sp.simplify(sp.expand(difference)) == 0


@claim(
    name="kernel-operator-reduced",
    equation="kernel-operator-reduced",
    section="4.2",
    style=Style.SYMBOLIC,
    scope="symbolic n",
    fast=True,
    tested_by=("prolate/test_prolates.py::test_prolates_solve_the_eigen_equation",),
)
def kernel_operator_reduced():
    """Slepian's operator treats the kernel symmetrically: L_rho J_n(Omega r rho) = L_r
    J_n(Omega r rho).

    .. math::

        L_\\rho J_n(\\Omega r\\rho) = L_r J_n(\\Omega r\\rho), \\quad
        L_x = \\frac{1}{x}\\frac{d}{dx}\\left(x(1-x^2)\\frac{d}{dx}\\right)
        - \\frac{n^2}{x^2} - \\Omega^2 x^2

    Proof. After differentiating, every ``J_{n+k}`` is reduced to ``J_n`` and
    ``J_{n+1}`` by Bessel's recurrence (``bessel-recurrence``); the difference
    simplifies to zero for a symbolic order ``n``.

    Paper: §4.2, Eq. ``<<kernel-operator-reduced>>``.
    """
    return _kernel_difference(potential_sign=-1)


@claim(
    name="kernel-operator-reduced/control",
    equation="kernel-operator-reduced",
    section="4.2",
    style=Style.SYMBOLIC,
    scope="symbolic n",
    control=True,
    fast=True,
)
def kernel_operator_reduced__control():
    """CONTROL (must fail): the kernel symmetry with the potential term's sign flipped.

    Replaces ``- Omega^2 x^2`` by ``+ Omega^2 x^2`` in ``L``.
    """
    return _kernel_difference(potential_sign=+1)


# ======================================================================================
# §4.3 The Zernike radial functions
# ======================================================================================


def _recurrence_holds(order: int, m: int, delta_shift=0) -> bool:
    """Whether ``(2t - 1) Q_m = o_{m-1} Q_{m-1} + (Delta_m + delta_shift) Q_m
    + o_m Q_{m+1}`` for ``Q = Q^order``, in ``t = rho^2``."""
    n = sp.Integer(order)
    table = zernike_table(order)
    delta, off = recurrence_coefficients(m, n)
    lhs = (2 * t - 1) * polynomial_value(table[m], t)
    rhs = (delta + delta_shift) * polynomial_value(
        table[m], t
    ) + off * polynomial_value(table[m + 1], t)
    if m > 0:
        rhs += recurrence_coefficients(m - 1, n)[1] * polynomial_value(table[m - 1], t)
    return sp.simplify(sp.expand(lhs - rhs)) == 0


@claim(
    name="zernike-orthonormal",
    equation="zernike-orthonormal",
    section="4.3",
    style=Style.EXACT_FINITE_RANGE,
    scope="n = 0..6, m = 0..4",
    fast=True,
    tested_by=("prolate/test_zernike.py::test_zernike_radial_is_orthonormal",),
)
def zernike_orthonormal():
    """The Zernike radial functions Q^n_m are orthonormal for int_0^1 . . rho drho, with
    Q^n_0 = sqrt(2(n+1)) rho^n.

    .. math::

        \\int_0^1 Q^n_m Q^n_{m'}\\,\\rho\\,d\\rho = \\delta_{mm'}, \\quad
        Q^n_0 = \\sqrt{2(n+1)}\\,\\rho^n

    Proof. Gram matrices of the Gram-Schmidt polynomials (``zernike_table``) in exact
    arithmetic, order by order.

    Paper: §4.3, Eq. ``<<zernike-orthonormal>>``.
    """
    ok = True
    for order in ZERNIKE_ORDERS:
        n = sp.Integer(order)
        table = zernike_table(order)
        ok &= sp.simplify(zernike(order, 0, rho) - sp.sqrt(2 * (n + 1)) * rho**n) == 0
        for p in range(5):
            for q in range(p, 5):
                gram = sum(
                    a * b / (2 * n + 2 * (i + j) + 2)
                    for i, a in enumerate(table[p])
                    for j, b in enumerate(table[q])
                )
                ok &= sp.simplify(gram - (1 if p == q else 0)) == 0
    return ok


@claim(
    name="zernike-eigenvalue",
    equation="zernike-eigenvalue",
    section="4.3",
    style=Style.EXACT_FINITE_RANGE,
    scope="n = 0..6, m = 0..4",
    fast=True,
)
def zernike_eigenvalue():
    """At Omega = 0, the Zernike functions are eigenfunctions of L: L Q^n_m = -l(l+2)
    Q^n_m, l = n + 2m.

    .. math::

        L\\big|_{\\Omega=0} Q^n_m = -l(l+2)\\, Q^n_m, \\quad l = n + 2m

    Proof. Exact differentiation of each ``Q^n_m``, order by order.

    Paper: §4.3, Eq. ``<<zernike-eigenvalue>>``.
    """
    ok = True
    for order in ZERNIKE_ORDERS:
        n = sp.Integer(order)
        for m in range(5):
            expression = zernike(order, m, rho)
            degree = n + 2 * m
            residual = (
                slepian_operator(expression, rho, order=n, omega=0)
                + degree * (degree + 2) * expression
            )
            ok &= sp.simplify(sp.expand(residual)) == 0
    return ok


@claim(
    name="zernike-recurrence",
    equation="zernike-recurrence",
    section="4.3",
    style=Style.EXACT_FINITE_RANGE,
    scope="n = 0..6, m = 0..3",
    fast=True,
    tested_by=("prolate/test_zernike.py::test_zernike_strategies_agree",),
)
def zernike_recurrence():
    """The Zernike three-term recurrence (2 rho^2 - 1) Q_m = o_{m-1} Q_{m-1} + Delta_m
    Q_m + o_m Q_{m+1}.

    .. math::

        (2\\rho^2 - 1) Q^n_m = o_{m-1} Q^n_{m-1} + \\Delta_m Q^n_m + o_m Q^n_{m+1}

    Proof. Exact polynomial identity in ``t = rho^2``, order by order, with the
    coefficients of ``recurrence_coefficients``.

    Paper: §4.3, Eq. ``<<zernike-recurrence>>``.
    """
    return all(
        _recurrence_holds(order, m) for order in ZERNIKE_ORDERS for m in range(4)
    )


@claim(
    name="zernike-recurrence/control",
    equation="zernike-recurrence",
    section="4.3",
    style=Style.EXACT_FINITE_RANGE,
    scope="n = 2, m = 1",
    control=True,
    fast=True,
)
def zernike_recurrence__control():
    """CONTROL (must fail): the Zernike recurrence with Delta_1 changed by 1/10.

    Perturbs one diagonal coefficient of ``zernike-recurrence`` at ``n = 2``.
    """
    return _recurrence_holds(2, 1, delta_shift=sp.Rational(1, 10))


# ======================================================================================
# §4.4 The prolates are eigenvectors of a tridiagonal matrix
# ======================================================================================


@claim(
    name="tridiagonal-action",
    equation="tridiagonal-action",
    section="4.4",
    style=Style.EXACT_FINITE_RANGE,
    scope="n = 0..6, m = 0..3, symbolic Omega",
    fast=True,
    tested_by=("prolate/test_prolates.py::test_prolate_strategies_agree",),
)
def tridiagonal_action():
    """-L acts on the Zernike functions as a tridiagonal matrix.

    .. math::

        -L Q_m = l(l+2) Q_m + \\frac{\\Omega^2}{2}\\left(o_{m-1} Q_{m-1}
        + (1 + \\Delta_m) Q_m + o_m Q_{m+1}\\right)

    Proof. Exact differentiation of each ``Q^n_m`` with a symbolic ``Omega``,
    order by order; ``rho^2 Q_m`` is reduced by ``zernike-recurrence``.

    Paper: §4.4, Eq. ``<<tridiagonal-action>>``.
    """
    ok = True
    for order in ZERNIKE_ORDERS:
        n = sp.Integer(order)
        for m in range(4):
            degree = n + 2 * m
            delta, off = recurrence_coefficients(m, n)
            rhs = degree * (degree + 2) * zernike(order, m, rho) + omega**2 / 2 * (
                (1 + delta) * zernike(order, m, rho) + off * zernike(order, m + 1, rho)
            )
            if m > 0:
                rhs += (
                    omega**2
                    / 2
                    * recurrence_coefficients(m - 1, n)[1]
                    * zernike(order, m - 1, rho)
                )
            residual = (
                -slepian_operator(zernike(order, m, rho), rho, order=n, omega=omega)
                - rhs
            )
            ok &= sp.simplify(sp.expand(residual)) == 0
    return ok


# ======================================================================================
# §4.5 From the eigenvector to the image and k-space
# ======================================================================================


@claim(
    name="noll/m0",
    equation="noll",
    section="4.5",
    style=Style.TERM_BY_TERM,
    scope="symbolic n and term index t",
    tested_by=("prolate/test_zernike.py::test_noll_identity",),
)
def noll__m0():
    """Noll's identity at m = 0: int_0^1 rho^n J_n(z rho) rho drho = J_{n+1}(z)/z.

    .. math::

        \\int_0^1 \\rho^n J_n(z\\rho)\\,\\rho\\,d\\rho = \\frac{J_{n+1}(z)}{z}

    Proof. Term ``t`` of each side's power series, for a symbolic order ``n`` and a
    symbolic term index ``t``; their ratio simplifies to 1.

    Paper: §4.5, Eq. ``<<noll>>``.
    """
    term = sp.Symbol("t", integer=True, nonnegative=True)
    z = sp.Symbol("z", positive=True)
    lhs_term = (
        (-1) ** term
        / (sp.factorial(term) * sp.gamma(term + n_sym + 1))
        * (z / 2) ** (2 * term + n_sym)
        / (2 * n_sym + 2 * term + 2)
    )
    rhs_term = (
        (-1) ** term
        / (sp.factorial(term) * sp.gamma(term + n_sym + 2))
        * (z / 2) ** (2 * term + n_sym + 1)
        / z
    )
    ratio = sp.simplify(sp.gammasimp(lhs_term / rhs_term))
    return sp.simplify(ratio - 1) == 0


@claim(
    name="noll/general",
    equation="noll",
    section="4.5",
    style=Style.TERM_BY_TERM,
    scope="n = 0..4, m = 0..4, to z^40",
    tested_by=("prolate/test_zernike.py::test_noll_identity",),
)
def noll__general():
    """Noll's identity: int_0^1 Q^n_m J_n(z rho) rho drho = sqrt(2(l+1)) (-1)^m
    J_{l+1}(z)/z.

    .. math::

        \\int_0^1 Q^n_m(\\rho) J_n(z\\rho)\\,\\rho\\,d\\rho
        = \\sqrt{2(l+1)}\\,(-1)^m \\frac{J_{l+1}(z)}{z}, \\quad l = n + 2m

    Proof. With ``J_n`` as its power series, the left side is a sum of polynomial
    moments; every power of ``z`` agrees with the right side's series.

    Paper: §4.5, Eq. ``<<noll>>``.
    """
    z = sp.Symbol("z", positive=True)
    ok = True
    for order in range(5):
        polys = zernike_polynomials(5, n=sp.Integer(order))
        for m in range(5):
            degree = order + 2 * m
            lhs = 0
            for term in range(21):
                bessel = (
                    (-1) ** term
                    / (sp.factorial(term) * sp.factorial(term + order))
                    * (z / 2) ** (2 * term + order)
                )
                moment = sum(
                    c / sp.Integer(2 * order + 2 * i + 2 * term + 2)
                    for i, c in enumerate(polys[m])
                )
                lhs += bessel * moment
            rhs = (
                sp.sqrt(2 * (degree + 1))
                * (-1) ** m
                * sum(
                    (-1) ** term
                    / (sp.factorial(term) * sp.factorial(term + degree + 1))
                    * (z / 2) ** (2 * term + degree + 1)
                    for term in range(21)
                )
                / z
            )
            difference = sp.expand(sp.simplify(lhs - rhs))
            low = sum(difference.coeff(z, k) * z**k for k in range(0, 41))
            ok &= sp.simplify(low) == 0
    return ok


# ======================================================================================
# §5.8 The forward direction from a known image
# ======================================================================================


def _compact_projection_difference(n: int, m: int, terms: int, phase_sign: int):
    """The coefficient of ``f_n = r^|n| (1 + r^2)`` on ``Q^|n|_m`` minus its compact
    projection with the phase ``i^(phase_sign |n|)``, as an expression in
    ``rho_max``."""
    radius, rho_max, x, rho_hat = sp.symbols("R rho_max x rho_hat", positive=True)
    big_omega = sp.Symbol("Omega", positive=True)
    order = abs(n)
    image = r**order * (1 + r**2)
    phi = zernike(order, m, rho_hat)
    # the harmonic transform of the image, zero past R
    harmonic = (
        2
        * sp.pi
        * I ** (-n)
        * sp.integrate(
            sp.expand(image * series_J(n, 2 * sp.pi * rho * r, terms) * r),
            (r, 0, radius),
        )
    )
    # the coefficient: the k-space harmonic projected onto phi on the unit disk
    coefficient = sp.integrate(
        sp.expand(harmonic.subs(rho, rho_max * rho_hat) * phi * rho_hat),
        (rho_hat, 0, 1),
    )
    # the finite Hankel operator of order |n| applied to phi, at x = r / R
    operator = sp.integrate(
        sp.expand(series_J(order, big_omega * x * rho_hat, terms) * phi * rho_hat),
        (rho_hat, 0, 1),
    )
    projection = (
        2
        * sp.pi
        * I ** (phase_sign * order)
        * radius**2
        * sp.integrate(sp.expand(image.subs(r, radius * x) * operator * x), (x, 0, 1))
    ).subs(big_omega, 2 * sp.pi * rho_max * radius)
    return sp.expand(coefficient - projection), rho_max


@claim(
    name="compact-projection",
    equation="compact-projection",
    section="5.8",
    style=Style.TERM_BY_TERM,
    scope="|n| <= 2 (both signs), m <= 1, to rho_max^(2|n|+8), symbolic rho_max, R",
    fast=True,
    tested_by=("prolate/test_plan.py::test_compact_projection_gives_the_coefficients",),
)
def compact_projection():
    """Compact projection: a k-space coefficient is 2 pi i^-|n| R^2 times the image
    projected on T phi.

    .. math::

        \\int_0^1 F_n(\\rho_{\\max}\\hat\\rho)\\,\\varphi(\\hat\\rho)\\,
        \\hat\\rho\\,d\\hat\\rho
        = 2\\pi i^{-|n|} R^2 \\int_0^1 f_n(Rx)\\,(T\\varphi)(x)\\,x\\,dx

    with ``T`` the finite Hankel operator of ``Omega = 2 pi rho_max R``, so
    ``T phi = mu phi`` gives ``2 pi i^-|n| mu`` times the image's projection.

    Proof. For ``f_n = r^|n| (1 + r^2)`` on ``[0, R]`` and ``phi = Q^|n|_m``, both
    sides are polynomial integrals with ``J`` as its power series; every power of
    ``rho_max`` agrees.

    Paper: §5.8, Eq. ``<<compact-projection>>``.
    """
    terms = 4
    ok = True
    for n in range(-2, 3):
        for m in range(2):
            difference, rho_max = _compact_projection_difference(
                n, m, terms, phase_sign=-1
            )
            ok &= all(
                sp.simplify(difference.coeff(rho_max, k)) == 0
                for k in range(2 * abs(n) + 2 * terms)
            )
    return ok


@claim(
    name="compact-projection/control",
    equation="compact-projection",
    section="5.8",
    style=Style.TERM_BY_TERM,
    scope="n = 1, m = 0",
    control=True,
    fast=True,
)
def compact_projection__control():
    """CONTROL (must fail): the compact projection with the phase i^+|n|.

    Flips the phase of ``compact-projection`` at ``n = 1``.
    """
    difference, _ = _compact_projection_difference(1, 0, 4, phase_sign=+1)
    return sp.simplify(difference) == 0
