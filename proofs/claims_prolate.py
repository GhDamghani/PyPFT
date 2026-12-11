"""Exact (SymPy) proofs of §3-§4: the prolates' operator, the Zernike recurrence, the
tridiagonal matrix, Noll's identity and the constants of the image."""

import sympy as sp
from registry import claim

I = sp.I

n_sym, omega = sp.symbols("n Omega", positive=True)
rho, r, t = sp.symbols("rho r t", positive=True)  # t = rho^2


def zernike_polynomials(count: int, n=n_sym):
    """Orthonormal Q^n_m (m < count) for the inner product int_0^1 . . rho drho, by
    Gram-Schmidt on rho^(n+2j) with symbolic n; returned as coefficient lists in
    ``t = rho^2`` of the factor multiplying ``rho^n``."""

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


def as_expression(poly, n=n_sym, variable=rho):
    """``rho^n * poly(rho^2)`` as an expression in ``rho``."""
    return variable**n * sum(c * variable ** (2 * i) for i, c in enumerate(poly))


def slepian(expression, order=n_sym, c=omega):
    """Slepian's operator (the Slepian operator equation of §4.2)."""
    return (
        sp.diff(rho * (1 - rho**2) * sp.diff(expression, rho), rho) / rho
        - order**2 / rho**2 * expression
        - c**2 * rho**2 * expression
    )


def _coefficients(m, n=n_sym):
    """The recurrence coefficients of the Zernike recurrence (§4.3) for Q^n_m."""
    degree = n + 2 * m
    delta = sp.Integer(0) if degree == 0 else n**2 / (degree * (degree + 2))
    nxt = n + 2 * (m + 1)
    off = 2 * (m + 1) * (m + 1 + n) / (nxt * sp.sqrt(nxt**2 - 1))
    return delta, off


ORDERS = range(0, 7)  # harmonics n = 0..6, exact arithmetic
QS = {order: zernike_polynomials(5, n=sp.Integer(order)) for order in ORDERS}


def _value(poly, variable=t):
    return sum(c * variable**i for i, c in enumerate(poly))


@claim(
    fast=True,
    equation="zernike-orthonormal",
    section="4.3",
    statement="Q^n_0 = sqrt(2(n+1)) rho^n, and Q^n_m, m = 0..4, are orthonormal for "
    "int_0^1 . . rho drho (n = 0..6, exact)",
)
def zernike_orthonormal():
    ok = True
    for order in ORDERS:
        n = sp.Integer(order)
        ok &= (
            sp.simplify(
                as_expression(QS[order][0], n=n) - sp.sqrt(2 * (n + 1)) * rho**n
            )
            == 0
        )
        for p in range(5):
            for q in range(p, 5):
                gram = sum(
                    a * b / (2 * n + 2 * (i + j) + 2)
                    for i, a in enumerate(QS[order][p])
                    for j, b in enumerate(QS[order][q])
                )
                ok &= sp.simplify(gram - (1 if p == q else 0)) == 0
    return ok


@claim(
    fast=True,
    equation="zernike-recurrence",
    section="4.3",
    statement="three-term recurrence (2 rho^2 - 1) Q_m = o_{m-1} Q_{m-1} + Delta_m Q_m + "
    "o_m Q_{m+1}, m = 0..3 (n = 0..6, exact)",
)
def zernike_recurrence():
    ok = True
    for order in ORDERS:
        n = sp.Integer(order)
        for m in range(4):
            delta, off = _coefficients(m, n)
            lhs = (2 * t - 1) * _value(QS[order][m])
            rhs = delta * _value(QS[order][m]) + off * _value(QS[order][m + 1])
            if m > 0:
                rhs += _coefficients(m - 1, n)[1] * _value(QS[order][m - 1])
            ok &= sp.simplify(sp.expand(lhs - rhs)) == 0
    return ok


@claim(
    fast=True,
    equation="zernike-eigenvalue",
    section="4.3",
    statement="Fact 1: at Omega = 0, L Q^n_m = -l(l+2) Q^n_m with l = n + 2m, m = 0..4 "
    "(n = 0..6, exact)",
)
def zernike_eigenvalue():
    ok = True
    for order in ORDERS:
        n = sp.Integer(order)
        for m in range(5):
            expression = as_expression(QS[order][m], n=n)
            degree = n + 2 * m
            residual = (
                slepian(expression, order=n, c=0) + degree * (degree + 2) * expression
            )
            ok &= sp.simplify(sp.expand(residual)) == 0
    return ok


@claim(
    fast=True,
    equation="tridiagonal-action",
    section="4.4",
    statement="-L Q_m = l(l+2) Q_m + (Omega^2/2)(o_{m-1} Q_{m-1} + (1+Delta_m) Q_m + "
    "o_m Q_{m+1}), m = 0..3, symbolic Omega (n = 0..6, exact)",
)
def tridiagonal_action():
    ok = True
    for order in ORDERS:
        n = sp.Integer(order)
        q = lambda k: as_expression(QS[order][k], n=n)  # noqa: E731
        for m in range(4):
            degree = n + 2 * m
            delta, off = _coefficients(m, n)
            rhs = degree * (degree + 2) * q(m) + omega**2 / 2 * (
                (1 + delta) * q(m) + off * q(m + 1)
            )
            if m > 0:
                rhs += omega**2 / 2 * _coefficients(m - 1, n)[1] * q(m - 1)
            residual = -slepian(q(m), order=n) - rhs
            ok &= sp.simplify(sp.expand(residual)) == 0
    return ok


@claim(
    fast=True,
    equation="kernel-operator-reduced",
    section="4.2",
    statement="Step 1: L_rho J_n(Omega r rho) = L_r J_n(Omega r rho): the kernel is "
    "treated symmetrically, symbolic n, via Bessel's recurrences",
)
def kernel_symmetry():
    z = omega * r * rho
    kernel = sp.besselj(n_sym, z)

    def reduce_orders(expression):
        """Express every J_{n+k}(z) through J_n(z) and J_{n+1}(z)."""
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

    def operator(expression, variable, other):
        return (
            sp.diff(
                variable * (1 - variable**2) * sp.diff(expression, variable), variable
            )
            / variable
            - n_sym**2 / variable**2 * expression
            - omega**2 * variable**2 * expression
        )

    difference = operator(kernel, rho, r) - operator(kernel, r, rho)
    difference = sp.expand_func(difference)
    difference = reduce_orders(sp.expand(difference))
    return sp.simplify(sp.expand(difference)) == 0


@claim(
    equation="noll",
    section="4.5",
    statement="Noll's identity at m = 0, symbolic n: int_0^1 rho^n J_n(z rho) rho drho = "
    "J_{n+1}(z)/z, term by term in the power series",
)
def noll_m0():
    s, tt = sp.symbols("s t", integer=True, nonnegative=True)
    z = sp.symbols("z", positive=True)
    lhs_term = (
        (-1) ** tt
        / (sp.factorial(tt) * sp.gamma(tt + n_sym + 1))
        * (z / 2) ** (2 * tt + n_sym)
        / (2 * n_sym + 2 * tt + 2)
    )
    rhs_term = (
        (-1) ** tt
        / (sp.factorial(tt) * sp.gamma(tt + n_sym + 2))
        * (z / 2) ** (2 * tt + n_sym + 1)
        / z
    )
    ratio = sp.simplify(sp.gammasimp(lhs_term / rhs_term))
    return sp.simplify(ratio - 1) == 0


@claim(
    equation="noll",
    section="4.5",
    statement="Noll's identity for n = 0..4, m = 0..4: int_0^1 Q^n_m J_n(z rho) rho drho = "
    "sqrt(2(l+1)) (-1)^m J_{l+1}(z)/z, equal in every power of z to z^40",
)
def noll_general():
    z = sp.symbols("z", positive=True)
    ok = True
    for order in range(5):
        polys = zernike_polynomials(5, n=sp.Integer(order))
        for m in range(5):
            degree = order + 2 * m
            lhs = 0
            for tt in range(21):
                bessel = (
                    (-1) ** tt
                    / (sp.factorial(tt) * sp.factorial(tt + order))
                    * (z / 2) ** (2 * tt + order)
                )
                moment = sum(
                    c / sp.Integer(2 * order + 2 * i + 2 * tt + 2)
                    for i, c in enumerate(polys[m])
                )
                lhs += bessel * moment
            rhs = (
                sp.sqrt(2 * (degree + 1))
                * (-1) ** m
                * sum(
                    (-1) ** tt
                    / (sp.factorial(tt) * sp.factorial(tt + degree + 1))
                    * (z / 2) ** (2 * tt + degree + 1)
                    for tt in range(21)
                )
                / z
            )
            difference = sp.expand(sp.simplify(lhs - rhs))
            low = sum(difference.coeff(z, k) * z**k for k in range(0, 41))
            ok &= sp.simplify(low) == 0
    return ok


def _series_J_signed(n: int, z, terms: int):
    """J_n(z) for any integer n, as its power series (J_{-m} = (-1)^m J_m)."""
    m = abs(n)
    series = sum(
        (-1) ** k / (sp.factorial(k) * sp.factorial(k + m)) * (z / 2) ** (2 * k + m)
        for k in range(terms)
    )
    return series if n >= 0 else (-1) ** m * series


@claim(
    equation="image-in-h",
    section="3.4",
    statement="the image constant: the inverse harmonic transform of the disk-limited "
    "F_n(rho) = Q^|n|_m(rho/rho_max) is 2 pi i^|n| rho_max^2 h(2 pi rho_max r), with h "
    "Noll's Bessel term; symbolic rho_max, |n| <= 3 (both signs), m <= 2, to r^14",
)
def image_constant():
    r, rho_max, rho, rh = sp.symbols("r rho_max rho rhat", positive=True)
    terms = 8
    ok = True
    for n in range(-3, 4):
        order = abs(n)
        for m in range(3):
            phi = as_expression(QS[order][m], n=sp.Integer(order), variable=rh)
            # Eq. inverse-harmonic-transform: 2 pi i^n int_0^rho_max F_n(rho) J_n(2 pi rho r) rho drho
            integrand = sp.expand(
                phi.subs(rh, rho / rho_max)
                * _series_J_signed(n, 2 * sp.pi * rho * r, terms)
                * rho
            )
            image = 2 * sp.pi * I**n * sp.integrate(integrand, (rho, 0, rho_max))
            degree = order + 2 * m
            z = 2 * sp.pi * rho_max * r
            closed = (
                2
                * sp.pi
                * I**order
                * rho_max**2
                * sp.sqrt(2 * (degree + 1))
                * (-1) ** m
                * _series_J_signed(degree + 1, z, terms)
                / z
            )
            difference = sp.expand(image - closed)
            ok &= all(
                sp.simplify(difference.coeff(r, k)) == 0
                for k in range(order + 2 * terms - 1)
            )
    return ok


@claim(
    equation="double-orthogonality-plane",
    section="3.6",
    statement="orthogonality on the whole plane, on the actual image functions: "
    "int_0^inf h_m h_m' z dz = delta_mm' for Noll's h_m = sqrt(2(l+1)) (-1)^m "
    "J_{l+1}(z)/z, n = 0..3, m, m' <= 2 (SymPy's Bessel integrals), hence "
    "<g_m, g_m'> on [0, inf) = rho_max^2 delta_mm'",
)
def plane_orthogonality():
    z = sp.Symbol("z", positive=True)
    rho_max = sp.Symbol("rho_max", positive=True)
    ok = True
    for order in range(4):
        for m in range(3):
            for m2 in range(m, 3):
                a, b = order + 2 * m + 1, order + 2 * m2 + 1
                constant = sp.sqrt(2 * a) * sp.sqrt(2 * b) * (-1) ** (m + m2)
                value = constant * sp.integrate(
                    sp.besselj(a, z) * sp.besselj(b, z) / z, (z, 0, sp.oo)
                )
                ok &= sp.simplify(value - (1 if m == m2 else 0)) == 0
    # g(r) = 2 pi i^|n| rho_max^2 h(2 pi rho_max r): int |g|^2 r dr = (2 pi rho_max^2)^2 / (2 pi rho_max)^2
    # times int |h|^2 z dz
    ok &= (
        sp.simplify(
            (2 * sp.pi * rho_max**2) ** 2 / (2 * sp.pi * rho_max) ** 2 - rho_max**2
        )
        == 0
    )
    return ok


@claim(
    fast=True,
    equation="double-orthogonality-disk",
    section="3.6",
    statement="constants of the image: ||g||^2 on [0,R] is rho_max^2 Omega^2 mu^2, on the "
    "whole plane rho_max^2; hence lambda = Omega^2 mu^2",
)
def double_orthogonality_constants():
    rho_max, big_r, mu = sp.symbols("rho_max R mu", positive=True)
    zeta, rh = sp.symbols("z rhat", positive=True)
    constant = 2 * sp.pi * rho_max**2  # |image constant|
    # on [0, R]: |g|^2 = constant^2 mu^2 phi(rhat)^2, r dr = R^2 rhat drhat, int phi^2 rhat = 1
    on_disk = constant**2 * mu**2 * big_r**2
    omega_def = 2 * sp.pi * rho_max * big_r
    # on [0, inf): |g|^2 = constant^2 |h(z)|^2, r dr = z dz / (2 pi rho_max)^2, Parseval: int|h|^2 z = 1
    whole = constant**2 / (2 * sp.pi * rho_max) ** 2
    return (
        sp.simplify(on_disk - rho_max**2 * omega_def**2 * mu**2) == 0
        and sp.simplify(whole - rho_max**2) == 0
        and sp.simplify(on_disk / whole - omega_def**2 * mu**2) == 0
    )


@claim(
    fast=True,
    equation="coefficient-bound",
    section="3.7",
    statement="coefficient bound: |a| <= (norm of f)(norm of g)/rho_max^2 equals "
    "sqrt(lambda)/rho_max times the norm of f, since ||g||_[0,R] = rho_max sqrt(lambda)",
)
def coefficient_bound_constant():
    rho_max, lam, norm_f = sp.symbols("rho_max lambda norm_f", positive=True)
    norm_g = rho_max * sp.sqrt(lam)
    return (
        sp.simplify(norm_f * norm_g / rho_max**2 - sp.sqrt(lam) / rho_max * norm_f) == 0
    )


@claim(
    fast=True,
    equation="compact-projection",
    section="5.8",
    statement="compact projection: for an image harmonic f_n = r^|n| (1 + r^2) on [0, R], "
    "int_0^1 F_n(rho_max rhat) phi(rhat) rhat drhat = 2 pi i^-|n| R^2 int_0^1 f_n(R x) "
    "(T phi)(x) x dx, T the finite Hankel operator of Omega = 2 pi rho_max R, so "
    "T phi = mu phi gives 2 pi i^-|n| mu; phi = Q^|n|_m, |n| <= 2 (both signs), m <= 1, "
    "symbolic rho_max and R, every power of rho_max to 2|n| + 8",
)
def compact_projection():
    radius, rho_max, x, rh = sp.symbols("R rho_max x rhat", positive=True)
    big_omega = sp.Symbol("Omega", positive=True)
    terms = 4
    ok = True
    for n in range(-2, 3):
        order = abs(n)
        image = r**order * (1 + r**2)
        for m in range(2):
            phi = as_expression(QS[order][m], n=sp.Integer(order), variable=rh)
            # the harmonic transform of the image, zero past R
            harmonic = (
                2
                * sp.pi
                * I ** (-n)
                * sp.integrate(
                    sp.expand(
                        image * _series_J_signed(n, 2 * sp.pi * rho * r, terms) * r
                    ),
                    (r, 0, radius),
                )
            )
            # the coefficient: the k-space harmonic projected onto phi on the unit disk
            coefficient = sp.integrate(
                sp.expand(harmonic.subs(rho, rho_max * rh) * phi * rh), (rh, 0, 1)
            )
            # the finite Hankel operator of order |n| applied to phi, at x = r / R
            operator = sp.integrate(
                sp.expand(
                    _series_J_signed(order, big_omega * x * rh, terms) * phi * rh
                ),
                (rh, 0, 1),
            )
            projection = (
                2
                * sp.pi
                * I ** (-order)
                * radius**2
                * sp.integrate(
                    sp.expand(image.subs(r, radius * x) * operator * x), (x, 0, 1)
                )
            ).subs(big_omega, 2 * sp.pi * rho_max * radius)
            difference = sp.expand(coefficient - projection)
            ok &= all(
                sp.simplify(difference.coeff(rho_max, k)) == 0
                for k in range(2 * order + 2 * terms)
            )
    return ok


def _constant_term(expression, variable):
    """The term of a Laurent polynomial that does not contain ``variable``: (1/2pi) times
    the integral over a full turn, with ``variable`` = exp(i angle)."""
    return sp.Add(
        *[
            term
            for term in sp.Add.make_args(sp.expand(expression))
            if not term.has(variable)
        ]
    )


def _coupling(n: int, k: int, n_prime: int, k_prime: int, z, rh, terms: int):
    """The shift coupling C^{n n'}_{k k'} with Zernike functions in place of prolates:
    int_0^1 Q^|n|_k J_{n-n'}(z rhat) Q^|n'|_k' rhat drhat, J as its power series."""
    phi = as_expression(QS[abs(n)][k], n=sp.Integer(abs(n)), variable=rh)
    phi_prime = as_expression(
        QS[abs(n_prime)][k_prime], n=sp.Integer(abs(n_prime)), variable=rh
    )
    integrand = sp.expand(
        phi * _series_J_signed(n - n_prime, z * rh, terms) * phi_prime * rh
    )
    return sp.integrate(integrand, (rh, 0, 1))


@claim(
    equation="shift-coupling",
    section="12.4",
    statement="shift coupling: the coefficients of e^{-i z rhat cos(theta0 - psi)} sum_n' "
    "F_n'(rhat) e^{i n' psi}, F_n' = sum_k' a_n'k' phi_|n'|k', projected onto "
    "phi_|n|k, are sum (-i)^(n-n') e^{-i(n-n') theta0} C^{nn'}_{kk'} a_n'k' with "
    "C = int_0^1 phi_|n|k J_{n-n'}(z rhat) phi_|n'|k' rhat drhat, z = 2 pi rho_max r0; "
    "C(0) = I and C^{nn'}_{kk'} = (-1)^(n-n') C^{n'n}_{k'k}; any orthonormal family "
    "(here Zernike), |n'| <= 1, k, k' <= 1, |n| <= 2, symbolic a and theta0, to z^8",
)
def shift_coupling():
    z, v, w, rh = sp.symbols("z v w rhat")  # v = e^{i psi}, w = e^{i theta0}
    order = 8
    terms = order // 2 + 1
    inputs = {(m, k): sp.Symbol(f"a{m}_{k}") for m in range(-1, 2) for k in range(2)}
    spectrum = sum(
        value * as_expression(QS[abs(m)][k], n=sp.Integer(abs(m)), variable=rh) * v**m
        for (m, k), value in inputs.items()
    )
    plane_wave = sum(
        (-I * z * rh) ** p * ((w / v + v / w) / 2) ** p / sp.factorial(p)
        for p in range(order + 1)
    )
    product = sp.expand(plane_wave * spectrum)
    ok = True
    for n in range(-2, 3):
        harmonic = _constant_term(product * v ** (-n), v)
        for k in range(2):
            phi = as_expression(QS[abs(n)][k], n=sp.Integer(abs(n)), variable=rh)
            projected = sp.integrate(sp.expand(harmonic * phi * rh), (rh, 0, 1))
            rule = sum(
                (-I) ** (n - m)
                * w ** (-(n - m))
                * _coupling(n, k, m, k_prime, z, rh, terms)
                * value
                for (m, k_prime), value in inputs.items()
            )
            difference = sp.expand(projected - rule)
            ok &= all(
                sp.simplify(difference.coeff(z, p)) == 0 for p in range(order + 1)
            )
    pairs = [(m, k) for m in range(-2, 3) for k in range(2)]
    for n, k in pairs:
        for m, k_prime in pairs:
            coupling = _coupling(n, k, m, k_prime, z, rh, terms)
            ok &= sp.simplify(coupling.subs(z, 0) - int((n, k) == (m, k_prime))) == 0
            swapped = _coupling(m, k_prime, n, k, z, rh, terms)
            ok &= sp.expand(coupling - (-1) ** (n - m) * swapped) == 0
    return ok


@claim(
    fast=True,
    equation="compact-projection",
    section="5.8",
    control=True,
    statement="CONTROL (must fail): the compact projection with the phase i^+|n|",
)
def compact_projection_control():
    radius, rho_max, x, rh = sp.symbols("R rho_max x rhat", positive=True)
    big_omega = sp.Symbol("Omega", positive=True)
    terms, n = 4, 1
    image = r * (1 + r**2)
    phi = as_expression(QS[n][0], n=sp.Integer(n), variable=rh)
    harmonic = (
        2
        * sp.pi
        * I ** (-n)
        * sp.integrate(
            sp.expand(image * _series_J_signed(n, 2 * sp.pi * rho * r, terms) * r),
            (r, 0, radius),
        )
    )
    coefficient = sp.integrate(
        sp.expand(harmonic.subs(rho, rho_max * rh) * phi * rh), (rh, 0, 1)
    )
    operator = sp.integrate(
        sp.expand(_series_J_signed(n, big_omega * x * rh, terms) * phi * rh),
        (rh, 0, 1),
    )
    projection = (
        2
        * sp.pi
        * I**n
        * radius**2
        * sp.integrate(sp.expand(image.subs(r, radius * x) * operator * x), (x, 0, 1))
    ).subs(big_omega, 2 * sp.pi * rho_max * radius)
    return sp.simplify(sp.expand(coefficient - projection)) == 0


@claim(
    fast=True,
    equation="slepian-operator",
    section="4.2",
    control=True,
    statement="CONTROL (must fail): with the sign of the potential term flipped, "
    "L_rho J_n(Omega r rho) = L_r J_n(Omega r rho) is false",
)
def kernel_symmetry_control():
    z = omega * r * rho
    kernel = sp.besselj(n_sym, z)

    def flipped(expression, variable):
        return (
            sp.diff(
                variable * (1 - variable**2) * sp.diff(expression, variable), variable
            )
            / variable
            - n_sym**2 / variable**2 * expression
            + omega**2 * variable**2 * expression
        )

    j0, j1 = sp.besselj(n_sym, z), sp.besselj(n_sym + 1, z)
    rules = {
        sp.besselj(n_sym - 1, z): 2 * n_sym / z * j0 - j1,
        sp.besselj(n_sym + 2, z): 2 * (n_sym + 1) / z * j1 - j0,
    }
    rules[sp.besselj(n_sym - 2, z)] = (
        2 * (n_sym - 1) / z * rules[sp.besselj(n_sym - 1, z)] - j0
    )
    difference = sp.expand_func(flipped(kernel, rho) - flipped(kernel, r))
    return sp.simplify(sp.expand(sp.expand(difference).subs(rules))) == 0


@claim(
    fast=True,
    equation="zernike-recurrence",
    section="4.3",
    control=True,
    statement="CONTROL (must fail): the recurrence with Delta_1 changed by 1/10 is false (n = 2)",
)
def recurrence_control():
    n, m = sp.Integer(2), 1
    delta, off = _coefficients(m, n)
    lhs = (2 * t - 1) * _value(QS[2][m])
    rhs = (
        (delta + sp.Rational(1, 10)) * _value(QS[2][m])
        + off * _value(QS[2][m + 1])
        + _coefficients(m - 1, n)[1] * _value(QS[2][m - 1])
    )
    return sp.simplify(sp.expand(lhs - rhs)) == 0
