"""Exact (SymPy) proofs of the identities of §1-§2: Bessel functions, Jacobi-Anger,
the harmonic transform's phases and the Shannon count."""

import sympy as sp
from registry import claim

I = sp.I


def _series_J(n: int, z, terms: int):
    """The power series of J_n(z) (n >= 0), to ``terms`` terms (Bessel power series)."""
    return sum(
        (-1) ** t / (sp.factorial(t) * sp.factorial(t + n)) * (z / 2) ** (2 * t + n)
        for t in range(terms)
    )


@claim(
    fast=True,
    equation="jacobi-anger",
    section="1.3",
    statement="Jacobi-Anger: exp(-i z cos(alpha)) = sum_n (-i)^n J_n(z) exp(i n alpha), "
    "equal order by order in z up to z^10",
)
def jacobi_anger():
    z, u = sp.symbols("z u")  # u = exp(i alpha)
    order = 10
    lhs = sp.series(sp.exp(-I * z * (u + 1 / u) / 2), z, 0, order + 1).removeO()
    rhs = 0
    for n in range(-order, order + 1):
        m = abs(n)
        j = _series_J(m, z, order + 1) * (
            1 if n >= 0 else (-1) ** m
        )  # J_{-m} = (-1)^m J_m
        rhs += (-I) ** n * j * u**n
    difference = sp.expand(sp.series(sp.expand(lhs - rhs), z, 0, order + 1).removeO())
    return difference == 0


def _definition_coefficient(n: int, k: int):
    """The coefficient of z^k in J_n(z) as *defined* by the integral of §1.2,
    (i^n / 2 pi) int_0^{2 pi} exp(-i z cos(alpha)) exp(-i n alpha) d alpha.

    With u = exp(i alpha), the z^k term of the exponential is (-i z)^k (u + 1/u)^k / (2^k k!),
    and (1/2 pi) int u^j d alpha is 1 for j = 0 and 0 otherwise, so the integral keeps the
    coefficient of u^n in (u + 1/u)^k. Exact: no integral is evaluated numerically."""
    u = sp.Symbol("u")
    laurent = sp.expand((u + 1 / u) ** k * u ** (-n))
    constant = sp.Add(*[term for term in sp.Add.make_args(laurent) if not term.has(u)])
    return I**n * (-I) ** k / (2**k * sp.factorial(k)) * constant


ORDERS_BESSEL = range(-8, 9)
POWERS = range(0, 21)


@claim(
    fast=True,
    equation="bessel",
    section="1.2",
    statement="J_{-n} = (-1)^n J_n, from the integral definition itself: every power-series "
    "coefficient of order -n is (-1)^n times that of order n (|n| <= 8, to z^20)",
)
def negative_order():
    return all(
        sp.simplify(
            _definition_coefficient(-n, k) - (-1) ** n * _definition_coefficient(n, k)
        )
        == 0
        for n in range(0, 9)
        for k in POWERS
    )


@claim(
    fast=True,
    equation="bessel-series",
    section="1.2",
    statement="the integral definition and the power series are the same function: equal "
    "coefficients of z^k for n = 0..8, k <= 20",
)
def definition_is_series():
    z = sp.Symbol("z")
    ok = True
    for n in range(0, 9):
        series = sp.expand(_series_J(n, z, 11))
        for k in POWERS:
            ok &= sp.simplify(_definition_coefficient(n, k) - series.coeff(z, k)) == 0
    return ok


@claim(
    fast=True,
    equation="bessel-recurrence",
    section="1.2",
    statement="J_{n-1} + J_{n+1} = (2n/z) J_n, term by term in the power series, "
    "symbolic n > 0 and symbolic term index t",
)
def bessel_recurrence():
    n = sp.Symbol("n", positive=True)
    t = sp.Symbol("t", integer=True, positive=True)
    # the coefficient of (z/2)^(2t+n-1) on each side; J_{n+1} contributes its term t-1
    lower = (-1) ** t / (sp.factorial(t) * sp.gamma(t + n))
    upper = (-1) ** (t - 1) / (sp.factorial(t - 1) * sp.gamma(t + n + 1))
    right = (
        n * (-1) ** t / (sp.factorial(t) * sp.gamma(t + n + 1))
    )  # (2n/z) = n / (z/2)
    general = sp.simplify(sp.gammasimp(lower + upper - right)) == 0
    first = (
        sp.simplify(sp.gammasimp(1 / sp.gamma(n) - n / sp.gamma(n + 1))) == 0
    )  # t = 0
    return general and first


@claim(
    fast=True,
    equation="hankel",
    section="1.4",
    statement="the Hankel pair H_n[r^n e^{-a r^2}] = (pi/a)^(n+1) rho^n e^{-pi^2 rho^2/a}, "
    "term by term, symbolic n and a",
)
def hankel_gauss_pair():
    n, a, r, rho = sp.symbols("n a r rho", positive=True)
    t = sp.Symbol("t", integer=True, nonnegative=True)
    # term t of 2 pi int r^n e^{-a r^2} J_n(2 pi rho r) r dr, with the series of J_n
    moment = sp.integrate(
        r ** (2 * n + 2 * t + 1) * sp.exp(-a * r**2), (r, 0, sp.oo), conds="none"
    )
    term = (
        2
        * sp.pi
        * (-1) ** t
        / (sp.factorial(t) * sp.gamma(t + n + 1))
        * (sp.pi * rho) ** (2 * t + n)
        * moment
    )
    # term t of (pi/a)^(n+1) rho^n exp(-pi^2 rho^2 / a)
    target = (
        (sp.pi / a) ** (n + 1)
        * rho**n
        * (-((sp.pi * rho) ** 2) / a) ** t
        / sp.factorial(t)
    )
    return sp.simplify(sp.gammasimp(term / target) - 1) == 0


@claim(
    fast=True,
    equation="hankel",
    section="1.4",
    control=True,
    statement="CONTROL (must fail): the Hankel pair with the exponent pi^2 rho^2/(2a)",
)
def hankel_gauss_pair_control():
    n, a, r, rho = sp.symbols("n a r rho", positive=True)
    t = sp.Symbol("t", integer=True, nonnegative=True)
    moment = sp.integrate(
        r ** (2 * n + 2 * t + 1) * sp.exp(-a * r**2), (r, 0, sp.oo), conds="none"
    )
    term = (
        2
        * sp.pi
        * (-1) ** t
        / (sp.factorial(t) * sp.gamma(t + n + 1))
        * (sp.pi * rho) ** (2 * t + n)
        * moment
    )
    target = (
        (sp.pi / a) ** (n + 1)
        * rho**n
        * (-((sp.pi * rho) ** 2) / (2 * a)) ** t
        / sp.factorial(t)
    )
    return sp.simplify(sp.gammasimp(term / target) - 1) == 0


@claim(
    fast=True,
    equation="bessel",
    section="1.2",
    control=True,
    statement="CONTROL (must fail): J_{-n} = J_n without the sign (-1)^n",
)
def negative_order_control():
    return all(
        sp.simplify(_definition_coefficient(-n, k) - _definition_coefficient(n, k)) == 0
        for n in range(0, 9)
        for k in POWERS
    )


def _gauss_transform(n, a, amplitude, variable):
    """H_n of amplitude * x^n e^{-a x^2}, by the pair above, as a function of ``variable``."""
    return (
        amplitude
        * (sp.pi / a) ** (n + 1)
        * variable**n
        * sp.exp(-sp.pi**2 * variable**2 / a)
    )


@claim(
    fast=True,
    equation="hankel-inverse",
    section="1.4",
    statement="H_n is its own inverse on every r^n e^{-a r^2}: applying the pair twice "
    "returns the function (symbolic n, a)",
)
def hankel_self_inverse():
    n, a, r = sp.symbols("n a r", positive=True)
    b = sp.pi**2 / a  # the exponent of the first transform
    once_amplitude = (sp.pi / a) ** (n + 1)
    twice = _gauss_transform(n, b, once_amplitude, r)
    return sp.simplify(twice - r**n * sp.exp(-a * r**2)) == 0


@claim(
    fast=True,
    equation="hankel-parseval",
    section="1.4",
    statement="Hankel Parseval for the span of r^n e^{-a r^2}, a > 0: the inner product of "
    "two members equals that of their transforms (symbolic n, a1, a2)",
)
def hankel_parseval():
    n, a1, a2, r, rho = sp.symbols("n a1 a2 r rho", positive=True)
    space = sp.integrate(
        r ** (2 * n + 1) * sp.exp(-(a1 + a2) * r**2), (r, 0, sp.oo), conds="none"
    )
    g1 = _gauss_transform(n, a1, 1, rho)
    g2 = _gauss_transform(n, a2, 1, rho)
    frequency = sp.integrate(sp.expand(g1 * g2 * rho), (rho, 0, sp.oo), conds="none")
    return sp.simplify(sp.gammasimp(space / frequency) - 1) == 0


@claim(
    equation="harmonic-transform",
    section="2.1",
    statement="the angular integral of the 2-D Fourier transform: int_0^{2pi} "
    "exp(-i z cos(theta - psi)) e^{i m theta} dtheta = 2 pi (-i)^m J_m(z) e^{i m psi}, "
    "every power of z to z^16, |m| <= 6, symbolic psi",
)
def angular_integral():
    z, u, v = sp.symbols("z u v")  # u = e^{i theta}, v = e^{i psi}
    order = 16
    ok = True
    for m in range(-6, 7):
        integrand = sp.expand(
            sum(
                (-I * z) ** k * ((u / v + v / u) / 2) ** k / sp.factorial(k)
                for k in range(order + 1)
            )
            * u**m
        )
        integral = (
            2
            * sp.pi
            * sp.Add(*[term for term in sp.Add.make_args(integrand) if not term.has(u)])
        )
        bessel = _series_J(abs(m), z, order) * (1 if m >= 0 else (-1) ** m)
        target = 2 * sp.pi * (-I) ** m * bessel * v**m
        difference = sp.expand(integral - target)
        ok &= all(sp.simplify(difference.coeff(z, k)) == 0 for k in range(order + 1))
    return ok


@claim(
    fast=True,
    equation="abs-order",
    section="2.1",
    statement="i^n J_n = i^|n| J_|n| and i^-n J_n = i^-|n| J_|n| for every integer n",
)
def phases_depend_on_abs_n():
    ok = True
    for m in range(1, 9):
        # J_{-m} = (-1)^m J_m, so the coefficient of J_m is (-1)^m i^{-m} and (-1)^m i^m
        ok &= sp.simplify((-1) ** m * I ** (-m) - I**m) == 0
        ok &= sp.simplify((-1) ** m * I**m - I ** (-m)) == 0
    return ok


@claim(
    fast=True,
    equation="shannon-derivation",
    section="3.5",
    statement="Shannon count: with the Debye count Z_n(W) ~ (sqrt(W^2-n^2) - "
    "n arccos(n/W))/pi, sum over all n of Z_n(W) = W^2/4",
)
def shannon_count():
    w, n = sp.symbols("Omega n", positive=True)
    debye = (sp.sqrt(w**2 - n**2) - n * sp.acos(n / w)) / sp.pi
    total = 2 * sp.integrate(debye, (n, 0, w))  # harmonics n and -n
    return sp.simplify(total - w**2 / 4) == 0


@claim(
    fast=True,
    equation="shannon",
    section="3.5",
    statement="the same count as an area ratio: pi R^2 * pi rho_max^2 = Omega^2/4",
)
def shannon_area_form():
    r, rho = sp.symbols("R rho_max", positive=True)
    omega = 2 * sp.pi * rho * r
    return sp.simplify(sp.pi * r**2 * sp.pi * rho**2 - omega**2 / 4) == 0
