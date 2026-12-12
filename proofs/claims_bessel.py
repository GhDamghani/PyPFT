"""Proofs of §1-§2: Bessel functions, the Jacobi-Anger expansion, the Hankel transform
and the phases of the harmonic transform.

Styles: term by term (the Bessel identities, through power-series coefficients) and
symbolic (the Hankel pair's consequences and the phases).
"""

import sympy as sp
from registry import Style, claim
from sympy_helpers import I, constant_term, plane_wave, series_J

BESSEL_ORDERS = range(0, 9)  # n = 0..8 in the Bessel definition claims
BESSEL_POWERS = range(0, 21)  # z^0 .. z^20


def _definition_coefficient(n: int, k: int):
    """The coefficient of z^k in J_n(z) as defined by the integral of §1.2,
    (i^n / 2 pi) int_0^{2 pi} exp(-i z cos(alpha)) exp(-i n alpha) d alpha.

    With u = exp(i alpha), the z^k term of the exponential is
    (-i z)^k (u + 1/u)^k / (2^k k!), and the integral keeps the coefficient of u^n in
    (u + 1/u)^k: no integral is evaluated numerically.
    """
    u = sp.Symbol("u")
    constant = constant_term((u + 1 / u) ** k * u ** (-n), u)
    return I**n * (-I) ** k / (2**k * sp.factorial(k)) * constant


def _gauss_transform(n, a, amplitude, variable):
    """H_n of ``amplitude * x^n e^{-a x^2}`` by the Gaussian pair, in ``variable``."""
    return (
        amplitude
        * (sp.pi / a) ** (n + 1)
        * variable**n
        * sp.exp(-sp.pi**2 * variable**2 / a)
    )


def _gauss_pair_terms(exponent_scale):
    """Term ``t`` of ``H_n[r^n e^{-a r^2}]`` and of the pair's right side with the
    exponent ``pi^2 rho^2 / (exponent_scale * a)``; their ratio is 1 for scale 1."""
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
    target = (
        (sp.pi / a) ** (n + 1)
        * rho**n
        * (-((sp.pi * rho) ** 2) / (exponent_scale * a)) ** t
        / sp.factorial(t)
    )
    return term, target


# ======================================================================================
# §1.2 Bessel functions
# ======================================================================================


@claim(
    name="bessel",
    equation="bessel",
    section="1.2",
    style=Style.TERM_BY_TERM,
    scope="|n| <= 8, to z^20",
    fast=True,
    tested_by=(
        "dht/test_kernel_properties.py::test_negative_order_kernel_relates_by_sign",
    ),
)
def bessel():
    """J_{-n} = (-1)^n J_n, from the integral definition of J_n itself.

    .. math::

        J_{-n}(z) = (-1)^n J_n(z)

    Proof. Every power-series coefficient of the integral definition of order ``-n``
    is ``(-1)^n`` times that of order ``n`` (``_definition_coefficient``, exact).

    Paper: §1.2, Eq. ``<<bessel>>``.
    """
    return all(
        sp.simplify(
            _definition_coefficient(-n, k) - (-1) ** n * _definition_coefficient(n, k)
        )
        == 0
        for n in BESSEL_ORDERS
        for k in BESSEL_POWERS
    )


@claim(
    name="bessel/control",
    equation="bessel",
    section="1.2",
    style=Style.TERM_BY_TERM,
    scope="|n| <= 8, to z^20",
    control=True,
    fast=True,
)
def bessel__control():
    """CONTROL (must fail): J_{-n} = J_n without the sign (-1)^n.

    Drops the sign of ``bessel``; it is false for every odd ``n``.
    """
    return all(
        sp.simplify(_definition_coefficient(-n, k) - _definition_coefficient(n, k)) == 0
        for n in BESSEL_ORDERS
        for k in BESSEL_POWERS
    )


@claim(
    name="bessel-series",
    equation="bessel-series",
    section="1.2",
    style=Style.TERM_BY_TERM,
    scope="n = 0..8, to z^20",
    fast=True,
)
def bessel_series():
    """The integral definition of J_n and its power series are the same function.

    .. math::

        J_n(z) = \\sum_{t \\ge 0} \\frac{(-1)^t}{t!\\,(t+n)!}
        \\left(\\frac{z}{2}\\right)^{2t+n}

    Proof. The coefficients of ``z^k`` of both sides agree exactly.

    Paper: §1.2, Eq. ``<<bessel-series>>``.
    """
    z = sp.Symbol("z")
    ok = True
    for n in BESSEL_ORDERS:
        series = sp.expand(series_J(n, z, 11))
        for k in BESSEL_POWERS:
            ok &= sp.simplify(_definition_coefficient(n, k) - series.coeff(z, k)) == 0
    return ok


@claim(
    name="bessel-recurrence",
    equation="bessel-recurrence",
    section="1.2",
    style=Style.TERM_BY_TERM,
    scope="symbolic n > 0 and term index t",
    fast=True,
)
def bessel_recurrence():
    """J_{n-1} + J_{n+1} = (2n/z) J_n.

    .. math::

        J_{n-1}(z) + J_{n+1}(z) = \\frac{2n}{z} J_n(z)

    Proof. The coefficients of ``(z/2)^(2t+n-1)`` agree for a symbolic order ``n``
    and a symbolic term index ``t`` (``J_{n+1}`` contributes its term ``t - 1``), and
    separately for ``t = 0``.

    Paper: §1.2, Eq. ``<<bessel-recurrence>>``.
    """
    n = sp.Symbol("n", positive=True)
    t = sp.Symbol("t", integer=True, positive=True)
    lower = (-1) ** t / (sp.factorial(t) * sp.gamma(t + n))
    upper = (-1) ** (t - 1) / (sp.factorial(t - 1) * sp.gamma(t + n + 1))
    right = n * (-1) ** t / (sp.factorial(t) * sp.gamma(t + n + 1))  # 2n/z = n/(z/2)
    general = sp.simplify(sp.gammasimp(lower + upper - right)) == 0
    first = sp.simplify(sp.gammasimp(1 / sp.gamma(n) - n / sp.gamma(n + 1))) == 0
    return general and first


# ======================================================================================
# §1.3 The Jacobi-Anger expansion
# ======================================================================================


@claim(
    name="jacobi-anger",
    equation="jacobi-anger",
    section="1.3",
    style=Style.TERM_BY_TERM,
    scope="to z^10",
    fast=True,
)
def jacobi_anger():
    """Jacobi-Anger: exp(-i z cos alpha) = sum_n (-i)^n J_n(z) e^{i n alpha}.

    .. math::

        e^{-iz\\cos\\alpha} = \\sum_{n=-\\infty}^{\\infty} (-i)^n J_n(z) e^{in\\alpha}

    Proof. With ``u = e^{i alpha}``, both sides are equal order by order in ``z``.

    Paper: §1.3, Eq. ``<<jacobi-anger>>``.
    """
    z, u = sp.symbols("z u")
    order = 10
    lhs = sp.series(sp.exp(-I * z * (u + 1 / u) / 2), z, 0, order + 1).removeO()
    rhs = sum(
        (-I) ** n * series_J(n, z, order + 1) * u**n for n in range(-order, order + 1)
    )
    difference = sp.expand(sp.series(sp.expand(lhs - rhs), z, 0, order + 1).removeO())
    return difference == 0


# ======================================================================================
# §1.4 The Hankel transform
# ======================================================================================


@claim(
    name="hankel",
    equation="hankel",
    section="1.4",
    style=Style.TERM_BY_TERM,
    scope="symbolic n, a",
    fast=True,
    tested_by=("prolate/test_plan.py::test_gaussian_image_from_uniform_kspace",),
)
def hankel():
    """The Gaussian Hankel pair H_n[r^n e^{-a r^2}] = (pi/a)^(n+1) rho^n e^{-pi^2
    rho^2/a}.

    .. math::

        2\\pi \\int_0^\\infty r^n e^{-a r^2} J_n(2\\pi\\rho r)\\, r\\,dr
        = \\left(\\frac{\\pi}{a}\\right)^{n+1} \\rho^n e^{-\\pi^2\\rho^2/a}

    Proof. With ``J_n`` as its power series, term ``t`` of the left side is a Gamma
    moment; its ratio to term ``t`` of the right side's exponential series simplifies
    to 1 for symbolic ``n``, ``a`` and ``t``.

    Paper: §1.4, Eq. ``<<hankel>>``.
    """
    term, target = _gauss_pair_terms(exponent_scale=1)
    return sp.simplify(sp.gammasimp(term / target) - 1) == 0


@claim(
    name="hankel/control",
    equation="hankel",
    section="1.4",
    style=Style.TERM_BY_TERM,
    scope="symbolic n, a",
    control=True,
    fast=True,
)
def hankel__control():
    """CONTROL (must fail): the Gaussian Hankel pair with the exponent pi^2 rho^2/(2a).

    Halves the exponent of ``hankel``'s right side.
    """
    term, target = _gauss_pair_terms(exponent_scale=2)
    return sp.simplify(sp.gammasimp(term / target) - 1) == 0


@claim(
    name="hankel-inverse",
    equation="hankel-inverse",
    section="1.4",
    style=Style.SYMBOLIC,
    scope="symbolic n, a",
    fast=True,
)
def hankel_inverse():
    """H_n is its own inverse on every r^n e^{-a r^2}.

    .. math::

        \\mathcal H_n\\left[\\mathcal H_n\\left[r^n e^{-ar^2}\\right]\\right]
        = r^n e^{-ar^2}

    Proof. Applying the Gaussian pair (``hankel``) twice, the second time with the
    exponent ``pi^2 / a``, returns the function.

    Paper: §1.4, Eq. ``<<hankel-inverse>>``.
    """
    n, a, r = sp.symbols("n a r", positive=True)
    b = sp.pi**2 / a  # the exponent of the first transform
    once_amplitude = (sp.pi / a) ** (n + 1)
    twice = _gauss_transform(n, b, once_amplitude, r)
    return sp.simplify(twice - r**n * sp.exp(-a * r**2)) == 0


@claim(
    name="hankel-parseval",
    equation="hankel-parseval",
    section="1.4",
    style=Style.SYMBOLIC,
    scope="symbolic n, a1, a2",
    fast=True,
)
def hankel_parseval():
    """Hankel Parseval on the span of r^n e^{-a r^2}, a > 0.

    .. math::

        \\int_0^\\infty f_1 f_2\\, r\\,dr
        = \\int_0^\\infty \\mathcal H_n f_1\\, \\mathcal H_n f_2\\, \\rho\\,d\\rho

    Proof. For two Gaussians ``r^n e^{-a_1 r^2}`` and ``r^n e^{-a_2 r^2}`` both
    integrals are Gamma moments, and their ratio simplifies to 1.

    Paper: §1.4, Eq. ``<<hankel-parseval>>``.
    """
    n, a1, a2, r, rho = sp.symbols("n a1 a2 r rho", positive=True)
    space = sp.integrate(
        r ** (2 * n + 1) * sp.exp(-(a1 + a2) * r**2), (r, 0, sp.oo), conds="none"
    )
    g1 = _gauss_transform(n, a1, 1, rho)
    g2 = _gauss_transform(n, a2, 1, rho)
    frequency = sp.integrate(sp.expand(g1 * g2 * rho), (rho, 0, sp.oo), conds="none")
    return sp.simplify(sp.gammasimp(space / frequency) - 1) == 0


# ======================================================================================
# §2.1 The continuous transform, in three steps
# ======================================================================================


@claim(
    name="harmonic-transform",
    equation="harmonic-transform",
    section="2.1",
    style=Style.TERM_BY_TERM,
    scope="|m| <= 6, to z^16, symbolic psi",
)
def harmonic_transform():
    """The angular integral of the 2-D Fourier transform gives 2 pi (-i)^m J_m(z) e^{i m
    psi}.

    .. math::

        \\int_0^{2\\pi} e^{-iz\\cos(\\theta-\\psi)} e^{im\\theta}\\,d\\theta
        = 2\\pi (-i)^m J_m(z) e^{im\\psi}

    Proof. With ``u = e^{i theta}`` and ``v = e^{i psi}``, the integral is ``2 pi``
    times the constant term in ``u``; every power of ``z`` agrees.

    Paper: §2.1, Eq. ``<<harmonic-transform>>``.
    """
    z, u, v = sp.symbols("z u v")
    order = 16
    wave = plane_wave(z, u, v, order)
    ok = True
    for m in range(-6, 7):
        integral = 2 * sp.pi * constant_term(wave * u**m, u)
        target = 2 * sp.pi * (-I) ** m * series_J(m, z, order) * v**m
        difference = sp.expand(integral - target)
        ok &= all(sp.simplify(difference.coeff(z, k)) == 0 for k in range(order + 1))
    return ok


@claim(
    name="abs-order",
    equation="abs-order",
    section="2.1",
    style=Style.EXACT_FINITE_RANGE,
    scope="n = -8..8",
    fast=True,
    tested_by=("prolate/test_zernike.py::test_zernike_radial_uses_the_absolute_order",),
)
def abs_order():
    """The phases depend on |n| only: i^n J_n = i^|n| J_|n| and i^-n J_n = i^-|n| J_|n|.

    .. math::

        i^{\\pm n} J_n = i^{\\pm|n|} J_{|n|}

    Proof. For ``n = -m < 0``, ``J_{-m} = (-1)^m J_m`` (``bessel``), so the claim is
    ``(-1)^m i^{-+m} = i^{+-m}``, checked for ``m = 1..8`` (the identity has period 4
    in ``m``).

    Paper: §2.1, Eq. ``<<abs-order>>``.
    """
    ok = True
    for m in range(1, 9):
        ok &= sp.simplify((-1) ** m * I ** (-m) - I**m) == 0
        ok &= sp.simplify((-1) ** m * I**m - I ** (-m)) == 0
    return ok
