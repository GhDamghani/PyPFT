"""Proofs of §3: the image of a prolate in the function space, the Shannon count, double
orthogonality and the coefficient bound.

Styles: term by term (the image constant), exact over a finite range (orthogonality on
the plane, through SymPy's Bessel integrals) and symbolic (the counts and constants).
"""

import sympy as sp
from registry import Style, claim
from sympy_helpers import I, series_J, zernike

# ======================================================================================
# §3.4 Concentration: what fraction of the image lies inside the object
# ======================================================================================


@claim(
    name="image-in-h",
    equation="image-in-h",
    section="3.4",
    style=Style.TERM_BY_TERM,
    scope="|n| <= 3 (both signs), m <= 2, to r^14, symbolic rho_max",
    tested_by=(
        "prolate/test_plan.py::test_closed_form_image_matches_brute_force_quadrature",
    ),
)
def image_in_h():
    """The image of the disk-limited harmonic Q^|n|_m(rho/rho_max) is 2 pi i^|n|
    rho_max^2 h(2 pi rho_max r), h Noll's Bessel term.

    .. math::

        2\\pi i^n \\int_0^{\\rho_{\\max}} Q^{|n|}_m(\\rho/\\rho_{\\max})
        J_n(2\\pi\\rho r)\\,\\rho\\,d\\rho
        = 2\\pi i^{|n|} \\rho_{\\max}^2 \\sqrt{2(l+1)}\\,(-1)^m
        \\frac{J_{l+1}(z)}{z}, \\quad z = 2\\pi\\rho_{\\max} r,\\ l = |n| + 2m

    Proof. With ``J_n`` as its power series, the inverse harmonic transform is a
    polynomial integral; every power of ``r`` agrees with the closed form.

    Paper: §3.4, Eq. ``<<image-in-h>>``.
    """
    r, rho_max, rho, rho_hat = sp.symbols("r rho_max rho rho_hat", positive=True)
    terms = 8
    ok = True
    for n in range(-3, 4):
        order = abs(n)
        for m in range(3):
            phi = zernike(order, m, rho_hat)
            integrand = sp.expand(
                phi.subs(rho_hat, rho / rho_max)
                * series_J(n, 2 * sp.pi * rho * r, terms)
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
                * series_J(degree + 1, z, terms)
                / z
            )
            difference = sp.expand(image - closed)
            ok &= all(
                sp.simplify(difference.coeff(r, k)) == 0
                for k in range(order + 2 * terms - 1)
            )
    return ok


# ======================================================================================
# §3.5 How many prolates are useful
# ======================================================================================


@claim(
    name="shannon",
    equation="shannon",
    section="3.5",
    style=Style.SYMBOLIC,
    fast=True,
    tested_by=("prolate/test_prolates.py::test_concentrations_sum_to_shannons_count",),
)
def shannon():
    """The Shannon count as an area product: pi R^2 * pi rho_max^2 = Omega^2/4.

    .. math::

        \\pi R^2 \\cdot \\pi\\rho_{\\max}^2 = \\frac{\\Omega^2}{4},
        \\quad \\Omega = 2\\pi\\rho_{\\max} R

    Proof. Substitution of ``Omega``.

    Paper: §3.5, Eq. ``<<shannon>>``.
    """
    radius, rho_max = sp.symbols("R rho_max", positive=True)
    omega = 2 * sp.pi * rho_max * radius
    return sp.simplify(sp.pi * radius**2 * sp.pi * rho_max**2 - omega**2 / 4) == 0


@claim(
    name="shannon-derivation",
    equation="shannon-derivation",
    section="3.5",
    style=Style.SYMBOLIC,
    fast=True,
    tested_by=(
        "prolate/test_prolates.py::test_prolate_count_is_the_zero_count_plus_a_margin",
    ),
)
def shannon_derivation():
    """Shannon count: the Debye zero counts Z_n(Omega) summed over every harmonic give
    Omega^2/4.

    .. math::

        2\\int_0^\\Omega \\frac{\\sqrt{\\Omega^2-n^2} - n\\arccos(n/\\Omega)}{\\pi}\\,dn
        = \\frac{\\Omega^2}{4}

    Proof. The integral over ``n`` (both signs of the harmonic) evaluates in closed
    form for a symbolic ``Omega``.

    Paper: §3.5, Eq. ``<<shannon-derivation>>``.
    """
    omega, n = sp.symbols("Omega n", positive=True)
    debye = (sp.sqrt(omega**2 - n**2) - n * sp.acos(n / omega)) / sp.pi
    total = 2 * sp.integrate(debye, (n, 0, omega))  # harmonics n and -n
    return sp.simplify(total - omega**2 / 4) == 0


# ======================================================================================
# §3.6 Double orthogonality
# ======================================================================================


@claim(
    name="double-orthogonality-plane",
    equation="double-orthogonality-plane",
    section="3.6",
    style=Style.EXACT_FINITE_RANGE,
    scope="n = 0..3, m, m' <= 2",
    tested_by=(
        "prolate/test_properties.py::"
        "test_image_energy_on_the_plane_is_the_coefficients_energy",
    ),
)
def double_orthogonality_plane():
    """The images are orthogonal on the whole plane: <g_m, g_m'> on [0, inf) = rho_max^2
    delta_mm'.

    .. math::

        \\int_0^\\infty h_m h_{m'}\\, z\\,dz = \\delta_{mm'}, \\quad
        h_m = \\sqrt{2(l+1)}\\,(-1)^m \\frac{J_{l+1}(z)}{z}

    Proof. SymPy evaluates each ``int_0^inf J_a J_b / z dz`` exactly; with
    ``g(r) = 2 pi i^|n| rho_max^2 h(2 pi rho_max r)`` the change of variable gives the
    constant ``rho_max^2``.

    Paper: §3.6, Eq. ``<<double-orthogonality-plane>>``.
    """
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
    # int |g|^2 r dr = (2 pi rho_max^2)^2 / (2 pi rho_max)^2 * int |h|^2 z dz
    ok &= (
        sp.simplify(
            (2 * sp.pi * rho_max**2) ** 2 / (2 * sp.pi * rho_max) ** 2 - rho_max**2
        )
        == 0
    )
    return ok


@claim(
    name="double-orthogonality-disk",
    equation="double-orthogonality-disk",
    section="3.6",
    style=Style.SYMBOLIC,
    fast=True,
    tested_by=(
        "prolate/test_prolates.py::"
        "test_prolate_images_are_orthogonal_on_the_object_with_concentration_weights",
    ),
)
def double_orthogonality_disk():
    """The image's energy is rho_max^2 Omega^2 mu^2 on [0, R] and rho_max^2 on the
    plane, so lambda = Omega^2 mu^2.

    .. math::

        \\|g\\|^2_{[0,R]} = \\rho_{\\max}^2 \\Omega^2 \\mu^2, \\quad
        \\|g\\|^2_{[0,\\infty)} = \\rho_{\\max}^2, \\quad
        \\lambda = \\Omega^2\\mu^2

    Proof. On ``[0, R]`` the image is ``2 pi rho_max^2 mu phi(r/R)`` with ``phi``
    normalized; on the plane, ``double-orthogonality-plane``. The constants simplify
    symbolically.

    Paper: §3.6, Eq. ``<<double-orthogonality-disk>>``.
    """
    rho_max, radius, mu = sp.symbols("rho_max R mu", positive=True)
    constant = 2 * sp.pi * rho_max**2  # |image constant|
    on_disk = constant**2 * mu**2 * radius**2  # r dr = R^2 x dx, int phi^2 x dx = 1
    omega = 2 * sp.pi * rho_max * radius
    whole = constant**2 / (2 * sp.pi * rho_max) ** 2  # r dr = z dz / (2 pi rho_max)^2
    return (
        sp.simplify(on_disk - rho_max**2 * omega**2 * mu**2) == 0
        and sp.simplify(whole - rho_max**2) == 0
        and sp.simplify(on_disk / whole - omega**2 * mu**2) == 0
    )


# ======================================================================================
# §3.7 Why the poorly concentrated prolates cannot carry much
# ======================================================================================


@claim(
    name="coefficient-bound",
    equation="coefficient-bound",
    section="3.7",
    style=Style.SYMBOLIC,
    fast=True,
    tested_by=(
        "prolate/test_properties.py::test_coefficients_obey_the_concentration_bound",
    ),
)
def coefficient_bound():
    """Coefficient bound: |a| <= ||f|| ||g|| / rho_max^2 = (sqrt(lambda) / rho_max)
    ||f||.

    .. math::

        |a| \\le \\frac{\\|f\\|\\,\\|g\\|_{[0,R]}}{\\rho_{\\max}^2}
        = \\frac{\\sqrt\\lambda}{\\rho_{\\max}} \\|f\\|

    Proof. Cauchy-Schwarz with ``||g||_[0,R] = rho_max sqrt(lambda)``
    (``double-orthogonality-disk``); the constants simplify symbolically.

    Paper: §3.7, Eq. ``<<coefficient-bound>>``.
    """
    rho_max, lam, norm_f = sp.symbols("rho_max lambda norm_f", positive=True)
    norm_g = rho_max * sp.sqrt(lam)
    return (
        sp.simplify(norm_f * norm_g / rho_max**2 - sp.sqrt(lam) / rho_max * norm_f) == 0
    )
