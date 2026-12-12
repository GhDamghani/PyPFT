"""Proofs of §12: the discrete structure of the maps, energy, symmetries, the shift and
its coupling, and the limits (noise, singular values).

Styles: symbolic sizes (the fit and the projection, as matrices of size ``N x K``),
generic matrix (the noise moments), term by term (angular integrals over a full turn
as constant terms of Laurent polynomials), exact over a finite range and symbolic.
"""

import sympy as sp
from registry import Style, claim
from sympy_helpers import I, constant_term, plane_wave, series_J, zernike

N_SIZE, K_SIZE = sp.symbols("N K", integer=True, positive=True)

NOISE_CLOSURE_TEST = (
    "prolate/test_properties.py::test_projection_has_trace_d_and_the_noise_closure_norm"
)


def _symbolic_fit():
    """A ring matrix ``Phi`` (``N x K``) and weights ``W`` (``N x N``) of symbolic
    sizes, the fit ``P = (Phi^T W Phi)^{-1} Phi^T W`` and the projection
    ``Pi = Phi P``. Only the invertibility of the Gram matrix ``Phi^T W Phi`` is
    assumed (it holds whenever ``Phi`` has full column rank)."""
    phi = sp.MatrixSymbol("Phi", N_SIZE, K_SIZE)
    weights = sp.MatrixSymbol("W", N_SIZE, N_SIZE)
    fit = (phi.T * weights * phi).I * phi.T * weights
    return phi, weights, fit, phi * fit


# ======================================================================================
# §12.1 Discrete structure
# ======================================================================================


@claim(
    name="analysis-inverts-synthesis",
    equation="analysis-inverts-synthesis",
    section="12.1",
    style=Style.SYMBOLIC_SIZES,
    scope="any N x K, any weights",
    fast=True,
    tested_by=("prolate/test_plan.py::test_analysis_inverts_synthesis",),
)
def analysis_inverts_synthesis():
    """Analysis inverts synthesis: P Phi = I for a ring matrix of any size and any
    weights.

    .. math::

        P\\Phi = I_K, \\quad P = (\\Phi^T W \\Phi)^{-1} \\Phi^T W

    Proof. Matrix algebra on ``N x K`` and ``N x N`` matrix symbols.

    Paper: §12.1, Eq. ``<<analysis-inverts-synthesis>>``.
    """
    phi, _, fit, _ = _symbolic_fit()
    return sp.simplify((fit * phi).doit() - sp.Identity(K_SIZE)) == sp.ZeroMatrix(
        K_SIZE, K_SIZE
    )


@claim(
    name="projection-idempotent",
    equation="projection-idempotent",
    section="12.1",
    style=Style.SYMBOLIC_SIZES,
    scope="any N x K",
    fast=True,
    tested_by=("prolate/test_plan.py::test_projection_is_idempotent_and_self_adjoint",),
)
def projection_idempotent():
    """The projection Pi = Phi P is idempotent and has trace K.

    .. math::

        \\Pi^2 = \\Pi, \\quad \\operatorname{tr}\\Pi = K

    Proof. ``Pi^2 = Phi (P Phi) P = Pi`` by ``analysis-inverts-synthesis``, and
    ``tr(Phi P) = tr(P Phi) = tr I_K``, on matrix symbols.

    Paper: §12.1, Eq. ``<<projection-idempotent>>``.
    """
    phi, _, fit, pi = _symbolic_fit()
    idempotent = sp.simplify(
        (phi * (fit * phi).doit() * fit).doit() - pi
    ) == sp.ZeroMatrix(N_SIZE, N_SIZE)
    trace = sp.simplify(sp.trace((fit * phi).doit()) - K_SIZE) == 0
    return idempotent and trace


@claim(
    name="projection-selfadjoint",
    equation="projection-selfadjoint",
    section="12.1",
    style=Style.SYMBOLIC_SIZES,
    scope="any N x K, symmetric W",
    fast=True,
    tested_by=("prolate/test_plan.py::test_projection_is_idempotent_and_self_adjoint",),
)
def projection_selfadjoint():
    """The projection is W-self-adjoint: W Pi = Pi^T W for symmetric weights.

    .. math::

        W\\Pi = \\Pi^T W, \\quad W^T = W

    Proof. Matrix algebra on matrix symbols, using ``W^T = W``.

    Paper: §12.1, Eq. ``<<projection-selfadjoint>>``.
    """
    _, weights, _, pi = _symbolic_fit()
    adjoint = (pi.T * weights).subs(weights.T, weights)
    return sp.simplify(adjoint - weights * pi) == sp.ZeroMatrix(N_SIZE, N_SIZE)


# ======================================================================================
# §12.2 Energy
# ======================================================================================


@claim(
    name="continuous-parseval",
    equation="continuous-parseval",
    section="12.2",
    style=Style.EXACT_FINITE_RANGE,
    scope="complex a, |n| <= 2, two radial functions per harmonic",
    fast=True,
    tested_by=("prolate/test_plan.py::test_kspace_energy_is_the_coefficients_energy",),
)
def continuous_parseval():
    """Energy on the disk is 2 pi rho_max^2 times the coefficients' energy.

    .. math::

        \\rho_{\\max}^2 \\int_0^{2\\pi}\\!\\int_0^1
        \\Big|\\sum_{nk} a_{nk} q_{nk}(\\hat\\rho) e^{in\\psi}\\Big|^2
        \\hat\\rho\\,d\\hat\\rho\\,d\\psi
        = 2\\pi\\rho_{\\max}^2 \\sum_{nk} |a_{nk}|^2

    Proof. Any radial family orthonormal per harmonic gives it; here the Zernike
    ``Q^|n|_0``, ``Q^|n|_1`` with complex symbolic coefficients and their conjugates
    as separate symbols. The angular integral is a constant term in
    ``v = e^{i psi}``; the radial one is exact.

    Paper: §12.2, Eq. ``<<continuous-parseval>>``.
    """
    rho_max = sp.Symbol("rho_max", positive=True)
    rho_hat, v = sp.symbols("rho_hat v", positive=True)  # v = e^{i psi}
    orders, prolates = range(-2, 3), range(2)

    def radial(n, k):  # Q^n_0, Q^n_1, orthonormal for int_0^1 . . rho_hat drho_hat
        if k == 0:
            return sp.sqrt(2 * (n + 1)) * rho_hat**n
        return sp.sqrt(2 * (n + 3)) * rho_hat**n * ((n + 2) * rho_hat**2 - (n + 1))

    a = {(n, k): sp.Symbol(f"a{n}_{k}") for n in orders for k in prolates}
    a_bar = {(n, k): sp.Symbol(f"ab{n}_{k}") for n in orders for k in prolates}
    field = sum(a[n, k] * radial(abs(n), k) * v**n for n in orders for k in prolates)
    field_bar = sum(
        a_bar[n, k] * radial(abs(n), k) * v ** (-n) for n in orders for k in prolates
    )
    angular = 2 * sp.pi * constant_term(field * field_bar, v)  # int_0^{2 pi} . dpsi
    energy = rho_max**2 * sp.integrate(sp.expand(angular * rho_hat), (rho_hat, 0, 1))
    target = 2 * sp.pi * rho_max**2 * sum(a[key] * a_bar[key] for key in a)
    return sp.expand(energy - target) == 0


# ======================================================================================
# §12.3 Symmetries
# ======================================================================================


@claim(
    name="rotation",
    equation="rotation",
    section="12.3",
    style=Style.TERM_BY_TERM,
    scope="|m| <= 5, to z^12, symbolic psi, Theta",
    fast=True,
    tested_by=("prolate/test_plan.py::test_rotating_the_spokes_rotates_the_image",),
)
def rotation():
    """Rotating an image by Theta multiplies its harmonic m by e^{-i m Theta} in
    k-space.

    .. math::

        \\mathcal F\\left[f_m(r) e^{im(\\theta-\\Theta)}\\right]
        = e^{-im\\Theta}\\, \\mathcal F\\left[f_m(r) e^{im\\theta}\\right]

    Proof. The full angular integral as a constant term in ``u = e^{i theta}``, with
    ``v = e^{i psi}`` and ``w = e^{i Theta}``; every power of ``z`` agrees.

    Paper: §12.3, Eq. ``<<rotation>>``.
    """
    z, u, v, w = sp.symbols("z u v w")
    order = 12
    wave = plane_wave(z, u, v, order)
    ok = True
    for m in range(-5, 6):
        rotated = 2 * sp.pi * constant_term(wave * u**m * w ** (-m), u)
        unrotated = 2 * sp.pi * (-I) ** m * series_J(m, z, order) * v**m
        difference = sp.expand(rotated - w ** (-m) * unrotated)
        ok &= all(sp.simplify(difference.coeff(z, k)) == 0 for k in range(order + 1))
    return ok


@claim(
    name="real-symmetry",
    equation="real-symmetry",
    section="12.3",
    style=Style.TERM_BY_TERM,
    scope="a ring at r0 with |m| <= 3, to z^12",
    fast=True,
    tested_by=(
        "prolate/test_plan.py::test_real_image_has_twisted_conjugate_coefficients",
    ),
)
def real_symmetry():
    """A real image's k-space harmonics have the twisted conjugate symmetry (-1)^n F_n =
    conj(F_-n).

    .. math::

        (-1)^n F_n = \\overline{F_{-n}}

    Proof. A real image is a ring at ``r0`` with harmonics ``c_m``,
    ``c_{-m} = conj(c_m)`` and a real mean. With ``z = 2 pi rho r0`` real, its 2-D
    Fourier transform's harmonics are constant terms in ``u = e^{i theta}`` and
    ``v = e^{i psi}``; conjugation swaps ``c`` and ``conj(c)`` and ``i`` with
    ``-i``. Every power of ``z`` agrees.

    Paper: §12.3, Eq. ``<<real-symmetry>>``.
    """
    z, u, v = sp.symbols("z u v")
    order, orders = 12, range(-3, 4)
    c = {m: sp.Symbol(f"c{m}") for m in range(0, 4)}
    c_bar = {m: sp.Symbol(f"cb{m}") for m in range(0, 4)}
    image = {m: (c[m] if m >= 0 else c_bar[-m]) for m in orders}
    image[0] = sp.Symbol("c0r", real=True)  # the mean of a real image is real
    wave = plane_wave(z, u, v, order)
    transform = sp.expand(
        2 * sp.pi * constant_term(wave * sum(image[m] * u**m for m in orders), u)
    )
    harmonic = {n: constant_term(transform * v ** (-n), v) for n in orders}

    def conjugate(expression):  # z and c0r real; c <-> conj c; i -> -i
        swap = {
            **{c[m]: c_bar[m] for m in range(1, 4)},
            **{c_bar[m]: c[m] for m in range(1, 4)},
        }
        return sp.expand(expression.subs(swap, simultaneous=True).subs(I, -I))

    ok = True
    for n in orders:
        difference = sp.expand((-1) ** n * harmonic[n] - conjugate(harmonic[-n]))
        ok &= all(sp.simplify(difference.coeff(z, k)) == 0 for k in range(order + 1))
    return ok


# ======================================================================================
# §12.4 Operations that leave the span
# ======================================================================================


def _shift_rule_holds(order: int, inputs: range, outputs: range, phase_sign: int):
    """Whether harmonic ``n`` of ``exp(-i z cos(theta0 - psi)) sum_n' F_n' e^{i n'
    psi}``
    is ``sum_n' (-i)^(n-n') e^{phase_sign i (n-n') theta0} J_{n-n'}(z) F_n'``."""
    z, v, w = sp.symbols("z v w")  # v = e^{i psi}, w = e^{i theta0}
    spectrum = {m: sp.Symbol(f"F{m}") for m in inputs}
    wave = plane_wave(z, w, v, order)
    product = sp.expand(wave * sum(value * v**m for m, value in spectrum.items()))
    ok = True
    for n in outputs:
        harmonic = constant_term(product * v ** (-n), v)
        rule = sum(
            (-I) ** (n - m)
            * w ** (phase_sign * (n - m))
            * series_J(n - m, z, order)
            * value
            for m, value in spectrum.items()
        )
        difference = sp.expand(harmonic - rule)
        ok &= all(sp.simplify(difference.coeff(z, k)) == 0 for k in range(order + 1))
    return ok


@claim(
    name="shift",
    equation="shift",
    section="12.4",
    style=Style.TERM_BY_TERM,
    scope="|n'| <= 2, |n| <= 4, to z^10, symbolic F_n' and theta0",
)
def shift():
    """Shift rule: shifting an image by r0 at theta0 couples k-space harmonic n to every
    n' through J_{n-n'}.

    .. math::

        \\left[e^{-iz\\cos(\\theta_0-\\psi)} \\sum_{n'} F_{n'} e^{in'\\psi}\\right]_n
        = \\sum_{n'} (-i)^{n-n'} e^{-i(n-n')\\theta_0} J_{n-n'}(z) F_{n'}

    Proof. Harmonic ``n`` is a constant term in ``v = e^{i psi}``, with
    ``w = e^{i theta0}``; every power of ``z`` agrees.

    Paper: §12.4, Eq. ``<<shift>>``.
    """
    return _shift_rule_holds(10, range(-2, 3), range(-4, 5), phase_sign=-1)


@claim(
    name="shift/control",
    equation="shift",
    section="12.4",
    style=Style.TERM_BY_TERM,
    scope="|n'| <= 1, |n| <= 2, to z^6",
    control=True,
)
def shift__control():
    """CONTROL (must fail): the shift rule with the phase e^{+i(n-n') theta0}.

    Flips the phase of ``shift``.
    """
    return _shift_rule_holds(6, range(-1, 2), range(-2, 3), phase_sign=+1)


def _coupling(n: int, k: int, n_prime: int, k_prime: int, z, rho_hat, terms: int):
    """The shift coupling ``C^{n n'}_{k k'}`` with Zernike functions in place of
    prolates: ``int_0^1 Q^|n|_k J_{n-n'}(z rho_hat) Q^|n'|_k' rho_hat drho_hat``."""
    integrand = sp.expand(
        zernike(abs(n), k, rho_hat)
        * series_J(n - n_prime, z * rho_hat, terms)
        * zernike(abs(n_prime), k_prime, rho_hat)
        * rho_hat
    )
    return sp.integrate(integrand, (rho_hat, 0, 1))


@claim(
    name="shift-coupling",
    equation="shift-coupling",
    section="12.4",
    style=Style.TERM_BY_TERM,
    scope="|n'| <= 1, k, k' <= 1, |n| <= 2, to z^8, symbolic a and theta0",
)
def shift_coupling():
    """Shift coupling: on an orthonormal radial family, the shift acts on coefficients
    through C^{nn'}_{kk'}.

    .. math::

        a'_{nk} = \\sum_{n'k'} (-i)^{n-n'} e^{-i(n-n')\\theta_0}
        C^{nn'}_{kk'}(z)\\, a_{n'k'}, \\quad
        C^{nn'}_{kk'} = \\int_0^1 \\varphi_{|n|k} J_{n-n'}(z\\hat\\rho)
        \\varphi_{|n'|k'}\\,\\hat\\rho\\,d\\hat\\rho

    with ``z = 2 pi rho_max r0``, ``C(0) = I`` and
    ``C^{nn'}_{kk'} = (-1)^(n-n') C^{n'n}_{k'k}``.

    Proof. Any orthonormal family gives it; here the Zernike functions. The shifted
    spectrum's harmonic ``n`` is a constant term in ``v = e^{i psi}``, projected onto
    ``phi_|n|k`` exactly; every power of ``z`` agrees. ``C(0)`` and the swap symmetry
    are checked on every pair.

    Paper: §12.4, Eq. ``<<shift-coupling>>``.
    """
    z, v, w, rho_hat = sp.symbols("z v w rho_hat")  # v = e^{i psi}, w = e^{i theta0}
    order = 8
    terms = order // 2 + 1
    inputs = {(m, k): sp.Symbol(f"a{m}_{k}") for m in range(-1, 2) for k in range(2)}
    spectrum = sum(
        value * zernike(abs(m), k, rho_hat) * v**m for (m, k), value in inputs.items()
    )
    product = sp.expand(plane_wave(z * rho_hat, w, v, order) * spectrum)
    ok = True
    for n in range(-2, 3):
        harmonic = constant_term(product * v ** (-n), v)
        for k in range(2):
            projected = sp.integrate(
                sp.expand(harmonic * zernike(abs(n), k, rho_hat) * rho_hat),
                (rho_hat, 0, 1),
            )
            rule = sum(
                (-I) ** (n - m)
                * w ** (-(n - m))
                * _coupling(n, k, m, k_prime, z, rho_hat, terms)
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
            coupling = _coupling(n, k, m, k_prime, z, rho_hat, terms)
            ok &= sp.simplify(coupling.subs(z, 0) - int((n, k) == (m, k_prime))) == 0
            swapped = _coupling(m, k_prime, n, k, z, rho_hat, terms)
            ok &= sp.expand(coupling - (-1) ** (n - m) * swapped) == 0
    return ok


# ======================================================================================
# §12.5 Limits and links
# ======================================================================================


def _expectation_of_quadratic_form(matrix, nu):
    """``E[eta^H matrix eta]`` for white noise, ``E[conj(eta_i) eta_j] = nu^2
    delta_ij``: the quadratic form in symbolic noise samples, every product
    ``conj(eta_i) eta_j`` replaced by its moment."""
    size = matrix.shape[0]
    eta = sp.symbols(f"e0:{size}")
    eta_bar = sp.symbols(f"eb0:{size}")
    form = sp.Poly(
        sum(
            eta_bar[i] * matrix[i, j] * eta[j] for i in range(size) for j in range(size)
        ),
        *eta_bar,
        *eta,
    )
    expectation = 0
    for exponents, coefficient in form.terms():
        i, j = exponents.index(1), exponents.index(1, size) - size
        expectation += coefficient * (nu**2 if i == j else 0)
    return sp.expand(expectation)


@claim(
    name="singular-values",
    equation="singular-values",
    section="12.5",
    style=Style.SYMBOLIC,
    fast=True,
    tested_by=(
        "prolate/test_prolates.py::"
        "test_singular_values_match_the_stored_nystrom_reference",
    ),
)
def singular_values():
    """The transform's singular values are Omega |mu| = sqrt(lambda).

    .. math::

        \\sigma = 2\\pi R^2 |\\mu| \\frac{\\sqrt{2\\pi}\\,\\rho_{\\max}}
        {\\sqrt{2\\pi}\\,R} = \\Omega|\\mu| = \\sqrt\\lambda

    Proof. The normalization constants simplify symbolically, with
    ``lambda = Omega^2 mu^2`` (``double-orthogonality-disk``).

    Paper: §12.5, Eq. ``<<singular-values>>``.
    """
    rho_max, radius, mu = sp.symbols("rho_max R mu", positive=True)
    omega = 2 * sp.pi * rho_max * radius
    sigma = (
        2
        * sp.pi
        * radius**2
        * mu
        * sp.sqrt(2 * sp.pi)
        * rho_max
        / (sp.sqrt(2 * sp.pi) * radius)
    )
    return (
        sp.simplify(sigma - omega * mu) == 0
        and sp.simplify(sp.sqrt((omega * mu) ** 2) - omega * mu) == 0
    )


@claim(
    name="noise-closure/expectation",
    equation="noise-closure",
    section="12.5",
    style=Style.GENERIC_MATRIX,
    scope="N = 2..4",
    fast=True,
    tested_by=(NOISE_CLOSURE_TEST,),
)
def noise_closure__expectation():
    """White noise through a matrix: E||M eta||^2 = nu^2 ||M||_F^2.

    .. math::

        \\mathbb E\\,\\|M\\eta\\|^2 = \\nu^2 \\|M\\|_F^2, \\quad
        \\mathbb E[\\bar\\eta_i \\eta_j] = \\nu^2 \\delta_{ij}

    Proof. A generic complex ``M`` (entries and their conjugates as separate
    symbols); the quadratic form's moments are taken term by term.

    Paper: §12.5, Eq. ``<<noise-closure>>``.
    """
    nu = sp.Symbol("nu", positive=True)
    ok = True
    for size in range(2, 5):
        entries = sp.Matrix(size, size, lambda a, b: sp.Symbol(f"m{a}{b}"))
        conjugates = sp.Matrix(size, size, lambda a, b: sp.Symbol(f"mb{a}{b}"))
        gram = conjugates.T * entries  # M^H M
        expectation = _expectation_of_quadratic_form(gram, nu)
        frobenius = sum(
            conjugates[a, b] * entries[a, b] for a in range(size) for b in range(size)
        )
        ok &= sp.expand(expectation - nu**2 * frobenius) == 0
    return ok


@claim(
    name="noise-closure/trace",
    equation="noise-closure",
    section="12.5",
    style=Style.SYMBOLIC_SIZES,
    scope="any N x K",
    fast=True,
    tested_by=(NOISE_CLOSURE_TEST,),
)
def noise_closure__trace():
    """The closure's noise norm: tr((I - Pi)^T (I - Pi)) = N - 2K + ||Pi||_F^2.

    .. math::

        \\operatorname{tr}\\left((I-\\Pi)^T(I-\\Pi)\\right)
        = N - 2K + \\|\\Pi\\|_F^2

    Proof. The trace expands to ``N - tr Pi - tr Pi^T + tr(Pi^T Pi)`` on matrix
    symbols; ``tr Pi^T = tr Pi = K`` by ``projection-idempotent``.

    Paper: §12.5, Eq. ``<<noise-closure>>``.
    """
    _, _, _, pi = _symbolic_fit()
    identity = sp.Identity(N_SIZE)
    closure = sp.expand(sp.Trace((identity - pi).T * (identity - pi))).doit()
    target = N_SIZE - sp.Trace(pi) - sp.Trace(pi.T) + sp.Trace(pi.T * pi)
    return sp.simplify(sp.expand(closure - target).doit()) == 0


@claim(
    name="noise-covariance",
    equation="noise-covariance",
    section="12.5",
    style=Style.EXACT_FINITE_RANGE,
    scope="N2 = 3..8",
    fast=True,
    tested_by=(
        "prolate/test_properties.py::test_noise_covariance_of_the_coefficients",
    ),
)
def noise_covariance():
    """The ring DFT of white noise has covariance (nu^2/N2) I, so Cov(P_n x_n) =
    (nu^2/N2) P_n P_n^T.

    .. math::

        \\operatorname{Cov}\\left(\\tfrac{1}{N_2} E\\eta\\right)
        = \\frac{\\nu^2}{N_2} I, \\quad
        \\operatorname{Cov}(P_n x_n) = \\frac{\\nu^2}{N_2} P_n P_n^T

    Proof. The covariance sums of the centered DFT are reduced modulo the
    cyclotomic polynomial of a primitive ``N2``-th root of unity (exact), and the
    propagation through a real fit is matrix algebra on symbolic entries.

    Paper: §12.5, Eq. ``<<noise-covariance>>``.
    """
    nu = sp.Symbol("nu", positive=True)
    u = sp.Symbol("u")  # a primitive N2-th root of unity
    ok = True
    for spokes in range(3, 9):
        cyclotomic = sp.cyclotomic_poly(spokes, u)
        orders = range(-(spokes // 2), spokes - spokes // 2)
        for n in orders:
            for n2 in orders:
                # E[x_n conj(x_n2)] = nu^2 / N2^2 sum_q u^{-n q} u^{n2 q}
                total = sum(u ** ((n2 - n) * q % spokes) for q in range(spokes))
                reduced = sp.rem(sp.expand(total), cyclotomic, u)
                expected = spokes if n == n2 else 0
                ok &= (
                    sp.expand(
                        nu**2 / spokes**2 * reduced - nu**2 / spokes**2 * expected
                    )
                    == 0
                )
    fit = sp.Matrix(2, 3, lambda a, b: sp.Symbol(f"p{a}{b}", real=True))
    spokes = sp.Symbol("N2", positive=True)
    covariance = fit * (nu**2 / spokes * sp.eye(3)) * fit.T
    ok &= sp.simplify(covariance - nu**2 / spokes * fit * fit.T) == sp.zeros(2, 2)
    return ok
