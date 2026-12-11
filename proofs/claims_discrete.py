"""Exact (SymPy) proofs of §5 and §12: the discrete maps, the symmetries, the shift rule,
the singular values and the noise law."""

import sympy as sp
from registry import claim

I = sp.I

# ======================================================================================
# The fit and the projection, for symbolic sizes
# ======================================================================================

N_SIZE, K_SIZE = sp.symbols("N K", integer=True, positive=True)


def _symbolic_fit():
    """A ring matrix Phi (N x K) and symmetric weights W (N x N) of symbolic sizes, the fit
    P = (Phi^T W Phi)^{-1} Phi^T W and the projection Pi = Phi P. Only the invertibility of
    the Gram matrix Phi^T W Phi is assumed (it holds whenever Phi has full column rank).
    """
    phi = sp.MatrixSymbol("Phi", N_SIZE, K_SIZE)
    weights = sp.MatrixSymbol("W", N_SIZE, N_SIZE)
    fit = (phi.T * weights * phi).I * phi.T * weights
    return phi, weights, fit, phi * fit


def _symmetric(expression, weights):
    """Use W^T = W (the weights are a symmetric matrix)."""
    return expression.subs(weights.T, weights)


@claim(
    fast=True,
    equation="analysis-inverts-synthesis",
    section="12.1",
    statement="P Phi = I for a ring matrix of any size N x K and any weights",
)
def fit_inverts_synthesis():
    phi, _, fit, _ = _symbolic_fit()
    return sp.simplify((fit * phi).doit() - sp.Identity(K_SIZE)) == sp.ZeroMatrix(
        K_SIZE, K_SIZE
    )


@claim(
    fast=True,
    equation="projection-idempotent",
    section="12.1",
    statement="Pi = Phi P is idempotent (Pi^2 = Pi) and has trace K, any size N x K",
)
def projection_idempotent():
    phi, _, fit, pi = _symbolic_fit()
    idempotent = sp.simplify(
        (phi * (fit * phi).doit() * fit).doit() - pi
    ) == sp.ZeroMatrix(N_SIZE, N_SIZE)
    # tr(Phi P) = tr(P Phi) (the trace is cyclic) = tr(I_K) = K
    trace = sp.simplify(sp.trace((fit * phi).doit()) - K_SIZE) == 0
    return idempotent and trace


@claim(
    fast=True,
    equation="projection-selfadjoint",
    section="12.1",
    statement="Pi is W-self-adjoint, W Pi = Pi^T W, for symmetric W, any size N x K",
)
def projection_selfadjoint():
    _, weights, _, pi = _symbolic_fit()
    return sp.simplify(
        _symmetric(pi.T * weights, weights) - weights * pi
    ) == sp.ZeroMatrix(N_SIZE, N_SIZE)


def _expectation_of_quadratic_form(matrix, nu):
    """E[eta^H matrix eta] for white noise, E[conj(eta_i) eta_j] = nu^2 delta_ij, computed
    by expanding the quadratic form in symbolic noise samples and replacing every product
    conj(eta_i) eta_j by its moment."""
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
        i, j = (
            exponents.index(1),
            exponents.index(1, size) - size,
        )  # the conj(eta_i) eta_j term
        expectation += coefficient * (nu**2 if i == j else 0)
    return sp.expand(expectation)


@claim(
    fast=True,
    equation="noise-closure",
    section="12.5",
    statement="noise closure: E||M eta||^2 = nu^2 ||M||_F^2 for white noise (generic complex "
    "M, N = 2..4), and tr((I-Pi)^T(I-Pi)) = N - 2K + ||Pi||_F^2 for any size N x K",
)
def noise_law():
    nu = sp.Symbol("nu", positive=True)
    moments = True
    for size in range(2, 5):
        entries = sp.Matrix(size, size, lambda a, b: sp.Symbol(f"m{a}{b}"))
        conjugates = sp.Matrix(size, size, lambda a, b: sp.Symbol(f"mb{a}{b}"))
        gram = conjugates.T * entries  # M^H M, with mb the conjugates of m
        expectation = _expectation_of_quadratic_form(gram, nu)
        frobenius = sum(
            conjugates[a, b] * entries[a, b] for a in range(size) for b in range(size)
        )
        moments &= sp.expand(expectation - nu**2 * frobenius) == 0
    # the trace expansion, symbolic sizes: tr((I-Pi)^T(I-Pi)) = N - tr Pi - tr Pi^T + tr(Pi^T Pi),
    # and tr Pi^T = tr Pi = K (projection-idempotent), so it is N - 2K + ||Pi||_F^2
    _, _, _, pi = _symbolic_fit()
    identity = sp.Identity(N_SIZE)
    closure = sp.expand(sp.Trace((identity - pi).T * (identity - pi))).doit()
    target = N_SIZE - sp.Trace(pi) - sp.Trace(pi.T) + sp.Trace(pi.T * pi)
    trace_rule = sp.simplify(sp.expand(closure - target).doit()) == 0
    return moments and trace_rule


@claim(
    fast=True,
    equation="noise-covariance",
    section="12.5",
    statement="noise covariance: the centered ring DFT (1/N2) E of white noise has "
    "covariance (nu^2/N2) I across harmonics (N2 = 3..8, exact roots of unity), so "
    "Cov(P_n x_n) = (nu^2/N2) P_n P_n^T for a real fit P_n",
)
def noise_covariance():
    nu = sp.Symbol("nu", positive=True)
    u = sp.Symbol(
        "u"
    )  # a primitive N2-th root of unity: reduce modulo its cyclotomic polynomial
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
    # with Cov(x_n) = (nu^2/N2) I over the rings, Cov(P x) = P Cov(x) P^T
    fit = sp.Matrix(2, 3, lambda a, b: sp.Symbol(f"p{a}{b}", real=True))
    spokes = sp.Symbol("N2", positive=True)
    covariance = fit * (nu**2 / spokes * sp.eye(3)) * fit.T
    ok &= sp.simplify(covariance - nu**2 / spokes * fit * fit.T) == sp.zeros(2, 2)
    return ok


# ======================================================================================
# Symmetries and the shift
# ======================================================================================


def _series_J(n: int, z, terms: int):
    """J_n(z) for any integer n, as its power series (J_{-m} = (-1)^m J_m)."""
    m = abs(n)
    series = sum(
        (-1) ** t / (sp.factorial(t) * sp.factorial(t + m)) * (z / 2) ** (2 * t + m)
        for t in range(terms)
    )
    return series if n >= 0 else (-1) ** m * series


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


@claim(
    fast=True,
    equation="real-symmetry",
    section="12.3",
    statement="real images: for a real image (a ring at radius r0 with harmonics c_m, "
    "c_{-m} = conj c_m, |m| <= 3), the 2-D Fourier transform's harmonics, computed "
    "as the full angular integral, satisfy (-1)^n F_n = conj(F_-n), to z^12",
)
def twisted_symmetry():
    z, u, v = sp.symbols(
        "z u v"
    )  # z = 2 pi rho r0 (real); u = e^{i theta}, v = e^{i psi}
    order, orders = 12, range(-3, 4)
    c = {m: sp.Symbol(f"c{m}") for m in range(0, 4)}
    c_bar = {m: sp.Symbol(f"cb{m}") for m in range(0, 4)}
    image = {
        m: (c[m] if m >= 0 else c_bar[-m]) for m in orders
    }  # c_{-m} = conj(c_m): real f
    image[0] = sp.Symbol("c0r", real=True)  # the mean of a real image is real
    plane_wave = sum(
        (-I * z) ** k * ((u / v + v / u) / 2) ** k / sp.factorial(k)
        for k in range(order + 1)
    )
    transform = sp.expand(
        2 * sp.pi * _constant_term(plane_wave * sum(image[m] * u**m for m in orders), u)
    )
    harmonic = {
        n: _constant_term(transform * v ** (-n), v) for n in orders
    }  # F_n (times 1/r0)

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


@claim(
    fast=True,
    equation="rotation",
    section="12.3",
    statement="rotation: the 2-D Fourier transform of the rotated harmonic f_m(r) e^{i m "
    "(theta - Theta)} is e^{-i m Theta} times that of f_m(r) e^{i m theta}, as the "
    "full angular integral, every power of z to z^12, |m| <= 5, symbolic psi, Theta",
)
def rotation_rule():
    z, u, v, w = sp.symbols(
        "z u v w"
    )  # u = e^{i theta}, v = e^{i psi}, w = e^{i Theta}
    order = 12
    plane_wave = sum(
        (-I * z) ** k * ((u / v + v / u) / 2) ** k / sp.factorial(k)
        for k in range(order + 1)
    )
    ok = True
    for m in range(-5, 6):
        rotated = 2 * sp.pi * _constant_term(plane_wave * u**m * w ** (-m), u)
        unrotated = 2 * sp.pi * (-I) ** m * _series_J(m, z, order) * v**m
        difference = sp.expand(rotated - w ** (-m) * unrotated)
        ok &= all(sp.simplify(difference.coeff(z, k)) == 0 for k in range(order + 1))
    return ok


@claim(
    equation="shift",
    section="12.4",
    statement="shift rule: the harmonic n of exp(-i z cos(theta0 - psi)) sum_n' F_n' e^{i n' "
    "psi} is sum_n' (-i)^(n-n') e^{-i(n-n') theta0} J_{n-n'}(z) F_n', symbolic F_n' "
    "(|n'| <= 2), symbolic theta0, |n| <= 4, every power of z to z^10",
)
def shift_rule():
    z, v, w = sp.symbols("z v w")  # v = e^{i psi}, w = e^{i theta0}
    order = 10
    inputs = {m: sp.Symbol(f"F{m}") for m in range(-2, 3)}
    plane_wave = sum(
        (-I * z) ** k * ((w / v + v / w) / 2) ** k / sp.factorial(k)
        for k in range(order + 1)
    )
    product = sp.expand(plane_wave * sum(value * v**m for m, value in inputs.items()))
    ok = True
    for n in range(-4, 5):
        harmonic = _constant_term(product * v ** (-n), v)
        rule = sum(
            (-I) ** (n - m) * w ** (-(n - m)) * _series_J(n - m, z, order) * value
            for m, value in inputs.items()
        )
        difference = sp.expand(harmonic - rule)
        ok &= all(sp.simplify(difference.coeff(z, k)) == 0 for k in range(order + 1))
    return ok


@claim(
    equation="shift",
    section="12.4",
    control=True,
    statement="CONTROL (must fail): the shift rule with the phase e^{+i(n-n') theta0}",
)
def shift_rule_control():
    z, v, w = sp.symbols("z v w")
    order = 6
    inputs = {m: sp.Symbol(f"F{m}") for m in range(-1, 2)}
    plane_wave = sum(
        (-I * z) ** k * ((w / v + v / w) / 2) ** k / sp.factorial(k)
        for k in range(order + 1)
    )
    product = sp.expand(plane_wave * sum(value * v**m for m, value in inputs.items()))
    ok = True
    for n in range(-2, 3):
        harmonic = _constant_term(product * v ** (-n), v)
        rule = sum(
            (-I) ** (n - m) * w ** (n - m) * _series_J(n - m, z, order) * value
            for m, value in inputs.items()
        )
        difference = sp.expand(harmonic - rule)
        ok &= all(sp.simplify(difference.coeff(z, k)) == 0 for k in range(order + 1))
    return ok


# ======================================================================================
# Constants
# ======================================================================================


@claim(
    fast=True,
    equation="singular-values",
    section="12.5",
    statement="singular values: 2 pi R^2 |mu| sqrt(2 pi) rho_max / (sqrt(2 pi) R) = "
    "Omega |mu| = sqrt(lambda)",
)
def singular_values():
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
    fast=True,
    equation="continuous-parseval",
    section="12.2",
    statement="energy on the disk: rho_max^2 int int |sum_nk a_nk q_nk(rhat) e^{i n psi}|^2 "
    "rhat drhat dpsi = 2 pi rho_max^2 sum |a_nk|^2, complex a, harmonics |n| <= 2, "
    "two orthonormal radial functions per harmonic (the Zernike Q^|n|_k)",
)
def continuous_parseval():
    rho_max = sp.Symbol("rho_max", positive=True)
    rh, v = sp.symbols("rhat v", positive=True)  # v = e^{i psi}
    orders, prolates = range(-2, 3), range(2)

    def zernike(n, k):  # orthonormal for int_0^1 . . rhat drhat (Q^n_0, Q^n_1)
        if k == 0:
            return sp.sqrt(2 * (n + 1)) * rh**n
        return sp.sqrt(2 * (n + 3)) * rh**n * ((n + 2) * rh**2 - (n + 1))

    a = {(n, k): sp.Symbol(f"a{n}_{k}") for n in orders for k in prolates}
    a_bar = {(n, k): sp.Symbol(f"ab{n}_{k}") for n in orders for k in prolates}
    field = sum(a[n, k] * zernike(abs(n), k) * v**n for n in orders for k in prolates)
    field_bar = sum(
        a_bar[n, k] * zernike(abs(n), k) * v ** (-n) for n in orders for k in prolates
    )
    angular = 2 * sp.pi * _constant_term(field * field_bar, v)  # int_0^{2 pi} . dpsi
    energy = rho_max**2 * sp.integrate(sp.expand(angular * rh), (rh, 0, 1))
    target = 2 * sp.pi * rho_max**2 * sum(a[key] * a_bar[key] for key in a)
    return sp.expand(energy - target) == 0
