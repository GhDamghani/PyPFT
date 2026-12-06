# Proofs

Symbolic certificates, in SymPy, of the identities the prolate Polar Fourier Transform
rests on. They import nothing from `src/pypft`, so a bug in the package cannot hide in
a proof, and they are not part of the wheel.

## Running

```powershell
uv run --group proofs python proofs/run_proofs.py
```

`--fast` runs only the claims tagged `fast`, which `tests/test_proofs.py` also runs
under pytest when the `proofs` group is installed. CI runs neither: the proofs certify fixed identities of the paper and are run by hand. One line is printed per claim, and
the exit status is non-zero if any claim fails or any control passes.

## What a claim is

`registry.py`'s `@claim(equation=..., section=..., statement=..., control=..., fast=...)`
registers a function returning `True` when its identity holds. `equation` is a stable
key naming the identity in the paper; `section` is the paper section. Equation
numbers are read from an optional `equations.json` (`{key: number}`) next to
`run_proofs.py`, written by the paper's build; without it each claim is labeled by its
key.

A claim is proved in one of five styles:

- **symbolic**: the identity holds with its symbols left free;
- **symbolic sizes**: matrices of symbolic dimensions `N x K`;
- **exact, finite range**: exact rational, surd and root-of-unity arithmetic over a
  stated finite range of integer orders, where SymPy cannot complete the symbolic
  simplification;
- **term by term**: every power-series coefficient up to a stated order, or the
  general coefficient with a symbolic index;
- **generic matrix**: a matrix with symbolic entries.

Angular integrals over a full turn are never evaluated numerically: with `u = e^{i a}`
the integrand is a Laurent polynomial in `u`, and the integral is its constant term.

## Controls

Five claims are deliberately false: `J_{-n} = J_n` without its sign, the Gaussian
Hankel pair with the wrong exponent, the commuting operator with its potential term's
sign flipped, the Zernike recurrence with one coefficient changed by `1/10`, and the
shift rule with the opposite phase. They pass only when SymPy cannot prove them, which
shows that the proofs around them are not vacuous.

## Claims and their numerical tests

The last column names the test in `tests/properties/` that checks the same identity
numerically on the implementation.

| key                          | section | module               | tier    | numerical test |
| ---------------------------- | ------- | -------------------- | ------- | -------------- |
| `jacobi-anger`               | 1.3     | `claims_bessel.py`   | fast    | —              |
| `bessel`                     | 1.2     | `claims_bessel.py`   | fast    | —              |
| `bessel-series`              | 1.2     | `claims_bessel.py`   | fast    | —              |
| `bessel-recurrence`          | 1.2     | `claims_bessel.py`   | fast    | —              |
| `hankel`                     | 1.4     | `claims_bessel.py`   | fast    | —              |
| `hankel`                     | 1.4     | `claims_bessel.py`   | control | —              |
| `bessel`                     | 1.2     | `claims_bessel.py`   | control | —              |
| `hankel-inverse`             | 1.4     | `claims_bessel.py`   | fast    | —              |
| `hankel-parseval`            | 1.4     | `claims_bessel.py`   | fast    | —              |
| `harmonic-transform`         | 2.1     | `claims_bessel.py`   | full    | —              |
| `abs-order`                  | 2.1     | `claims_bessel.py`   | fast    | —              |
| `shannon-derivation`         | 3.5     | `claims_bessel.py`   | fast    | —              |
| `shannon`                    | 3.5     | `claims_bessel.py`   | fast    | —              |
| `analysis-inverts-synthesis` | 5.4     | `claims_discrete.py` | fast    | —              |
| `projection-idempotent`      | 12.1    | `claims_discrete.py` | fast    | —              |
| `projection-selfadjoint`     | 12.1    | `claims_discrete.py` | fast    | —              |
| `noise-closure`              | 12.5    | `claims_discrete.py` | fast    | —              |
| `noise-covariance`           | 12.5    | `claims_discrete.py` | fast    | —              |
| `real-symmetry`              | 12.3    | `claims_discrete.py` | fast    | —              |
| `rotation`                   | 12.3    | `claims_discrete.py` | fast    | —              |
| `shift`                      | 12.4    | `claims_discrete.py` | full    | —              |
| `shift`                      | 12.4    | `claims_discrete.py` | control | —              |
| `singular-values`            | 12.5    | `claims_discrete.py` | fast    | —              |
| `continuous-parseval`        | 12.2    | `claims_discrete.py` | fast    | —              |
| `zernike-orthonormal`        | 4.3     | `claims_prolate.py`  | fast    | —              |
| `zernike-recurrence`         | 4.3     | `claims_prolate.py`  | fast    | —              |
| `zernike-eigenvalue`         | 4.3     | `claims_prolate.py`  | fast    | —              |
| `tridiagonal-action`         | 4.4     | `claims_prolate.py`  | fast    | —              |
| `kernel-operator-reduced`    | 4.2     | `claims_prolate.py`  | fast    | —              |
| `noll`                       | 4.5     | `claims_prolate.py`  | full    | —              |
| `noll`                       | 4.5     | `claims_prolate.py`  | full    | —              |
| `image-in-h`                 | 3.2     | `claims_prolate.py`  | full    | —              |
| `double-orthogonality-plane` | 3.6     | `claims_prolate.py`  | full    | —              |
| `double-orthogonality-disk`  | 3.3-3.6 | `claims_prolate.py`  | fast    | —              |
| `coefficient-bound`          | 3.7     | `claims_prolate.py`  | fast    | —              |
| `slepian-operator`           | 4.2     | `claims_prolate.py`  | control | —              |
| `zernike-recurrence`         | 4.3     | `claims_prolate.py`  | control | —              |
