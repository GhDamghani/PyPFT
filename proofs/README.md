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

Six claims are deliberately false: `J_{-n} = J_n` without its sign, the Gaussian
Hankel pair with the wrong exponent, the commuting operator with its potential term's
sign flipped, the Zernike recurrence with one coefficient changed by `1/10`, the
shift rule with the opposite phase, and the compact projection with the opposite
phase. They pass only when SymPy cannot prove them, which shows that the proofs
around them are not vacuous.

## Claims and their numerical tests

The last column names the test under `tests/` that checks the same identity
numerically on the implementation; `—` where none does (the shift and its coupling
need operations the package does not offer).

| key                          | section | module               | tier    | numerical test                                                                                          |
| ---------------------------- | ------- | -------------------- | ------- | ------------------------------------------------------------------------------------------------------- |
| `jacobi-anger`               | 1.3     | `claims_bessel.py`   | fast    | —                                                                                                       |
| `bessel`                     | 1.2     | `claims_bessel.py`   | fast    | `dht/test_kernel_properties.py::test_negative_order_kernel_relates_by_sign`                             |
| `bessel-series`              | 1.2     | `claims_bessel.py`   | fast    | —                                                                                                       |
| `bessel-recurrence`          | 1.2     | `claims_bessel.py`   | fast    | —                                                                                                       |
| `hankel`                     | 1.4     | `claims_bessel.py`   | fast    | `prolate/test_plan.py::test_gaussian_image_from_uniform_kspace`                                         |
| `hankel`                     | 1.4     | `claims_bessel.py`   | control | —                                                                                                       |
| `bessel`                     | 1.2     | `claims_bessel.py`   | control | —                                                                                                       |
| `hankel-inverse`             | 1.4     | `claims_bessel.py`   | fast    | —                                                                                                       |
| `hankel-parseval`            | 1.4     | `claims_bessel.py`   | fast    | —                                                                                                       |
| `harmonic-transform`         | 2.1     | `claims_bessel.py`   | full    | —                                                                                                       |
| `abs-order`                  | 2.1     | `claims_bessel.py`   | fast    | `prolate/test_zernike.py::test_zernike_radial_uses_the_absolute_order`                                  |
| `shannon-derivation`         | 3.5     | `claims_bessel.py`   | fast    | `prolate/test_prolates.py::test_prolate_count_is_the_zero_count_plus_a_margin`                          |
| `shannon`                    | 3.5     | `claims_bessel.py`   | fast    | `prolate/test_prolates.py::test_concentrations_sum_to_shannons_count`                                   |
| `analysis-inverts-synthesis` | 12.1    | `claims_discrete.py` | fast    | `prolate/test_plan.py::test_analysis_inverts_synthesis`                                                 |
| `projection-idempotent`      | 12.1    | `claims_discrete.py` | fast    | `prolate/test_plan.py::test_projection_is_idempotent_and_self_adjoint`                                  |
| `projection-selfadjoint`     | 12.1    | `claims_discrete.py` | fast    | `prolate/test_plan.py::test_projection_is_idempotent_and_self_adjoint`                                  |
| `noise-closure`              | 12.5    | `claims_discrete.py` | fast    | `prolate/test_properties.py::test_projection_has_trace_d_and_the_noise_closure_norm`                    |
| `noise-covariance`           | 12.5    | `claims_discrete.py` | fast    | `prolate/test_properties.py::test_noise_covariance_of_the_coefficients`                                 |
| `real-symmetry`              | 12.3    | `claims_discrete.py` | fast    | `prolate/test_plan.py::test_real_image_has_twisted_conjugate_coefficients`                              |
| `rotation`                   | 12.3    | `claims_discrete.py` | fast    | `prolate/test_plan.py::test_rotating_the_spokes_rotates_the_image`                                      |
| `shift`                      | 12.4    | `claims_discrete.py` | full    | —                                                                                                       |
| `shift`                      | 12.4    | `claims_discrete.py` | control | —                                                                                                       |
| `singular-values`            | 12.5    | `claims_discrete.py` | fast    | `prolate/test_prolates.py::test_singular_values_match_the_stored_nystrom_reference`                     |
| `continuous-parseval`        | 12.2    | `claims_discrete.py` | fast    | `prolate/test_plan.py::test_kspace_energy_is_the_coefficients_energy`                                   |
| `zernike-orthonormal`        | 4.3     | `claims_prolate.py`  | fast    | `prolate/test_zernike.py::test_zernike_radial_is_orthonormal`                                           |
| `zernike-recurrence`         | 4.3     | `claims_prolate.py`  | fast    | `prolate/test_zernike.py::test_zernike_strategies_agree`                                                |
| `zernike-eigenvalue`         | 4.3     | `claims_prolate.py`  | fast    | —                                                                                                       |
| `tridiagonal-action`         | 4.4     | `claims_prolate.py`  | fast    | `prolate/test_prolates.py::test_prolate_strategies_agree`                                               |
| `kernel-operator-reduced`    | 4.2     | `claims_prolate.py`  | fast    | `prolate/test_prolates.py::test_prolates_solve_the_eigen_equation`                                      |
| `noll`                       | 4.5     | `claims_prolate.py`  | full    | `prolate/test_zernike.py::test_noll_identity`                                                           |
| `noll`                       | 4.5     | `claims_prolate.py`  | full    | `prolate/test_zernike.py::test_noll_identity`                                                           |
| `image-in-h`                 | 3.4     | `claims_prolate.py`  | full    | `prolate/test_plan.py::test_closed_form_image_matches_brute_force_quadrature`                           |
| `double-orthogonality-plane` | 3.6     | `claims_prolate.py`  | full    | `prolate/test_properties.py::test_image_energy_on_the_plane_is_the_coefficients_energy`                 |
| `double-orthogonality-disk`  | 3.6     | `claims_prolate.py`  | fast    | `prolate/test_prolates.py::test_prolate_images_are_orthogonal_on_the_object_with_concentration_weights` |
| `coefficient-bound`          | 3.7     | `claims_prolate.py`  | fast    | `prolate/test_properties.py::test_coefficients_obey_the_concentration_bound`                            |
| `compact-projection`         | 5.8     | `claims_prolate.py`  | fast    | `prolate/test_plan.py::test_compact_projection_gives_the_coefficients`                                  |
| `shift-coupling`             | 12.4    | `claims_prolate.py`  | full    | —                                                                                                       |
| `compact-projection`         | 5.8     | `claims_prolate.py`  | control | —                                                                                                       |
| `slepian-operator`           | 4.2     | `claims_prolate.py`  | control | —                                                                                                       |
| `zernike-recurrence`         | 4.3     | `claims_prolate.py`  | control | —                                                                                                       |
