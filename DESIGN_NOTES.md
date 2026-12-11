# Design Notes

Technical rationale and pitfall warnings for PyPFT that are too detailed for an inline comment but have
lasting value for anyone changing the referenced code. Source code and the test suite point
here by section heading rather than repeating this content inline.

## Packaging: `dependencies` must precede `[project.urls]`

`pyproject.toml`'s `[project]` table must keep `dependencies = [...]` before `[project.urls]`. TOML
attaches a bare `dependencies` key to whichever table header precedes it, so if `[project.urls]` comes
first, `dependencies` silently attaches to `[project.urls]` instead of `[project]`. `numba`/`scipy` then
vanish from the resolved lock, and `uv sync` fails with a setuptools `project.urls.dependencies`
validation error — a confusing symptom for what is really a table-ordering mistake.

## DHT: the kernel's Bessel values must be computed directly, never via order recurrence

`src/pypft/dht/`'s kernel construction (`BaseDHT._bessel_kernel`) always calls `scipy.special.jv`
directly, once per order — never via the three-term Bessel order recurrence. That recurrence is
exponentially unstable once the order exceeds the argument, which the kernel evaluates by construction: a
recurrence-built kernel measures `max|Y^{nN} @ Y^{nN} - I|` at `2.1e+16` by order 47 (size 64), against
`~7e-6` for the direct/cached kernel at the same order. `tests/dht/conftest.py`'s `DHT_ORDERS` includes
high orders (16, 32, 64), not just low ones, specifically to keep this class of numerical instability
visible; `tests/dht/tolerance.py`'s `dht_tolerance(order, size)` model (rather than a flat tolerance)
exists for the same reason — a flat bound is either too loose to catch this failure mode or too tight to
accept the correct kernel above ~order 24.

## DHT: kernel formulation is `Y^{nN}`, not the symmetric `T^{nN}`

The DHT uses Baddour's `Y^{nN}` formulation (paper's Eq. 39), not the alternative symmetric `T^{nN}`
formulation (Eq. 44). Both are self-inverse (`M @ M = I`), but `T^{nN}` only preserves Parseval's theorem
on Sec. 7's "scaled" vectors, not on raw `f`/`F` values directly, and produces wrong (sign-oscillating)
results when checked against a known continuous Hankel-transform pair (a self-reciprocal Gaussian,
`tests/dht/test_gaussian.py`). `Y^{nN}` is used so the public API works correctly in terms of raw signal
values — see `src/pypft/dht/_base.py`'s module docstring for the full rationale.

## DFT: `SCIPY_WORKERS` is not offered as a separate strategy

`DFTImplementation.SCIPY`'s ~33% win over `NUMPY` on batched, non-trailing-axis input is attributable to
`scipy.fft`'s algorithm, not parallelism: explicit worker parallelism (`workers=-1`) measures only ~2%
faster than `SCIPY`'s own default in that regime. A dedicated `SCIPY_WORKERS` strategy would add a third
implementation for a ~2% gain, which isn't worthwhile.

## PFT: `STACKED_KERNEL` has no separate `PARALLEL` strategy

`PFTImplementation.STACKED_KERNEL`'s performance win comes from a single BLAS call (`numpy.matmul` across
every harmonic and batch element at once), not from added parallelism — it is BLAS-bound, not
Python-overhead-bound, so a `numba`-parallelized `PARALLEL` strategy would have nothing to win against.

## PFT: `STACKED_KERNEL`'s kernel-stack cache is required for its own performance win

`scaled_hankel`'s `STACKED_KERNEL` strategy caches its per-harmonic kernel stack (an `lru_cache` keyed on
the hashable `(grid, direction)`, bounded by `STACKED_KERNEL_CACHE_MAXSIZE`). Rebuilding and copying the
whole stack on every call makes `STACKED_KERNEL` measure *slower* than `HARMONIC_LOOP` even on the batched
`(radial, angular, batch)` workload it is otherwise chosen for — the cache is load-bearing for
`STACKED_KERNEL` being the default at all.

## Grid: the spatial row index is a spoke, and the transform identifies it with a harmonic

`pypft.bessel_zero.BesselZeroGrid` is the space-limited grid of Yao & Baddour, Part II (PeerJ CS 6:e257), Eqs.
14-15: $\theta_p = 2\pi p / N_2$, $r_{pk} = j_{|p|k} R / j_{|p|N_1}$, $\rho_{qm} = j_{|q|m} / R$. This
section records how it relates to an ordinary, uniform polar grid, why a uniform polar array must be
interpolated along each spoke before it is transformed, and why the average dB error alone cannot
certify accuracy. `tests/bessel_zero/test_grid_relationship.py` pins each fact on small grids.

**Same spokes, different radii.** For equal `n_angular`, a uniform polar grid and `BesselZeroGrid` have the
same uniform, centered spokes. They differ only along each spoke: a uniform grid uses the same radii on
every spoke; `BesselZeroGrid` uses $r_{pk}$, which depends on the spoke. Away from the center the spacing
settles to about $\pi R / j_{|p|N_1}$, close to uniform; near the center it is not, there is no sample
at $r = 0$, and the innermost radius $j_{|p|1} R / j_{|p|N_1}$ grows with $|p|$. At `n_radial=382,
n_angular=15, R=40`, radial index 10 sits at $r = 1.124$ on spoke $p = 0$ and at $r = 1.458$ on spokes
$p = \pm 7$. A column of constant radial index is therefore not a ring; Part II itself notes that these
grids "are not true polar grids in the sense of equispaced sampling".

**The spatial row index is a spoke, not a harmonic.** Row `i` of `BesselZeroGrid.r` holds the radii along
spoke $\theta_i$, sampled with Bessel order $|p_i|$ of the spoke's own angular sample index $p_i$.
Harmonics only exist after the angular DFT. The transform identifies the two indices: Part I
(Mathematics 7(8):698), Eq. 18, computes harmonic $n$ at $r = j_{nk} R / j_{nN_1}$ from samples taken at
$r = j_{pk} R / j_{pN_1}$, with $p$ the summation index, and calls this "a key assumption" of the
development, the one that permits the invertibility of the discrete transforms. Appendix A.6 compares it
with the conventional definition (Eq. A17), which samples harmonic $n$ at its own radii on every spoke
and does not yield an invertible square transform. The output side mirrors this: frequency-domain spoke
$q$, filed at $\rho_{qm}$, is assembled from harmonics $n$ evaluated at their own $\rho_{nm}$.
`BesselZeroGrid.harmonics` is named after this identification; in the space domain it indexes spokes.

**Where the error comes from.** For the centered Gaussian $f = e^{-r^2}$ on the `n_radial=382,
n_angular=15, R=40` grid, the angular DFT of the on-grid samples has a spurious harmonic $\pm 1$ of
magnitude 0.060, and its harmonic 0 peaks at 0.939 instead of 1, because the samples of one radial index
sit at different radii. A circularly symmetric function has no harmonic 1 at all. The discrete Hankel
transform is not the problem: `hankel_transform` of the exact harmonic-0 samples $e^{-r_{0k}^2}$, scaled
by $2\pi$, matches $\pi e^{-\rho^2/4}$ to $1.8 \times 10^{-16}$ of its peak.

**Measurements.** A Gaussian centered at $\mathbf{x}_0$, $f = e^{-|\mathbf{x} - \mathbf{x}_0|^2}$, with
exact transform $\pi e^{-\rho^2/4} e^{-i \boldsymbol{\rho} \cdot \mathbf{x}_0}$ on the grid's own
$(\rho_{qm}, \psi_q)$. "On grid" samples $f$ at $(r_{pk}, \theta_p)$. "Uniform as-is" samples $f$ at
`n_radial` uniform radii strictly inside $(0, R)$, the same on every spoke, and feeds them to
`kspace_from_image` unchanged. "Uniform, spline" interpolates `n_radial + 1` uniform radii on $[0, R]$ along
each spoke onto `BesselZeroGrid.r` with a cubic spline (`scipy.interpolate.CubicSpline`). "Ring evaluation" computes
each harmonic from true rings and evaluates it at every spoke's own radii (described below), on seven
spokes. `E_avg` is the mean of
$20 \log_{10}(|F - F_\text{exact}| / \max|F|)$ over all samples; "rel. L2" is
$\lVert F - F_\text{exact} \rVert / \lVert F_\text{exact} \rVert$.

| `n_radial` | `n_angular` | `R` | $\mathbf{x}_0$ | on grid `E_avg` | on grid rel. L2 | uniform as-is rel. L2 | uniform, spline rel. L2 | ring evaluation rel. L2 |
| ---------- | ----------- | --- | -------------- | --------------- | --------------- | --------------------- | ----------------------- | ----------------------- |
| 382        | 15          | 40  | $(0, 0)$       | −63.80 dB       | 0.243           | 0.071                 | 0.243                   | 4.3e-16                 |
| 382        | 15          | 40  | $(2, -1)$      | −86.62 dB       | 0.244           | 0.242                 | 0.244                   | 2.0e-2                  |
| 764        | 15          | 40  | $(2, -1)$      | −106.43 dB      | 0.239           | 0.237                 | 0.239                   | 2.0e-2                  |
| 382        | 15          | 80  | $(2, -1)$      | −64.31 dB       | 0.172           | 0.175                 | 0.172                   | 1.9e-2                  |
| 764        | 15          | 80  | $(2, -1)$      | −86.49 dB       | 0.140           | 0.138                 | 0.140                   | 1.9e-2                  |
| 200        | 63          | 10  | $(0, 0)$       | −68.23 dB       | 1.07            | 1.73                  | 1.07                    | 1.0e-15                 |
| 200        | 63          | 10  | $(2, -1)$      | −98.20 dB       | 2.16            | 2.19                  | 2.16                    | 4.6e-13                 |
| 400        | 63          | 20  | $(2, -1)$      | −96.26 dB       | 1.43            | 1.45                  | 1.43                    | 3.4e-13                 |
| 800        | 63          | 40  | $(2, -1)$      | −95.33 dB       | 0.928           | 0.928                 | 0.928                   | 2.7e-13                 |

What the table shows:

- **On-grid samples carry an error of 0.14 to 2.2 in relative L2**, against `E_avg` values between −64
  and −106 dB. Doubling `n_radial` at fixed `R` improves `E_avg` by about 20 dB and leaves the relative
  L2 error essentially unchanged (0.244 to 0.239): more radial samples cannot remove it.
- **The error falls as `R` grows relative to a fixed object**, at a fixed radial sample density
  (`n_radial / R` constant): 0.244 to 0.140 from `R=40` to `R=80` at `n_angular=15`, and 2.16 to 1.43 to 0.928
  from `R=10` to `R=20` to `R=40` at `n_angular=63`: a factor of about 0.6 per doubling of `R`, more
  slowly than $1/R$. For $m \gg |n|$, McMahon's expansion
  $j_{nm} \approx (m + n/2 - 1/4)\pi$ gives a frequency-side radius offset between spoke $q$ and
  harmonic $n$ of about $(|n| - |q|)\,\pi / (2R)$, independent of $N_1$, which explains the direction of
  this trend but not its rate.
- **Per-spoke interpolation is the bridge from a uniform polar array.** The spline column reproduces the
  on-grid column to the digits shown in every case. `pypft.bessel_zero.resample_uniform_polar` is this
  interpolation, on uniform radii in `pypft.geometry.cartesian_to_polar`'s convention ($k R / n$,
  $k = 0, \dots, n - 1$): on the `n_radial=382, n_angular=15, R=40` grid it reproduces the on-grid
  relative L2 error to three digits (0.243 centered, 0.244 off-center), and on `n_radial=64,
  n_angular=15, R=10` its `kspace_from_image` result is within $1.1 \times 10^{-5}$ (relative L2) of the
  on-grid one. Fed as-is, a uniform polar array is read as if sample
  $(p, k)$ sat at $r_{pk}$, i.e. as a function warped differently along each spoke. For the centered
  Gaussian at `n_angular=15` that happens to score *better* (0.071), only because identical radii on
  every spoke avoid the spurious harmonics of a circularly symmetric function; at `n_angular=63` it
  scores worse (1.73 against 1.07). Even the uniform radii matter: with `cartesian_to_polar`'s radii,
  which start at the center, the same centered case scores 0.196 as-is, and the off-center one 0.249.
  None of this is a property of the data.
- **A ring evaluation shows the error is the identification, not the conventions.** It computes harmonic
  $n$ from true rings at $r = r_{nk}$ (a 4096-point angular quadrature), applies the order-$|n|$ DHT,
  and evaluates the result off-grid at each output spoke's own $\rho_{qm}$ through the DHT's
  Fourier-Bessel expansion,
  $F_n(\rho) \approx 2\pi i^{-n} s_n \frac{2R^2}{j_{nN}^2} \sum_k \frac{f_n(r_{nk}) J_{|n|}(\rho\, r_{nk})}{J_{|n|+1}^2(j_{|n|k})}$
  ($s_n$ the negative-order sign), then sums $F_n(\rho_{qm}) e^{in\psi_q}$ over $n$. Every piece is
  PyPFT's own DHT/DFT math; only the spoke-to-harmonic identification differs, and it reaches rounding
  error wherever `n_angular` holds enough harmonics for the function (the `n_angular=15` off-center rows
  stop at 2e-2 from angular truncation). It is not a square matrix on one array, so it is not exactly
  invertible, and its output stage costs $(N_2/2 + 1)^2$ Bessel matrices of $N_1^2$ values: a
  measurement, not a method this package ships. For uniform polar k-space the prolate method
  (`pypft.prolate`) is the accurate alternative; see "PFT: the exact path on uniform polar data" below.

**Why `E_avg` alone is misleading.** `E_avg` averages a logarithm over all samples, so it is dominated by
the many samples where both the computed and the exact transform are essentially zero. It reports
−98.20 dB for a case whose relative L2 error is 2.16, an output that is no approximation at all. It
reproduces Yao & Baddour's published figures and nothing more, which is why `pypft.bessel_zero.check_adequacy`
is fitted on the relative L2 error instead (next section). Accuracy statements in this package report
the relative L2 error alongside `E_avg`.

**The three-part answer** to "can the PFT be applied to a uniformly polar-sampled image?":

1. As a discrete transform, `kspace_from_image`/`image_from_kspace` apply to any `(n_radial, n_angular)` array,
   uniformly sampled or not: they invert each other exactly, and every discrete rule (orthogonality,
   shift, convolution, Parseval) holds. Part II states that the transforms can be applied to any matrix.
2. As an approximation of the continuous 2-D Fourier transform, the input must be samples at
   $(r_{pk}, \theta_p)$, and the output approximates samples at $(\rho_{qm}, \psi_q)$. A uniform polar
   image must be interpolated along each spoke onto `BesselZeroGrid.r` first
   (`pypft.bessel_zero.resample_uniform_polar`), never fed as-is.
3. Even on the grid, the approximation carries the identification error above. It is small only when the
   function's content varies slowly across the per-spoke radius offsets; the relative L2 error, not
   `E_avg`, is the honest measure of it.

## Grid: `check_adequacy` is fitted on the relative L2 error

`pypft.bessel_zero.check_adequacy` predicts the forward transform's relative L2 error from
`(n_angular, n_radial)` alone, with a log-log least-squares fit
$\log_2 e = c_0 + c_1 \log_2 n_\text{angular} + c_2 \log_2 n_\text{radial}$, and warns when the
prediction exceeds a threshold. The measured quantity is the relative L2 error of `kspace_from_image` of the
centered Gaussian $e^{-r^2}$ sampled on the grid, against $\pi e^{-\rho^2/4}$ on the grid's own
$(\rho_{qm}, \psi_q)$, at `R=40`:

| `n_angular` | `n_radial` = 383 | `n_radial` = 767 | `n_radial` = 1535 |
| ----------- | ---------------- | ---------------- | ----------------- |
| 15          | 0.2422           | 0.1261           | 0.0784            |
| 32          | 0.4343           | 0.2477           | 0.1619            |
| 64          | 0.6439           | 0.4265           | 0.3052            |

The fit is $c_0 = 0.506$, $c_1 = 0.818$, $c_2 = -0.687$: each doubling of `n_angular` multiplies the
error by about 1.76, and each doubling of `n_radial` divides it by about 1.6. Its largest residual is
0.152 in $\log_2$, a factor of 1.11. Smaller grids leave the log-linear regime as the error approaches 1
(0.67 at `n_radial=95, n_angular=15`, 0.92 at `n_radial=95, n_angular=64`), so they are not fitted.

The threshold is 0.25: Yao & Baddour's own worked example, `n_radial=382, n_angular=15, R=40`, measures
0.243 (predicted 0.219), so a grid is reported when it is predicted to approximate the continuous
transform worse than that reference grid does. `n_radial=383, n_angular=64` (predicted 0.72, and
measured to give a positive `E_max`) warns; the suggested `n_radial` solves the fit for the threshold.

For the centered Gaussian, the error falls with `n_radial`: its exact transform has harmonic 0 alone,
so only the space-side radius offsets between spokes contribute, and they shrink as the grid gets
denser. The fit cannot see what the check has no input for. An off-center function also carries the
frequency-side offset of about $(|n| - |q|)\,\pi / (2R)$, which does not shrink with `n_radial` (0.244
to 0.239 from doubling it at `R=40`, previous section), and the check does not know `R` relative to the
object. A grid it accepts can therefore still give a large error; silence is necessary, not sufficient.

## PFT: the exact path on uniform polar data

The exact path (`pypft.BesselZeroPlan.kspace_from_image`/`image_from_kspace`, and every
`pypft.BaseSignal` step) is Baddour's discrete PFT on `BesselZeroGrid`: square and exactly invertible
for any array, with every discrete rule (orthogonality, shift, convolution, Parseval) holding exactly.
As an approximation of the continuous transform it carries the spoke-to-harmonic identification error of
the grid section above, and uniform polar data reaches it only through a per-spoke spline
(`resample_uniform_polar`/`resample_uniform_polar_frequency`).

The bridge is not what costs accuracy. On 64 analytic lines of 128 samples ($\rho \le \pi$) of a
Gaussian of width 4 at $(6, -3)$ pixels, `resample_uniform_polar_frequency` reproduces the analytic
transform on `grid.rho` of `n_radial=40, n_angular=31, R=48` to 4.2e-5 relative L2, while the exact
path's image is off by 0.81: its own identification error. The prolate method's `ProlatePlan.from_kspace`
on the same 128 spokes (`object_radius=24`, `epsilon=1e-6`, every resolved harmonic) measures 9.2e-12
(`tests/acquisition/test_kspace.py`).

On measured cardiac k-space (`notebooks/bz_06_measured_kspace.ipynb`, the MD-CNN excerpt) the exact path
on `n_radial=128, n_angular=98, R=208` pixels gives an unrecognizable image, while a `ProlatePlan` on
the data's own 392 spokes (`object_radius=160` pixels, `epsilon=1e-3`) shows the anatomy; there is no
ground truth for a number. Building that plan takes about 12 s and applying it to four coils about
0.2 s. Use the exact path where exact invertibility and the discrete rules matter, and the prolate
method to reconstruct uniform polar k-space.

## Prolate: `epsilon` is chosen by the rings, not by the accuracy wanted

`ProlatePlan`'s `epsilon` keeps every prolate with image amplitude $\sqrt\lambda = |c\mu| \ge
\varepsilon$. Each kept prolate needs radial samples: the fewest rings for a ring-fit condition of at
most `CONDITION_LIMIT` (10) follow `minimum_rings`'s sampling law,
$N_{1,\min} \approx \alpha(\varepsilon)\, c / \pi + \beta(\varepsilon)$, with $\alpha$ = 1.48, 2.52, 4.72
and $\beta$ = 3, 5, 10 at $\varepsilon$ = 1e-3, 1e-6, 1e-12, measured on this package's plans. An
acquisition fixes the rings and $k_{\max}$, so the one free quantity is the object radius:
`maximum_space_bandwidth(n_radial, epsilon) / k_max` is the largest object the rings support. On the
MD-CNN excerpt (208 rings out to $\pi$ rad/pixel) that is 139 px at 1e-3, 81 px at 1e-6 and 42 px at
1e-12; the body needs about 160 px, which reconstructs at 1e-3 with condition 32.5 and closure 0.095.

So for measured data: fix $R$ from the object, take the smallest `epsilon` whose `minimum_rings` the
measured rings meet, and stop at the data's own error level (closure, noise), which on MR data gives
1e-3. `epsilon` is a guarantee (an object inside $r \le R$ puts at most $\sqrt\lambda$ of its norm on a
dropped prolate), not the typical error, and a smaller one costs more prolates, more rings, a larger
image grid (`image_radius_factor`: 1.5, 2, 4 times $R$) and a slower plan. Use 1e-6 or smaller only
with rings to spare (2.5 times Nyquist or more) and clean or synthetic data.
`notebooks/pp_03_choosing_radius_and_epsilon.ipynb` walks through the recipe.

## Prolate: the PPFT's discrete Hankel transform has rank `K_n`

Each of `ProlatePlan`'s maps is an angular DFT plus one matrix per harmonic, so `image_from_kspace`
restricted to harmonic $n$ is one matrix $\mathsf H_n = S'_n A_n$ from the $N_1$ rings to the image
rings: the method's discrete Hankel transform of order $n$. Unlike `pypft.dht`'s square, self-inverse
`Y^{nN}` kernel, it factors through the $K_n$ prolate coefficients, so its rank is $K_n$: it projects
the rings onto the model's span before it transforms. It is never formed; the plan stores the ring fits
and the image synthesis per harmonic (`ApplyImplementation.STACKED` stacks them zero-padded).
`notebooks/pp_02_prolate_plan.ipynb` builds $\mathsf H_5$ column by column and checks its rank.

## Prolate: the PPFT is not a spoke interpolator

Predicting unmeasured spokes by fitting the kept ones and calling `evaluate_kspace` at the dropped
angles works, but on measured data a periodic cubic spline along each ring does better: keeping every
2nd line of the MD-CNN excerpt (196 spokes), the PPFT's relative L2 on the 196 dropped spokes is 0.099
against the spline's 0.037. The PPFT's angular step is trigonometric interpolation (a DFT over the
kept spokes, truncated at the harmonics they resolve), so on noise-free data it matches the best
interpolator; on measured data it adds its closure (0.096 on the kept spokes, mostly at the k-space
center), because it replaces the kept spokes by their projection onto its span while interpolation
reproduces them. Past ring ~100 every method is near $\sqrt 2$: those samples are mostly noise. Use
interpolation to densify spokes; the PPFT's strength is the image, where its support prior keeps
undersampling errors inside $r \le R$. `notebooks/cmp_01_comparing_methods.ipynb` measures both.

## Acquisition: radial lines become pairs of spokes, at uniform angles only

A radial acquisition records k-space along lines through the center; PyPFT's polar layout is spokes from
the center. `pypft.acquisition.radial_lines_to_polar` splits each line at its center sample: the samples
after the center are the spoke at the line's angle, the samples before it, reversed, the spoke half a turn
round. Both start at the shared center sample, so radius 0 is a real sample on every spoke, and both keep
`min(center + 1, readout - center)` samples: an asymmetric (partial) echo is cut to its shorter side
rather than padded, so every kept sample was measured or zero-filled by the scanner itself.

$L$ lines at $m \pi / L$, each multiple once modulo $\pi$ and in any order, give exactly the $2L$
uniform, centered spokes of a uniform polar array, which is what `resample_uniform_polar_frequency` and
`pypft.prolate.ProlatePlan.from_kspace` read. Anything else (golden-angle, tiny-golden-angle, or irregular
trajectories) has no uniform polar layout: placing its lines on the nearest uniform spoke would silently
rotate data, so the converter raises `NonUniformAnglesError` instead. Such data needs a regridding step
first, which is a different problem from changing the layout.

Units follow the readout. One readout of $M$ samples, inverse-DFT'd, gives $M$ pixels across the
readout's field of view (oversampled, if the scanner oversamples), and its samples are $2\pi / M$ radians
per pixel apart in frequency, so `RadialKSpace.radius` is $n_\text{radial} \cdot 2\pi / M$ radians per
pixel. A grid's `R` is then in those pixels: half the readout's field of view, $M/2$, covers everything
the acquisition can see. Zero-padding a readout keeps the frequency spacing and the field of view in
length units but halves the pixel, so `R` in pixels doubles with it.

## Acquisition: a layout describes an array, never a file

A `RadialLineLayout` names an array's axes and the geometry of its lines; how the array was stored is a
separate question, answered once for every layout by `pypft.acquisition._files`. Tying a layout to one
file format would multiply layouts by formats (the same `(slices, phases, readout, lines, coils, 2)`
array saved with `numpy.save` would need a second member) and make a reader's code depend on a file
library. So readers take arrays (`_axis_sizes(shape)`, `_select_lines(values, index=...)`), and the file
layer reads arrays without knowing their layout.

The file layer has two kinds of file. A `.npy` file holds a single array, read as it is. A `.npz` or
`.mat` file holds named arrays: `stored_arrays` lists the numeric ones with their shapes from the
headers alone (the `.npy` header of each `.npz` member, `scipy.io.whosmat` for MATLAB 5), so an
interface can offer the choice before any data is read, and `load_stored_array(path, name=...)` reads
the chosen one. The array is then loaded whole and the selection applied in memory; `scipy.io.loadmat`
reads a variable whole anyway, so selecting while loading would save memory for `.npy` files only.
MATLAB 7.3 files are HDF5, which `scipy.io` does not read; they are reported as unreadable.

## Acquisition: the MD-CNN dataset's line angles are measured

The MD-CNN radial cine dataset (Harvard Dataverse, doi:10.7910/DVN/CI3WB6) documents its `data` axes
but not its trajectory. Measured on `P01_slc1_phs25_lins196_cols832_cha16.mat`, cardiac phase 0:

- **Center and echo.** The coil-summed magnitude peaks at readout index 416, `832 // 2`. Samples are
  non-zero only at indices 296 to 623: 120 before the center and 207 after it, an asymmetric echo inside
  a twice-oversampled 416-sample window, zero-padded to 832. `radial_lines_to_polar` therefore keeps 416
  samples per spoke, of which the outer 208 are zero.
- **Angles.** A filtered back-projection of all 196 lines (ramp filter, 16 coils, root sum of squares)
  under candidate orderings: line $l$ at $\pi l / 196$ gives a sharp cardiac image; at $2\pi l / 196$,
  doubled ghost contours; at golden-angle ($111.25°$) or tiny-golden-angle ($23.63°$) increments, noise
  with a bright center. A gradient-to-intensity sharpness measure ($\sum |\nabla I| / \sum I$) gives
  0.348, 0.273, 0.229 and 0.229, and the peak-to-mean ratio 20.4, 9.9, 4.6 and 5.0. The reader uses
  $\pi l / L$ with the center at `readout // 2`.
- **Orientation is not determined.** $-\pi l / 196$ gives the mirrored image, equally sharp (0.348), so
  the data cannot tell the two apart, and nothing in the file records the first line's direction
  relative to the patient. The reader uses $+\pi l / L$; its images may be a mirrored or rotated view of
  the scanner's own.

The test sample `tests/samples/P01_slc1_phs1_lins196_cols416_cha4.mat` (`pypft.samples.Sample.MD_CNN_EXCERPT`)
keeps the dataset's layout with one phase, the 416-sample window (the zero-padding dropped, the center at
index 208) and the four strongest coils, in single precision: 1.9 MB. The dataset is CC0 1.0. The sample is
downloaded, never committed (`.gitignore`): `pypft.samples` fetches the source file from Dataverse, checks
its published MD5 and cuts the excerpt, so neither the repository's history nor the package carries
measured binary data. Dataverse refuses `urllib`'s default `User-Agent` (HTTP 403), so downloads send
their own.

## NUFFT: units, signs and orientation

`pypft.nufft` computes `A f (k_j) = h^2 sum_q f(x_q) exp(-i k_j . x_q)`: frequencies in
radians per length unit (the prolate and Bessel-zero methods' unit), the forward sign
negative, and `h^2` making the sum a quadrature of the continuous transform
`int f(x) exp(-i k . x) dx`, so a pixel image and an analytic k-space compare without
a scale factor. Pixel `(row, col)` sits at `((col - width/2), (row - height/2)) * h`
with `y` down the rows, `cartesian_to_polar`'s center and orientation, and
`kspace_points` takes a polar sample to `(r cos a, r sin a)` in the same frame, so a
polar angle means the same thing on both sides. finufft works in its own units: its
modes are integer pixel indices and its points angles in `[-pi, pi)`, so a frequency
`k` enters as `k h` folded into that interval, an odd grid side's half-pixel offset
becomes a per-point phase, and finufft's first dimension is the rows. `tolerance`
therefore bounds the distance to the discrete sum, never to the continuous transform:
the quadrature error of the pixels is the user's to control through `pixel_size`.

## NUFFT: neither inverse is exact

The density-compensated inverse `A^H W y` is a quadrature of the inverse Fourier
integral over the samples' cells: on uniform polar data it converges as the square of
the ring spacing (1.1e-2 at 40 rings on the white paper's Gaussian), and nothing makes
`A^H W A` the identity on pixels. The least-squares inverse fits pixels to the samples;
it is exact only for an image that lies on its pixel model, and its normal matrix
`A^H W A` is very ill-conditioned with Nyquist-sized pixels. Early-stopped conjugate
gradients act as a regularizer: from zero they reach 9.2e-7 on the Gaussian at the
100-iteration cap, while an exact `lstsq` reaches 8.9e-4, because the exact solution
also fits the components the samples barely constrain. The cap is therefore part of
the method, reported by `NufftConvergenceWarning` rather than raised, and the last
digits of the result depend on finufft's threading (hence a looser recompute tolerance
for that fixture). Neither inverse has the prolate method's `A S = I` on a span, which
is why the white paper uses them as references rather than as competitors on exactness.

## Domains: one state word per coordinate group

A sample's coordinates fall into groups that the transform changes one at a time. A polar sample has two:
the radial coordinate, which the discrete Hankel transform takes from space (`SPATIAL`) to frequency
(`FREQUENCY`), and the angular coordinate, which the angular DFT takes from a physical angle (`ANGULAR`) to a
harmonic order (`HARMONIC`). The naming rule is that each coordinate system gets its own domain enum, and
a member's name is one state word per coordinate group, with no system prefix: `PolarDomain` has
`SPATIAL_ANGULAR`, `SPATIAL_HARMONIC`, `FREQUENCY_HARMONIC` and `FREQUENCY_ANGULAR`, in chain order. Naming
every group's state, rather than only the ones that differ from the starting point, keeps each name
meaningful on its own, and leaving the system out of the member keeps it in one place, the enum and the
signal class (`PolarSpatialAngularSignal`, ...). Step methods follow the member names (`to_spatial_harmonic`,
...), since the class a method is called on already names the system.

The rule is motivated by other coordinate systems with the same structure. A spherical sample would have a
radial group and an angular group whose harmonics are spherical harmonics, so a `SphericalDomain` would read
`SPATIAL_ANGULAR` → `SPATIAL_HARMONIC` → `FREQUENCY_HARMONIC` → `FREQUENCY_ANGULAR` without colliding with
`PolarDomain`. A cylindrical sample adds an axial group, which adds a third state word. Where two systems
must be told apart in one namespace, the system comes from the enum's class name: trace labels and the file
names `PFTTrace.save` writes are `step_<system>_<member>` (`step_polar_spatial_angular`).

Axes follow the same idea. `PolarAxis` names the two sample axes (`RADIAL = 0`, `ANGULAR = 1`) and nothing
else: the batch axis is not a coordinate of the sample but the axis after the sample axes, index
`POLAR_SAMPLE_NDIM` (2) for a polar sample, and it is named only by `DEFAULT_BATCH_AXIS = -1`. "3-D" never
means "a batch of 2-D samples", since a spherical or cylindrical sample is itself three-dimensional. Under
the naming layer, the steps stay axis-flexible: `pypft.dft.angular_dft`, `pypft.dht.hankel_transform` and
`pypft.bessel_zero.scaled_hankel` take their axes explicitly and accept any rank, so a layer with a different
layout applies the same steps on whichever axes it names. Only `kspace_from_image`/`image_from_kspace` and the signal
classes fix the polar layout.

## Visualization: phase color range is pinned to `[-pi, pi]`

Every phase `imshow` call in `src/pypft/viz.py` pins `vmin`/`vmax` to `[-pi, pi]` explicitly, rather than
leaving the range to `matplotlib`'s own auto-scaling. Without an explicit `vmin`/`vmax`, `matplotlib`
auto-scales a phase plot's color range from the actual data — fine for a signal whose phase genuinely
varies, but a real-valued signal's phase is *exactly* `0.0` at every pixel, which drives
`matplotlib.colors.Normalize` into its degenerate `vmin == vmax` case. That case maps every value to
normalized `0.0`, **not** the midpoint `0.5` a naive reading would expect — so a perfectly flat phase
array renders as `twilight`'s pale wrap-around endpoint (`cmap(0.0)`, RGB `(226, 217, 226)`) instead of
the true, correctly-scaled color for that phase value (`cmap(0.5)`, RGB `(47, 20, 54)` at phase 0). The
same degenerate path is hit by *any* exactly-constant phase, not just zero, silently discarding whatever
the constant value actually was.

## Visualization: `render_cartesian`'s `grid.theta` must be negated

`render_cartesian` computes Cartesian coordinates as `y = -grid.r * np.sin(grid.theta)` — the negation is
required, not optional. `grid.theta` follows `pypft.geometry`'s image-coordinate convention (increasing
angle rotates toward increasing row, i.e. downward on screen), but `imshow`'s own `origin="lower"` expects
`y` to increase upward. A bare `np.sin(grid.theta)` without the negation renders every image upside down.

## Notebooks: citations link to raw-HTML anchors in a References cell

A tutorial notebook cites a source as `[[1]](#ref-1) (Eq. 41)` and ends with a Markdown cell headed
`## References` whose entries start `1. <a id="ref-1"></a>`. The format needs no code cell to render, so it
reads the same in JupyterLab, on GitHub, and in the Sphinx build, executed or not. JupyterLab stores each
anchor's `id` as `data-jupyter-id` and resolves `#ref-<k>` links against it, the same way it handles its
own heading anchors, so the links jump to their entries there. GitHub's renderer sanitizes `id`s, so there
the links may not jump; the anchor is an empty element either way, so it adds no visible text.

In the Sphinx build, MyST turns every `[text](#target)` link into a cross-reference and resolves it
against headings and explicit targets only. A raw-HTML anchor is neither, so each citation raises a
`myst.xref_missing` warning, which `sphinx-build -W` turns into an error. The link itself still works in
the built page: MyST falls back to a plain `href="#ref-1"`, and the raw `<a id="ref-1">` is passed
through to the same page. `docs/conf.py` therefore silences exactly the `ref-<k>` targets via
`nitpick_ignore_regex`, which MyST's resolver consults before warning, and leaves every other
cross-reference warning intact. The two alternatives MyST resolves natively both render badly
elsewhere: a `(ref-1)=` target line shows up as literal text outside MyST, and heading-per-entry anchors
are slugged differently by each viewer. Since the ignore disables Sphinx's own check for these links,
`tests/test_notebook_citations.py` checks that every `#ref-<k>` link has a matching anchor in its own
notebook.
