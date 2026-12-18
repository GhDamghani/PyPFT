# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

PyPFT is a Polar Fourier Transform toolkit for reconstructing polar-coordinate MR images: it chains an
angular FFT (`numpy.fft.fft`), a Hankel transform (not available elsewhere in the Python ecosystem, hence
this package), and an inverse angular FFT — see `README.md` for the math and the underlying papers. `README.md` is a short landing page (description, pipeline equation, install, quickstart, citing, license); the per-layer API tour lives in `docs/user_guide.rst`, and contributor material (dev setup, quality gate, conventions, PR process) lives in `CONTRIBUTING.md` plus the `docs/contributing.rst` setup tutorial. `CLAUDE.md` itself is tracked; `.vscode/` is gitignored and untracked -- no tracked file may depend on it (the snippets this file names are a convenience, never required).

PyPFT is built incrementally, one reviewable unit at a time. So far: `src/pypft/dht/` (the
discrete Hankel transform, three strategy implementations), `src/pypft/dft/` (the angular discrete Fourier
transform, two strategy implementations), `src/pypft/utils/validators.py` (shared input validation),
`src/pypft/axes.py` (the axis vocabulary and centered-angular convention), `src/pypft/geometry.py` (the
Cartesian↔polar image bridge), `src/pypft/bessel_zero/grid.py` (`BesselZeroGrid`, the transform's own order-dependent
sampling grid, plus the production `sample_cartesian` sampler, the `resample_uniform_polar`
uniform-polar-to-grid bridge, and the `check_adequacy`/`check_nyquist_adequacy` warnings), `src/pypft/bessel_zero/transform.py`
(`kspace_from_image`/`image_from_kspace`, the full PFT/IPFT pipeline, the `scaled_hankel` step underlying both -- two
strategy implementations, accepting a single `(radial, angular)` sample or a `(radial, angular, batch)`
batch of them),
`src/pypft/bessel_zero/domains.py` (`PolarDomain`/`BaseSignal`, the typed legal-move shell over `transform.py`'s numerics),
`src/pypft/prolate/` (the prolate method, the PPFT), `src/pypft/acquisition/` (experimental radial k-space
converted into PyPFT's uniform polar layout: per-array-layout readers, a selection of a single sample or a
batch), `src/pypft/samples/` (downloads test samples
too large to commit from their public sources), `src/pypft/viz.py` (`plot_signal`/`BaseSignal.plot`,
`render_cartesian`, and `trace_kspace_from_image`/`trace_image_from_kspace` -- `Axes`/`Figure`-based visualization,
never writing to disk), `tests/oracles/` (independent test-only references, e.g. `bessel_zero_kernel.py`, a from-scratch
`O(N**4)` oracle reproducing `kspace_from_image`/`image_from_kspace`), `tests/strategies.py` (parametrization over
every implementation of an algorithm), analytical-property test suites for both transforms
(`tests/dht/test_kernel_properties.py`, `tests/bessel_zero/test_transform_properties.py`), and a Sphinx docs skeleton
(`docs/`) with tutorial notebooks in a shared and a Bessel-zero series. The only command-line entry point is `python -m pypft.samples` (no
console script). Do not
assume any prior architecture, module, or API still exists — check the current file tree before referencing
paths from git history; module names like `backends/`, `cli/`, `core/`, `fields/`, `grids/`, `idft/`, `io/`
may still appear in older commits but do not correspond to anything in the current tree. `CHANGELOG.md`
does not exist and must not be recreated without checking with the developer first, even though some commit
messages still follow the Keep-a-Changelog convention (new commits do not: see "Commit messages" below). `DESIGN_NOTES.md` (repo root) holds general
technical rationale and pitfall warnings referenced by file/section from source and from this file's own
Architecture sections below — see the Conventions section for what belongs there.

## Environment and commands

Dependency management is via **uv** (`uv.lock` is committed). PyPFT supports every CPython in
`supported_python_versions.txt` (3.12, 3.13, 3.14; `requires-python = ">=3.12"`, no upper cap) and is
**developed on the oldest**: `.python-version` pins `3.12`. `[project] dependencies` publish
per-interpreter wheel floors via `python_version` markers (oldest release with a cp3XX wheel on all three
OSes; the table lives in `pyproject.toml`'s comments), no upper bounds; `[tool.uv]
constraint-dependencies` pins the dev environment to exactly those floors (uv-only, never in wheel
metadata). The 3.12 floors are the first releases built against NumPy 2 (`numpy 2.0.0`,
`scipy 1.13.0`, `matplotlib 3.8.4`, `numba 0.60.0`; extras `cupy-cuda12x 13.2.0`, `torch 2.4.0`): NumPy
2.0 is the first whose module is an array-API namespace, and it breaks the C ABI. `pytest`'s `filterwarnings` also ignores pyparsing-3.3's camelCase deprecation warning,
which every matplotlib before 3.11 triggers internally. Code must stay 3.12-compatible (no PEP 649
unquoted forward references, no 3.13+ stdlib APIs). To test the newest releases locally:
`uv pip install --no-config --upgrade finufft matplotlib numba llvmlite numpy opencv-python-headless scipy`, then
`./scripts/Invoke-QualityGate.ps1 -NoSync`.

- Set up a fresh clone in one step: `./scripts/Install-DevEnvironment.ps1 [-SkipSamples]` (`uv sync`,
  the samples download, `pre-commit install --overwrite`; idempotent).
- Install/sync the environment: `uv sync` — run this after every pull/branch switch, since `pyproject.toml`
  changes frequently right now.
- Run the test suite: `uv run pytest` (tests live under `tests/`, mirroring `src/pypft/`'s package layout —
  e.g. `tests/dht/` for `src/pypft/dht/`; top-level modules like `axes.py`/`geometry.py`/`grid.py`
  have their tests directly under `tests/`). Tests marked `@pytest.mark.slow` (more than about a second)
  are excluded by `addopts = "-m 'not slow'"`; `uv run pytest -m slow` runs only them. Notebooks run
  through `./scripts/Test-Notebooks.ps1` (`pytest --nbmake notebooks/`) and the docs build, not here.
- Run a single test: `uv run pytest tests/path/to/test_file.py::test_name`
- Build the package: `uv build`
- Build the docs: `uv run sphinx-build -W docs docs/_build` (warnings fail the build; `docs/_build/`,
  `docs/_notebooks/`, `docs/jupyter_execute/`, and `docs/.jupyter_cache/` are gitignored, generated
  artifacts — see the docs section below for why `_notebooks/`/`jupyter_execute/` exist at all).
- Add/upgrade a dependency (don't hand-edit version pins): `uv add "<pkg>>=X.Y.Z"` or
  `uv add --group dev "<pkg>>=X.Y.Z"`, then `uv lock` / `uv sync`.
- Format/lint/type-check: `uv run black src tests benchmarks scripts`,
  `uv run isort src tests benchmarks scripts`, `uv run flake8 src scripts` (only `src` and `scripts` are
  linted — `--extend-select=D1` in `pyproject.toml` enforces missing-docstring checks via
  `flake8-docstrings`), `uv run pyright`, `uv run lint-imports` (import-linter's
  `[tool.importlinter]` contracts: the methods are independent of each other, and no shared
  module imports one; only `pypft/__init__.py` re-exports them), `uv run vulture src scripts`.
- Run the whole quality gate at once (what CI runs): `./scripts/Invoke-QualityGate.ps1` — fetching
  missing test samples (`python -m pypft.samples --directory tests/samples --cache-directory
  .local_files/samples`), pytest (fast tier), black `--check`, isort `--check-only`, flake8, pyright,
  lint-imports, vulture, `sphinx-build -W`, `uv build`, in that order, stopping at the first failure. There is no
  `nbmake` step: the docs build executes every notebook with `nb_execution_raise_on_error = True`. Its
  `cache` mode re-executes only notebooks whose content changed, so after a `src/` change run
  `./scripts/Test-Notebooks.ps1` (standalone; `tests.yml` runs it on every leg) or clear
  `docs/.jupyter_cache/`. The slow tier is not in the gate.
- Benchmark the DHT/DFT/PFT-batching implementations: `uv run python benchmarks/run_dht_benchmarks.py` /
  `uv run python benchmarks/run_dft_benchmarks.py` / `uv run python benchmarks/run_pft_benchmarks.py` —
  none are part of `uv run pytest` (they live outside `testpaths`), since they're dev tooling, not a
  correctness check. All three write timestamped Markdown reports to the gitignored
  `.local_files/benchmarks/results/`.
- Run the symbolic proofs: `uv run --group proofs python proofs/run_proofs.py [--fast]`. `proofs/`
  (tracked, top level, not in the wheel) holds SymPy certificates of the prolate method's identities,
  importing nothing from `src/pypft`; `proofs/README.md` explains claims, the five proof styles and the
  six controls (deliberately false claims that must fail). Four claim modules by topic
  (`claims_bessel.py`, `claims_function_space.py`, `claims_prolates.py`, `claims_discrete.py`), run
  in `run_proofs.CLAIM_MODULES` order, each control after its claim; shared SymPy code in
  `sympy_helpers.py`. Tracked files under `proofs/` (and their test and PRs) never mention the white
  paper: no section numbers, no `<<key>>` syntax, no "paper". Every claim has a unique `name` (its
  `equation` key, `<key>/<variant>`, `<name>/control`) that its function is named after (`/` ->
  `__`, `-` -> `_`, enforced by `registry.py`), a `Style`, a `scope`, `tested_by`, and a docstring
  whose first paragraph is its `statement`. `run_proofs.py`: `--list`, `--name PATTERN`,
  `--markdown` (the README's claim table, which `tests/test_proofs.py` checks: regenerate it after
  any claim change, then run `prettify_markdown_tables.py`). The `proofs` dependency group
  (`sympy`, `mpmath`) is not in a plain `uv sync`; `tests/test_proofs.py` runs the claims tagged
  `fast` and is skipped without SymPy. CI never installs the group, so the proofs run only
  locally, by hand: they certify fixed identities and do not change with the code. Display numbers
  come from an optional, gitignored `proofs/equations.json` the white paper's local build writes.
  `proofs/` is black/isort formatted but excluded from flake8 and pyright (SymPy's stubs do not
  type its operators).
- Regenerate the package's Mermaid class diagram: `uv run python scripts/make_class_diagram.py
  [--output <path>]` — parses `src/pypft` with `ast` (nothing is imported, stdlib only), printing to
  stdout by default. `--no-private` gives the public-API view, `--no-module-functions` the pure-class
  view. Dev tooling like the benchmarks: not part of `uv run pytest` or the quality gate, and the
  diagram is not committed anywhere, so nothing goes stale when `src/` changes.
- Regenerate the README figures: `uv run python scripts/make_readme_figures.py [--output-dir <path>]`
  (needs the downloaded MD-CNN sample; ~15 s, mostly building the prolate plan) writes
  `docs/_static/readme/` -- `cardiac.png` (coil-0 k-space disk cropped to the radius every spoke
  reaches, next to a `ProlatePlan`'s root-sum-of-squares image, `R = 160` px, `epsilon = 1e-3`, cropped
  to the object disk), `maze_pipeline.png` (the maze
  fixture's four domains, magnitude only, frequency side on a 4-decade log scale) and
  `pipeline_light.svg`/`pipeline_dark.svg` (one per GitHub theme, picked by `<picture>`). `README.md`
  references them by `raw.githubusercontent.com/.../main/...` URLs so they also render on PyPI;
  re-run and commit the images when a figure's code changes. Not part of the gate.
- Regenerate the regression fixtures: `uv run python scripts/make_regression_fixtures.py
  [--check] [--family NAME ...]` writes `tests/regression/*.json` (decision A12: an expensive
  reference is computed once and stored). Nine families, each a `compute_*` function in the
  script and one file with its inputs, the producing `pypft` version and its values:
  `forward_errors` (Gaussian dB errors over eight grids up to 64x766), `kernel_oracle`
  (`tests/oracles`' kernel matrix applied to a seeded input at 32x12), `adequacy_fit_points`
  (`check_adequacy`'s nine relative L2 points), `maze_uniform_difference`, `prolate_nystrom`
  (Nystrom `|c mu|` at `c = 40`), `ppft_brute_force` (`tests/oracles/ppft_brute_force.py`'s
  quadrature image of a seeded model k-space at `c = 16`) and `prolate_md_cnn_closure` (the
  MD-CNN sample's closure under a `ProlatePlan`, `R = 160` px, `epsilon = 1e-3`: 0.0954, ~12 s,
  needs the downloaded sample), `nufft_gaussian` (both NUFFT inverses' relative L2 on the
40x128 Gaussian, every density) and `nufft_md_cnn_round_trip` (the DC-NUDFT round trip, 0.102,
needs the sample). A `Family` may carry its own `rtol`. Tests read them
  via `tests/fixture_store.py` (imports the script with `importlib`, which itself puts the repo
  root on `sys.path` to import `tests.fixtures`/`tests.oracles`); fast tests compare current
  output on cheap inputs, and `tests/test_regression_fixtures.py`'s slow test recomputes every
  family (~2.5 min, mostly the adequacy points). `--check` exits 1 on a mismatch. Regenerate only
  when the math deliberately changes, in its own commit. Not part of the gate.
- Regenerate the maze test fixture: `uv run python scripts/make_maze.py` (defaults `--rings 8`,
  `--inner-sectors 8`, `--seed 0`, `--wall-thickness 0.25`, `--n-radial 576`, `--n-angular 48`, `--radius
  1.0`, `--maze-fraction 0.95`, `--image-size 512`, `--output-dir tests/samples`) — a **circular** maze
  built in polar coordinates: a courtyard inside concentric rings of cells, sector counts doubling outward
  but capped at `n_angular // SAMPLES_PER_SECTOR` (3) and always dividing `n_angular`, so every radial wall
  sits exactly on a sample angle (default layout `(8,) + (16,) * 7`). Carved by iterative randomized DFS
  from the outer entrance, driven only by `numpy.random.default_rng(seed)`, plus one courtyard doorway.
  Walls (value `0`, uniform physical thickness) are evaluated analytically by `draw_maze` —
  **no Cartesian raster and no `sample_cartesian`**, which is the point: a polar-native image — through
  two samplers: `sample_maze_on_grid` (at `grid.r`/`grid.theta`, the exact path) and
  `sample_maze_uniform_polar` (uniform radii `k * R / n_radial`, `cartesian_to_polar`'s convention, same
  spokes and counts: "what your data is on"). Writes `maze_polar.tif` (the fixture: uncompressed 8-bit
  `(radial, angular)` TIFF on `BesselZeroGrid`, the `PolarDomain.SPATIAL_ANGULAR` sample signal in
  `notebooks/bz_03_domains.ipynb`, loaded with `plt.imread`, feeds `kspace_from_image` directly),
  `maze_uniform_polar.tif` (same format, goes through `resample_uniform_polar` first; its `kspace_from_image`
  is within 7.8e-3 relative L2 of the on-grid fixture's), `maze_cartesian.png` (`render_cartesian`'s
  display) and `maze_source.png` (the same maze evaluated on a pixel grid). The default grid triggers
  `check_adequacy`'s `AdequacyWarning` (predicted 0.43 > 0.25): expected, since the grid is fixed by the
  committed fixture, and `tests/test_make_maze.py` wraps `main()` in `pytest.warns`. The grid
  size is bounded by `jn_zeros` cost: 576x48 takes ~8s, 784x96 ~70s. The defaults reproduce the
  committed files; `tests/test_make_maze.py` (which imports the script via `importlib`, since `scripts/` is
  not a package) checks that array-for-array, plus seed determinism and maze perfection. Neither
  `THIRD-PARTY-NOTICES.md` nor `scripts/make_test_image.py` exists in the tree.
- Download the test samples that are not in the repository: `uv run python -m pypft.samples --directory
  tests/samples --cache-directory .local_files/samples` (samples already present are skipped; `--overwrite`
  rewrites them). The only one so far is `tests/samples/P01_slc1_phs1_lins196_cols416_cha4.mat`, the MD-CNN
  excerpt that `tests/acquisition`, `notebooks/03_experimental_data.ipynb` and `bz_06_measured_kspace.ipynb` read; it is
  gitignored and **must never be committed** (it was purged from history). Without it those tests fail, so
  run this once per clone (the gate does it for you).
- Strip notebooks to their committed form: `python scripts/strip_notebook.py [--check] [paths]` (defaults
  to `notebooks/`). Standard-library only, so it runs without the project environment; it is what the
  `strip-notebook` pre-commit hook (`.pre-commit-config.yaml`, installed per clone with
  `uv run pre-commit install`) calls, and `tests/test_notebook_clean.py` checks the same form. It drops
  notebook/cell metadata, outputs and execution counts but **renumbers cell ids to `"0"`, `"1"`, ...
  rather than dropping them**: nbformat 4.5 requires ids, and a notebook without them raises
  `MissingIDFieldWarning`, which fails `nbmake` under `filterwarnings = ["error"]`. Opening a notebook in
  VS Code re-adds a `kernelspec`/`language_info` block, which fails CI if committed unstripped.
- `pytest.ini_options` sets `filterwarnings = ["error"]` — any `warnings.warn` in `src/` needs a matching
  `pytest.warns` test, or the suite fails.

`pyproject.toml`'s `[project]` table must keep `dependencies = [...]` before `[project.urls]` — see
`DESIGN_NOTES.md`, "Packaging: `dependencies` must precede `[project.urls]`" for why.

## CI

Two workflows, both `ubuntu-latest` only, `shell: pwsh`, on every pull request and push to `main` or `develop`:

- `.github/workflows/ci.yml` (**quality gate**): one job on the development setup -- `setup-uv` with no
  `python-version`, so uv reads `.python-version` (3.12), `uv sync` to the dependency floors, then
  `scripts/Invoke-QualityGate.ps1`.
  Both workflows restore the downloaded test samples with `actions/cache` (key: a hash of
  `src/pypft/samples/**`), so the ~230 MB MD-CNN source is downloaded again only when that module
  changes.
- `.github/workflows/tests.yml` (**tests**): a `python-versions` job reads `supported_python_versions.txt`
  via `scripts/Get-PythonVersions.ps1`, then a Python × `{minimum, latest}` matrix (`UV_PYTHON` per leg):
  `uv sync`, `python -m pypft.samples --directory tests/samples`, on `latest` `uv pip install --no-config --upgrade <runtime deps>`, then
  `uv run --no-sync pytest` and `scripts/Test-Notebooks.ps1 -NoSync` (`--no-sync` keeps the upgrade).
  A `slow-tests` job ("Slow tests (development Python, minimum dependencies)") runs
  `uv run pytest -m slow --durations=0` once on the development setup.
  `Invoke-QualityGate.ps1 -NoSync` still exists for running the whole gate on latest locally.

**Every merge into `main` is a release.** A pull request into `main` must raise
`pyproject.toml`'s version above `main`'s, to a version with no tag yet, and carry its release
note `release_notes/<version>.md` (tracked, top level, outside `docs/` so Sphinx never reads
it): `.github/workflows/release-version.yml` ("Release version is new", `pull_request_target`,
checks out the base and fetches the head as git objects only) runs
`scripts/Test-ReleaseVersion.ps1 -Base <ref> -Head <ref>` (also runnable locally, e.g.
`-Base origin/main -Head origin/develop`). The version bump and the note land on `develop` in
one `Bump version to X.Y.Z` PR first. `.github/workflows/publish.yml` runs on every push to
`main`: `scripts/New-GitHubRelease.ps1` tags the merge commit `v<version>` and publishes the
GitHub Release with the note (fails if the tag exists), then `scripts/Build-Distribution.ps1
-Tag <tag>` (fails unless the tag is `v<pyproject version>`, then a clean `uv build` and
`twine check --strict`), then upload to PyPI behind the `pypi` environment's manual approval,
via Trusted Publishing, no stored token. It is one workflow because a release created with
`GITHUB_TOKEN` triggers no other workflow, and the PyPI trusted publisher names `publish.yml`.

`tests.yml` ends with a `Tests matrix` job that fails unless every leg and the slow job passed: the one check the
rulesets require, whatever the legs are named. `.github/workflows/main-source.yml` ("Source
branch is develop", `pull_request_target`, checks out nothing) fails a pull request into `main`
unless its head is `develop` of this repository. `Build-Distribution.ps1 -Tag` also fails unless
the tag's commit is on `origin/main` (`publish.yml` checks out full history for it).

Read the Docs builds no pull requests (switched off in its project settings), so no pull request
carries its status; the quality gate's `sphinx-build -W` step is every pull request's docs check.

No inline shell logic lives in the YAML, so a red CI leg is always reproducible locally (the two
exceptions only compare event fields).

## Branching

The branch rules for every coding agent, Claude included, live in `AGENTS.md` (read it;
it overrides defaults). In short: feature branches off `develop`, pull requests into
`develop`, pushed with an explicit refspec; never merge, never enable auto-merge, never
push to `main` or `develop`. Implementation details:

- GitHub rulesets, **admin-only and untracked**: `.local_files/rulesets/main.json`/
  `develop.json`, applied by `.local_files/scripts/Set-BranchProtection.ps1 -Mode
  Apply|Status|Suspend|Resume [-DryRun]` (admin `gh`; creates or updates by name, creates
  `develop` if missing, never changes the default branch). `main`: no bypass actors, PR with 0
  approvals, merge commit only, required checks quality gate, `Tests matrix`, `Release version is new`, `Source branch is
  develop`. `develop`: the same without the source check. Never add admin-only tooling to the
  tracked tree; keep it under `.local_files/`.
- `scripts/forbid_branch.py commit|push` (stdlib only), pre-commit hooks installed for
  `pre-commit`, `pre-merge-commit` and `pre-push`: no commit or merge while on `main`/`develop`
  (detached `HEAD` allowed), no push to either (`PRE_COMMIT_REMOTE_BRANCH`). These bind every
  agent and person alike.
- `scripts/agent_guards.json` is the agent-neutral list of forbidden shell commands;
  `scripts/Install-AgentGuards.ps1` writes it into each supported agent's permission file
  (so far Claude Code's gitignored `.claude/settings.json`, as Bash and PowerShell
  `permissions.deny` rules, merged, never removing settings). Add an adapter function there
  for another agent only once its permission format is confirmed. The list also blocks
  agent shell commands whose *text* matches, such as a heredoc quoting a forbidden command:
  write such text with a file tool instead.
- Both installers run from `Install-DevEnvironment.ps1`. `tests/test_branch_guards.py` pins the
  required checks' job names, the triggers, `forbid_branch.py`, the hook stages
  and the guard policy.

## Architecture: the package facade

`src/pypft/__init__.py` re-exports the public surface, listed in `__all__` (which keeps `flake8`'s
`F401` satisfied for a pure re-export module): the axis vocabulary, the DHT API, the geometry
functions, `pypft.methods` (`PolarFourierPlan`, `PolarSampleLayout`, `PolarPoints`,
`UniformPolarGrid`, `PixelGrid`), the three plans (`BesselZeroPlan`, `ProlatePlan`, `NufftPlan`; every other name of the prolate and NUFFT methods stays under `pypft.prolate`/`pypft.nufft`), the generic viz (`plot_polar`, `render_cartesian`), and the
Bessel-zero method's everyday names (`BesselZeroGrid`, `BesselZeroPlan`, `LimitKind`, the samplers
and resamplers, the domain signals, `plot_signal`, `render_signal`, `PFTTrace`,
`trace_kspace_from_image`/`trace_image_from_kspace`), and the disk cache's `cache_directory`/
`clear_cache`. `pypft.bessel_zero.__all__` additionally
lists its warnings/errors (`AdequacyWarning`, `NyquistWarning`, `AngularUpsamplingWarning`,
`RadiusCoverageError`) and plumbing (`scaled_hankel`, `Direction`, `PFTImplementation`), which stay
off the top level: filtering a warning is an opt-in developer action, and `scaled_hankel` is the
plan's internal step. `pypft.dft`, `pypft.utils.validators`, `pypft.acquisition` and
`pypft.samples` are likewise reached by their own module paths and documented via `docs/api.rst`.

## Architecture: methods and plans (`src/pypft/methods.py`, `src/pypft/bessel_zero/`)

PyPFT ships radial discretizations of the same transform as **peer methods** (no default), one
package per method (`bessel_zero/`; `prolate/` next). Each method is a frozen, hashable *plan*
built from its parameters that satisfies `pypft.methods.PolarFourierPlan` **structurally** (no
inheritance): `image_layout`/`kspace_layout` (`PolarSampleLayout`: `radii` `(radial, angular)`,
`angles` `(angular,)`) and `kspace_from_image`/`image_from_kspace(values, *, batch_axis)` --
forward is image to k-space. A method that reconstructs onto pixels uses a
`PixelGrid(height, width, pixel_size)` as its `image_layout` (arrays `(rows, cols[, batch])`;
pixel `(row, col)` at `((col - width/2), (row - height/2)) * pixel_size`, `cartesian_to_polar`'s
center; per-pixel `x`/`y`/`radii`/`angles`). The `nufft` extra installs `finufft>=2.4.0` (py3-none
wheels, one floor for every CPython; 2.3.x imports `packaging` undeclared). Method extras stay on the method (`BesselZeroGrid.check_adequacy()`,
the domain chain). Names keep `Polar`: a cylindrical/spherical system gets its own Protocol rather
than a dimension-neutral rename. `bessel_zero/` holds `grid.py` (`BesselZeroGrid`, its
`space_layout`/`frequency_layout`, `check_adequacy`/`check_nyquist_adequacy` methods),
`resample.py` (`sample_cartesian`, `resample_uniform_polar[_frequency]`), `transform.py`
(`scaled_hankel`, `PFTImplementation`, input validation), `plan.py` (`BesselZeroPlan(grid,
implementation)`), `domains.py`, and `viz.py` (signal wrappers over the generic `pypft.viz`). No
aliases of the old `PolarGrid`/`forward_pft`/`inverse_pft`/`check_adequacy(grid)` names exist.
Tests mirror it under `tests/bessel_zero/`.

## Architecture: the prolate method (`src/pypft/prolate/`)

The PPFT (white paper `.local_files/prolate_pft/`, App. B the implementer's brief). Building
blocks: `zernike_radial` (private `_ZernikeImplementation`), `prolates(order, space_bandwidth, *, epsilon,
implementation, mu)` -> `Prolates` (`ProlateImplementation`: `NAIVE` Nystrom reference,
`TRIDIAGONAL` default; `MuImplementation`), cached by every argument. `ProlatePlan(kspace_layout:
UniformPolarGrid, *, object_radius, epsilon, n_max=None, image_grid=None, implementation)`
(`_plan.py`) is a frozen, hashable `PolarFourierPlan`; every matrix is built on construction
(`BuildImplementation`, `_build.py`: `NAIVE` serial, `THREADED` default, one order per CPU at
a time on a thread pool, bit-identical; the cardiac `c = 500` plan takes 2.7 s threaded vs 12.7 s
serial, mostly one thin SVD per fit giving both the fit and its condition; the image matrix is
`i^n` times a real matrix, so its fit is a real SVD times `i^-n`). Plans with at least
`PLAN_DISK_CACHE_MINIMUM_DIMENSION` (1000) coefficients go to the disk cache (below;
`_build.py`'s `build_orders` owns the per-order build and the cache round trip, the plan
only the truncation decision); `build` and
`cache` are `compare=False` fields. Key points:

- **The model disk is the last ring**: `k_max = (N1 - 1) * radius / N1`, rings at `j / (N1 - 1)`,
  space-bandwidth number `c = k_max R`; `evaluate_kspace` treats the last ring as inside however it rounds
  (`DISK_EDGE_TOLERANCE`). `n_c = min(n_top, n_max, (N2 - 1) // 2)`.
- **Four maps**, block diagonal after the angular DFT (`/ N2`): `analyze` (ring fit `P_n`, weights
  the rings' cells in `u du`), `synthesize_kspace` (`Phi_n`), `synthesize_image` (`G_n`, closed
  form via Noll's identity, constant `k_max^2 / (2 pi) i^|n|`), `analyze_image` (`G_n^+`, weights
  `r`). `image_from_kspace = G A`, `kspace_from_image = S G^+`; `evaluate_image`/`evaluate_kspace`
  at any points; `closure` is `||S A x - x|| / ||x||` (not accuracy). `ProlateSpectrum` holds
  `(H, K_max[, batch])` coefficients, zero-padded past each `K_n`.
- **Default image grid**: `2 n_c + 1` spokes, out to `image_radius_factor(epsilon) * R` (1.5 at
  `epsilon >= 1e-3`, 2 at `1e-6`, 4 at `<= 1e-12`, measured: smaller `epsilon` keeps prolates that live farther
  out), `max(ceil(1.05 q), ceil(q) + 3)` rings, `q = k_max r_img / pi` (the margin matters at small
  `c`).
- **Warnings**: `AngularTruncationWarning` when the spokes cut harmonics the prolates have (not when
  `n_max` already cuts them); `ProlateAdequacyWarning` when any ring or image fit's condition
  exceeds `CONDITION_LIMIT` (10), naming `minimum_rings(space_bandwidth, epsilon)` (the sampling law,
  interpolated in `log10(epsilon)`) and the largest object radius the rings support
  (`maximum_space_bandwidth(n_radial, epsilon) / k_max`, the law solved for `c`).
  `minimum_spokes(space_bandwidth, epsilon)` is `2 n_top + 1` (bisection over the order). The white paper's own 40x128 Gaussian warns (condition 317)
  yet reconstructs to 3.6e-14. A harmonic with more prolates than rings or image rings raises.
- **Apply strategies** (`_apply.py`, `ApplyImplementation`): `NAIVE` (per-call weighted `lstsq`),
  `PRECOMPUTED`, `STACKED` (zero-padded stacks, one batched matmul; default, numbers in its
  docstring), `NUMBA` (parallel loops skipping the padding; slower than `STACKED`, shipped
  anyway). `STACKED` alone (`ARRAY_API_APPLY_IMPLEMENTATIONS`) also takes any array-API
  array: the four maps and `image_from_kspace`/`kspace_from_image` run on its library and
  device, the angular DFT as the array API's `fft` plus an index gather (a dense phase
  matrix made a GPU batch of 8 slower than 8 single calls: consumer GPUs run float64
  slowly), the stacks and indices copied per `(plan, side, namespace, device)` by the
  `lru_cache`d `_device_operands`; `ProlateSpectrum` then holds
  that library's array. `closure`, `evaluate_*`, `from_flat`/`flat` stay NumPy only.
- **Image at any point** (`evaluate_image(..., implementation=ImageImplementation)`):
  `BESSEL_SERIES` (Noll's identity everywhere) or `DISK_PROLATES` (default: inside `r <= R`
  the stretched prolate `k_max^2/(2 pi) i^|n| mu phi(r/R)`, Bessel-free, the series past
  it; 2.5x faster on 256^2 pixels, agree to 1e-13). Tests: `tests/prolate/test_plan.py` (~1.4 s; every exact property over every
  strategy, analytic Gaussian, compact projection, energies, rotation, brute-force oracle fixture).

## Architecture: the NUFFT method (`src/pypft/nufft/`)

The operator (`_functions.py`, `_operator.py`): `A f (k_j) = h^2 sum_q f(x_q) exp(-i k_j . x_q)` from a
`PixelGrid` image to a `PolarSampleLayout`'s points (`kspace_points`: `r cos a`, `r sin a`, `y`
down the rows). `nufft_forward` (`A`), `nufft_adjoint` (`A^H`, with the `h^2`) and
`nufft_exponential_sum` (`sum_j c_j exp(+i k_j . x)` at any points, no `h^2`), each
`(rows, cols[, batch])`/`(radial, angular[, batch])`, float32/real promoted to `complex128`.
`NufftImplementation`: `NAIVE` (chunked direct sums, exact, ~7 s at 128^2 x 128^2) and `FINUFFT`
(default, ~6 ms; types 2/1/3; modes are pixel indices, so frequencies become `k h` folded into
`[-pi, pi)`, an odd size's half-pixel offset is a per-point phase, finufft's first dimension
is rows; batch = `n_trans`; `NufftUnavailableError(ImportError)` names the `nufft` extra) and
`CUFINUFFT` (`cufinufft`, in the `cuda12` extra only: its wheels link CUDA 12's `cudart`/`cuFFT`,
floor 2.5.0, the first whose Windows DLL loads; takes CuPy arrays and PyTorch CUDA tensors, returned in
their own library and device, NumPy through CuPy and back; `cufinufft.Plan`s with their points
cached per points/shape/batch/library/device, `CUFINUFFT_GPU_METHOD = 1` (point-driven spreading,
2.5x faster on center-crowded polar points); batch of 8 at 128^2: forward 2.0 ms vs `FINUFFT`'s 9.7).
Strategies other than `CUFINUFFT` raise `TypeError` for a non-NumPy array (`takes_array_api`).
`tolerance` bounds the distance to the discrete sum, not to the continuous transform. Tests:
`tests/nufft/test_operator.py` against `tests/oracles/nudft.py`'s dense matrix (even and odd
grids, frequencies past the pixel Nyquist), adjointness, linearity, batches, an off-center
Gaussian; `tests/nufft/test_backends.py` (GPU against `FINUFFT`, skipped without `cufinufft`, CuPy and
a device; `tests/nufft/strategies.py` holds the shared skips); benchmark
`benchmarks/bench_nufft.py`/`run_nufft_benchmarks.py` (`test_bench_batch_by_library`). Locally
`cufinufft` needs CUDA 12's `bin` registered with `os.add_dll_directory` (Python ignores `PATH`
for DLL dependencies): an untracked `.pth` in `.venv` does it, and `uv sync` removes cufinufft. Import-linter
treats it as a third independent method.

`NufftPlan(kspace_layout, image_grid, *, inverse, density, regularization, max_iterations,
cg_tolerance, tolerance, implementation)` (`_plan.py`) is the `PolarFourierPlan`
(`image_layout` is the `PixelGrid`): forward is `A`; `NufftInverse.DENSITY_COMPENSATED`
(DC-NUDFT, default) is `A^H W y`, `W = w / (h^2 (2 pi)^2)`; `LEAST_SQUARES` (LS-NUDFT) is CG on
`(A^H W A + regularization) f = A^H W y` from zero, per batch column, written with `xp.` only (both
maps run on the GPU with `CUFINUFFT`; `evaluate_image` and the weights stay NumPy), `NufftConvergenceWarning`
at `max_iterations` (100). `evaluate_image` (DC only) at any points. `PixelNyquistWarning`
when a sample's `|kx|` or `|ky|` exceeds `pi / h`. `DensityCompensation` (`_density.py`):
`CELL_AREA` (default; annular sectors, the paper's weights), `VORONOI` (merged duplicate
points share a cell; a guard ring closes the outer cells), `PIPE_MENON` (20 iterations through
the operator with a Gaussian image window of std a quarter of the grid side, which keeps the
kernel positive; worse than `CELL_AREA` on uniform polar data). The LS-NUDFT system is very
ill-conditioned: early-stopped CG lands far closer to the truth (9.2e-7 on the 40x128 Gaussian)
than an exact `lstsq` (8.9e-4 on the white paper's grid), and its last digits vary with
finufft's threading, hence `NUFFT_RECOMPUTE_RTOL`. Tests: `tests/nufft/test_plan.py`.

## Architecture: the disk cache (`src/pypft/cache.py`)

Parameter-determined arrays are stored as `.npz` (`allow_pickle=False`) under
`cache_directory()`: `CACHE_DIRECTORY_VARIABLE` (`PYPFT_CACHE_DIR`) when set, else the platform's
per-user cache directory plus `CACHE_APP_NAME` (`%LOCALAPPDATA%\pypft\Cache`,
`~/Library/Caches/pypft`, `$XDG_CACHE_HOME`/`~/.cache` + `pypft`), stdlib only. **On by
default**; `clear_cache()` deletes the directory; both are re-exported at the top level.
`load_arrays`/`store_arrays(namespace, key, ...)`: file = sha256 of `(namespace, installed pypft
version, CACHE_FORMAT_VERSION, key)` (raise the format version whenever a stored layout changes,
since dev builds share one version string), written to a `mkstemp` `.part` file and
`os.replace`d; unreadable/unwritable files warn `CacheWarning` and compute instead. Two users:
`pypft.dht._cached` (namespace `dht_kernel`, kernels of size >= `KERNEL_DISK_CACHE_MINIMUM_SIZE`
128, under the in-memory `lru_cache`, so `CACHED_BESSEL` and the Bessel-zero kernel
stack all benefit; `NaiveDHT` stays uncached) and `ProlatePlan` (namespace `prolate_plan`: per
order the prolates' `zernike`/`mu` and both real fits, the conditions and the truncation flag;
matrices are recomputed on read, warnings re-emitted at the same stacklevel). `tests/conftest.py`
points `PYPFT_CACHE_DIR` at a session temp directory deleted at the end; tests of the cache use
`monkeypatch.setenv` on `tmp_path`. Tests: `tests/test_cache.py`, `tests/prolate/test_build.py`,
`tests/dht/test_disk_cache.py`; benchmark: `bench_prolate.py`'s `test_bench_build*` groups.

## Architecture: the array-API seam (`src/pypft/backend.py`)

Plans are built on the CPU in `float64` NumPy (SciPy has no other backend); applying
them is written against the array API, so it runs in the input's own library and on its
device. `backend.array_namespace(value)` returns `numpy` itself for a NumPy array
(nothing optional imported: the CPU path is unchanged, benchmarked against `develop`)
and `array-api-compat`'s namespace otherwise; `device` (a hashable `Device`, keyed by
the native device or, for CuPy's unhashable one, its type and `repr`), `type_is_array`,
`from_numpy` complete it. Its static types live in the private `src/pypft/_array_api.py`,
re-exported from `backend`: `ArrayNamespace` (what `array_namespace` returns: every
`xp.` name the apply code uses, array-API signatures, attributes `Final` so a module can
satisfy it) and `Array` (the attributes and operators used, plus `__array__` so NumPy's
types accept one). Grow them when apply code needs a new name. The `numpy` module (2.0+,
why the 3.12 floor is NumPy 2) satisfies `ArrayNamespace` structurally and NumPy's and
`array_api_strict`'s arrays satisfy `Array`, checked by pyright in
`tests/test_backend_typing.py`; `array_api_strict`'s module cannot (its functions take
its own array class). A parameter NumPy's stubs restrict to `ndarray` (`astype`,
`moveaxis`) is `Any`, and reductions take only the arguments PyPFT passes (newer NumPy
stubs split them into overloads): check pyright on the floor and on latest NumPy after
changing a signature. vulture excludes the module. `array-api-compat` is the optional `gpu` extra (floor `1.9`, pinned in
`constraint-dependencies`); the accelerator extras `cuda12`/`cuda13`/`rocm`/`torch` add
`pypft[gpu]` plus `cupy-cuda12x`/`cupy-cuda13x`/`cupy-rocm-7-0`/`torch` at per-CPython wheel
floors (table in `pyproject.toml`; `rocm`
experimental: never run on an AMD GPU), and
`scripts/Test-ExtrasResolve.ps1` (run by `ci.yml` after the gate and by `publish.yml` before
the build, ~5 s, `--no-config`) resolves every extra on every supported CPython for Linux,
Windows and macOS 14 (`MACOSX_DEPLOYMENT_TARGET`; finufft has no macOS 13 arm64 wheel); without it a non-NumPy array raises
`BackendUnavailableError(ImportError)` naming the extra. Rule inside an apply function:
`xp.` only, never `np.`, on the input or result. So far only `scaled_hankel`'s
`STACKED_KERNEL` is written this way (`ARRAY_API_PFT_IMPLEMENTATIONS`): its stack is
copied per `(grid, direction, namespace, device)` as `complex128` (PyTorch multiplies
only matching dtypes) by the `lru_cache`d `_stacked_kernel_and_factors_on`;
`HARMONIC_LOOP` raises `TypeError` for a non-NumPy array. The DFT, the plan and the
domain chain stay NumPy only. Tests: `tests/backends.py` parametrizes a `library`
argument over `numpy`, `array_api_strict` (dev dependency, the strict CPU stand-in for
every other library), `cupy` and `torch` (skipped when not importable);
`tests/test_backend.py`, `tests/bessel_zero/test_transform_backends.py`.
`benchmarks/bench_pft.py`'s `test_bench_stacked_kernel_batched_by_library` times each,
synchronizing the GPU per call (128x31, batch 64: NumPy 3.9 ms, PyTorch/CuPy ~0.9 ms on
an RTX 5060 Ti); GPU results match NumPy to 8.2e-16 relative. `BACKENDS` lists PyTorch
before CuPy: on Windows PyTorch's complex CUDA matmul crashes the process if CuPy loaded
its CUDA libraries first. Neither library is a dependency; to run those tests, install
them into the venv by hand (`uv sync` removes them).

## Architecture: the validators module

`src/pypft/utils/` is a real (typed) package, not an implicit namespace package — it has an
`__init__.py`. `src/pypft/py.typed` marks the whole distribution as typed (PEP 561); both are declared in
`[tool.setuptools.package-data]` so `uv build` includes `py.typed` in the wheel.

`src/pypft/utils/validators.py` is the shared validation module, and its module docstring is the
authoritative spec for how validation is done project-wide — read it before adding a new validator. Key
points:

- One class per type, named `<Type>Validator` (e.g. `IntValidator`, `PathValidator`), holding
  `@staticmethod`s. Validators for locally-defined (in-package) types live on the class where that type is
  defined, to avoid circular imports — not in this shared module (e.g. `DHTImplementation`'s enum
  membership is validated in `src/pypft/dht/__init__.py`, not here; `BesselZeroGrid`'s own type-validator,
  `_type_is_polar_grid`, likewise lives in `src/pypft/bessel_zero/grid.py`; `BaseSignal`'s own type-validator,
  `_type_is_base_signal`, lives in `src/pypft/bessel_zero/domains.py` and is reused by `pypft.viz`).
  `NumpyValidator` has `value_is_1d`/`value_is_at_least_1d`, `value_is_2d`/`value_is_finite` (for
  `pypft.bessel_zero.sample_cartesian`'s image argument), `value1_axis_length_matches_value2` (single-axis) and
  `value1_shape_matches_value2` (for `pypft.bessel_zero.kspace_from_image`/`image_from_kspace`'s whole-array shape check
  against a `BesselZeroGrid`), and `value_has_ndim_in(value, ndims)` (general-purpose rank check). The polar
  layer's "a single sample or a batch" rank check is `pypft.axes._value_is_polar_sample_or_batch` (built
  on `value_has_ndim_in` with `POLAR_SAMPLE_NDIM`), shared by `kspace_from_image`/`image_from_kspace`,
  `pypft.bessel_zero.BaseSignal` and `resample_uniform_polar`; `scaled_hankel` accepts any rank
  (`value_is_at_least_1d` plus its two distinct named axes). `MatplotlibValidator` (`type_is_axes`, `type_is_figure`) covers
  `pypft.viz`'s `Axes`/`Figure` arguments and its `PFTTrace.figures` field, ordered before `NumpyValidator`
  (third-party classes are alphabetical: `matplotlib` before `numpy`). `BoolValidator.type_is_bool` validates `ProlatePlan.cache`. `IntValidator.value1_is_less_than_value2`,
  `StrValidator.type_is_str` and `MappingValidator.type_is_mapping` (`collections.abc.Mapping`) validate
  `pypft.acquisition`'s selections; `PathValidator.value_has_suffix_in` (case-insensitive suffix set)
  validates `pypft.acquisition`'s array files. `tests/utils/test_validators.py` covers those five only.
- Methods are named `type_is_<typename>` (type-validators, raise `TypeError`) or
  `value_<is|has|should|...>_<condition>` (value-validators, raise `ValueError`, or an `OSError` subclass
  for filesystem-state checks like "path writable").
- Validators only validate — they never mutate/replace their arguments — and assume prior type-validation
  has already run (no redundant `isinstance` re-checks inside a value-validator).
- Classes/methods are ordered to mirror PEP 8 import order: builtins → stdlib → third-party, with
  type-validators before value-validators, simple types before composite types, single-input before
  multi-input validators.
- VS Code snippets in `.vscode/helpers.code-snippets` scaffold new validators: `v-type` for a
  type-validator, `v-value` for a value-validator (the snippets use `@classmethod`; match the file's actual
  `@staticmethod` convention instead).
- New validators land here only for shared/third-party types; check the module docstring's "expected
  additions by phase" style inventory in the development plan before adding one, so a validator that
  belongs on a not-yet-written class isn't accidentally duplicated later.

## Architecture: axes and the centered-angular convention (`src/pypft/axes.py`)

`PolarAxis(IntEnum)` names the two sample axes of a polar array (`RADIAL = 0`, `ANGULAR = 1`) and has
**no batch member**: the batch axis is not a coordinate of the sample but "the axis after the sample axes",
index `POLAR_SAMPLE_NDIM` (`= len(PolarAxis) = 2`), named only by `DEFAULT_BATCH_AXIS`. "3-D" never means
"batched" anywhere in the repo (future spherical/cylindrical samples are genuinely 3-D); prose says "a
single sample" / "a batch of samples". `_value_is_polar_sample_or_batch(value)` is the shared rank
validator, raising "value must be a single sample (radial, angular) or a batch (radial, angular,
batch)". It is an `IntEnum` specifically so `isinstance(PolarAxis.RADIAL, int)` is `True` — every `axis`
parameter typed `PolarAxis | int` is already covered by `IntValidator.type_is_int`, and must **not** be
type-validated with `EnumValidator.type_is_enum` first (that raises on a bare `int`).

Only the batch axis is ever defaulted (`DEFAULT_BATCH_AXIS = -1`), since on a batch the axis after the
sample axes is also the last one — "default to the last axis" and "default to the batch axis" coincide. Low-level generic transforms (`pypft.dht`,
`pypft.dft`) separately default their own `axis` to `-1` for an unrelated, purely conventional reason;
polar-layer functions never default a *transform* axis.

`_center_angular`/`_uncenter_angular` reorder an angular axis between "natural" order (index `0` holds
angle/harmonic `0`, ascending — what `cv2.warpPolar` and an uncentered DFT both produce) and PyPFT's own
"centered" order (index `i` holds angle/harmonic `i - size // 2`). **`axes.py` is the only module in
`src/` allowed to call `numpy.fft.fftshift`/`ifftshift`** — a lint-as-test in `tests/test_axes.py` asserts
this by scanning every other file under `src/pypft/` for the literal names (including inside docstrings —
`src/pypft/dft/_base.py` describes its own centering in prose rather than naming the functions, to stay
clean of the regex). Anything that needs to reorder an angular axis imports these two helpers instead of
calling `fftshift`/`ifftshift` directly — `src/pypft/geometry.py` and `src/pypft/dft/_base.py` are the two
current consumers.

## Architecture: the Cartesian↔polar image bridge (`src/pypft/geometry.py`)

`cartesian_to_polar`/`polar_to_cartesian` wrap `cv2.warpPolar` (forward and its inverse-map mode; no interpolation flag is passed, so `warpPolar` samples the nearest pixel, up to half a pixel off) to
resample an ordinary image onto, and back off of, a **uniform** polar grid. This is explicitly *not* the
discrete Hankel transform's own sampling grid (which is order-dependent and non-uniform, per Baddour's
`r_nk`) — these two functions exist because `warpPolar` is the natural first illustration of what "polar"
means for an image, not because their output feeds the transform. The real, order-dependent sampler is
`pypft.bessel_zero.sample_cartesian` (see the sampling-grid section below).

Two deliberate conversions happen at this boundary, each undone by the opposite function:

- **Layout.** `cv2.warpPolar` lays its own output out `(angular, radial[, channel])` — the reference
  implementation's convention. PyPFT's own convention is the opposite, `(radial, angular[, channel])`
  (`pypft.axes.PolarAxis`), so every crossing of this boundary transposes via `numpy.moveaxis`.
- **Angular convention.** `warpPolar`'s angular axis is in natural order; PyPFT's is centered. `PolarAxis` /
  `axes._center_angular`/`_uncenter_angular` handle this, so nothing downstream has to think about it.

One easy-to-get-backwards fact, pinned by `tests/test_geometry.py`'s angular-origin test: `cv2.warpPolar`
measures its angle directly on image coordinates (`atan2(row - center_y, col - center_x)`, no `y`-flip), so
rotating from the positive-`x` axis towards the positive-`y` axis (downward on screen) is its *positive*
direction — counter-clockwise in image coordinates, but clockwise as the image is drawn. `+pi/2` and
`-pi/2` are tested as separate cases because a symmetric test set can't see this sign convention if it's
ever inverted by accident.

## Architecture: the sampling grid (`src/pypft/bessel_zero/grid.py`)

`BesselZeroGrid` is the discrete Hankel transform's *actual* sampling grid — order-dependent and
non-uniform, unlike `pypft.geometry`'s uniform illustration grid. It is a frozen, hashable dataclass
(`n_radial`, `n_angular`, `R`, `limit_kind`); every array-valued attribute (`r`, `rho`, `theta`, `psi`,
`harmonics`, `parity`) is a `@property` recomputed from those four fields on access rather than cached on
the instance, since the underlying `pypft.dht.sample_points` call is already memoized by its own
`(order, size)` kernel cache. Key points:

- **Row `i`'s Bessel order is `abs(harmonics(n_angular)[i])`.** `BesselZeroGrid.r`/`.rho` loop over
  `pypft.dft.harmonics(n_angular)` and call `pypft.dht.sample_points` once per row — the "key cross-check"
  this reuses is that `grid.r` at the harmonic-0 row is bit-identical to `sample_points(0, n_radial, R)[0]`,
  since it is the exact same call. `theta`/`psi` are the single 1-D array
  `harmonics(n_angular) * (2 * pi / n_angular)`, shared by both domains.
- **In the space domain, row `i` is a spoke, not a harmonic.** Its radii use the Bessel order of the
  spoke's own angular sample index `p`; the transform *identifies* `p` with the harmonic order (Part I,
  Eq. 18; Appendix A.6), which is what makes it square and invertible. Consequences, all measured in
  `DESIGN_NOTES.md`, "Grid: the spatial row index is a spoke, and the transform identifies it with a
  harmonic," and pinned by `tests/bessel_zero/test_grid_relationship.py`: a column of constant radial index is not a
  ring; a uniform polar array (`cartesian_to_polar`) has the same spokes but must be interpolated along
  each spoke onto `grid.r` before transforming (`resample_uniform_polar`, below, reproduces on-grid results); even
  on-grid, the identification leaves a relative L2 error of ~0.14-2.2 that `E_avg` hides (e.g. −98 dB vs.
  L2 2.16). **Every accuracy report gives the relative L2 error next to `E_avg`**, and `check_adequacy`
  is necessary, not sufficient.
- **`LimitKind.SPACE_LIMITED` vs. `BAND_LIMITED`** (PeerJ CS Part II, Eqs. 14-17) are the same
  Bessel-zero ratios with `r`/`rho` swapped and `R` reinterpreted as the band limit `Wr` — implemented as
  exactly that: `BesselZeroGrid.r`/`.rho` pick one of `sample_points`'s two outputs for `SPACE_LIMITED` and the
  other for `BAND_LIMITED`, rather than a second formula.
- **`grid.check_adequacy()`** warns (`AdequacyWarning`, never raises) when `n_radial` is too small for
  `n_angular`, using a log-log least-squares fit of this package's own measured **relative L2 error** of
  the centered forward Gaussian to `(n_angular, n_radial)` at `R=40` (nine points, `n_angular in (15, 32,
  64)` × `n_radial in (383, 767, 1535)`, largest residual a factor of 1.11) — *not* a formula from either
  paper, and blind to `R` and to off-center content. Threshold `0.25`: the worked example `(382, 15, R=40)`
  measures 0.243 (predicted 0.219), so a grid warns when predicted worse than that reference. Fit points,
  coefficients and rationale: `DESIGN_NOTES.md`, "Grid: `check_adequacy` is fitted on the relative L2
  error"; `tests/bessel_zero/test_grid.py` re-measures three points against the fit.
- **`resample_uniform_polar(values, grid, *, radius)`** is the bridge from uniform polar data onto the grid:
  `values` is `(radial, angular[, batch])`, real or complex, centered angular axis, radii exactly
  `cartesian_to_polar`'s (`k * radius / n`, `k = 0 .. n-1`; `radius = min(height, width) / 2` for a
  `cartesian_to_polar` result). Same spoke count as the grid → one `scipy` `CubicSpline` per spoke along the
  radius (the outermost piece extrapolates the < 1-step gap past the last sample); different count → a
  radial spline plus a periodic angular spline. Raises `RadiusCoverageError(ValueError)` when
  `grid.R > radius`, `NotImplementedError` for band-limited grids, and warns
  `AngularUpsamplingWarning(UserWarning)` when the data has fewer spokes than the grid. Both classes are
  reachable via `pypft.bessel_zero.grid.*` only, like `AdequacyWarning`. Tests: `tests/bessel_zero/test_resample.py`. Its input
  checks live in the private `_validate_uniform_polar(values, grid, radius, *, extent, extent_name,
  caller)`; `extent`/`extent_name` name what must fit inside `radius` (`grid.R` on the space side,
  `max(grid.rho)` on the frequency side). Both public resamplers go through `_resample_uniform_polar_onto`,
  so `_UPSAMPLING_STACKLEVEL` (4) points the `AngularUpsamplingWarning` at the user's line — pinned by
  `tests/bessel_zero/test_resample.py::test_angular_upsampling_warning_points_at_the_callers_line`.
- **`resample_uniform_polar_frequency(values, grid, *, radius)`** is the frequency-domain counterpart (uniform
  polar k-space, `radius` in radians per unit of `grid.R`) onto `grid.rho`/`grid.psi`: `image_from_kspace`'s input.
  The private helpers `_resample_matching_spokes`/`_resample_other_spokes` take the target radii
  (`grid.r` or `grid.rho`) rather than the grid's own space radii. High-order spokes reach farthest:
  `max(grid.rho) ~= (n_radial + n_angular / 4) * pi / R` must not exceed `radius`.
- **`grid.check_nyquist_adequacy(band_limit)`** warns (`NyquistWarning`) using PeerJ CS Part II's Eq. 21
  directly (`j_(0, N1) >= band_limit * R`, checked via `scipy.special.jn_zeros`) — the order-0 zero is the
  binding constraint since it is the smallest across every harmonic order the transform uses. Only
  `LimitKind.SPACE_LIMITED` is supported; band-limited grids raise `NotImplementedError` rather than
  silently checking the wrong condition.
- **`sample_cartesian(image, grid)`** is the production sampler: one `cv2.remap` call at `grid.r`/
  `grid.theta`, using the same angle convention as `pypft.geometry` (measured directly on image
  coordinates, no `y`-flip). `cv2.remap`'s `INTER_LINEAR` interpolates on a fixed-point, 1/32-pixel
  sub-pixel grid rather than at full `float64` precision — `tests/bessel_zero/test_grid.py`'s tolerance for this
  function matches `tests/test_geometry.py`'s own round-trip tolerance for the same reason.
- Grid construction is deliberately a **single implementation**, no `DHTImplementation`-style strategy
  pattern or benchmark — there is nothing here to pick a fastest strategy between.

## Architecture: the PFT/IPFT pipeline (`src/pypft/bessel_zero/transform.py`)

`BesselZeroPlan(grid).kspace_from_image(f)`/`BesselZeroPlan(grid).image_from_kspace(F)` are the full chain from `README.md`'s diagram: an angular
DFT/IDFT (`pypft.dft`) around a per-harmonic, `R`-scaled discrete Hankel transform (`pypft.dht`). This is a
direct, verified port of Yao & Baddour's own MATLAB appendix (PeerJ CS Part II, Appendix A-5/A-6) onto
`pypft.dft`'s and `pypft.dht`'s existing, separately-verified public entry points — no new numerical kernel
is introduced here, only composition. Key points:

- **`kspace_from_image`/`image_from_kspace` follow PyPFT's own `(radial, angular[, batch])` axis layout**
  (`pypft.axes.PolarAxis`), matching `pypft.geometry.cartesian_to_polar`'s convention — **not**
  `BesselZeroGrid.r`'s/`sample_cartesian`'s own `(angular, radial)` layout (each row of `BesselZeroGrid.r` is one
  harmonic's own radial samples, the natural shape for *building* the grid, not for storing a transformed
  image). A `sample_cartesian` result must be transposed before it is passed to `kspace_from_image`. Both accept
  a single sample or a batch of samples — costs no new numerical kernel, since the angular DFT/IDFT and the
  DHT already operate along one named axis of an otherwise arbitrary-rank array. `batch_axis: int =
  DEFAULT_BATCH_AXIS` is keyword-only on both (`pypft.axes`'s axis-default tiering: only the batch axis is
  ever defaulted); passing it on a single sample, or naming anything other than index `POLAR_SAMPLE_NDIM`
  of a batch, raises `ValueError`. The fixed layout is what makes `kspace_from_image`/`image_from_kspace` polar.
- **The steps under them are axis-flexible**, so a future cylindrical/spherical layer can reuse them:
  `scaled_hankel`, `angular_dft`/`inverse_angular_dft` and `hankel_transform` take explicit axes and any
  rank. `_scaled_hankel_stacked_kernel` moves the harmonic/radial axes to `_STACK_HARMONIC_AXIS`/
  `_STACK_RADIAL_AXIS` (0/1) and flattens every other axis into one matmul column axis.
  `tests/bessel_zero/test_transform.py`'s "Axis flexibility" section pins this on a 4-D `(3, radial, 2, angular)`
  layout for both implementations and directions.
- **`scaled_hankel(values, grid, *, direction, axis, angular_axis, implementation)`** is the per-harmonic
  step underlying both directions: it loops over `grid.harmonics` (one Hankel transform per harmonic, since
  each order needs its own kernel), and is the single place in `src/` that names the radial axis —
  `kspace_from_image`/`image_from_kspace` always pass `PolarAxis.RADIAL`/`PolarAxis.ANGULAR` explicitly rather than relying on
  `hankel_transform`'s own unrelated `axis=-1` default. `angular_axis` is a
  required argument (not derived as "the other axis") since an N-D input has more than two axes to choose
  from. **Two `PFTImplementation` strategies**, dispatched like `DHTImplementation`/`DFTImplementation`:
  `HARMONIC_LOOP` (one `hankel_transform`/`inverse_hankel_transform` call per harmonic — a trailing batch
  axis rides along for free via those functions' own N-D support) and `STACKED_KERNEL` (every harmonic's
  kernel stacked into one `(n_angular, n_radial, n_radial)` array via `CachedBesselDHT._bessel_kernel`
  directly, applied with a single batched `numpy.matmul` across every harmonic and batch element at once).
  `DEFAULT_PFT_IMPLEMENTATION` is `STACKED_KERNEL`, picked by `benchmarks/run_pft_benchmarks.py`'s batched
  `(radial, angular, batch)` scenario (~4.7ms vs. `HARMONIC_LOOP`'s ~5.2-6.2ms at `n_angular=31,
  n_radial=128, batch=64`) — `HARMONIC_LOOP` stays faster on a single unbatched 2-D call (~2.7ms vs.
  ~3.6ms), but batching is the scenario this default is chosen for. The kernel stack itself is cached (an
  `lru_cache` keyed on the hashable `(grid, direction)`, `STACKED_KERNEL_CACHE_MAXSIZE`-bounded, mirroring
  `CachedBesselDHT`'s own `(n, size)` cache) — see `DESIGN_NOTES.md`, "PFT: `STACKED_KERNEL`'s kernel-stack
  cache is required for its own performance win," for why this cache is load-bearing.
- **Negative orders reuse the positive-order kernel.** `Y^{(-n)N} = (-1)^n Y^{nN}` exactly (the
  denominator's squared Bessel term is unchanged because `J_{n-1}(j_nk) = -J_{n+1}(j_nk)` at a zero of
  `J_n`), so `scaled_hankel` always calls the DHT with `abs(n)` and multiplies the sign in afterwards; the
  DHT's own `n >= 0` contract (`IntValidator.value_is_non_negative`) is untouched.
- **Per-harmonic scale factors**, on top of `hankel_transform`/`inverse_hankel_transform`'s own
  `R**2/j_nN`/`j_nN/R**2`: forward is `2*pi * i**(-n)`, inverse is `i**n / (2*pi)` (Appendix A-5/A-6).
- **Verified against the paper's own published figures, exactly**, at `N2=15, N1=383, R=40`: forward
  `E_avg`/`E_max` = −63.80/−8.38 dB, inverse `E_avg`/`E_max` = −98.03/−12.26 dB (measured to the paper's own
  precision by `tests/bessel_zero/test_transform.py`). **`E_max` legitimately occurs at the grid's central gap and can
  turn positive at an inadequate grid size — every accuracy gate checks the average dB error, never the
  max.** Round-trip is a *regression* test only: the DHT's self-inverse kernel and the forward/inverse
  scale factors cancel exactly across a round trip regardless of whether the forward transform is itself
  numerically accurate at a given grid size, so round-trip can never certify accuracy.
- `tests/fixtures.py` holds the shared Gaussian oracle (`gaussian_f`/`gaussian_F`) and a code-generated
  Shepp-Logan phantom (`shepp_logan_phantom`, no binary test asset) used for a qualitative round-trip check,
  since the Gaussian oracle alone is circularly symmetric and would not catch every axis mix-up.

## Architecture: typed domain objects (`src/pypft/bessel_zero/domains.py`)

`PolarDomain(Enum)` names the four points a polar array occupies across the PFT/IPFT chain
(`SPATIAL_ANGULAR`/`SPATIAL_HARMONIC`/`FREQUENCY_HARMONIC`/`FREQUENCY_ANGULAR`). **Naming rule: one
domain enum per coordinate system, members name every coordinate group's state, no system prefix** —
first word the radial state (`SPATIAL`/`FREQUENCY`, changed only by the DHT), second the angular state
(`ANGULAR` physical angle / `HARMONIC` harmonic order, changed only by the angular DFT/IDFT). A future
`SphericalDomain`/`CylindricalDomain` gets its own enum by the same rule, without touching `PolarDomain`;
no shared abstract `Domain` base exists until a second system does. Rationale: `DESIGN_NOTES.md`,
"Domains: one state word per coordinate group."
`BaseSignal` (frozen dataclass: `values`, `grid`, `domain: ClassVar[PolarDomain]`, `batch_axis`) and its four
subclasses (`PolarSpatialAngularSignal`, `PolarSpatialHarmonicSignal`, `PolarFrequencyHarmonicSignal`,
`PolarFrequencyAngularSignal`) are a thin, optional wrapper over `pypft.bessel_zero.transform`'s already-verified numerics —
`values`-in/`values`-out through `kspace_from_image`/`image_from_kspace`/`scaled_hankel`/`angular_dft` remains the
primitive the numeric path never requires this module for. Key points:

- **One ordered `_POLAR_CHAIN` tuple, no `_LEGAL_MOVES` table.** The chain is a path graph (no branches, no
  cycles), so a transition is legal exactly when it moves one step along `_POLAR_CHAIN` — encoding legality
  separately would just duplicate it. Each subclass defines only the step methods for its own neighbors
  (named after the *destination* domain in full: `to_spatial_angular`/`to_spatial_harmonic`/
  `to_frequency_harmonic`/`to_frequency_angular`, so
  `signal.to_spatial_harmonic().to_frequency_harmonic().to_frequency_angular()` reads as the
  chain itself), so calling a step method that does not exist on a given subclass is a `pyright` error on a
  hand-written chain, not just a runtime `AttributeError`. `tests/bessel_zero/test_domains.py` pins both the `_POLAR_CHAIN`
  order (by member name) and that every `_STEP_TOWARD`/`_STEP_BACKWARD` entry is `to_<destination>`.
  There are no deprecated aliases for any other names. `to(domain)` is the dynamic counterpart: a 5-line walk along `_POLAR_CHAIN`, never a general
  graph search, since the only decision at each step is which direction and which of `_STEP_TOWARD`/
  `_STEP_BACKWARD` advances one edge that way.
- **`batch_axis: int = DEFAULT_BATCH_AXIS`** mirrors `kspace_from_image`/`image_from_kspace`'s own parameter exactly —
  `BaseSignal.__post_init__` reuses `pypft.bessel_zero.transform._validate_pft_input` directly (the same
  sample-or-batch, batch-axis-after-the-sample-axes validation) rather than duplicating it, and every step method threads
  `self.batch_axis` through to the signal it returns, since batching never changes along the chain.

## Architecture: experimental acquisitions (`src/pypft/acquisition/`)

Converts measured radial k-space into what PyPFT reads. Three layers; rationale and the dataset
measurements in `DESIGN_NOTES.md`, "Acquisition: radial lines become pairs of spokes, at uniform angles
only," "Acquisition: a layout describes an array, never a file" and "Acquisition: the MD-CNN dataset's
line angles are measured."

- **Layout-independent** (`_kspace.py`): `radial_lines_to_polar(lines, *, angles, center_index)` takes
  `(readout, line[, batch])` lines through the k-space center and splits each at `center_index` into two
  spokes (forward half at the line's angle, backward half reversed at angle + pi), keeping
  `min(center + 1, readout - center)` samples. Angles must be multiples of `pi / L`, each once modulo pi,
  in any order; anything else (golden angle) raises `NonUniformAnglesError(ValueError)`. Returns
  `RadialKSpace(values, radius)` (frozen, `eq=False`; `radius = n_radial * 2 pi / readout` radians per
  pixel of the readout's inverse DFT), with `save`/`load` to `.npz` (`allow_pickle=False`).
  `radial_lines_to_points` (same arguments, any angles) returns `RadialPoints(values, layout:
  PolarPoints)`: spoke `l` the forward half, `L + l` the backward, angles wrapped to `[-pi, pi)`,
  radii `k * 2 pi / readout`; a `NufftPlan`'s input (golden-angle Gaussian 1.2e-2).
  Readers' `read_points`/public `select_radial_points` share `read`'s selection (`_selected_lines`).
- **Readers** (`_base.py`): `BaseRadialReader`, classmethod-only like the DHT strategies, with four hooks
  on **arrays, never files** (`_axis_sizes(shape)`, `_select_lines(values, *, index)`, `_line_angles`,
  `_center_index`) and template methods `selectable_axes(values)`/`read(values, *, selection)`. A
  *selection* maps each selectable axis to an index or `None` (keep whole); omitted axes take index 0;
  kept axes are flattened in C order into the one batch axis. The selection is applied in
  `_select_lines`, before the real/imaginary parts are joined. `RadialLineLayoutError(ValueError)` for
  arrays in the wrong layout.
- **Layouts**: `RadialLineLayout` enum + `_READERS` dict in `__init__.py` (`DHTImplementation`'s pattern);
  public `selectable_axes(values, *, layout)` and `select_radial_kspace(values, *, layout, selection)`.
  **Naming rule: a member names the array's axes in order, never a dataset, scanner, file format or
  "acquisition"** -- the same layout reads measured and generated data, from any file, alike; provenance
  goes in docstrings. One layout so far, `SLICE_PHASE_READOUT_LINE_COIL_COMPLEX`
  (`SlicePhaseReadoutLineCoilComplexReader` in `_slice_phase_readout_line_coil_complex.py`): a real
  `(slices, phases, readout, lines, coils, 2)` array (complex raises), selectable `slice`/`phase`/`coil`,
  line `l` at `l * pi / L` and center `readout // 2`. The MD-CNN dataset is stored in it (MATLAB variable
  `data`); its angles/center are measured, not documented by the dataset, and its orientation (mirror) is
  undetermined.
- **Files** (`_files.py`, layout-free): `ARRAY_FILE_SUFFIXES` (`.npy`, `.npz`, `.mat`);
  `holds_several_arrays(path)` (suffix only: `.npz`/`.mat`); `stored_arrays(path)` lists a multi-array
  file's numeric arrays and shapes from headers only (`np.lib.format` header of each `.npz` member,
  `scipy.io.whosmat`; structs/cells/text dropped; `ValueError` for `.npy` or none numeric);
  `load_stored_array(path, *, name=None)` (`name` required for `.npz`/`.mat`, forbidden for `.npy`;
  unreadable files, MATLAB 7.3 included, and non-numeric arrays become `ValueError`).
- Tests: `tests/acquisition/` (`test_kspace.py` analytic k-space, `test_readers.py` on the fixture and
  synthetic arrays, `test_files.py` the file layer -- the same array from all three formats converts
  alike). `np.testing.assert_array_equal` takes its arrays positionally there.

## Architecture: test samples (`src/pypft/samples/`)

Measured samples too large for the repository and the wheel are downloaded, never committed. `Sample`
(an `Enum` whose value is the output file name) maps through the private `_RECIPES` dict to a `_Recipe`:
a `RemoteFile(url, filename, md5)` source plus `make(source, output)`, which writes the sample from the
downloaded source. Adding a sample = a `Sample` member, its recipe (its cutting code in its own private
module, like `_md_cnn.py`), and a `.gitignore` line; `tests/test_samples.py::test_every_sample_has_a_recipe`
pins the registry's completeness.

- `download_file(remote, *, directory)` streams to `<name>.part`, checks the publisher's MD5
  (`ChecksumError(ValueError)` otherwise) and renames only on a match; a cached file with the right MD5 is
  reused. It sends `User-Agent: pypft` (`USER_AGENT`): Harvard Dataverse answers urllib's default with 403.
- `fetch_sample(sample, *, directory, cache_directory=None, overwrite=False)` returns an existing sample
  untouched unless `overwrite`; without `cache_directory` the source goes to a `TemporaryDirectory` and is
  deleted. The sample is written as `<stem>.part<suffix>` (scipy's `savemat` appends `.mat` to other
  names) and renamed when complete.
- `MD_CNN_EXCERPT` (`_md_cnn.py`): Dataverse file `doi:10.7910/DVN/CI3WB6/XS8ZVS`
  (`P01_slc1_phs25_lins196_cols832_cha16.mat`, 233 MB, MD5 `e1a7ff0a...`), cut by `make_excerpt` to the
  first slice and phase, the central 416 readout samples (center at 208), the four strongest coils (14, 5,
  10, 13 sorted), float32, compressed (1.9 MB), in the dataset's own 6-D layout.
- Tests never touch the network: they download local files through `file://` URLs and monkeypatch
  `_RECIPES` to a synthetic dataset file. Tests for this package live in `tests/test_samples.py`, not
  `tests/samples/`, which is the fixture data directory.

## Architecture: the explicit PFT kernel oracle (`tests/oracles/bessel_zero_kernel.py`)

`kernel_matrix(grid, *, direction)` builds the PFT's combined `E^{-}`/`E^{+}` operator directly from Yao &
Baddour's own definition (PeerJ CS Part II, Eqs. 1-3) — one `(n_radial, n_radial)` DHT kernel per harmonic
(via `NaiveDHT._bessel_kernel`, not `pypft.dht`'s cached entry points, to stay independent of the code under
test) Kronecker-multiplied against that harmonic's `(n_angular, n_angular)` angular phase factor and summed.
Applying the resulting `(n_radial*n_angular, n_radial*n_angular)` matrix to a raveled input and reshaping
reproduces `kspace_from_image`/`image_from_kspace` and every `PFTImplementation` of `scaled_hankel` exactly
(`tests/oracles/test_bessel_zero_kernel.py`) — a **stronger** check than the
Gaussian oracle above, since it certifies the FFT-plus-per-harmonic-Hankel composition against the paper's
direct definition rather than only against a known analytic answer. It lives in `tests/oracles/`, not `src/`:
building this matrix costs `O(n_angular * n_radial**2)` and touches all `O((n_radial*n_angular)**2)` of its
entries, so it exists purely as a from-scratch test oracle, never as a public entry point. Sign convention
matches `scaled_hankel` exactly, including its own `_harmonic_sign` — duplicated here rather than imported,
so a bug shared between the two modules cannot cancel itself out in the comparison.

`tests/bessel_zero/test_transform_properties.py` exercises the Mathematics 7(8):698 (Part I) operational rules this
kernel obeys — orthogonality (Eqs. 34, 37), the complex-exponential/delta pair (Eq. 43), the generalized
shift operator and its shift-modulation/modulation/convolution/multiplication consequences (Eqs. 46-71,
built from `kernel_matrix` columns exactly as `tests/dht/test_kernel_properties.py` builds them from the raw
DHT kernel — see below), and the non-symmetric-kernel generalized Parseval relationship (Eqs. 80, 87-88,
using a "starred" conjugate built from the *opposite*-direction kernel, since the plain conjugate only
preserves the inner product for the *symmetric* kernel choice this package does not implement anywhere).
Properties about the transform itself rather than the kernel alone — rotation equivariance (Eq. 75),
linearity, the harmonic-0/DC term, and a real signal's own harmonic spectrum having a twisted conjugate
symmetry (`F_{-n} = (-1)^n * conj(F_n)`, not plain conjugate symmetry, because of `scaled_hankel`'s own
negative-order sign) — are tested directly against `kspace_from_image`/`image_from_kspace` instead, since that is both
simpler and closer to how a caller would actually observe them.

## Architecture: visualization (`src/pypft/viz.py`)

`Axes`/`Figure`-based figures for a `pypft.bessel_zero.BaseSignal`. `plot_signal`/`render_cartesian`
never write to disk, and `trace_kspace_from_image`/`trace_image_from_kspace` don't either on their own —
only `PFTTrace.save` does, and only when a caller calls it explicitly. Key points:

- **`plot_signal(signal, ax=None)` renders every domain the same way — a gamma-enhanced magnitude
  and a phase map**, unconditionally, with no domain-based dispatch
  (`matplotlib.colors.PowerNorm`, never a hand-rolled `** gamma`, so the colorbar's own tick values stay
  meaningful). Every `PolarDomain` member is treated as complex-valued: `SPATIAL_HARMONIC` is an angular
  DFT's own coefficients, generically complex even when the space-domain signal being transformed is real
  (a DFT of real input is only symmetric, not real, in general); `SPATIAL_ANGULAR` can likewise carry a
  non-trivial phase after a full forward-then-inverse round trip. Since
  every domain takes the same path, `plot_signal` always returns `tuple[Axes, Axes]`, and there is no
  `_plot_complex_signal`/`_plot_magnitude_signal` helper split, since there is no dispatch for such a
  helper to support.
  `plot_signal` still type-validates a given `ax` as a 2-tuple *before* unpacking it into
  `(magnitude_ax, phase_ax)` — an unguarded unpack would raise `ValueError` instead of `TypeError` on a
  wrong-length `ax`, breaking `plot_signal`'s own documented type-validation contract. `BaseSignal.plot()`
  is a thin delegate to this function, using a **function-local** import of `pypft.viz` (`domains.py`
  cannot import it at module level: `pypft.viz` itself imports `PolarDomain`/`BaseSignal` from `pypft.bessel_zero.domains`,
  so a top-level import would be circular).
- **`_magnitude_cmap(domain)` grayscales `SPATIAL_ANGULAR`'s own magnitude specifically**, everywhere a
  magnitude is drawn (`plot_signal`, `render_cartesian`) — a
  `SPATIAL_ANGULAR` magnitude is literally a photographic image (`pypft.bessel_zero.sample_cartesian`'s own image
  argument), unlike every other domain's more abstract Fourier/harmonic-coefficient magnitude, which stays
  at `matplotlib`'s own default colormap (`cmap=None`, resolved by each `imshow` call). Phase panels are
  never affected by domain — `cmap="twilight"` (a cyclic colormap, correct for any wrapped `[-pi, pi]`
  quantity regardless of domain) is unconditional, and so is its color *range*: `_PHASE_VMIN`/`_PHASE_VMAX`
  (`-np.pi`/`np.pi`) are always passed explicitly to every phase `imshow` call — see below for why.
- **Every phase `imshow` call pins `vmin`/`vmax` to `[-pi, pi]` explicitly**, rather than leaving the range
  to `matplotlib`'s own auto-scaling — see `DESIGN_NOTES.md`, "Visualization: phase color range is pinned
  to `[-pi, pi]`," for why (a degenerate-`Normalize` failure mode for any exactly-constant phase, e.g. a
  real-valued `SPATIAL_ANGULAR` signal). `tests/bessel_zero/test_viz.py::test_plot_signal_phase_color_range_is_fixed_for_constant_phase`
  pins this down: `phase_ax.images[0].get_clim() == (-np.pi, np.pi)` must hold for a real-valued signal.
- **`render_cartesian(signal, *, height, width, ax=None)`** is the display-only counterpart for the two
  non-harmonic domains specifically (`SPATIAL_ANGULAR`/`FREQUENCY_ANGULAR`, `_PHYSICAL_ANGLE_DOMAINS` — the two
  whose angular axis is a physical angle, not a harmonic order): it interpolates `BesselZeroGrid.r`/`.theta`'s own non-uniform sample points onto
  an ordinary Cartesian pixel grid via `scipy.interpolate.griddata`. This is an **approximation for display
  only** — its output must never be fed back into `kspace_from_image`/`image_from_kspace`, unlike
  `pypft.bessel_zero.sample_cartesian`'s own exact, order-dependent sampling. **`grid.theta` must be negated before
  use here** (`y = -grid.r * np.sin(grid.theta)`, not a bare `sin`) — see `DESIGN_NOTES.md`,
  "Visualization: `render_cartesian`'s `grid.theta` must be negated," for why.
  `tests/bessel_zero/test_viz.py::test_render_signal_orientation_matches_image_convention` pins this down: a bright
  wedge at `theta=+pi/2` must render in the physical lower half.
- **`trace_kspace_from_image`/`trace_image_from_kspace`** walk the same `pypft.bessel_zero.BaseSignal` chain
  `kspace_from_image`/`image_from_kspace` are built on (rather than duplicating the pipeline), so their `values` are
  identical to calling `kspace_from_image`/`image_from_kspace` directly. They return a `PFTTrace` (frozen dataclass:
  `values`, `signals` — all 4 domains visited, in order — `figures`, and `figure_labels`), **always the same
  type regardless of** `visualize_steps`/`visualize_pipeline` — a value-dependent
  return type is a `pyright` defect, which is why tracing is a separate entry point rather than a
  `visualize=`/`record=` flag on `kspace_from_image`/`image_from_kspace` themselves. `visualize_steps` builds one figure
  per domain (4), each rendered via `plot_signal`; `visualize_pipeline` builds one holistic mosaic figure
  (two panels per domain, via `plt.subplots` with a computed `ncols`, each panel likewise rendered via
  `plot_signal`). There is deliberately no option to render a traced
  panel as a Cartesian circle instead of the ordinary polar-index table, to keep this module's surface
  area proportional to its value: `render_cartesian` (above) remains the one function for rendering a
  polar signal as a Cartesian circle, called directly by a caller who wants one, e.g. on `trace.signals[0]`/
  `trace.signals[-1]`.
- **`PFTTrace.figures`/`figure_labels` and `filterwarnings = ["error"]`**: `figures: tuple[Figure, ...] =
  field(default=(), compare=False, repr=False)` (a `Figure` is neither comparable nor usefully
  representable) plus a `PFTTrace.close()` method are both required because matplotlib's own "more than 20
  figures have been opened" `RuntimeWarning` becomes a **test failure** under this project's
  `filterwarnings = ["error"]`. Tests must assert `plt.get_fignums()` actually returns to its prior length
  after `close()`, not just that the return types are right. `figure_labels` is a same-length, parallel
  tuple of names (`"step_<system>_<member>"`, e.g. `"step_polar_spatial_angular"`, the system taken from
  the enum's class name by `viz._domain_label`, and `"pipeline"`) `PFTTrace.__post_init__` validates against `figures`' own
  length — what `PFTTrace.save(directory)` names each `"<index>_<label>.png"` file after. `save` is the
  **one** explicit, opt-in place this module ever writes to disk: never called
  implicitly by tracing itself, and it creates `directory` (`Path.mkdir(parents=True, exist_ok=True)`) after
  validating it with the shared `PathValidator`.
- **Cross-module RST type references must be fully qualified.** A docstring's `:type:`/`:rtype:` field
  naming a type defined in *another* module (e.g. `pypft.bessel_zero.BaseSignal`, `pypft.bessel_zero.BesselZeroGrid`) must
  spell out the dotted path, not the bare class name — `sphinx-build -W` raises a `more than one target
  found for cross-reference` (`ref.python`) warning otherwise, since both the bare name (re-exported at
  `pypft.<Name>`) and the fully-qualified original resolve as candidates. A module documenting its *own*
  type (e.g. `pypft.bessel_zero.grid`'s own docstrings naming `BesselZeroGrid`) stays bare, since Sphinx resolves an
  unqualified reference to the current module first. `transform.py`'s existing `:type grid:
  pypft.bessel_zero.BesselZeroGrid` already followed this; `viz.py` is what makes the rule explicit.
- **`tests/conftest.py` forces the `Agg` backend** (`matplotlib.use("Agg")`) before any test imports
  `matplotlib.pyplot` — every CI OS is headless, so an interactive backend (e.g. `TkAgg`) fails outright.
  This only matters for plain `pytest` collection: a notebook executed via `nbmake` runs under a real
  Jupyter/`ipykernel` kernel, which usually defaults to the inline backend; every notebook still starts its
  first code cell with `%matplotlib inline` for viewers whose kernel defaults differently (enforced by
  `tests/test_notebook_style.py`).

## Notebook citations and `CITATION.cff`

There is no citation code in `src/`. A tutorial notebook cites a paper with a numbered in-text link,
`[[1]](#ref-1) (Eq. 41)` -- equation/figure/appendix locators always in parentheses *outside* the link,
never a bare "Eq. 21" -- to an entry of its own final Markdown cell, headed `## References`, whose entries
read `1. <a id="ref-1"></a> N. Baddour, "...," ... [doi:...](https://doi.org/...)`. Numbering is per
notebook, `1..K` in first-citation order. Nothing executes, so it renders unexecuted. Verified: links jump in
JupyterLab (which stores the anchor as `data-jupyter-id` and resolves `#ref-k` against it) and in the
Sphinx build; on GitHub (not checked live) the links may not jump, since GitHub rewrites `id`s. `tests/test_notebook_citations.py` checks, per notebook: every `](#ref-k)` link has its anchor,
every entry is cited, contiguous first-citation numbering (list number == anchor number == link text),
the References cell is the final cell of a citing notebook (and absent otherwise), every locator is paired
with a citation, no author-year `[Baddour2019a]` labels or `bibliography(`/`pypft.references` remain, and
every entry's DOI is listed under `references:` in the root `CITATION.cff`.

`CITATION.cff` (CFF 1.2.0, validated with `uvx cffconvert --validate`) is how PyPFT itself is cited
(GitHub's "Cite this repository" button) and is the canonical list of cited papers: every notebook
References entry's DOI must appear under its `references:` (the entry text itself is copied, not checked); README's "Citing" section points at it. Author is `alias: GhDamghani`, matching `pyproject.toml`.
MyST cannot see raw-HTML anchors, so `docs/conf.py` sets `nitpick_ignore_regex = [("myst", r"ref-\d+")]`
to silence exactly those `myst.xref_missing` warnings under `-W` -- see `DESIGN_NOTES.md`, "Notebooks:
citations link to raw-HTML anchors in a References cell."

## Architecture: the discrete Hankel transform (`src/pypft/dht/`)

Implements the DHT as a transform in its own right (not a discretized integral), following N. Baddour,
"The Discrete Hankel Transform" (2019, `.local_files/sources/baddour2019.md`) — read that source before
changing any of the kernel math. Key points:

- **Kernel choice**: the transform uses Baddour's `Y^{nN}` formulation (paper's Eq. 39), not the
  alternative symmetric `T^{nN}` formulation (Eq. 44) — see `DESIGN_NOTES.md`, "DHT: kernel formulation is
  `Y^{nN}`, not the symmetric `T^{nN}`," for why; `tests/dht/test_gaussian.py` and
  `src/pypft/dht/_base.py`'s module docstring carry the same rationale.
- **Strategy pattern**: `src/pypft/dht/_base.py`'s `BaseDHT` defines two overridable hooks —
  `_bessel_kernel(n, size)` (computing the Bessel-valued kernel) and `_apply(kernel, vector)` (applying it
  to a signal) — matching the two independent optimization axes of the transform. `forward`/`inverse` are
  template methods built on top of those hooks and never need overriding. All methods are
  classmethods/staticmethods; a DHT implementation is never instantiated (mirrors the validators' stateless
  convention). A third template method, `_apply_along_axis`, generalizes `_apply` to an arbitrary `axis` of
  an N-D array by moving that axis to `-2` (not `0`) before delegating to `_apply` and moving it back
  after — `-2` is load-bearing because `numpy.matmul` (which every `_apply` is built on) treats only the
  *last two* dimensions as the matrix and broadcasts over every leading dimension, so a trailing batch axis
  is only mishandled if the target axis is moved to `0` instead. `forward`/`inverse` take a keyword-only
  `axis: int = -1`.
- **Implementations**, each overriding one hook of the class above it: `_naive.NaiveDHT` (direct
  `scipy.special.jv` calls, `moveaxis`+`matmul`) → `_cached.CachedBesselDHT` (LRU-caches the kernel by
  `(n, size)`, bounded by `KERNEL_CACHE_MAXSIZE`, since it depends only on those two, never on the signal).
- **The kernel's Bessel values are always computed via a direct `jv()` call per order** — see
  `DESIGN_NOTES.md`, "DHT: the kernel's Bessel values must be computed directly, never via order
  recurrence," for why, including `DHT_ORDERS`' high-order coverage (16/32/64) and `dht_tolerance`'s
  order-dependent model.
- **Order-dependent tolerance:** even the correct kernel's self-inverse residual grows with order (an
  inherent discretization effect, not a bug) — from ~1.9e-9 at order 0 to ~1.1e-5 at order 64 (size 64). A
  flat tolerance is either too loose (hiding a regression) or too tight (rejecting the correct kernel above
  ~order 24), so order-sensitive assertions in `tests/dht/` use `tests/dht/tolerance.py`'s
  `dht_tolerance(order, size)` model instead of the flat `RTOL`/`ATOL` in `tests/dht/conftest.py`.
- **Negative-order relation and the shift/modulation/multiplication/convolution rules** (baddour2019.md's
  Transform Rules section) are exercised in `tests/dht/test_kernel_properties.py`. `Y^{(-n)N} = (-1)^n *
  Y^{nN}` is verified against a locally-defined `_general_bessel_kernel` (built for any integer `n`, unlike
  `BaseDHT._bessel_kernel`'s `n >= 0`-only contract) — neither `baddour2019.md` nor the Part I paper states
  this identity, so it is not attributed to either source; it follows independently from
  `J_{-n}(x) = (-1)^n * J_n(x)` (an exact Bessel identity for every `x`, not only at a zero). The four
  transform rules are all built from one `_generalized_shift(kernel, transform, k0) = kernel @
  (kernel[:, k0] * transform)` helper (Eq. 70: the shift of a signal is defined via *its own transform*,
  since the ordinary `f_{k-k0}` shift is unusable — the index can fall outside `[1, N-1]` and, unlike the
  DFT's exponential, the Bessel kernel does not wrap around); self-inverse `Y` makes the same helper
  direction-agnostic, serving both the shift-modulation (Eq. 76-77) and modulation-shift (Eq. 82) rules, and
  the convolution (Eq. 83-86) and multiplication (Eq. 89-92) rules built on top of it.
- **Selection**: `DHTImplementation` (an `Enum`) maps to these two classes via the `_IMPLEMENTATIONS` dict
  in `src/pypft/dht/__init__.py`. `DEFAULT_IMPLEMENTATION` is a hardcoded module-level constant
  (`CACHED_BESSEL`), chosen by running `benchmarks/run_dht_benchmarks.py`: for repeated forward calls at a
  fixed order/size (the realistic usage pattern), `CACHED_BESSEL` is ~2800-3000x faster than `NAIVE` — re-run that
  script (it exports a timestamped Markdown report to `.local_files/benchmarks/results/`) before changing
  `DEFAULT_IMPLEMENTATION`.
- **Public API**: `hankel_transform`, `inverse_hankel_transform`, and `sample_points` in
  `src/pypft/dht/__init__.py` validate their arguments (via the `*Validator` classes above) and dispatch
  through `_IMPLEMENTATIONS`; internal `BaseDHT` subclass methods assume already-validated input.

## Architecture: the angular discrete Fourier transform (`src/pypft/dft/`)

The centered angular DFT/IDFT that sits between PyPFT's stored, centered-angular arrays and the DHT's
per-harmonic processing — internal plumbing (no notebook; see the Notebooks section), exercised end-to-end
once `transform.py`'s PFT pipeline exists, and directly by `tests/dft/test_oracle.py` in the meantime. Same
strategy shape as `pypft.dht`:

- **Strategy pattern**: `src/pypft/dft/_base.py`'s `BaseDFT` defines two overridable hooks — `_forward`/
  `_inverse` — that call the raw, natural-order FFT/IFFT with no opinion on centering. The public
  `forward`/`inverse` template methods (not overridden) own the centered-angular convention themselves:
  they reorder to natural order, delegate to the hook, then reorder back to centered order, via
  `pypft.axes._center_angular`/`_uncenter_angular` — exactly the DHT's `_bessel_kernel`/`_apply` split,
  renamed for the DFT's single optimization axis (which FFT library computes the transform).
- **Implementations**: `_numpy.NumpyDFT` (`numpy.fft.fft`/`ifft`) and `_scipy.ScipyDFT` (`scipy.fft.fft`/
  `ifft`). `ScipyDFT`'s hooks return `cast(np.ndarray, ...)` — `scipy.fft`'s backend-dispatch decorator
  otherwise makes `pyright` infer a dispatch-machinery return type instead of the actual array.
- **Selection**: `DFTImplementation` maps to these two classes via `_IMPLEMENTATIONS` in
  `src/pypft/dft/__init__.py`. `DEFAULT_IMPLEMENTATION` is `NUMPY`, picked by
  `benchmarks/run_dft_benchmarks.py`'s repeated-forward-call scenario (essentially tied with `SCIPY` there,
  ~11.7us vs. ~12.1us). See `DESIGN_NOTES.md`, "DFT: `SCIPY_WORKERS` is not offered as a separate
  strategy," for why there is no `workers=-1` implementation, and the constant's own docstring and the
  benchmark report for the full numbers.
- **`harmonics(n_angular)`/`AngularParity`**: also live in `src/pypft/dft/__init__.py`, since this module
  owns the harmonic-range derivation. `harmonics` returns `-(n_angular // 2) .. n_angular - n_angular // 2
  - 1`, correct for either parity — there is deliberately **no `value_is_odd` validator**: an even angular
  sample count is fully valid, just with one asymmetry (below).
- **The even-`N2` Nyquist caveat**: for even `n_angular`, harmonic `-n_angular // 2` has no
  `+n_angular // 2` partner in `harmonics`' range, so a real-valued signal's usual conjugate symmetry
  (`X[-n] == conj(X[n])`) is one-sided at that one bin. Both `tests/dft/test_parity.py` (a direct
  conjugate-symmetry check) and `tests/dft/test_oracle.py` (reproducing the published PFT error figures at
  `N2=15/16/17`, composing this module with the existing DHT) exist specifically to keep this regression
  visible without waiting for the full PFT pipeline.

## Documentation (`docs/`)

A Sphinx skeleton (`furo` theme, `myst_nb` for notebooks, plain `autodoc` for the API reference — docstrings
are RST, not Google/NumPy style, so no napoleon extension is needed). Built with `sphinx-build -W docs
docs/_build` (warnings fail the build), part of the quality gate.

`notebooks/` is tracked at the repo root, not under `docs/`, so it can be shared as-is with `nbmake` (see
below). Sphinx requires toctree documents to live under its own source directory, so `docs/conf.py`
registers a `config-inited` hook that copies `notebooks/*.ipynb` into `docs/_notebooks/` before Sphinx reads
its sources; `docs/tutorials.rst`'s toctree globs `_notebooks/*`. This avoids a symlink (which needs
elevated privileges on Windows, one of CI's three platforms). `nb_execution_mode = "cache"` — the committed
notebooks carry no outputs, so the docs build executes them (~3 min cold; `.readthedocs.yaml`'s `pre_build`
downloads the MD-CNN sample for `09`). Each copy gets a hidden (`remove-cell`) first cell that `os.chdir`s
into `notebooks/`, so their `../tests/samples`/`../scripts` paths resolve. `myst_enable_extensions =
["dollarmath"]` is what makes notebook `$...$`/`$$...$$` math render in the docs at all (without it the
dollars show literally, with no build warning). Display math inside a list item needs a blank line and a
two-space indent before its `$$...$$` line, or the item's text and the math merge into one paragraph.

`docs/conf.py`'s `exclude_patterns` must list `"jupyter_execute"` and `".jupyter_cache"` (whose
`executed/*/base.ipynb` copies Sphinx otherwise reads as orphan documents on every rebuild that
reuses the cache) alongside `"_build"`: even with
notebook execution cached, `myst_nb`'s jupyter-cache machinery writes a `docs/jupyter_execute/` directory
directly under the *source* tree (not under `docs/_build/`) as a side effect of a second `sphinx-build -W`
run against an already-pickled environment. Without the exclude, Sphinx then discovers those `.ipynb`
files as new source documents outside any toctree on the next build and `-W` fails on the resulting
warning — reproducible with zero other changes, purely by running `sphinx-build -W docs docs/_build` twice
in a row. `docs/jupyter_execute/` is gitignored either way, so deleting it (along with `docs/_build/`,
`docs/_notebooks/`, `docs/.jupyter_cache/`) before a build is always safe if it ever reappears.

## Notebooks

`notebooks/` is tracked and executed in CI via `nbmake` (see the CI section above), in **series**
(decision P2: flat files, series prefixes): a shared series `00`-`04` for what every method uses, then
one series per method (`bz_01`... for the Bessel-zero method, `pp_01`... for the prolate method, `nu_01`...
for the NUFFT method), then `cmp_01`, comparing them. Each series assumes only the shared series and its own predecessors.
`docs/tutorials.rst` has one captioned, globbed toctree per series (`_notebooks/0*`, `_notebooks/bz_*`,
`_notebooks/pp_*`, `_notebooks/nu_*`, `_notebooks/cmp_*`),
so the prefix is the rendered order; `NOTEBOOK_PATHS` and the `docs/conf.py` copy hook stay
non-recursive.

Shared series:

- `00_installation_and_quickstart.ipynb` — math-first description of the PFT (rendered pipeline equation,
  radial MRI named only as an application), a `pip`-first install section (venv on macOS/Linux/PowerShell/
  cmd, `py -3.12 -m venv`, conda, `python -m pip`, editable install from a clone, one line for uv), the
  methods named as peers, and a commented Bessel-zero tour:
  `BesselZeroGrid(n_radial=1024, n_angular=31, R=120)` (silent under `check_adequacy`) →
  `sample_cartesian(...).T` → `kspace_from_image`/`image_from_kspace` → `render_signal`/`plot_signal`,
  ending with a linked list of both series.
- `01_polar_images_and_grids.ipynb` — sampling grids in general (Cartesian vs. uniform polar figure),
  PyPFT's angle convention stated directly (`atan2(y, x)` on image coordinates, `+x` toward `+y`, i.e.
  clockwise on screen), `cartesian_to_polar`/`polar_to_cartesian` round trip with an error map, and the
  angular-origin check visualized (wedge, polar image and angular profile with measured/predicted
  `axvline`s, then an `assert`). `polar_to_cartesian` returns exactly `0` outside the inscribed circle
  (its inverse `warpPolar` call passes `WARP_FILL_OUTLIERS`), so the notebook needs no masking.
- `02_angular_harmonics.ipynb` — `pypft.dft`: the harmonics of `N2` samples and the unpaired one of an
  even `N2` (`harmonics`, `angular_parity`), the centered order (`exp(3i theta)` lands on harmonic 3 with
  value `N2`), a five-petal image's harmonic energy via `cartesian_to_polar` + `angular_dft` along
  `PolarAxis.ANGULAR`, and the one-sided conjugate symmetry at the unpaired harmonic.
- `03_experimental_data.ipynb` — measured radial k-space: a lines-to-spokes figure, `stored_arrays`/
  `load_stored_array` then `selectable_axes`/`select_radial_kspace` on the committed MD-CNN excerpt as a
  single sample and as a coil batch, a log-magnitude plot of the uniform polar k-space (the asymmetric
  echo's zeros visible), `radial_lines_to_polar` on synthetic interleaved/golden-angle lines, and
  `RadialKSpace.save` to a `tempfile.mkdtemp` directory. No reconstruction: that is per method.
- `04_batches_and_plotting.ipynb` — written against the plan interface (`PolarFourierPlan`), with
  `BesselZeroPlan` as the method available: a batch built on `plan.image_layout.radii`, transformed in
  one call, the batch-axis-after-the-sample-axes `ValueError`, `np.moveaxis`, then `plot_polar` and
  `render_cartesian(values, layout=plan.kspace_layout, ...)` one sample at a time.

Bessel-zero series:

- `bz_01_sampling_grid.ipynb` — `BesselZeroGrid`: a same-spokes-different-radii overlay against a uniform
  grid, why `grid.r` is 2-D (one row per spoke, order `abs(p)`, the spoke-harmonic identification cited
  to Part I Eq. 18 / App. A.6), a row-equality matrix (only ±n rows coincide: Bourget/Siegel) and
  per-order spacing, the paper's scatter figures (clockwise `set_theta_direction(-1)`), a polar-pixel
  figure (annular-sector cells colored by area over a Cartesian pixel, `LogNorm` centered on 1, `y`
  down), the central gap (gap radius per harmonic and vs. `N1`, forward pointer to `bz_04` for
  `E_max`), the grid's angular axis (untwinned rows; harmonics themselves are `02`'s), `check_adequacy`,
  and `check_nyquist_adequacy` with Part II's Eqs. 20/21 rendered and a zeros-vs-order plot
  (`band_limit` 30 passes, 31 warns at `N1=384, R=40`), then "Uniform polar samples and the transform's
  grid": the three-part answer, radius of one index across spokes, spurious harmonics bar plot, the
  same uniform array fed as-is vs. through `resample_uniform_polar` (relative L2), and a 63-spoke
  `E_avg`-hides-it case.
- `bz_02_discrete_hankel_transform.ipynb` — continuous Hankel transform in the package's convention
  (`J_n(rho r)`, no `2*pi`; `rho` in radians per length unit, `rho_nk = j_nk / R`), its 2-D-FT origin
  (`2*pi * i**(-n)`), `R` and the sample points, the self-reciprocal `exp(-r^2/2)` Gaussian, the `Y^{nN}`
  matrix built in-notebook by a `dht_kernel(order, size)` helper (any integer order), self-inverse
  (approximate per Baddour's Eq. 37), delta pair, negative orders, the generalized shift (order-0 bump
  shifted to rings at `r_{0k0}`) and its four rules checked with the dimensionless `Y` transform.
- `bz_03_domains.ipynb` — the four domains as the map of the chain, an off-center Gaussian walked
  `to_spatial_harmonic().to_frequency_harmonic().to_frequency_angular()` with every intermediate drawn
  by `signal.plot(ax=...)`, illegal-move `AttributeError`, a step back, `to(domain)`, a batch walked with
  `BaseSignal.batch_axis`, then "Drawing signals": the maze fixture, `plot_signal`'s color scales (gamma
  0.3 `PowerNorm` vs. a linear scale, grayscale `SPATIAL_ANGULAR`, `twilight` phase pinned to
  `[-pi, pi]`), `trace_kspace_from_image`/`trace_image_from_kspace` with `visualize_steps`/
  `visualize_pipeline`, the `PFTTrace` fields, `PFTTrace.save` into a persistent `output_directory`
  (`tempfile.mkdtemp`) the reader is told to change, and `close()`.
- `bz_04_pft_and_ipft.ipynb` — `kspace_from_image`/`image_from_kspace` at Yao & Baddour's
  `N2=15, N1=383, R=40`, `plot_signal` + `render_signal` of `f`/`F`, dB error map (index table, frequency
  plane near the center, error vs. `rho`, histogram), the inverse figures, and an inadequate-grids
  section: `(382, 63)` fails `check_adequacy`, `(96, 15)` fails both checks (`band_limit=12`), warnings
  recorded with `warnings.catch_warnings(record=True)`; forward `E_avg` degrades while the round trip
  stays at rounding error; relative L2 reported beside every `E_avg`; an off-center-Gaussian section
  showing where the error sits; then "When the identification matters": when to use the exact path,
  and a pointer to the prolate method for uniform polar data. `bz_01`'s uniform-grid section points to
  it.
- `bz_05_pft_properties.ipynb` — builds `E^-`/`E^+` in-notebook from Part I's Eq. 32 (`pft_kernels`,
  dimensionless; `kspace_from_image = 2*pi*R**2 * E^-`, `image_from_kspace = E^+.T / (2*pi*R**2)`,
  checked by transforming an identity batch), then orthogonality, the non-unitarity figure, delta pair,
  generalized shift (a center bump shifted to a sample point), the four rules, starred-conjugate
  Parseval, rotation, linearity, zeroth harmonic, and the twisted conjugate symmetry
  `F_{-n} = (-1)^n conj(F_n)`.
- `bz_06_measured_kspace.ipynb` — the MD-CNN excerpt read as a coil batch (as in `03`), a
  `BesselZeroGrid(128, 98, R=208)` checked against the data radius, the exact path
  (`resample_uniform_polar_frequency` -> `image_from_kspace`, coil root-sum-of-squares) next to the
  prolate method (`ProlatePlan.from_kspace`, `object_radius=160`, `epsilon=1e-3`, `n_max` at the spokes'
  limit, ~12 s to build), which alone shows the anatomy.

Prolate series (all on `ProlatePlan`; every number below is printed by the notebook):

- `pp_01_prolates_and_zernike_radials.ipynb` — a Gauss-Jacobi rule for `u du`, orthonormal
  `zernike_radial`, `prolates(0, 40)` and their concentrations, `NAIVE` vs `TRIDIAGONAL` `|c mu|`, the
  Shannon count (401 vs `c^2/4 = 400`, per order the zero count to +-1), k-space orthonormality. Cites
  Slepian IV.
- `pp_02_prolate_plan.ipynb` — the white paper's off-center Gaussian on 64x128 out to 8 rad/unit, `R = 9`,
  `epsilon = 1e-6`, `n_max = 63`: the four maps, `A S = I`, `Pi` idempotent, closure, image on the grid
  and at pixels (~2e-14), `A' S' = I`, `H_5` built column by column (rank `K_5`), and the double
  orthogonality on the object disk via a harmonic-0 plan (`n_max=0`, `c = 40`). Cites Noll.
- `pp_03_choosing_radius_and_epsilon.ipynb` — closure against `R`, the sampling law and a ring sweep
  (the 24-ring `ValueError`), both warnings recorded, `maximum_space_bandwidth`/`minimum_spokes` for
  the cardiac geometry, `image_radius_factor`, the four-step recipe.
- `pp_04_prolate_properties.ipynb` — a DFT-counterpart table, then on a `c = 16` plan: inverses, one
  harmonic, linearity, rotation as a phase, reflection, twisted conjugate symmetry, discrete Parseval
  through the Gram matrices (and their `N1^-2` approach), DC and center values, the coefficient bound.
- `pp_05_measured_kspace.ipynb` — the MD-CNN batch at `R = 160` px, `epsilon = 1e-3` (warning
  recorded, ~14 s), the image, closure 0.095 per ring, then every 4th/14th spoke (0.13/0.37 against all
  392, ~23 s).
NUFFT series:

- `nu_01_operator_and_density.ipynb` — the operator on a `PixelGrid` (the white paper's Gaussian, 120x120
  pixels of 0.1, against the analytic k-space), `FINUFFT` vs `NAIVE` and the adjoint identity on 32x32,
  the three `DensityCompensation` weights against the radius, `PixelNyquistWarning` recorded.
- `nu_02_reconstruction.ipynb` — DC-NUDFT and LS-NUDFT with every density on the 40x128 Gaussian (1.1e-2,
  9.2e-7; `NufftConvergenceWarning` recorded), error maps, the MD-CNN coils' DC-NUDFT image
  (root-sum-of-squares, round trip 0.102), and 64 golden-angle lines through `radial_lines_to_points`.

- `cmp_01_comparing_methods.ipynb` — the Gaussian from 40x128 uniform samples: Bessel-zero 14x21 `R = 8`
  interpolated (0.78) vs prolate (3e-14) at the Bessel-zero image points; a which-method table (with DC-NUDFT/LS-NUDFT columns from `nu_02`); dropped
  spoke prediction at every 2nd line (prolate 0.099 vs periodic cubic spline 0.037, ~23 s).

Internal plumbing (the DHT's N-D generalization, the DFT's strategies) gets no notebook of its own.
Notebooks link to each other with plain Markdown links to the `.ipynb` file
(`[bz_01_sampling_grid](bz_01_sampling_grid.ipynb)`); `myst_nb` resolves them in the docs build, and a
link to a missing notebook fails `sphinx-build -W`. See "Notebook citations and `CITATION.cff`" above for
the citation format — `bz_01_sampling_grid`/`bz_04_pft_and_ipft` cite Yao & Baddour Part II;
`03_experimental_data` and `bz_06_measured_kspace` cite the MD-CNN dataset and its paper (both in
`CITATION.cff`); `bz_02_discrete_hankel_transform` cites Baddour's DHT chapter; `bz_05_pft_properties`
cites the Part I paper; `pp_01` cites Slepian's generalized prolates, `pp_02` Noll; `pp_05`, `nu_02` and `cmp_01`
cite the MD-CNN dataset and paper; `00`/`01`/`02`/`04`/`bz_03`/`pp_03`/`pp_04`/`nu_01` cite nothing.

**Notebook style lints** (`CONTRIBUTING.md`, "Notebook style"): `tests/test_notebook_style.py` (no
hard-wrapped Markdown — two consecutive prose lines, or a list item followed by a prose line, fail; no
backticked span containing `^` or `_{`; a figure-drawing notebook's first code cell starts, after comments,
with `%matplotlib inline`) and `tests/test_no_backend_mentions.py` (no `cv2`/`cv`/`cv_`/
`OpenCV`/`warpPolar`/`remap` in any cell; also scans `README.md`, `CONTRIBUTING.md`, `docs/*.rst`, but
**never `src/` docstrings** — the developer's call; the `opencv-python-headless` distribution name is
exempt) apply to every notebook under `notebooks/` (`NOTEBOOK_PATHS` in `tests/conftest.py`, a glob). Rewritten notebooks also comment every
code-cell step, pass arguments by keyword (`ax.imshow(X=...)`, `np.max(a=...)`), label both axes of every plot showing a quantity, and use
American spelling (`center`, `toward`).

## Conventions (from `CONTRIBUTING.md`)

- **Constant extraction**: extract constants as much as possible — module-level constants go at the top of
  the module; anything shared more broadly goes at whatever level actually shares it.
- **Errors/warnings**: raise exceptions for invalid state — prefer purpose-built subclasses of builtin
  exceptions (e.g. `Val1ValueError(ValueError)`) over generic ones when callers need to distinguish cases;
  use the `warnings` module (not silent fallback) when degrading gracefully instead of raising.
- **Type annotations**: required on all function signatures, with input validation via the
  `*Validator` classes above.
- **Keyword arguments**: pass arguments by keyword at every call site where the callee's signature allows
  it — PyPFT's own API as well as third-party calls (`numpy`/`scipy`/`cv2`/etc.) — e.g.
  `BesselZeroGrid(n_radial=383, n_angular=15, R=40.0)`, not `BesselZeroGrid(383, 15, 40.0)`. Exempt only where the
  callee itself forces positional-only arguments (e.g. some NumPy/SciPy C-extension entry points).
- **Docstrings**: reStructuredText (PEP 287 / Sphinx `:param:`/`:type:`/`:raises:` style), not
  Google/NumPy style — see any method in `validators.py` for the pattern. Avoid Sphinx cross-reference
  roles (`:class:`/`:func:`/`:meth:`/`:data:`) — flake8's RST checker doesn't recognize them; use plain
  double-backtick literals (`` ``Name`` ``) instead, per the existing files. This also matters for
  `sphinx-build -W`: a module docstring written as plain indented prose rather than valid RST (inconsistent
  bullet-list indentation, missing blank lines around nested lists) raises docutils errors that `-W`
  escalates to build failures, even though `flake8-rst-docstrings` may not catch every case in isolation.
- **No historical narration**: docstrings, comments, and notebooks describe the current design and its
  rationale only — never "used to be," "no longer," "was removed/replaced," "an earlier revision," or
  similar before/after framing. `git log`/`git blame` is the record of what changed; source-level prose is
  not a changelog.
- **No explanations targeted at the Claude user, anywhere in the repo except this file**: source code, tests, and notebooks
  read as ordinary documentation for a human engineer — never as notes addressed to an AI coding assistant
  (bug-hunting narratives like "found by actually looking at a rendered image," process commentary like
  "written to fail without the fix," or any other meta-commentary about how or why a change was made). A
  general technical explanation with lasting value (a numerical-instability warning, a design-choice
  rationale) belongs in `DESIGN_NOTES.md` at the repo root, referenced by file and section from the code it
  explains — not inlined. A one-off changelog-style note needed only while actively working belongs in a
  scratch file under `.local_files/` (gitignored), never committed into tracked source.
- **Markdown tables are always prettified**: every pipe table in a tracked `.md` file has its cells
  padded to the column's widest cell and its delimiter row dashed to the same width (`:` markers kept),
  the format of the `darkriszty.markdown-table-prettify` VS Code extension. `python
  scripts/prettify_markdown_tables.py [--check] [paths]` (stdlib only; defaults to every tracked
  `.md`) does it; the `prettify-markdown-tables` pre-commit hook runs it. Tables inside code fences and notebook Markdown cells
  are not touched. Write or edit a table, then run the script before committing.
- **Line length**: 88 chars everywhere — `pyproject.toml`'s `[tool.black]`/`[tool.flake8]`, `README.md`,
  and `.vscode/settings.json` (editor rulers, `rewrap.wrappingColumn`) all agree.
- **Code-sectioning comments**: `# ` + repeated character to fill the line width — `=` for a top-level
  section, `-` for a subsection, `*`/`.` for the same one indent level in. Snippets: `@ section`,
  `@ subsection`, `@ isection`, `@ isubsection` in `.vscode/helpers.code-snippets`.

## Commit messages

The style is the one `git log` already shows (e.g. `Add a terminal interface for transforming files`,
`Read uniform polar k-space on the exact and ring inverse paths`). It applies to every commit and to every
commit plan suggested for this repo, and **overrides any general commit-message guidance or skill that
asks for type prefixes** (`fix - `/`enh - `/`cos - `, Conventional Commits' `feat:`/`fix:`, Keep a
Changelog sections):

- **Subject**: one line, imperative mood, starting with a capitalized verb (`Add`, `Fix`, `Read`,
  `Document`, `Rename`, `Remove`, ...), no prefix or scope tag, no trailing period, at most 72 characters.
  It names what the commit does to the project, in the project's own vocabulary (`Sample the maze on each
  harmonic's own rings for the ring route`), not which files it touched.
- **Co-author**: a commit an LLM agent made always ends with a `Co-Authored-By:` trailer
  naming that agent (`AGENTS.md`); the trailer is not a body and is never omitted.
- **Body**: optional, and usually absent. When the subject cannot carry a non-obvious reason or a caveat,
  add a blank line and then wrapped prose (72 characters per line) saying why, not restating the diff.
- **One topic per commit.** Code, its tests, and the notebook cells that call it land together, so every
  commit passes the quality gate; prose-only documentation of that change may follow in its own
  `Document ...` commit.
- **Version bumps** are their own commit, `Bump version to X.Y.Z`, touching only the version.
- A merge commit keeps GitHub's generated `Merge pull request #N from ...` subject.

## Benchmarking

`benchmarks/` (tracked) holds `bench_dht.py`/`bench_dft.py`/`bench_pft.py` (pytest-benchmark test functions
comparing the DHT/DFT/PFT-batching implementations, respectively) and `run_dht_benchmarks.py`/
`run_dft_benchmarks.py`/`run_pft_benchmarks.py` (run them and export a sorted Markdown report each); see the
DHT/DFT/PFT architecture sections above for how their results drove each subsystem's own
`DEFAULT_IMPLEMENTATION`/`DEFAULT_PFT_IMPLEMENTATION`.

**A benchmark result never justifies deleting an implementation.** If a strategy measures slower than its siblings, say so in the relevant
`DEFAULT_*_IMPLEMENTATION`/benchmark docstring and *suggest* removing it in the phase/PR report; do not
delete the module, the enum member, or its `[project]` dependency (e.g. `numba`) unilaterally. Removing a
working implementation is the developer's call to make, not an automatic consequence of a slow number.

## Local, gitignored data

`.local_files/` (gitignored) holds local scratch/reference material for development, not part of the
package or test suite.

**Long local documents are split, one file per section, behind an index** (to save tokens: read
the index, then only the sections the task needs). A plan or working document that grows past
about 20 KB keeps its name as a short index (preamble plus a linked list of sections with their
subsection titles) and moves each `## N. Title` section to `<folder>/NN-<slug>.md`, so `§N`
references keep working; examples: `plan/README.md` → `plan/sections/`, `ppft_slides/PLAN.md` →
`ppft_slides/plan/`. `python .local_files/scripts/split_markdown.py SOURCE OUTDIR INDEX` does the
split. Edit a section in its own file; add a section as a new file plus an index line, never by
inlining it back into the index. The white paper (`prolate_pft/`, a Quarto book: `source/` ->
`sections/`) follows the same idea with its own build. Reference papers under `sources/` stay whole.

`.local_files/README.md` is the folder's index (read it first); superseded plans and slide
backups live under `archive/`, working notes the plan cites under `notes/`.

Contents:

- `sources/` — reference papers on the DHT, the polar-coordinate DFT/PFT, and Bessel functions (Baddour
  2019's DHT book chapter and Mathematics Part I paper, Yao & Baddour's PeerJ CS Part II paper and its
  supplementary appendix, `bessel_properties.md`, a distillation of Bessel-function recurrence/derivative
  relations — retained for reference even though nothing in `src/` currently derives a kernel via Bessel
  recurrence (see `DESIGN_NOTES.md`, "DHT: the kernel's Bessel values must be computed directly, never via
  order recurrence") — and `pft_properties.md`, an
  equation-level distillation of both papers' operational rules, mirroring `bessel_properties.md`'s own
  style). These are the sources the notebooks' References cells and `CITATION.cff` cite.
- `benchmarks/results/` — timestamped Markdown reports generated by `benchmarks/run_dht_benchmarks.py`/
  `run_dft_benchmarks.py`/`run_pft_benchmarks.py` (gitignored since they're generated artifacts, not
  source, even though the scripts that produce them are tracked in the top-level `benchmarks/` directory).
