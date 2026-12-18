"""Write the regression fixtures under ``tests/regression/``.

A regression fixture stores a reference that costs more to compute than the test
that uses it: an oracle's output, a measured error, a fit point. Each family has a
``compute_*`` function here, the only code that produces its values, and one JSON
file holding the inputs, the ``pypft`` version that produced it and the values.
Fast tests compare the current code against the stored values on a small input;
one slow test per family calls the same ``compute_*`` function and must match the
stored file.

Run it only when the mathematics deliberately changes, and commit the regenerated
files on their own so their diff is reviewed::

    uv run python scripts/make_regression_fixtures.py [--check] [--family NAME ...]

``--check`` recomputes and compares without writing, exiting 1 on any mismatch.
Every family is deterministic: inputs are fixed or drawn from a seeded generator.
"""

import argparse
import importlib.metadata
import json
import sys
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    # The kernel oracle and the Gaussian pair live in the ``tests`` package.
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image  # noqa: E402

from pypft.acquisition import (  # noqa: E402
    RadialLineLayout,
    load_stored_array,
    select_radial_kspace,
)
from pypft.bessel_zero.grid import BesselZeroGrid  # noqa: E402
from pypft.bessel_zero.plan import BesselZeroPlan  # noqa: E402
from pypft.bessel_zero.resample import resample_uniform_polar  # noqa: E402
from pypft.bessel_zero.transform import Direction  # noqa: E402
from pypft.methods import PixelGrid, UniformPolarGrid  # noqa: E402
from pypft.nufft import (  # noqa: E402
    DensityCompensation,
    NufftInverse,
    NufftPlan,
    kspace_points,
)
from pypft.prolate import (  # noqa: E402
    ProlateAdequacyWarning,
    ProlatePlan,
    ProlateSpectrum,
)
from tests.fixtures import gaussian_F, gaussian_f  # noqa: E402
from tests.oracles.bessel_zero_kernel import kernel_matrix  # noqa: E402
from tests.oracles.ppft_brute_force import image_by_quadrature  # noqa: E402
from tests.oracles.prolate_nystrom import singular_values  # noqa: E402

DESCRIPTION = "Write the regression fixtures under tests/regression/."
FIXTURE_DIRECTORY = REPO_ROOT / "tests" / "regression"
SAMPLES_DIRECTORY = REPO_ROOT / "tests" / "samples"

#: Tolerances between a stored number and its recomputation. Recomputation on the
#: same code differs only by BLAS/FFT rounding between machines.
RECOMPUTE_RTOL = 1e-9
RECOMPUTE_ATOL = 1e-9
#: The NUFFT families' relative tolerance: ``finufft`` spreads on several threads,
#: so its sums differ in the last bits from run to run, and the least-squares
#: inverse's conjugate gradients on an ill-conditioned system amplify that to
#: about ``1e-3`` relative in its error.
NUFFT_RECOMPUTE_RTOL = 1e-2

# ======================================================================================
# Families
# ======================================================================================

# --------------------------------------------------------------------------------------
# Forward PFT of the Gaussian pair: average and maximum dB error per grid
# --------------------------------------------------------------------------------------

#: ``R`` of Yao & Baddour Part II's Gaussian example.
FORWARD_ERRORS_R = 40.0
#: ``(n_angular, n_radial)`` grids; ``n_radial`` is Baddour's ``N1 - 1``.
FORWARD_ERRORS_GRIDS = (
    (15, 382),
    (16, 382),
    (17, 382),
    (15, 766),
    (32, 382),
    (32, 766),
    (64, 382),
    (64, 766),
)


def forward_error_db(*, n_angular: int, n_radial: int) -> tuple[float, float]:
    """Compute the forward-PFT dB error of the Gaussian pair on one grid.

    :param n_angular: The number of angular samples.
    :type n_angular: int
    :param n_radial: The number of radial samples.
    :type n_radial: int
    :returns: The average and maximum dB error against the analytic transform.
    :rtype: tuple[float, float]

    """
    grid = BesselZeroGrid(n_radial=n_radial, n_angular=n_angular, R=FORWARD_ERRORS_R)
    computed = BesselZeroPlan(grid=grid).kspace_from_image(values=gaussian_f(grid.r.T))
    expected = gaussian_F(grid.rho.T)
    error_db = 20 * np.log10(np.abs(expected - computed) / np.max(np.abs(computed)))
    return float(np.mean(error_db)), float(np.max(error_db))


def compute_forward_errors() -> dict[str, Any]:
    """Measure the dB errors of every grid in ``FORWARD_ERRORS_GRIDS``.

    :returns: The family's inputs and values.
    :rtype: dict[str, Any]

    """
    rows = []
    for n_angular, n_radial in FORWARD_ERRORS_GRIDS:
        average_db, max_db = forward_error_db(n_angular=n_angular, n_radial=n_radial)
        rows.append(
            {
                "n_angular": n_angular,
                "n_radial": n_radial,
                "average_db": average_db,
                "max_db": max_db,
            }
        )
    return {"inputs": {"R": FORWARD_ERRORS_R}, "values": rows}


# --------------------------------------------------------------------------------------
# The explicit kernel oracle applied to a seeded input
# --------------------------------------------------------------------------------------

#: The oracle's grid: larger than its exhaustive test cases, still a fraction of a
#: second to build.
KERNEL_ORACLE_GRID = {"n_radial": 32, "n_angular": 12, "R": 6.0}
KERNEL_ORACLE_SEED = 0


def kernel_oracle_input() -> np.ndarray:
    """Draw the complex ``(radial, angular)`` input of the kernel-oracle family.

    :returns: The seeded input.
    :rtype: numpy.ndarray

    """
    rng = np.random.default_rng(seed=KERNEL_ORACLE_SEED)
    shape = (KERNEL_ORACLE_GRID["n_radial"], KERNEL_ORACLE_GRID["n_angular"])
    return rng.standard_normal(size=shape) + 1j * rng.standard_normal(size=shape)


def compute_kernel_oracle() -> dict[str, Any]:
    """Apply the explicit kernel matrix in both directions to the seeded input.

    :returns: The family's inputs and values.
    :rtype: dict[str, Any]

    """
    grid = BesselZeroGrid(**KERNEL_ORACLE_GRID)
    values = kernel_oracle_input()
    outputs = {}
    for direction in Direction:
        matrix = kernel_matrix(grid=grid, direction=direction)
        outputs[direction.name.lower()] = encode_complex(
            (matrix @ values.ravel()).reshape(values.shape)
        )
    return {
        "inputs": {
            "grid": KERNEL_ORACLE_GRID,
            "seed": KERNEL_ORACLE_SEED,
            "values": encode_complex(values),
        },
        "values": outputs,
    }


# --------------------------------------------------------------------------------------
# ``check_adequacy``'s fit points
# --------------------------------------------------------------------------------------

ADEQUACY_R = 40.0
ADEQUACY_N_ANGULAR = (15, 32, 64)
ADEQUACY_N_RADIAL = (383, 767, 1535)


def adequacy_relative_l2(*, n_angular: int, n_radial: int) -> float:
    """Measure the forward relative L2 error of the centered ``exp(-r**2)``.

    :param n_angular: The number of angular samples.
    :type n_angular: int
    :param n_radial: The number of radial samples.
    :type n_radial: int
    :returns: The relative L2 error against ``pi * exp(-rho**2 / 4)``.
    :rtype: float

    """
    grid = BesselZeroGrid(n_radial=n_radial, n_angular=n_angular, R=ADEQUACY_R)
    computed = BesselZeroPlan(grid=grid).kspace_from_image(
        values=np.exp(-(grid.r.T**2)) + 0j
    )
    exact = np.pi * np.exp(-(grid.rho.T**2) / 4)
    return float(np.linalg.norm(computed - exact) / np.linalg.norm(exact))


def compute_adequacy_fit_points() -> dict[str, Any]:
    """Measure the nine points ``check_adequacy``'s fit is fitted on.

    :returns: The family's inputs and values.
    :rtype: dict[str, Any]

    """
    rows = [
        {
            "n_angular": n_angular,
            "n_radial": n_radial,
            "relative_l2": adequacy_relative_l2(n_angular=n_angular, n_radial=n_radial),
        }
        for n_angular in ADEQUACY_N_ANGULAR
        for n_radial in ADEQUACY_N_RADIAL
    ]
    return {"inputs": {"R": ADEQUACY_R}, "values": rows}


# --------------------------------------------------------------------------------------
# The maze fixtures: uniform polar through ``resample_uniform_polar`` vs. on-grid
# --------------------------------------------------------------------------------------

#: ``scripts/make_maze.py``'s defaults, which produced the committed fixtures.
MAZE_GRID = {"n_radial": 576, "n_angular": 48, "R": 1.0}
MAZE_POLAR_FILENAME = "maze_polar.tif"
MAZE_UNIFORM_POLAR_FILENAME = "maze_uniform_polar.tif"


def compute_maze_uniform_difference() -> dict[str, Any]:
    """Measure how far the resampled uniform maze transforms from the on-grid maze.

    :returns: The family's inputs and values.
    :rtype: dict[str, Any]

    """
    on_grid = np.asarray(Image.open(SAMPLES_DIRECTORY / MAZE_POLAR_FILENAME))
    uniform = np.asarray(Image.open(SAMPLES_DIRECTORY / MAZE_UNIFORM_POLAR_FILENAME))
    grid = BesselZeroGrid(**MAZE_GRID)
    resampled = resample_uniform_polar(values=uniform, grid=grid, radius=grid.R)
    from_uniform = BesselZeroPlan(grid=grid).kspace_from_image(values=resampled + 0j)
    from_grid = BesselZeroPlan(grid=grid).kspace_from_image(values=on_grid + 0j)
    difference = np.linalg.norm(from_uniform - from_grid) / np.linalg.norm(from_grid)
    return {
        "inputs": {
            "grid": MAZE_GRID,
            "files": [MAZE_POLAR_FILENAME, MAZE_UNIFORM_POLAR_FILENAME],
        },
        "values": {"relative_l2": float(difference)},
    }


# --------------------------------------------------------------------------------------
# Disk prolates: Nystrom singular values
# --------------------------------------------------------------------------------------

#: Bandwidth and orders of the paper's independent singular-value check.
PROLATE_NYSTROM_SPACE_BANDWIDTH = 40.0
PROLATE_NYSTROM_ORDERS = (0, 10, 30)
#: Only the singular values above this are stored: below it the discretization's
#: rounding (about 1e-14 absolute) dominates.
PROLATE_NYSTROM_FLOOR = 1e-10


def compute_prolate_nystrom() -> dict[str, Any]:
    """Nystrom ``|c mu|`` of the disk prolates above the floor, per order.

    :returns: The family's inputs and values.
    :rtype: dict[str, Any]

    """
    values = {}
    for order in PROLATE_NYSTROM_ORDERS:
        amplitudes = singular_values(
            order=order, space_bandwidth=PROLATE_NYSTROM_SPACE_BANDWIDTH
        )
        values[str(order)] = amplitudes[amplitudes > PROLATE_NYSTROM_FLOOR].tolist()
    return {
        "inputs": {
            "space_bandwidth": PROLATE_NYSTROM_SPACE_BANDWIDTH,
            "orders": list(PROLATE_NYSTROM_ORDERS),
            "floor": PROLATE_NYSTROM_FLOOR,
        },
        "values": values,
    }


# --------------------------------------------------------------------------------------
# Prolate plan: the closed-form image against brute-force quadrature
# --------------------------------------------------------------------------------------

#: A small plan: space-bandwidth number ``c = k_max R = 16``.
PPFT_BRUTE_FORCE_K_MAX = 8.0
PPFT_BRUTE_FORCE_OBJECT_RADIUS = 2.0
PPFT_BRUTE_FORCE_RINGS = 22
PPFT_BRUTE_FORCE_SPOKES = 63
PPFT_BRUTE_FORCE_EPSILON = 1e-6
PPFT_BRUTE_FORCE_SEED = 0
#: Image points, inside and outside the object radius, the center included.
PPFT_BRUTE_FORCE_RADII = (0.0, 0.5, 1.3, 2.0, 3.1, 4.0)
PPFT_BRUTE_FORCE_ANGLES = (0.0, 0.7, -1.2, 2.5, -3.0, 1.9)


def ppft_brute_force_plan() -> ProlatePlan:
    """Build the small prolate plan of the brute-force family.

    :returns: The plan.
    :rtype: pypft.prolate.ProlatePlan

    """
    rings = PPFT_BRUTE_FORCE_RINGS
    return ProlatePlan(
        kspace_layout=UniformPolarGrid(
            n_radial=rings,
            n_angular=PPFT_BRUTE_FORCE_SPOKES,
            radius=PPFT_BRUTE_FORCE_K_MAX * rings / (rings - 1),
        ),
        object_radius=PPFT_BRUTE_FORCE_OBJECT_RADIUS,
        epsilon=PPFT_BRUTE_FORCE_EPSILON,
    )


def ppft_brute_force_spectrum(plan: ProlatePlan) -> ProlateSpectrum:
    """Draw seeded complex Gaussian coefficients of ``plan``.

    :param plan: The plan.
    :type plan: pypft.prolate.ProlatePlan
    :returns: The coefficients.
    :rtype: pypft.prolate.ProlateSpectrum

    """
    rng = np.random.default_rng(seed=PPFT_BRUTE_FORCE_SEED)
    flat = rng.standard_normal(size=plan.dimension) + 1j * rng.standard_normal(
        size=plan.dimension
    )
    return ProlateSpectrum.from_flat(plan=plan, values=flat)


def compute_ppft_brute_force() -> dict[str, Any]:
    """Invert a seeded model k-space by brute-force quadrature.

    :returns: The family's inputs and values.
    :rtype: dict[str, Any]

    """
    plan = ppft_brute_force_plan()
    spectrum = ppft_brute_force_spectrum(plan=plan)
    image = image_by_quadrature(
        lambda rho, psi: plan.evaluate_kspace(spectrum, radii=rho, angles=psi),
        k_max=plan.k_max,
        radii=np.asarray(PPFT_BRUTE_FORCE_RADII),
        angles=np.asarray(PPFT_BRUTE_FORCE_ANGLES),
    )
    return {
        "inputs": {
            "k_max": PPFT_BRUTE_FORCE_K_MAX,
            "object_radius": PPFT_BRUTE_FORCE_OBJECT_RADIUS,
            "rings": PPFT_BRUTE_FORCE_RINGS,
            "spokes": PPFT_BRUTE_FORCE_SPOKES,
            "epsilon": PPFT_BRUTE_FORCE_EPSILON,
            "seed": PPFT_BRUTE_FORCE_SEED,
            "radii": list(PPFT_BRUTE_FORCE_RADII),
            "angles": list(PPFT_BRUTE_FORCE_ANGLES),
        },
        "values": {"image": encode_complex(image)},
    }


# --------------------------------------------------------------------------------------
# Prolate plan: closure on the measured MD-CNN sample
# --------------------------------------------------------------------------------------

MD_CNN_FILENAME = "P01_slc1_phs1_lins196_cols416_cha4.mat"
#: The object radius in pixels and the truncation of the white paper's run.
MD_CNN_OBJECT_RADIUS = 160.0
MD_CNN_EPSILON = 1e-3


def compute_prolate_md_cnn_closure() -> dict[str, Any]:
    """Measure every coil's closure of the MD-CNN sample under the prolate plan.

    The plan cuts the harmonics at the spokes' limit (``n_max``); its ring fit is
    poorly conditioned at this ring count, which the plan reports and which is
    expected here.

    :returns: The family's inputs and values.
    :rtype: dict[str, Any]

    """
    lines = load_stored_array(path=SAMPLES_DIRECTORY / MD_CNN_FILENAME, name="data")
    kspace = select_radial_kspace(
        values=lines,
        layout=RadialLineLayout.SLICE_PHASE_READOUT_LINE_COIL_COMPLEX,
        selection={"coil": None},
    )
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=ProlateAdequacyWarning)
        plan = ProlatePlan.from_kspace(
            kspace,
            object_radius=MD_CNN_OBJECT_RADIUS,
            epsilon=MD_CNN_EPSILON,
            n_max=(kspace.values.shape[1] - 1) // 2,
        )
    # The sample is single precision: every norm is taken in double precision, so
    # it does not depend on how the platform accumulates a complex64 sum.
    values = kspace.values.astype(np.complex128)
    model = plan.synthesize_kspace(spectrum=plan.analyze(values=values))
    residual = model - values
    per_coil = np.linalg.norm(residual, axis=(0, 1)) / np.linalg.norm(
        values, axis=(0, 1)
    )
    return {
        "inputs": {
            "sample": MD_CNN_FILENAME,
            "object_radius": MD_CNN_OBJECT_RADIUS,
            "epsilon": MD_CNN_EPSILON,
        },
        "values": {
            "dimension": plan.dimension,
            "n_c": plan.n_c,
            "closure": float(np.linalg.norm(residual) / np.linalg.norm(values)),
            "closure_per_coil": per_coil.tolist(),
        },
    }


# --------------------------------------------------------------------------------------
# NUFFT: the off-center Gaussian and the measured sample
# --------------------------------------------------------------------------------------

#: The white paper's Gaussian: unit width, centered at ``(x, y)``, ``y`` down.
NUFFT_GAUSSIAN_CENTER = (1.5, -0.7)
#: Its uniform polar k-space: 40 rings x 128 spokes out to 8 rad/unit.
NUFFT_GAUSSIAN_KSPACE = {"n_radial": 40, "n_angular": 128, "radius": 8.0}
#: The density-compensated image on 0.1-unit pixels over the Gaussian.
NUFFT_GAUSSIAN_DC_GRID = {"height": 120, "width": 120, "pixel_size": 0.1}
#: The least-squares unknowns: Nyquist-sized pixels ``pi / k_max`` over the object.
NUFFT_GAUSSIAN_LS_GRID = {"height": 48, "width": 48, "pixel_size": 0.375}
#: The measured sample's density-compensated image: one pixel per readout sample.
NUFFT_MD_CNN_GRID = {"height": 416, "width": 416, "pixel_size": 1.0}


def _off_center_gaussian(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluate the white paper's Gaussian at image points."""
    center_x, center_y = NUFFT_GAUSSIAN_CENTER
    return np.exp(-((x - center_x) ** 2 + (y - center_y) ** 2) / 2.0)


def _off_center_gaussian_kspace(layout: UniformPolarGrid) -> np.ndarray:
    """Its Fourier transform ``int f exp(-i k . x) dx`` at a layout's samples."""
    center_x, center_y = NUFFT_GAUSSIAN_CENTER
    kx, ky = kspace_points(layout=layout)
    return (
        2.0
        * np.pi
        * np.exp(-(kx**2 + ky**2) / 2.0)
        * np.exp(-1j * (kx * center_x + ky * center_y))
    )


def nufft_gaussian_errors(*, inverse: NufftInverse) -> dict[str, float]:
    """Reconstruct the Gaussian with one inverse and every density compensation.

    :param inverse: The reconstruction.
    :type inverse: pypft.nufft.NufftInverse
    :returns: The relative L2 error on the pixels, by density compensation name.
    :rtype: dict[str, float]

    """
    layout = UniformPolarGrid(**NUFFT_GAUSSIAN_KSPACE)
    grid = PixelGrid(
        **(
            NUFFT_GAUSSIAN_DC_GRID
            if inverse is NufftInverse.DENSITY_COMPENSATED
            else NUFFT_GAUSSIAN_LS_GRID
        )
    )
    values = _off_center_gaussian_kspace(layout=layout)
    truth = _off_center_gaussian(x=grid.x, y=grid.y)
    errors = {}
    for density in DensityCompensation:
        plan = NufftPlan(
            kspace_layout=layout, image_grid=grid, inverse=inverse, density=density
        )
        with warnings.catch_warnings():
            # The CG stops at its iteration cap short of its residual target on
            # this ill-conditioned system; the cap is part of what is measured.
            warnings.simplefilter(action="ignore", category=UserWarning)
            image = plan.image_from_kspace(values)
        errors[density.name] = float(
            np.linalg.norm(image - truth) / np.linalg.norm(truth)
        )
    return errors


def compute_nufft_gaussian() -> dict[str, Any]:
    """Measure both NUFFT inverses on the white paper's off-center Gaussian.

    :returns: The family's inputs and values.
    :rtype: dict[str, Any]

    """
    return {
        "inputs": {
            "center": list(NUFFT_GAUSSIAN_CENTER),
            "kspace": NUFFT_GAUSSIAN_KSPACE,
            "density_compensated_grid": NUFFT_GAUSSIAN_DC_GRID,
            "least_squares_grid": NUFFT_GAUSSIAN_LS_GRID,
        },
        "values": {
            "density_compensated": nufft_gaussian_errors(
                inverse=NufftInverse.DENSITY_COMPENSATED
            ),
            "least_squares": nufft_gaussian_errors(inverse=NufftInverse.LEAST_SQUARES),
        },
    }


def compute_nufft_md_cnn_round_trip() -> dict[str, Any]:
    """Take the MD-CNN sample to its density-compensated image and back.

    :returns: The family's inputs and values.
    :rtype: dict[str, Any]

    """
    lines = load_stored_array(path=SAMPLES_DIRECTORY / MD_CNN_FILENAME, name="data")
    kspace = select_radial_kspace(
        values=lines,
        layout=RadialLineLayout.SLICE_PHASE_READOUT_LINE_COIL_COMPLEX,
        selection={"coil": None},
    )
    values = kspace.values.astype(np.complex128)
    layout = UniformPolarGrid(
        n_radial=values.shape[0],
        n_angular=values.shape[1],
        radius=float(kspace.radius),
    )
    round_trip = {}
    for density in DensityCompensation:
        plan = NufftPlan(
            kspace_layout=layout,
            image_grid=PixelGrid(**NUFFT_MD_CNN_GRID),
            density=density,
        )
        end = plan.kspace_from_image(plan.image_from_kspace(values))
        round_trip[density.name] = float(
            np.linalg.norm(end - values) / np.linalg.norm(values)
        )
    return {
        "inputs": {"sample": MD_CNN_FILENAME, "image_grid": NUFFT_MD_CNN_GRID},
        "values": {"round_trip": round_trip},
    }


# ======================================================================================
# Storage
# ======================================================================================


@dataclass(frozen=True)
class Family:
    """One regression fixture: the file it is stored in and how it is computed."""

    filename: str
    compute: Callable[[], dict[str, Any]]
    rtol: float = RECOMPUTE_RTOL


FAMILIES = {
    "forward_errors": Family(
        filename="forward_errors.json", compute=compute_forward_errors
    ),
    "kernel_oracle": Family(
        filename="kernel_oracle.json", compute=compute_kernel_oracle
    ),
    "adequacy_fit_points": Family(
        filename="adequacy_fit_points.json", compute=compute_adequacy_fit_points
    ),
    "maze_uniform_difference": Family(
        filename="maze_uniform_difference.json",
        compute=compute_maze_uniform_difference,
    ),
    "prolate_nystrom": Family(
        filename="prolate_nystrom.json", compute=compute_prolate_nystrom
    ),
    "ppft_brute_force": Family(
        filename="ppft_brute_force.json", compute=compute_ppft_brute_force
    ),
    "prolate_md_cnn_closure": Family(
        filename="prolate_md_cnn_closure.json",
        compute=compute_prolate_md_cnn_closure,
    ),
    "nufft_gaussian": Family(
        filename="nufft_gaussian.json",
        compute=compute_nufft_gaussian,
        rtol=NUFFT_RECOMPUTE_RTOL,
    ),
    "nufft_md_cnn_round_trip": Family(
        filename="nufft_md_cnn_round_trip.json",
        compute=compute_nufft_md_cnn_round_trip,
        rtol=NUFFT_RECOMPUTE_RTOL,
    ),
}


def encode_complex(values: np.ndarray) -> dict[str, list]:
    """Encode a complex array as JSON-ready nested lists of its two parts.

    :param values: The array.
    :type values: numpy.ndarray
    :returns: ``{"real": ..., "imag": ...}``.
    :rtype: dict[str, list]

    """
    return {"real": np.real(values).tolist(), "imag": np.imag(values).tolist()}


def decode_complex(encoded: dict[str, list]) -> np.ndarray:
    """Decode an array written by ``encode_complex``.

    :param encoded: ``{"real": ..., "imag": ...}``.
    :type encoded: dict[str, list]
    :returns: The complex array.
    :rtype: numpy.ndarray

    """
    return np.asarray(encoded["real"]) + 1j * np.asarray(encoded["imag"])


def load_fixture(name: str) -> dict[str, Any]:
    """Read a stored family.

    :param name: A key of ``FAMILIES``.
    :type name: str
    :returns: The stored document (``family``, ``pypft_version``, ``inputs``,
        ``values``).
    :rtype: dict[str, Any]

    """
    path = FIXTURE_DIRECTORY / FAMILIES[name].filename
    return json.loads(path.read_text(encoding="utf-8"))


def values_match(stored: Any, computed: Any, rtol: float = RECOMPUTE_RTOL) -> bool:
    """Compare two JSON values, numbers within the recomputation tolerances.

    :param stored: The stored value.
    :type stored: Any
    :param computed: The recomputed value.
    :type computed: Any
    :param rtol: The relative tolerance between numbers.
    :type rtol: float
    :returns: Whether they match.
    :rtype: bool

    """
    if isinstance(stored, dict) and isinstance(computed, dict):
        return stored.keys() == computed.keys() and all(
            values_match(stored[key], computed[key], rtol) for key in stored
        )
    if isinstance(stored, list) and isinstance(computed, list):
        return len(stored) == len(computed) and all(
            values_match(a, b, rtol) for a, b in zip(stored, computed)
        )
    if isinstance(stored, float) and isinstance(computed, float):
        return abs(stored - computed) <= RECOMPUTE_ATOL + rtol * abs(stored)
    return stored == computed


def document(name: str) -> dict[str, Any]:
    """Compute a family and wrap it with its name and the producing version.

    :param name: A key of ``FAMILIES``.
    :type name: str
    :returns: The document to store.
    :rtype: dict[str, Any]

    """
    return {
        "family": name,
        "pypft_version": importlib.metadata.version("pypft"),
        **FAMILIES[name].compute(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Write, or with ``--check`` verify, the selected families.

    :param argv: Command-line arguments; ``None`` reads ``sys.argv``.
    :type argv: collections.abc.Sequence[str] | None
    :returns: The exit status: 1 when ``--check`` finds a mismatch, else 0.
    :rtype: int

    """
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--check", action="store_true", help="compare, do not write")
    parser.add_argument(
        "--family",
        action="append",
        choices=sorted(FAMILIES),
        help="a family to process (repeatable; default every family)",
    )
    arguments = parser.parse_args(args=argv)
    status = 0
    for name in arguments.family or list(FAMILIES):
        computed = document(name)
        path = FIXTURE_DIRECTORY / FAMILIES[name].filename
        if arguments.check:
            stored = load_fixture(name)
            matched = values_match(
                stored["inputs"], computed["inputs"]
            ) and values_match(
                stored["values"], computed["values"], FAMILIES[name].rtol
            )
            print(f"{name}: {'matches' if matched else 'MISMATCH'}")
            status = status if matched else 1
        else:
            FIXTURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(computed, indent=1) + "\n", encoding="utf-8")
            print(f"{name}: wrote {path}")
    return status


if __name__ == "__main__":
    sys.exit(main())
