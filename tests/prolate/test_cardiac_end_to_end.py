"""End-to-end reconstruction of the measured cardiac sample with the prolate method.

The slow tier records how long the whole path takes from the stored radial lines
to a coil-combined image, with the plan built from scratch (no disk cache): read
the lines, build the plan (``c = 500``, four coils), apply it, combine the coils.
``--durations`` reports the time; the test bounds it loosely so that a large
regression fails while machine noise does not.
"""

import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from pypft.acquisition import (
    RadialLineLayout,
    load_stored_array,
    select_radial_kspace,
)
from pypft.prolate import ProlateAdequacyWarning, ProlatePlan

from ..fixture_store import load_fixture

SAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "samples"
    / "P01_slc1_phs1_lins196_cols416_cha4.mat"
)
OBJECT_RADIUS = 160.0
EPSILON = 1e-3
#: Seconds the whole path may take on a CI runner (measured ~2 s on 16 threads).
TIME_LIMIT = 60.0


@pytest.mark.slow
def test_cardiac_reconstruction_from_lines_to_image():
    start = time.perf_counter()
    lines = load_stored_array(path=SAMPLE_PATH, name="data")
    kspace = select_radial_kspace(
        values=lines,
        layout=RadialLineLayout.SLICE_PHASE_READOUT_LINE_COIL_COMPLEX,
        selection={"coil": None},
    )
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore", category=ProlateAdequacyWarning)
        plan = ProlatePlan.from_kspace(
            kspace,
            object_radius=OBJECT_RADIUS,
            epsilon=EPSILON,
            n_max=(kspace.values.shape[1] - 1) // 2,
            cache=False,
        )
    values = kspace.values.astype(np.complex128)
    images = plan.image_from_kspace(values)
    combined = np.sqrt(np.sum(np.abs(images) ** 2, axis=-1))
    elapsed = time.perf_counter() - start

    assert plan.space_bandwidth == pytest.approx(500.0, abs=1.0)
    assert combined.shape == plan.image_layout.radii.shape
    assert np.all(np.isfinite(combined))
    stored = load_fixture("prolate_md_cnn_closure")["values"]
    assert plan.closure(values) == pytest.approx(stored["closure"], rel=1e-6)
    assert elapsed < TIME_LIMIT
