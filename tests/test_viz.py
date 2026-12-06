"""Tests for ``pypft.viz``: plotting any method's ``(values, layout)`` arrays."""

import numpy as np
import pytest
from matplotlib import pyplot as plt

from pypft.methods import UniformPolarGrid
from pypft.viz import plot_polar, render_cartesian

_LAYOUT = UniformPolarGrid(n_radial=16, n_angular=12, radius=1.0)


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every figure a test opens."""
    yield
    plt.close("all")


def test_plot_polar_draws_magnitude_and_phase():
    """Two panels, the phase pinned to ``[-pi, pi]``."""
    magnitude_ax, phase_ax = plot_polar(values=np.ones((4, 3)), title="x")
    assert magnitude_ax.get_title() == "x magnitude"
    assert phase_ax.images[0].get_clim() == (-np.pi, np.pi)


def test_plot_polar_rejects_a_batch():
    """Only a single sample can be drawn."""
    with pytest.raises(ValueError):
        plot_polar(values=np.ones((4, 3, 2)))


def test_plot_polar_rejects_a_wrong_length_ax():
    """``ax`` is validated as a pair before it is unpacked."""
    _, ax = plt.subplots()
    with pytest.raises(TypeError):
        plot_polar(values=np.ones((4, 3)), ax=(ax,))  # type: ignore[arg-type]


def test_render_cartesian_spans_the_layout_radius():
    """The image covers ``[-max radius, max radius]`` on both axes."""
    ax = render_cartesian(
        values=np.ones((16, 12)), layout=_LAYOUT, height=8, width=8, cmap="gray"
    )
    extent = float(np.max(a=_LAYOUT.radii))
    assert ax.images[0].get_extent() == [-extent, extent, -extent, extent]


def test_render_cartesian_rejects_a_shape_that_does_not_match_the_layout():
    """``values`` must have one entry per layout sample."""
    with pytest.raises(ValueError):
        render_cartesian(values=np.ones((15, 12)), layout=_LAYOUT, height=8, width=8)


def test_render_cartesian_rejects_something_that_is_not_a_layout():
    """``layout`` must provide ``radii`` and ``angles``."""
    with pytest.raises(TypeError):
        render_cartesian(
            values=np.ones((16, 12)),
            layout=object(),  # type: ignore[arg-type]
            height=8,
            width=8,
        )


def test_render_cartesian_puts_positive_angles_in_the_lower_half():
    """A bright wedge at ``+pi/2`` renders below the center (image coordinates)."""
    values = np.zeros((16, 12))
    values[:, list(_LAYOUT.angles).index(np.pi / 2)] = 1.0
    ax = render_cartesian(values=values, layout=_LAYOUT, height=33, width=33)
    image = np.nan_to_num(np.ma.filled(a=ax.images[0].get_array(), fill_value=0.0))
    # origin="lower": row 0 is the bottom of the plot.
    assert image[:16].sum() > image[17:].sum()
