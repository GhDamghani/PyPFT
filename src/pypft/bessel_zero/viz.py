"""Figures for the Bessel-zero method's domain signals and traced transforms.

``plot_signal`` and ``render_signal`` wrap ``pypft.viz.plot_polar``/
``render_cartesian`` for a ``pypft.bessel_zero.domains.BaseSignal``: the signal's
domain picks the titles, the grid layout and the magnitude colormap -- grayscale for
``SPATIAL_ANGULAR`` only, since that magnitude is literally a photographic image
(``pypft.bessel_zero.resample.sample_cartesian``'s argument), unlike every other
domain's more abstract Fourier/harmonic-coefficient magnitude.

``trace_kspace_from_image``/``trace_image_from_kspace`` run the same three-step chain
as ``BesselZeroPlan.kspace_from_image``/``image_from_kspace`` by walking
``BaseSignal``'s own verified chain, optionally building one figure per domain
(``visualize_steps``) and/or one mosaic of every domain (``visualize_pipeline``).
Every combination returns the same ``PFTTrace`` type, since a return type that
depends on an argument's *value* is a ``pyright`` defect -- this is why tracing is a
separate entry point rather than a flag on the plan.

Nothing here writes to disk on its own: ``PFTTrace.save`` is the one explicit,
opt-in exception, writing every figure of a trace as enumerated PNGs
(``00_...``, ``01_...``, ...). ``PFTTrace.close`` closes them, which matters because
``pytest.ini_options: filterwarnings = ["error"]`` turns matplotlib's "more than 20
figures have been opened" ``RuntimeWarning`` into a test failure.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from pypft.axes import DEFAULT_BATCH_AXIS
from pypft.bessel_zero.domains import (
    BaseSignal,
    PolarDomain,
    PolarFrequencyAngularSignal,
    PolarSpatialAngularSignal,
    _type_is_base_signal,
)
from pypft.bessel_zero.grid import BesselZeroGrid, _type_is_bessel_zero_grid
from pypft.utils.validators import MatplotlibValidator, PathValidator
from pypft.viz import plot_polar, render_cartesian

#: The two ``PolarDomain`` members whose angular axis is a physical angle rather
#: than a harmonic order -- the only ones ``render_signal`` can meaningfully
#: interpolate onto a Cartesian grid.
_PHYSICAL_ANGLE_DOMAINS = (PolarDomain.SPATIAL_ANGULAR, PolarDomain.FREQUENCY_ANGULAR)

#: The suffix every per-system domain enum's class name ends with
#: (``PolarDomain``); what precedes it names the coordinate system in a trace
#: label.
_DOMAIN_ENUM_SUFFIX = "Domain"

#: The magnitude colormap for ``PolarDomain.SPATIAL_ANGULAR`` specifically.
_SPATIAL_ANGULAR_MAGNITUDE_CMAP = "gray"


def _magnitude_cmap(domain: PolarDomain) -> str | None:
    """Resolve the magnitude colormap for ``domain``: grayscale for one domain only.

    :param domain: The signal's own domain.
    :type domain: pypft.bessel_zero.domains.PolarDomain
    :returns: ``_SPATIAL_ANGULAR_MAGNITUDE_CMAP`` for
        ``PolarDomain.SPATIAL_ANGULAR``, else ``None`` (``matplotlib``'s own
        default colormap).
    :rtype: str | None

    """
    if domain is PolarDomain.SPATIAL_ANGULAR:
        return _SPATIAL_ANGULAR_MAGNITUDE_CMAP
    return None


def _domain_label(domain: PolarDomain) -> str:
    """Name ``domain`` uniquely across coordinate systems, for a trace label.

    The coordinate system comes from the domain enum's own class name
    (``PolarDomain`` -> ``polar``), since a member name alone
    (``SPATIAL_ANGULAR``) carries no system prefix.

    :param domain: The domain to name.
    :type domain: pypft.bessel_zero.domains.PolarDomain
    :returns: ``"<system>_<lower-cased member name>"``, e.g.
        ``"polar_spatial_angular"``.
    :rtype: str

    """
    system = type(domain).__name__.removesuffix(_DOMAIN_ENUM_SUFFIX).lower()
    return f"{system}_{domain.name.lower()}"


# ======================================================================================
# Plotting a single signal
# ======================================================================================


def plot_signal(
    signal: BaseSignal, ax: tuple[Axes, Axes] | None = None
) -> tuple[Axes, Axes]:
    """Plot a signal as a (magnitude, phase) pair of index-table images.

    :param signal: The signal to render. Must be a single sample (no batch axis).
    :type signal: pypft.bessel_zero.domains.BaseSignal
    :param ax: The ``(magnitude_ax, phase_ax)`` pair to render onto, or ``None`` to
        create both.
    :type ax: tuple[Axes, Axes] | None
    :returns: The ``(magnitude_ax, phase_ax)`` pair used.
    :rtype: tuple[Axes, Axes]
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``signal.values`` is not a single sample.

    """
    _type_is_base_signal(value=signal)
    return plot_polar(
        values=signal.values,
        title=signal.domain.name,
        magnitude_cmap=_magnitude_cmap(domain=signal.domain),
        ax=ax,
    )


def render_signal(
    signal: BaseSignal, *, height: int, width: int, ax: Axes | None = None
) -> Axes:
    """Interpolate a physical-angle signal onto a Cartesian grid, for display only.

    ``pypft.viz.render_cartesian`` on the signal's own grid points: ``grid.r``/
    ``grid.theta`` for ``SPATIAL_ANGULAR``, ``grid.rho``/``grid.psi`` for
    ``FREQUENCY_ANGULAR``. **Its output must never be fed back into a transform.**

    :param signal: The signal to render -- in ``PolarDomain.SPATIAL_ANGULAR`` or
        ``PolarDomain.FREQUENCY_ANGULAR``, and a single sample (no batch axis).
    :type signal: pypft.bessel_zero.domains.BaseSignal
    :param height: The rendered image's height, in pixels.
    :type height: int
    :param width: The rendered image's width, in pixels.
    :type width: int
    :param ax: The ``Axes`` to render onto, or ``None`` to create one.
    :type ax: Axes | None
    :returns: ``ax``, with the interpolated Cartesian magnitude image drawn onto it.
    :rtype: Axes
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``signal.domain`` is not one of the two physical-angle
        domains, ``signal.values`` is not a single sample, or ``height``/``width``
        is not positive.

    """
    _type_is_base_signal(value=signal)
    if signal.domain not in _PHYSICAL_ANGLE_DOMAINS:
        raise ValueError(
            f"signal.domain must be SPATIAL_ANGULAR or FREQUENCY_ANGULAR (a "
            f"physical angle axis), got {signal.domain.name}"
        )
    layout = (
        signal.grid.space_layout
        if signal.domain is PolarDomain.SPATIAL_ANGULAR
        else signal.grid.frequency_layout
    )
    return render_cartesian(
        values=signal.values,
        layout=layout,
        height=height,
        width=width,
        title=signal.domain.name,
        cmap=_magnitude_cmap(domain=signal.domain),
        ax=ax,
    )


# ======================================================================================
# Traced transforms
# ======================================================================================


def _pipeline_mosaic(signals: tuple[BaseSignal, ...]) -> Figure:
    """Render every domain a traced call passed through onto one holistic figure.

    :param signals: Every domain a traced PFT/IPFT call passed through, in
        pipeline order.
    :type signals: tuple[pypft.bessel_zero.domains.BaseSignal, ...]
    :returns: One figure with two (magnitude, phase) panels per domain.
    :rtype: Figure

    """
    total_panels = 2 * len(signals)
    fig, axes = plt.subplots(nrows=1, ncols=total_panels, figsize=(4 * total_panels, 4))
    for index, signal in enumerate(signals):
        plot_signal(signal=signal, ax=(axes[2 * index], axes[2 * index + 1]))
    fig.suptitle("PFT pipeline")
    fig.tight_layout()
    return fig


def _step_figure(signal: BaseSignal) -> Figure:
    """Render one domain's own step figure.

    :param signal: The signal to render this step's figure for.
    :type signal: pypft.bessel_zero.domains.BaseSignal
    :returns: The one figure built for this domain step.
    :rtype: Figure

    """
    fig, (magnitude_ax, phase_ax) = plt.subplots(nrows=1, ncols=2, figsize=(8, 4))
    plot_signal(signal=signal, ax=(magnitude_ax, phase_ax))
    fig.tight_layout()
    return fig


def _trace_figures(
    signals: tuple[BaseSignal, ...],
    *,
    visualize_steps: bool,
    visualize_pipeline: bool,
) -> tuple[tuple[Figure, ...], tuple[str, ...]]:
    """Build the figures a traced call was asked for, plus a matching label per figure.

    :param signals: Every domain a traced PFT/IPFT call passed through, in
        pipeline order.
    :type signals: tuple[pypft.bessel_zero.domains.BaseSignal, ...]
    :param visualize_steps: Whether to render one figure per domain.
    :type visualize_steps: bool
    :param visualize_pipeline: Whether to render one holistic mosaic figure.
    :type visualize_pipeline: bool
    :returns: The figures created and a same-length tuple of labels naming
        each one (``"step_<system>_<domain>"``, e.g.
        ``"step_polar_spatial_angular"``, or ``"pipeline"``), in the order: the
        steps (if any), then the pipeline mosaic (if any).
    :rtype: tuple[tuple[Figure, ...], tuple[str, ...]]

    """
    figures: list[Figure] = []
    labels: list[str] = []
    if visualize_steps:
        for signal in signals:
            figures.append(_step_figure(signal=signal))
            labels.append(f"step_{_domain_label(domain=signal.domain)}")
    if visualize_pipeline:
        figures.append(_pipeline_mosaic(signals=signals))
        labels.append("pipeline")
    return tuple(figures), tuple(labels)


@dataclass(frozen=True)
class PFTTrace:
    """The result of a traced forward or inverse PFT, with optional figures.

    :param values: The final transform output -- identical to what
        ``BesselZeroPlan.kspace_from_image``/``image_from_kspace`` would return.
    :type values: np.ndarray
    :param signals: Every domain the trace passed through, in pipeline order
        (4 signals: the start domain, two intermediates, and the end domain).
    :type signals: tuple[pypft.bessel_zero.domains.BaseSignal, ...]
    :param figures: Every ``Figure`` created for this trace -- empty unless
        ``visualize_steps``/``visualize_pipeline`` was requested. Marked
        ``compare=False``/``repr=False`` since a ``Figure`` is neither
        comparable nor usefully representable.
    :type figures: tuple[Figure, ...]
    :param figure_labels: One label per element of ``figures``, in the same
        order -- what ``save`` names each file after.
    :type figure_labels: tuple[str, ...]
    :raises TypeError: If any element of ``figures`` is not a ``Figure``.
    :raises ValueError: If ``figures`` and ``figure_labels`` have different
        lengths.

    """

    values: np.ndarray
    signals: tuple[BaseSignal, ...]
    figures: tuple[Figure, ...] = field(default=(), compare=False, repr=False)
    figure_labels: tuple[str, ...] = field(default=(), compare=False, repr=False)

    def __post_init__(self) -> None:
        """Validate ``figures``/``figure_labels``, right after construction."""
        for figure in self.figures:
            MatplotlibValidator.type_is_figure(value=figure)
        if len(self.figures) != len(self.figure_labels):
            raise ValueError(
                f"figures has {len(self.figures)} entries but figure_labels "
                f"has {len(self.figure_labels)}"
            )

    def close(self) -> None:
        """Close every figure this trace created.

        ``pytest.ini_options: filterwarnings = ["error"]`` turns matplotlib's
        own "more than 20 figures have been opened" ``RuntimeWarning`` into a
        test failure, so a trace's figures must be closed once no longer
        needed rather than left open indefinitely.
        """
        for figure in self.figures:
            plt.close(figure)

    def save(self, directory: Path) -> tuple[Path, ...]:
        """Save every figure in this trace to ``directory``, enumerated in order.

        The one explicit, opt-in place this module ever writes to disk --
        never called implicitly by
        ``trace_kspace_from_image``/``trace_image_from_kspace`` themselves. Each file is
        named ``"<index>_<label>.png"`` (e.g. ``"00_step_polar_spatial_angular.png"``),
        using this trace's own ``figure_labels``.

        :param directory: Where to save each figure -- created, along with any
            missing parent directories, if it does not already exist.
        :type directory: Path
        :returns: The path written for each figure, in the same order as
            ``figures``.
        :rtype: tuple[Path, ...]
        :raises TypeError: If ``directory`` is not a ``Path``.
        :raises FileNotFoundError: If no existing ancestor directory of
            ``directory`` can be found on the filesystem.
        :raises NotADirectoryError: If ``directory``'s closest existing
            ancestor is not a directory.
        :raises PermissionError: If ``directory`` (or its closest existing
            ancestor) is not writable.

        """
        PathValidator.type_is_Path(value=directory)
        PathValidator.value_is_writable(value=directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for index, (figure, label) in enumerate(zip(self.figures, self.figure_labels)):
            path = directory / f"{index:02d}_{label}.png"
            figure.savefig(path)
            paths.append(path)
        return tuple(paths)


#: The domains a forward trace steps through after its start domain, in order.
_FORWARD_STEPS: tuple[PolarDomain, ...] = (
    PolarDomain.SPATIAL_HARMONIC,
    PolarDomain.FREQUENCY_HARMONIC,
    PolarDomain.FREQUENCY_ANGULAR,
)

#: The domains an inverse trace steps through after its start domain, in order.
_INVERSE_STEPS: tuple[PolarDomain, ...] = (
    PolarDomain.FREQUENCY_HARMONIC,
    PolarDomain.SPATIAL_HARMONIC,
    PolarDomain.SPATIAL_ANGULAR,
)


def _trace(
    start: BaseSignal,
    *,
    steps: tuple[PolarDomain, ...],
    visualize_steps: bool,
    visualize_pipeline: bool,
) -> PFTTrace:
    """Walk ``start`` one domain at a time through ``steps``, recording each signal.

    :param start: The signal the trace starts from.
    :type start: pypft.bessel_zero.domains.BaseSignal
    :param steps: The domains to visit after ``start``'s own, each one step along
        the chain from the previous.
    :type steps: tuple[PolarDomain, ...]
    :param visualize_steps: Whether to render one figure per domain.
    :type visualize_steps: bool
    :param visualize_pipeline: Whether to render one holistic mosaic figure.
    :type visualize_pipeline: bool
    :returns: The traced result, its ``values`` those of the last signal.
    :rtype: PFTTrace

    """
    signals = [start]
    for domain in steps:
        signals.append(signals[-1].to(domain=domain))
    figures, figure_labels = _trace_figures(
        signals=tuple(signals),
        visualize_steps=visualize_steps,
        visualize_pipeline=visualize_pipeline,
    )
    return PFTTrace(
        values=signals[-1].values,
        signals=tuple(signals),
        figures=figures,
        figure_labels=figure_labels,
    )


def trace_kspace_from_image(
    values: np.ndarray,
    grid: BesselZeroGrid,
    *,
    batch_axis: int = DEFAULT_BATCH_AXIS,
    visualize_steps: bool = False,
    visualize_pipeline: bool = False,
) -> PFTTrace:
    """Compute the forward PFT, recording every domain it passes through.

    Walks ``pypft.bessel_zero.domains.PolarSpatialAngularSignal``'s own verified chain
    (``to_spatial_harmonic`` -> ``to_frequency_harmonic`` ->
    ``to_frequency_angular``) rather than duplicating
    ``BesselZeroPlan.kspace_from_image``, so the result's ``values`` is
    identical to calling it directly.

    :param values: The space-domain samples ``f(r, theta)``; see
        ``BesselZeroPlan.kspace_from_image``.
    :type values: np.ndarray
    :param grid: The sampling grid ``values`` is defined on.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param batch_axis: The axis of ``values`` holding the batch dimension, only
        meaningful for a batch.
    :type batch_axis: int
    :param visualize_steps: Whether to render one figure per domain.
    :type visualize_steps: bool
    :param visualize_pipeline: Whether to render one holistic mosaic figure
        of every domain at once.
    :type visualize_pipeline: bool
    :returns: The traced result -- always a ``PFTTrace``, regardless of which
        visualization keywords were set.
    :rtype: PFTTrace
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``values`` is neither a single sample nor a batch, or its
        shape does not match ``grid``.

    """
    _type_is_bessel_zero_grid(value=grid)
    return _trace(
        start=PolarSpatialAngularSignal(
            values=values, grid=grid, batch_axis=batch_axis
        ),
        steps=_FORWARD_STEPS,
        visualize_steps=visualize_steps,
        visualize_pipeline=visualize_pipeline,
    )


def trace_image_from_kspace(
    values: np.ndarray,
    grid: BesselZeroGrid,
    *,
    batch_axis: int = DEFAULT_BATCH_AXIS,
    visualize_steps: bool = False,
    visualize_pipeline: bool = False,
) -> PFTTrace:
    """Compute the inverse PFT, recording every domain it passes through.

    The exact mirror of ``trace_kspace_from_image``: walks
    ``pypft.bessel_zero.domains.PolarFrequencyAngularSignal``'s own verified chain
    (``to_frequency_harmonic`` -> ``to_spatial_harmonic`` ->
    ``to_spatial_angular``), so ``values`` is identical to calling
    ``BesselZeroPlan.image_from_kspace`` directly.

    :param values: The frequency-domain samples ``F(rho, phi)``; see
        ``BesselZeroPlan.image_from_kspace``.
    :type values: np.ndarray
    :param grid: The sampling grid ``values`` is defined on.
    :type grid: pypft.bessel_zero.grid.BesselZeroGrid
    :param batch_axis: The axis of ``values`` holding the batch dimension, only
        meaningful for a batch.
    :type batch_axis: int
    :param visualize_steps: Whether to render one figure per domain.
    :type visualize_steps: bool
    :param visualize_pipeline: Whether to render one holistic mosaic figure
        of every domain at once.
    :type visualize_pipeline: bool
    :returns: The traced result -- always a ``PFTTrace``, regardless of which
        visualization keywords were set.
    :rtype: PFTTrace
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``values`` is neither a single sample nor a batch, or its
        shape does not match ``grid``.

    """
    _type_is_bessel_zero_grid(value=grid)
    return _trace(
        start=PolarFrequencyAngularSignal(
            values=values, grid=grid, batch_axis=batch_axis
        ),
        steps=_INVERSE_STEPS,
        visualize_steps=visualize_steps,
        visualize_pipeline=visualize_pipeline,
    )
