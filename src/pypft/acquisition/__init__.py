"""Radial k-space lines, measured or generated, converted into PyPFT's polar data.

Radial MRI records k-space along lines through its center; PyPFT stores polar data as
spokes from the center, ``(radial, angular[, batch])`` with a centered angular axis.
This package bridges the two, in three layers:

- **Layout-independent**: ``radial_lines_to_polar`` splits uniformly spaced lines into
  spokes, and ``RadialKSpace`` carries the result with the frequency radius it covers,
  ready for ``pypft.bessel_zero.resample_uniform_polar_frequency`` (the exact path,
  ``pypft.BesselZeroPlan.image_from_kspace``) or
  ``pypft.prolate.ProlatePlan.from_kspace`` (the prolate method). Data from any
  source goes through these two directly. Lines at any other angles (golden angle)
  go through ``radial_lines_to_points`` instead, into ``RadialPoints``: the samples
  with their ``pypft.methods.PolarPoints``, ``pypft.nufft.NufftPlan``'s input.
- **One reader per array layout**: ``select_radial_kspace`` reads an array whose
  lines are laid out as a given ``RadialLineLayout`` describes, whether measured or
  generated, and ``selectable_axes`` lists the axes a selection chooses from (slices,
  phases, coils, ...). A selection takes one index of an axis, or keeps the whole
  axis in the batch; ``select_radial_points`` reads the same selection into
  ``RadialPoints``. A layout describes an array's axes only, never a file format.
- **Files**: ``load_stored_array`` reads an array from a file, whatever its layout: a
  ``.npy`` file's single array, or one named array of a ``.npz`` or ``.mat`` file,
  which ``holds_several_arrays`` tells apart and ``stored_arrays`` lists.

A new layout is a ``pypft.acquisition._base.BaseRadialReader`` subclass overriding its
four hooks (axis sizes, line selection, line angles, center index), one new
``RadialLineLayout`` member, and its ``_READERS`` entry; the selection logic and the
conversion are shared.
"""

from collections.abc import Mapping
from enum import Enum, auto

import numpy as np

from pypft.utils.validators import EnumValidator

from ._base import BaseRadialReader, RadialLineLayoutError
from ._files import (
    ARRAY_FILE_SUFFIXES,
    holds_several_arrays,
    load_stored_array,
    stored_arrays,
)
from ._kspace import (
    NonUniformAnglesError,
    RadialKSpace,
    RadialPoints,
    radial_lines_to_points,
    radial_lines_to_polar,
)
from ._slice_phase_readout_line_coil_complex import (
    SlicePhaseReadoutLineCoilComplexReader,
)

__all__ = [
    "ARRAY_FILE_SUFFIXES",
    "NonUniformAnglesError",
    "RadialKSpace",
    "RadialLineLayout",
    "RadialLineLayoutError",
    "RadialPoints",
    "holds_several_arrays",
    "load_stored_array",
    "radial_lines_to_points",
    "radial_lines_to_polar",
    "select_radial_kspace",
    "select_radial_points",
    "selectable_axes",
    "stored_arrays",
]


class RadialLineLayout(Enum):
    """The array layouts of radial k-space lines ``select_radial_kspace`` reads.

    Each member names the axes of the array in order; its docstring entry gives the
    angle of every line and the center of k-space. A layout says nothing about the
    file the array is stored in (``load_stored_array``).

    - ``SLICE_PHASE_READOUT_LINE_COIL_COMPLEX``: shape ``(slices, phases, readout,
      lines, coils, 2)``, the last axis holding the real and imaginary parts; line
      ``l`` of ``L`` at ``l * pi / L``, the center at readout index
      ``readout // 2``; selectable axes ``slice``, ``phase``, ``coil``. The MD-CNN
      radial cine dataset (Harvard Dataverse, doi:10.7910/DVN/CI3WB6) is stored this
      way, as the ``data`` variable of MATLAB 5 files.
    """

    SLICE_PHASE_READOUT_LINE_COIL_COMPLEX = auto()


_READERS: dict[RadialLineLayout, type[BaseRadialReader]] = {
    RadialLineLayout.SLICE_PHASE_READOUT_LINE_COIL_COMPLEX: (
        SlicePhaseReadoutLineCoilComplexReader
    ),
}


def _reader(layout: RadialLineLayout) -> type[BaseRadialReader]:
    """Validate a layout and return its reader.

    :param layout: The layout.
    :type layout: RadialLineLayout
    :returns: The layout's reader.
    :rtype: type[pypft.acquisition._base.BaseRadialReader]
    :raises TypeError: If ``layout`` is not an enum member.
    :raises ValueError: If it is not an ``RadialLineLayout`` member.

    """
    EnumValidator.type_is_enum(value=layout)
    EnumValidator.value_is_enum_member(value=layout, enum_class=RadialLineLayout)
    return _READERS[layout]


def selectable_axes(values: np.ndarray, *, layout: RadialLineLayout) -> dict[str, int]:
    """List the axes a selection of an array chooses from, with their sizes.

    :param values: The array of radial lines.
    :type values: np.ndarray
    :param layout: The array's layout.
    :type layout: RadialLineLayout
    :returns: Every selectable axis's name and size, in the layout's axis order.
    :rtype: dict[str, int]
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If ``layout`` is not a ``RadialLineLayout`` member.
    :raises RadialLineLayoutError: If the array is not laid out as ``layout``
        describes.

    """
    return _reader(layout=layout).selectable_axes(values=values)


def select_radial_kspace(
    values: np.ndarray,
    *,
    layout: RadialLineLayout,
    selection: Mapping[str, int | None] | None = None,
) -> RadialKSpace:
    """Read an array's radial k-space, as a single sample or a batch of samples.

    ``selection`` maps a selectable axis (``selectable_axes``) to one of its indices,
    or to ``None`` to keep the whole axis; an omitted axis takes index ``0``. With
    every axis at one index the result is a single sample ``(radial, angular)``;
    otherwise every kept axis goes into one batch axis ``(radial, angular, batch)``,
    flattened in C order over the kept axes in the layout's own order, so
    ``values.reshape(radial, angular, *kept_sizes)`` separates them again. For
    example, ``{"phase": 0, "coil": None}`` reads every coil of the first phase as a
    batch.

    :param values: The array of radial lines, e.g. from ``load_stored_array``.
    :type values: np.ndarray
    :param layout: The array's layout.
    :type layout: RadialLineLayout
    :param selection: The index, or ``None``, per selectable axis.
    :type selection: Mapping[str, int | None] | None
    :returns: The selected k-space in PyPFT's uniform polar layout.
    :rtype: RadialKSpace
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If the selection names an unknown axis or an index outside its
        axis.
    :raises RadialLineLayoutError: If the array is not laid out as ``layout``
        describes.
    :raises NonUniformAnglesError: If the layout's lines are not at uniform angles.

    """
    return _reader(layout=layout).read(values=values, selection=selection)


def select_radial_points(
    values: np.ndarray,
    *,
    layout: RadialLineLayout,
    selection: Mapping[str, int | None] | None = None,
) -> RadialPoints:
    """Read an array's radial k-space as spokes at their own angles.

    The counterpart of ``select_radial_kspace`` for ``pypft.nufft.NufftPlan``: the
    same selection, converted by ``radial_lines_to_points``, so it reads a layout
    whatever its line angles.

    :param values: The array of radial lines, e.g. from ``load_stored_array``.
    :type values: np.ndarray
    :param layout: The array's layout.
    :type layout: RadialLineLayout
    :param selection: The index, or ``None``, per selectable axis.
    :type selection: Mapping[str, int | None] | None
    :returns: The selected k-space with the position of every sample.
    :rtype: RadialPoints
    :raises TypeError: If any argument has the wrong type.
    :raises ValueError: If the selection names an unknown axis or an index outside its
        axis.
    :raises RadialLineLayoutError: If the array is not laid out as ``layout``
        describes.

    """
    return _reader(layout=layout).read_points(values=values, selection=selection)
