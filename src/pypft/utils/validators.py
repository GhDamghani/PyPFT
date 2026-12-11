"""Shared validation module: the design rules and conventions for every validator.

Rules
-----

- Validators only validate the input arguments. They never mutate or replace
  them.
- Validators are stateless methods.
- Validators are designed to be composable. They can be combined to create
  more complex validation rules. For example, a validator for a list of
  integers can be composed of a type-validator for lists and a
  type-validator for integers.
- Validators assume that the values have been type-validated, unless the
  validator is a type-validator itself. This is to avoid redundant
  type-checking and improve performance.
- Validators raise ``TypeError`` for type violations, ``ValueError`` for
  value violations, and OS-level subclasses of ``OSError`` (e.g.
  ``PermissionError``, ``FileNotFoundError``) for filesystem state
  violations where a more specific OS exception is more appropriate than a
  generic ``ValueError``.
- To avoid circular imports, validators for local library types are defined
  in the same class as they are defined.

Conventions
-----------

- Each validator is a standalone class named ``<Type>Validator`` (e.g.
  ``IntValidator``, ``PathValidator``). Import the specific class you need.
- The order of classes and methods across the validator classes is inspired
  by the order of imports according to PEP 8:

  - Simple types: built-in, standard library, and then third-party
    libraries. Local types should be defined in the same class as the type
    definitions. The order of built-in types follows the standard type
    hierarchy laid out in the Python documentation:
    https://docs.python.org/3/reference/datamodel.html#the-standard-type-hierarchy
  - Composite types: if a composite type is validated, the composite type
    is listed in its collection type's class, after the simple-type
    validators. For example, ``tuple[int, ...]`` is listed in ``tuple``
    because it is the type of the collection.
  - Validators with multiple input arguments: they should be treated
    similarly to inherited types and listed under the lowest type in the
    hierarchy. For example, ``value1_should_contain_value2(value1: list,
    value2: int)`` is listed under ``list`` because it is the lowest type
    of composition in the type hierarchy.

- The order of validators in a class, as briefly discussed in the previous
  point, is:

  - Main outline: type validators, then value validators, then other
    validators.
  - Within each validator category: simple-type before composite-type.
  - Within each type category: single-input before multiple-input.

- Validators follow these name patterns:

  - Type validators: ``type_<'is'>_<typename>(value: <type>)``.
  - Value validators: ``value_<'is' | 'has' | 'should' | ...>_<condition>
    (value: <type>)``.
  - If composite type: use ``<simple_type>_<subtype>`` for ``<typename>``
    and update ``<type>`` to the composite type. For example,
    ``type_is_tuple_int(value: tuple[int, ...])``.
  - If multiple input arguments: use ``value1``, ``value2``, etc. for the
    input arguments and update ``<condition>`` to reflect the relationship
    between the values. For example, ``value1_is_greater_than_value2
    (value1: int, value2: int)``.

Development
-----------

VS Code snippets in ``.vscode/helpers.code-snippets``:

- ``v-type`` -- scaffolds a type-validator ``@classmethod`` with the
  standard RST docstring, ``isinstance`` validator, and ``TypeError`` raise.
- ``v-value`` -- scaffolds a value-validator ``@classmethod`` with the
  standard RST docstring and ``ValueError`` raise.
"""  # noqa: RST

import os
from collections.abc import Mapping
from enum import Enum, EnumType
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# ========================================================================================
# numbers.Integral: int, bool
# ========================================================================================


class BoolValidator:
    """Validate boolean (``bool``) values."""

    @staticmethod
    def type_is_bool(value: bool) -> None:
        """Type-validator for bool.

        :param value: The value to be validated.
        :type value: bool
        :raises TypeError: If the value is not a bool.

        """
        if not isinstance(value, bool):
            raise TypeError(
                f"value must be {bool.__name__}, got {type(value).__name__}"
            )


class IntValidator:
    """Validate integer (``int``) values."""

    @staticmethod
    def type_is_int(value: int) -> None:
        """Type-validator for int.

        :param value: The value to be validated.
        :type value: int
        :raises TypeError: If the value is not an int.

        """
        if not isinstance(value, int):
            raise TypeError(f"value must be {int.__name__}, got {type(value).__name__}")

    @staticmethod
    def value_is_non_negative(value: int) -> None:
        """Value-validator to check if an int is non-negative.

        :param value: The value to be validated.
        :type value: int
        :raises ValueError: If the value is negative.

        """
        if value < 0:
            raise ValueError(f"value must be non-negative, got {value}")

    @staticmethod
    def value_is_positive(value: int) -> None:
        """Value-validator to check if an int is strictly positive.

        :param value: The value to be validated.
        :type value: int
        :raises ValueError: If the value is not strictly positive.

        """
        if value <= 0:
            raise ValueError(f"value must be positive, got {value}")

    @staticmethod
    def value1_is_less_than_value2(value1: int, value2: int) -> None:
        """Value-validator to check if an int is strictly less than another.

        :param value1: The value to be validated.
        :type value1: int
        :param value2: The exclusive upper bound.
        :type value2: int
        :raises ValueError: If ``value1`` is not strictly less than ``value2``.

        """
        if value1 >= value2:
            raise ValueError(f"value must be less than {value2}, got {value1}")


# ========================================================================================
# numbers.Real: float
# ========================================================================================


class FloatValidator:
    """Validate floating-point (``float``) values."""

    @staticmethod
    def type_is_float(value: float) -> None:
        """Type-validator for float.

        :param value: The value to be validated.
        :type value: float
        :raises TypeError: If the value is not a float.

        """
        if not isinstance(value, float):
            raise TypeError(
                f"value must be {float.__name__}, got {type(value).__name__}"
            )

    @staticmethod
    def value_is_positive(value: float) -> None:
        """Value-validator to check if a float is positive.

        :param value: The value to be validated.
        :type value: float
        :raises ValueError: If the value is not strictly positive.

        """
        if value <= 0:
            raise ValueError(f"value must be positive, got {value}")

    @staticmethod
    def value_is_non_negative(value: float) -> None:
        """Value-validator to check if a float is non-negative.

        :param value: The value to be validated.
        :type value: float
        :raises ValueError: If the value is negative.

        """
        if value < 0:
            raise ValueError(f"value must be non-negative, got {value}")


# ========================================================================================
# Sequences: str
# ========================================================================================


class StrValidator:
    """Validate string (``str``) values."""

    @staticmethod
    def type_is_str(value: str) -> None:
        """Type-validator for str.

        :param value: The value to be validated.
        :type value: str
        :raises TypeError: If the value is not a str.

        """
        if not isinstance(value, str):
            raise TypeError(f"value must be {str.__name__}, got {type(value).__name__}")


# ========================================================================================
# Standard Library types
# ========================================================================================


class PathValidator:
    """Validate ``pathlib.Path`` values."""

    @staticmethod
    def type_is_Path(value: Path) -> None:
        """Type-validator for pathlib.Path.

        :param value: The value to be validated.
        :type value: Path
        :raises TypeError: If the value is not a pathlib.Path.

        """
        if not isinstance(value, Path):
            raise TypeError(
                f"value must be {Path.__name__}, got {type(value).__name__}"
            )

    @staticmethod
    def value_is_writable(value: Path) -> None:
        """Value-validator to check if a pathlib.Path is writable.

        If the path exists, it must be directly writable. If it does not
        exist, the validator walks up the directory tree to find the first
        existing ancestor and checks that it is a directory that is writable
        (i.e. the full path could be created). On POSIX, creating a file
        within a directory also requires execute (search) permission on that
        directory, so both ``W_OK`` and ``X_OK`` are checked for ancestors.

        :param value: The value to be validated.
        :type value: Path
        :raises FileNotFoundError: If no existing ancestor directory can be
            found on the filesystem (e.g. non-existent drive on Windows).
        :raises NotADirectoryError: If the closest existing ancestor is not
            a directory (e.g. a file), so no children can be created under it.
        :raises PermissionError: If the existing path or its closest existing
            ancestor is not writable.

        """
        if value.exists():
            if not os.access(value, os.W_OK):
                raise PermissionError(f"value must be a writable path, got {value}")
        else:
            ancestor = value.parent
            while not ancestor.exists():
                if ancestor == ancestor.parent:
                    raise FileNotFoundError(
                        f"value no existing ancestor directory found for: {value}"
                    )
                ancestor = ancestor.parent
            if not ancestor.is_dir():
                raise NotADirectoryError(
                    f"value ancestor is not a directory: {ancestor}"
                )
            if not os.access(ancestor, os.W_OK | os.X_OK):
                raise PermissionError(
                    f"value ancestor directory is not writable: {ancestor}"
                )

    @staticmethod
    def value_is_readable(value: Path) -> None:
        """Value-validator to check if a pathlib.Path is readable.

        :param value: The value to be validated.
        :type value: Path
        :raises FileNotFoundError: If the path does not exist.
        :raises PermissionError: If the path exists but is not readable.

        """
        if not value.exists():
            raise FileNotFoundError(f"value must exist, got {value}")
        if not os.access(value, os.R_OK):
            raise PermissionError(f"value must be a readable path, got {value}")

    @staticmethod
    def value_is_a_file(value: Path) -> None:
        """Value-validator to check if a pathlib.Path is a file.

        :param value: The value to be validated.
        :type value: Path
        :raises FileNotFoundError: If the path does not exist.
        :raises IsADirectoryError: If the path exists but is a directory.

        """
        if not value.exists():
            raise FileNotFoundError(f"value must exist, got {value}")
        if not value.is_file():
            raise IsADirectoryError(f"value must be a file, got {value}")

    @staticmethod
    def value_has_correct_suffix(value: Path, suffix: str) -> None:
        """Value-validator to check if a pathlib.Path has a specific suffix.

        :param value: The value to be validated.
        :type value: Path
        :param suffix: The expected suffix of the pathlib.Path.
        :type suffix: str
        :raises ValueError: If the value does not have the specified suffix.

        """
        # Compare case-insensitively so uppercase suffixes are also accepted.
        if value.suffix.lower() != suffix.lower():
            raise ValueError(f"value must have suffix {suffix}, got {value.suffix}")

    @staticmethod
    def value_has_suffix_in(value: Path, suffixes: tuple[str, ...]) -> None:
        """Value-validator to check if a pathlib.Path has one of several suffixes.

        :param value: The value to be validated.
        :type value: Path
        :param suffixes: The accepted suffixes, each with its leading dot.
        :type suffixes: tuple[str, ...]
        :raises ValueError: If the value has none of the accepted suffixes.

        """
        # Compare case-insensitively, like value_has_correct_suffix.
        if value.suffix.lower() not in {suffix.lower() for suffix in suffixes}:
            accepted = ", ".join(suffixes)
            raise ValueError(
                f"value must have one of the suffixes {accepted}, got "
                f"{value.suffix or 'no suffix'}"
            )


class EnumValidator:
    """Validate enum values."""

    @staticmethod
    def type_is_enum(value: Enum) -> None:
        """Type-validator for enum.Enum.

        :param value: The value to be validated.
        :type value: Enum
        :raises TypeError: If the value is not an enum.Enum.

        """
        if not isinstance(value, Enum):
            raise TypeError(
                f"value must be {Enum.__name__}, got {type(value).__name__}"
            )

    @staticmethod
    def value_is_enum_member(value: Any, enum_class: EnumType) -> None:
        """Value-validator to check if a value is a member of a specific enum class.

        :param value: The value to be validated.
        :type value: Any
        :param enum_class: The expected enum class of the value.
        :type enum_class: EnumType
        :raises ValueError: If the value is not a member of the specified enum class.

        """
        try:
            enum_class(value)
        except ValueError:
            raise ValueError(
                f"value must be a member of {enum_class.__name__}, got {value}"
            )


class MappingValidator:
    """Validate ``collections.abc.Mapping`` values."""

    @staticmethod
    def type_is_mapping(value: Mapping) -> None:
        """Type-validator for collections.abc.Mapping.

        :param value: The value to be validated.
        :type value: Mapping
        :raises TypeError: If the value is not a collections.abc.Mapping.

        """
        if not isinstance(value, Mapping):
            raise TypeError(
                f"value must be {Mapping.__name__}, got {type(value).__name__}"
            )


# ========================================================================================
# Third-party libraries
# ========================================================================================


class MatplotlibValidator:
    """Validate ``matplotlib`` figure/axes values."""

    @staticmethod
    def type_is_axes(value: Axes) -> None:
        """Type-validator for matplotlib.axes.Axes.

        :param value: The value to be validated.
        :type value: Axes
        :raises TypeError: If the value is not a matplotlib.axes.Axes.

        """
        if not isinstance(value, Axes):
            raise TypeError(
                f"value must be {Axes.__name__}, got {type(value).__name__}"
            )

    @staticmethod
    def type_is_figure(value: Figure) -> None:
        """Type-validator for matplotlib.figure.Figure.

        :param value: The value to be validated.
        :type value: Figure
        :raises TypeError: If the value is not a matplotlib.figure.Figure.

        """
        if not isinstance(value, Figure):
            raise TypeError(
                f"value must be {Figure.__name__}, got {type(value).__name__}"
            )


class NumpyValidator:
    """Validate ``numpy.ndarray`` values."""

    @staticmethod
    def type_is_ndarray(value: np.ndarray) -> None:
        """Type-validator for numpy.ndarray.

        :param value: The value to be validated.
        :type value: np.ndarray
        :raises TypeError: If the value is not a numpy.ndarray.

        """
        if not isinstance(value, np.ndarray):
            raise TypeError(
                f"value must be {np.ndarray.__name__}, got {type(value).__name__}"
            )

    @staticmethod
    def value_is_1d(value: np.ndarray) -> None:
        """Value-validator to check if a numpy.ndarray is one-dimensional.

        :param value: The value to be validated.
        :type value: np.ndarray
        :raises ValueError: If the value does not have exactly one dimension.

        """
        if value.ndim != 1:
            raise ValueError(f"value must be 1-D, got {value.ndim}-D")

    @staticmethod
    def value_is_2d(value: np.ndarray) -> None:
        """Value-validator to check if a numpy.ndarray is two-dimensional.

        :param value: The value to be validated.
        :type value: np.ndarray
        :raises ValueError: If the value does not have exactly two dimensions.

        """
        if value.ndim != 2:
            raise ValueError(f"value must be 2-D, got {value.ndim}-D")

    @staticmethod
    def value_is_at_least_1d(value: np.ndarray) -> None:
        """Value-validator to check if a numpy.ndarray has at least one dimension.

        Unlike ``value_is_1d``, this accepts arrays of any rank ``>= 1`` -- used by
        entry points that operate along a single named axis of an otherwise
        arbitrary-rank array (e.g. ``pypft.dht.hankel_transform``'s ``axis``
        argument), rather than requiring the whole array to be a bare vector.

        :param value: The value to be validated.
        :type value: np.ndarray
        :raises ValueError: If the value is 0-D (a scalar array).

        """
        if value.ndim < 1:
            raise ValueError(
                f"value must have at least 1 dimension, got {value.ndim}-D"
            )

    @staticmethod
    def value_has_ndim_in(value: np.ndarray, ndims: tuple[int, ...]) -> None:
        """Value-validator to check if a numpy.ndarray's rank is one of ``ndims``.

        The general-purpose rank check -- e.g. ``pypft.axes``'s "a single polar
        sample or a batch of them" check is built on it.

        :param value: The value to be validated.
        :type value: np.ndarray
        :param ndims: The set of ranks ``value.ndim`` is allowed to be.
        :type ndims: tuple[int, ...]
        :raises ValueError: If ``value.ndim`` is not one of ``ndims``.

        """
        if value.ndim not in ndims:
            allowed = " or ".join(str(ndim) for ndim in ndims)
            raise ValueError(f"value must be {allowed}-D, got {value.ndim}-D")

    @staticmethod
    def value_is_finite(value: np.ndarray) -> None:
        """Value-validator to check if every element of a numpy.ndarray is finite.

        :param value: The value to be validated.
        :type value: np.ndarray
        :raises ValueError: If any element is ``NaN`` or infinite.

        """
        if not np.all(np.isfinite(value)):
            raise ValueError("value must be finite, got NaN or infinite element(s)")

    @staticmethod
    def value_has_axis(value: np.ndarray, axis: int) -> None:
        """Value-validator to check if ``axis`` is a valid axis index for ``value``.

        :param value: The array ``axis`` is meant to index into.
        :type value: np.ndarray
        :param axis: The axis index to validate, ``numpy``-style (negative
            indices count from the end).
        :type axis: int
        :raises ValueError: If ``axis`` is out of bounds for ``value.ndim``.

        """
        if not (-value.ndim <= axis < value.ndim):
            raise ValueError(f"axis {axis} is out of bounds for {value.ndim}-D value")

    @staticmethod
    def value1_axis_length_matches_value2(
        value1: np.ndarray, axis1: int, value2: np.ndarray, axis2: int
    ) -> None:
        """Value-validator to check two arrays agree in length along given axes.

        :param value1: The first array.
        :type value1: np.ndarray
        :param axis1: The axis of ``value1`` to compare.
        :type axis1: int
        :param value2: The second array.
        :type value2: np.ndarray
        :param axis2: The axis of ``value2`` to compare.
        :type axis2: int
        :raises ValueError: If ``value1.shape[axis1] != value2.shape[axis2]``.

        """
        length1 = value1.shape[axis1]
        length2 = value2.shape[axis2]
        if length1 != length2:
            raise ValueError(
                f"value1 has length {length1} along axis {axis1}, but value2 has "
                f"length {length2} along axis {axis2}"
            )

    @staticmethod
    def value1_shape_matches_value2(value1: np.ndarray, value2: np.ndarray) -> None:
        """Value-validator to check two arrays have exactly the same shape.

        Unlike ``value1_axis_length_matches_value2``, this compares every axis
        at once -- for callers that need to validate a whole array's shape
        against a reference in one call.

        :param value1: The first array.
        :type value1: np.ndarray
        :param value2: The second array.
        :type value2: np.ndarray
        :raises ValueError: If ``value1.shape != value2.shape``.

        """
        if value1.shape != value2.shape:
            raise ValueError(
                f"value1 has shape {value1.shape}, but value2 has shape "
                f"{value2.shape}"
            )
