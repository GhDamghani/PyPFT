"""Type-checker conformance of array libraries to ``pypft.backend``'s protocols.

Nothing here checks types at run time: pyright, run by the quality gate, checks
that each annotated assignment below satisfies its protocol structurally.

``array_api_strict``'s module is not checked against ``ArrayNamespace``: its
functions take its own concrete array class, which a protocol's parameters cannot
narrow to. Its arrays are checked against ``Array``.
"""

import array_api_strict
import numpy as np

from pypft.backend import Array, ArrayNamespace

_NUMPY_NAMESPACE: ArrayNamespace = np
_NUMPY_ARRAY: Array = np.zeros(shape=(2, 3), dtype=np.complex128)
_STRICT_ARRAY: Array = array_api_strict.asarray([1.0, 2.0])


def test_protocol_conformance_is_checked_by_pyright() -> None:
    """The annotated assignments above are what pyright checks."""
    assert _NUMPY_NAMESPACE is np
    assert _NUMPY_ARRAY.shape == (2, 3)
    assert _STRICT_ARRAY.shape == (2,)
