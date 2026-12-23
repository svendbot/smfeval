"""Row-major lower-triangle packing of the 6x6 tangent covariance.

SQUARE files and separate covariance files store the 21 entries on and below the
diagonal, `c11 c21 c22 c31 ... c66`. Everything that reads or writes them uses
these two functions, so the order is the same everywhere.
"""

import numpy as np

# (row, col) of each lower-triangle entry, row-major (21 pairs)
_LOWER_INDICES = [(i, j) for i in range(6) for j in range(i + 1)]


def pack_lower_triangular(cov: np.ndarray) -> list[float]:
  """Row-major lower-triangle entries of a symmetric 6x6 matrix (21 values)."""
  return [float(cov[i, j]) for i, j in _LOWER_INDICES]


def unpack_lower_triangular(entries: list[float]) -> np.ndarray:
  """Expand 21 row-major lower-triangle entries into a symmetric 6x6 matrix."""
  cov = np.zeros((6, 6))
  for k, (i, j) in enumerate(_LOWER_INDICES):
    cov[i, j] = cov[j, i] = entries[k]
  return cov
