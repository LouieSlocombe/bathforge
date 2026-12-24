"""Fluctuations of an energy gap about its mean, with missing frames filled in.

C(t) could be computed from the pairs of frames that both have an energy. Missing frames
do not bias that estimate, but each one adds noise at every frequency. Where J is small,
this noise can exceed the error of J, even if only 1% of the frames are missing.

Up to 10 missing frames in a row are therefore replaced by the best linear prediction
from the frames around them, which follows from C(t). A few passes find C(t) and the
missing energies together. Predictions fluctuate less than the true energies, so the
expected covariance of their errors is added to C(t). This is the method of expectation
maximisation for normally distributed energies. Longer stretches stay empty, and the
pairs that need them are left out.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve, toeplitz

if TYPE_CHECKING:
    from .series import FloatArray

_LONGEST = 10
"""Most missing frames in a row to fill in."""
_NEIGHBOURS = 20
"""Frames on either side to predict from. Results with 80 are no better."""
_PASSES = 4
_RIDGE = 1e-8
"""Variance added to every frame, relative to C(0), so that a solution exists."""


@dataclass(frozen=True, eq=False)
class Fluctuation:
    """The deviation of one trajectory from its mean.

    Attributes:
        values: Deviation of each frame, or 0 where it is unknown.
        present: 1 for a frame with a value, also if it is filled in, and 0 for others.
        unseen: Covariance of the error of a frame that is filled in with the error of
            the frame 0, 1, 2, ... later in the same stretch, and 0 everywhere else.
    """

    values: FloatArray
    present: FloatArray
    unseen: FloatArray

    def products(
        self, start: int, stop: int, lags: int
    ) -> tuple[FloatArray, FloatArray]:
        """Return the sum of x(t) x(t + lag) for each lag, and the number of pairs.

        The sum runs over the frames t from ``start`` up to but not including ``stop``.
        """
        sums = lagged_products(self.values, start, stop, lags)
        inside = min(lags + 1, _LONGEST)
        sums[:inside] += self.unseen[start:stop, :inside].sum(axis=0)
        return sums, lagged_products(self.present, start, stop, lags).round()


def fill_missing(replicas: Sequence[FloatArray]) -> tuple[Fluctuation, ...]:
    """Return the fluctuation of each trajectory of one site.

    Args:
        replicas: Values along each trajectory, with NaN for missing frames.
    """
    parts = []
    work = []
    for replica in replicas:
        values, present = deviation(replica)
        known = present.astype(bool)
        part = Fluctuation(values, present, np.zeros((values.size, _LONGEST)))
        parts.append(part)
        for stretch in _short_stretches(known):
            # Interpolation is only the start. The passes below improve on it.
            values[stretch] = np.interp(stretch, np.flatnonzero(known), values[known])
            present[stretch] = 1.0
            work.append((part, known, stretch))
    for _ in range(_PASSES if work else 0):
        covariance = _covariance(parts)
        if covariance[0, 0] > 0.0:
            for part, known, stretch in work:
                _predict(part, known, stretch, covariance)
    return tuple(parts)


def deviation(replica: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the deviation from the mean, and 1 or 0 for present or missing frames.

    The deviation is 0 where the frame is missing, so that it adds nothing to a sum of
    products. The second array gives the number of terms in that sum.
    """
    valid = ~np.isnan(replica)
    # The mean of equal numbers can differ from them by rounding. Taking one of them
    # off first makes the deviation of a constant exactly zero.
    shifted = replica - replica[valid.argmax()]
    return np.where(valid, shifted - np.nanmean(shifted), 0.0), valid.astype(np.float64)


def lagged_products(
    x: FloatArray, start: int, stop: int, lags: int, y: FloatArray | None = None
) -> FloatArray:
    """Return the sum of x(t) y(t + lag) for each lag from 0 to ``lags``.

    The sum runs over ``start <= t < stop`` with ``t + lag`` inside ``y``, so the
    results for adjacent ranges add up to the result for the whole. By default, ``y``
    is ``x``.
    """
    head, tail = x[start:stop], (x if y is None else y)[start : stop + lags]
    size = 2 ** int(np.ceil(np.log2(head.size + tail.size)))
    # For a full autocorrelation (or the last block), both slices are identical.
    first = np.fft.rfft(head, size)
    same = y is None and head.size == tail.size
    second = first if same else np.fft.rfft(tail, size)
    products: FloatArray = np.fft.irfft(first.conj() * second, size)[: lags + 1]
    return products


def _short_stretches(known: NDArray[np.bool]) -> list[NDArray[np.intp]]:
    """Return the frames of each missing stretch that is short enough to fill in."""
    missing = np.flatnonzero(~known)
    stretches = np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1)
    return [stretch for stretch in stretches if 0 < stretch.size <= _LONGEST]


def _covariance(parts: Sequence[Fluctuation]) -> FloatArray:
    """Return the covariance matrix of frames that lie next to each other.

    The sums at every lag are divided by the same number, although they have different
    numbers of pairs. This keeps the matrix from having negative eigenvalues.
    """
    size = 2 * _NEIGHBOURS + _LONGEST
    sums = np.zeros(size)
    for part in parts:
        lags = min(size, part.values.size) - 1
        sums[: lags + 1] += part.products(0, part.values.size, lags)[0]
    matrix: FloatArray = toeplitz(sums / sum(part.present.sum() for part in parts))
    return matrix


def _predict(
    part: Fluctuation,
    known: NDArray[np.bool],
    stretch: NDArray[np.intp],
    covariance: FloatArray,
) -> None:
    """Replace the values of one stretch by their best linear prediction."""
    first = max(stretch[0] - _NEIGHBOURS, 0)
    around = np.flatnonzero(known[first : stretch[-1] + 1 + _NEIGHBOURS])
    inside = stretch - first
    shared = covariance[np.ix_(around, inside)]
    ridge = _RIDGE * covariance[0, 0] * np.eye(around.size)
    neighbours = covariance[np.ix_(around, around)] + ridge
    weights = solve(neighbours, shared, assume_a="pos")
    part.values[stretch] = part.values[first + around] @ weights
    errors = covariance[np.ix_(inside, inside)] - shared.T @ weights
    for lag in range(stretch.size):
        part.unseen[stretch[: stretch.size - lag], lag] = np.diagonal(errors, lag)
