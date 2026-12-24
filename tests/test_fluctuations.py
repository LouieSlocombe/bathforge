"""Tests for filling in missing frames."""

import math

import numpy as np
import pytest

from bathforge.fluctuations import fill_missing

DECAY = 0.9
VARIANCE = 4.0


def test_missing_frames_are_predicted_from_the_frames_around_them() -> None:
    # In this series, each frame depends on the one before it alone, so the best
    # prediction and its error are known.
    rng = np.random.default_rng(5)
    noise = rng.normal(size=60000) * math.sqrt(VARIANCE * (1.0 - DECAY**2))
    noise[0] = rng.normal() * math.sqrt(VARIANCE)
    x = noise.copy()
    for t in range(1, x.size):
        x[t] += DECAY * x[t - 1]
    x += 12500.0
    x[0] = x[100] = x[200:202] = x[300:311] = math.nan
    [part] = fill_missing([x])

    y = x - np.nanmean(x)
    close = pytest.approx
    spread = math.sqrt(VARIANCE)
    assert part.values[0] == close(DECAY * y[1], abs=0.03 * spread)
    assert part.unseen[0, 0] == close(VARIANCE * (1.0 - DECAY**2), rel=0.05)
    # The inverse of the covariance matrix couples neighbours only.
    own, next_one = 1.0 + DECAY**2, -DECAY
    scale = VARIANCE * (1.0 - DECAY**2)
    middle = DECAY / own * (y[99] + y[101])
    assert part.values[100] == close(middle, abs=0.03 * spread)
    assert part.unseen[100, 0] == close(scale / own, rel=0.05)
    errors = scale * np.linalg.inv([[own, next_one], [next_one, own]])
    pair = errors @ [y[199], y[202]] * DECAY / scale
    assert part.values[200:202] == close(pair, abs=0.03 * spread)
    assert part.unseen[200, :2] == close(errors[0], rel=0.05)
    assert part.unseen[201, :2] == close([errors[1, 1], 0.0], rel=0.05)

    # Eleven frames in a row are too many.
    filled = np.flatnonzero(np.isnan(x) & (part.present == 1.0))
    assert filled.tolist() == [0, 100, 200, 201]
    assert not part.values[300:311].any()
    assert np.count_nonzero(part.unseen) == 5
    known = ~np.isnan(x)
    assert part.values[known] == close(y[known])
