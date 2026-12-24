"""Tests for the separation of slow disorder from the bath."""

import math

import numpy as np
import pytest
from scipy.signal import lfilter

from bathforge.disorder import slow_disorder
from bathforge.series import FloatArray, GapSeries

SLOW_WIDTH, FAST_WIDTH = 80.0, 120.0
SLOW_TIME = 2e5
"""Relaxation time of the slow part in fs."""


def relaxing(
    rng: np.random.Generator, frames: int, step: float, time: float
) -> FloatArray:
    """Draw exact samples of a fluctuation of unit variance that relaxes in ``time``."""
    decay = math.exp(-step / time)
    noise = rng.normal(size=frames) * math.sqrt(1.0 - decay**2)
    noise[0] = rng.normal()
    values: FloatArray = lfilter([1.0], [1.0, -decay], noise)
    return values


def slow_and_fast(rng: np.random.Generator, frames: int, step: float) -> FloatArray:
    """Draw a gap with a 200 ps and a 100 fs relaxation."""
    slow = SLOW_WIDTH * relaxing(rng, frames, step, SLOW_TIME)
    return 12500.0 + slow + FAST_WIDTH * relaxing(rng, frames, step, 100.0)


def test_slow_and_fast_parts_are_separated() -> None:
    rng = np.random.default_rng(43)
    short = [slow_and_fast(rng, 8000, 5.0) for _ in range(10)]
    bath = GapSeries(tuple(short), 5.0)
    # 100 ns of frames that are 50 ps apart.
    snapshots = GapSeries((slow_and_fast(rng, 2000, 5e4),), 5e4)
    result = slow_disorder(snapshots, bath, max_lag=1000.0)
    assert result.timescale == 40000.0

    # The slow part moves a little within 40 ps, and that share belongs to J.
    ratio = result.timescale / SLOW_TIME
    share = 2.0 / ratio * (1.0 - (1.0 - math.exp(-ratio)) / ratio)
    slow = share * SLOW_WIDTH**2
    assert result.variance_error < 0.2 * slow
    assert abs(result.variance - slow) < 2.0 * result.variance_error
    assert result.width == pytest.approx(math.sqrt(slow), rel=0.1)
    fast = FAST_WIDTH**2 + (1.0 - share) * SLOW_WIDTH**2
    assert result.fast_variance == pytest.approx(fast, rel=0.05)
    assert result.mean == pytest.approx(12500.0, abs=15.0)


def test_errors_match_the_spread() -> None:
    rng = np.random.default_rng(47)
    results = []
    for _ in range(80):
        bath = GapSeries((slow_and_fast(rng, 6000, 5.0),), 5.0)
        snapshots = GapSeries((slow_and_fast(rng, 1000, 5e5),), 5e5)
        results.append(slow_disorder(snapshots, bath, max_lag=500.0))
    spread = np.std([r.variance for r in results])
    claimed = math.sqrt(np.mean([r.variance_error**2 for r in results]))
    assert claimed == pytest.approx(spread, rel=0.25)


def test_no_disorder_is_reported_as_none() -> None:
    rng = np.random.default_rng(53)
    fast = [FAST_WIDTH * relaxing(rng, 20000, 5.0, 100.0) for _ in range(3)]
    result = slow_disorder(
        GapSeries((fast[2][::100],), 500.0), GapSeries(tuple(fast[:2]), 5.0)
    )
    assert abs(result.variance) < 3.0 * result.variance_error
    small = slow_disorder(GapSeries((0.1 * fast[2],), 5.0), GapSeries((fast[0],), 5.0))
    assert small.variance < 0.0
    assert small.width == 0.0


def test_a_few_missing_snapshots_change_little() -> None:
    rng = np.random.default_rng(61)
    bath = GapSeries((slow_and_fast(rng, 6000, 5.0),), 5.0)
    whole = slow_and_fast(rng, 1000, 5e4)
    present = rng.random(1000) > 0.03
    full = slow_disorder(GapSeries((whole,), 5e4), bath, 500.0)
    damaged = GapSeries((np.where(present, whole, math.nan),), 5e4)
    result = slow_disorder(damaged, bath, 500.0)
    assert 10 < damaged.missing < 50
    assert abs(result.variance - full.variance) < 0.3 * full.variance_error
    assert result.variance_error == pytest.approx(full.variance_error, rel=0.1)
    # The others stay in order, so that neighbours are left out together.
    kept = slow_disorder(GapSeries((whole[present],), 5e4), bath, 500.0)
    assert (result.variance, result.variance_error) == (
        kept.variance,
        kept.variance_error,
    )


def test_a_few_snapshots_are_not_enough() -> None:
    rng = np.random.default_rng(1)
    bath = GapSeries((rng.normal(size=1000),), 5.0)
    with pytest.raises(ValueError, match="at least 8 snapshots with an energy"):
        slow_disorder(GapSeries((rng.normal(size=5),), 1e5), bath)
    failed = GapSeries((np.append(rng.normal(size=7), math.nan),), 1e5)
    with pytest.raises(ValueError, match="1 of 8 snapshots have no energy, more"):
        slow_disorder(failed, bath)
    with pytest.raises(ValueError, match=r"at least 8 .* are needed, got 7"):
        slow_disorder(failed, bath, max_missing=0.2)
