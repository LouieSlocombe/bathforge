"""Correlations between the energy-gap fluctuations of different sites.

Spectra and HEOM calculations with a separate bath for each site assume that the sites
fluctuate independently. The functions here check that assumption.

**When correlations matter.** ``benchmarks/shared_fluctuations.py`` compares separate
baths with HEOM calculations that treat shared fluctuations exactly, for two pairs of
sites like those of the FMO complex at 300 K:

- A correlation coefficient of 0.1 changes rates of energy transfer by up to 5%, and
  absorption by up to 3% of its peak. The warning is enough, and nothing else is needed.
- A coefficient of 0.3 changes rates by up to 16% and absorption by up to 11%. The
  exciton spectra of bathforge differ from HEOM by up to 14% even if nothing is shared,
  because they ignore relaxation. That is therefore the first thing to improve there.
- HEOM calculations need a shared bath above about 0.1. The coefficient is not enough to
  set it up. With 0.5, rates change by -43% to +31%, depending on which motions are
  shared. Two shared motions can even cancel at equal times, and still change rates by
  29%. `cross_correlation` shows them.

bathforge does not build shared baths, because simulations of the FMO complex have found
no correlation between its site energies (`Olbrich et al.
<https://doi.org/10.1021/jp1099514>`_). The script shows how to add one in QuTiP.

**Which trajectories show them.** The energies of the sites must come from the same
frames. This is the case if all pigments move in one simulation and all energies are
computed for each of its frames. If each simulation treats another pigment with quantum
mechanics, every site has its own trajectories, and nothing can be compared. In such a
trajectory, the other pigments follow a force field. Energies computed for them show
which motions of the surroundings are shared, but not the vibrations in J(w).
"""

import itertools
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.stats import t as t_distribution

from .analysis import block_edges
from .fluctuations import deviation, lagged_products
from .provenance import ResultWarning
from .series import FloatArray, GapSeries
from .spectral import lag_count

_FALSE_ALARM = 0.01


class CorrelationWarning(ResultWarning):
    """Two sites do not fluctuate independently."""


@dataclass(frozen=True, eq=False)
class SiteCorrelations:
    """Equal-time correlation coefficients of the energy gaps of several sites.

    Attributes:
        sites: Names of the sites, in the order of the rows and columns.
        coefficients: Correlation coefficient of each pair, from -1 to 1.
        errors: Standard error of each coefficient.
        blocks: Number of blocks behind the errors.
    """

    sites: tuple[str, ...]
    coefficients: FloatArray
    errors: FloatArray
    blocks: int

    def significant(self) -> dict[tuple[str, str], str]:
        """Describe each pair whose correlation is too large to be chance.

        The chance of naming any pair at all is 1% when the sites are independent.
        """
        pairs = math.comb(len(self.sites), 2)
        if not pairs:
            return {}
        limit = t_distribution.isf(0.5 * _FALSE_ALARM / pairs, self.blocks - 1)
        found = {}
        for i, j in itertools.combinations(range(len(self.sites)), 2):
            size, error = self.coefficients[i, j], self.errors[i, j]
            if abs(size) > limit * error:
                a, b = self.sites[i], self.sites[j]
                found[a, b] = (
                    f"the fluctuations of {a} and {b} are correlated "
                    f"({size:.2f} +/- {error:.2f}), which spectra and exports with a "
                    "separate bath for each site ignore"
                )
        return found


@dataclass(frozen=True, eq=False)
class CrossCorrelation:
    """The correlation between two sites as a function of the time between them.

    Attributes:
        times: Time in fs by which the second site is later than the first.
        coefficients: Correlation coefficient at each time.
        errors: Standard error of each coefficient.
    """

    times: FloatArray
    coefficients: FloatArray
    errors: FloatArray


def correlate_sites(
    sites: Mapping[str, GapSeries], max_lag: float | None = None
) -> SiteCorrelations:
    """Compute the equal-time correlation coefficients of all pairs of sites.

    Errors come from a jackknife over the same blocks as those of J(w).

    Args:
        sites: Energy gaps of each site. All must come from the same trajectories.
        max_lag: Longest lag in fs used for J(w). It sets the length of the blocks.

    Raises:
        ValueError: If the sites do not share frames.

    Warns:
        CorrelationWarning: For each correlation that is too large to be chance.
    """
    series = list(sites.values())
    _check_shared(sites)
    lags = lag_count(series[0], max_lag)
    products, squares = [], []
    for replicas in zip(*(s.replicas for s in series), strict=True):
        x, valid = map(np.array, zip(*map(deviation, replicas), strict=True))
        for start, stop in itertools.pairwise(block_edges(x.shape[1], lags)):
            part = x[:, start:stop]
            products.append(part @ part.T)
            # Entry (a, b) sums x_a^2 over the frames in which b is present too.
            squares.append(part**2 @ valid[:, start:stop].T)
    values, errors = _jackknife(
        np.array(products), np.array(squares), np.swapaxes(squares, 1, 2)
    )
    result = SiteCorrelations(tuple(sites), values, errors, len(products))
    for message in result.significant().values():
        warnings.warn(message, CorrelationWarning, stacklevel=2)
    return result


def cross_correlation(
    first: GapSeries, second: GapSeries, max_lag: float | None = None
) -> CrossCorrelation:
    """Compute the correlation of two sites at different times.

    It shows shared motions that cancel at equal times, such as a slow motion that
    shifts both sites alike and a vibration that shifts them in opposite directions.

    Args:
        first: Energy gaps of one site.
        second: Energy gaps of the other site, from the same trajectories.
        max_lag: Longest time between the sites in fs; by default a tenth of the
            shortest trajectory.
    """
    _check_shared({"the first": first, "the second": second})
    lags = lag_count(first, max_lag)
    blocks: list[list[FloatArray]] = []
    for replicas in zip(first.replicas, second.replicas, strict=True):
        (x, seen), (y, present) = map(deviation, replicas)
        terms = ((x, y), (x**2, present), (seen, y**2))
        for start, stop in itertools.pairwise(block_edges(x.size, lags)):
            sums = []
            for a, b in terms:
                later = lagged_products(a, start, stop, lags, b)
                earlier = lagged_products(b, start, stop, lags, a)
                sums.append(np.append(earlier[:0:-1], later))
            blocks.append(sums)
    values, errors = _jackknife(*np.swapaxes(blocks, 0, 1))
    times = np.arange(-lags, lags + 1) * first.timestep
    return CrossCorrelation(times, values, errors)


def _check_shared(sites: Mapping[str, GapSeries]) -> None:
    """Refuse sites that do not come from the same frames."""
    names = list(sites)
    reference = sites[names[0]]
    for name, series in sites.items():
        if not series.trajectories:
            msg = f"the trajectories of {name} are not known, so it cannot be compared"
            raise ValueError(msg)
        sizes = [replica.size for replica in series.replicas]
        if (
            series.trajectories != reference.trajectories
            or series.timestep != reference.timestep
            or sizes != [replica.size for replica in reference.replicas]
        ):
            msg = f"{names[0]} and {name} come from different trajectories"
            raise ValueError(msg)


def _jackknife(
    products: FloatArray, squares: FloatArray, others: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return coefficients and errors from sums over each block."""
    count = len(products)
    parts = (products, squares, others)
    totals = [part.sum(axis=0) for part in parts]
    whole = _coefficient(*totals)
    samples = _coefficient(
        *(total - part for total, part in zip(totals, parts, strict=True))
    )
    return whole, np.sqrt(count - 1) * np.std(samples, axis=0)


def _coefficient(
    products: FloatArray, squares: FloatArray, others: FloatArray
) -> FloatArray:
    """Return products/sqrt(squares*others), or 0 for a site that does not move."""
    size = np.sqrt(np.maximum(squares * others, 0.0))
    return np.divide(products, size, out=np.zeros_like(size), where=size > 0.0)
