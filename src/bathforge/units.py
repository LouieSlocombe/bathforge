"""Physical constants and unit conversions.

Every public function in bathforge takes and returns energies in cm^-1, times in
fs and temperatures in K. Frequencies are given as the energy hbar*w in cm^-1.
"""

import math
from types import MappingProxyType
from typing import Final

SPEED_OF_LIGHT: Final = 2.99792458e-5
"""Speed of light in cm/fs."""

HBAR: Final = 1.0 / (2.0 * math.pi * SPEED_OF_LIGHT)
"""Reduced Planck constant in cm^-1 fs."""

BOLTZMANN: Final = 0.695034800
"""Boltzmann constant in cm^-1/K."""

BOHR: Final = 0.529177210544
"""Atomic unit of length in angstrom."""

DEBYE: Final = 2.541746473
"""Atomic unit of dipole moment in debye."""

ENERGY_UNITS: Final = MappingProxyType(
    {
        "cm-1": 1.0,
        "eV": 8065.543937,
        "meV": 8.065543937,
        "hartree": 219474.6313632,
        "kJ/mol": 83.59347227,
        "kcal/mol": 349.7550879,
    }
)
"""Size of each supported energy unit in cm^-1."""

TIME_UNITS: Final = MappingProxyType({"fs": 1.0, "ps": 1e3, "ns": 1e6})
"""Length of each supported time unit in fs."""

LENGTH_UNITS: Final = MappingProxyType({"angstrom": 1.0, "nm": 10.0, "bohr": BOHR})
"""Size of each supported unit of length in angstrom."""


def energy_factor(unit: str) -> float:
    """Return the factor that converts an energy in ``unit`` to cm^-1."""
    try:
        return ENERGY_UNITS[unit]
    except KeyError:
        known = ", ".join(ENERGY_UNITS)
        msg = f"unknown energy unit {unit!r}; choose one of: {known}"
        raise ValueError(msg) from None


def time_factor(unit: str) -> float:
    """Return the factor that converts a time in ``unit`` to fs."""
    try:
        return TIME_UNITS[unit]
    except KeyError:
        known = ", ".join(TIME_UNITS)
        msg = f"unknown time unit {unit!r}; choose one of: {known}"
        raise ValueError(msg) from None


def length_factor(unit: str) -> float:
    """Return the factor that converts a length in ``unit`` to angstrom."""
    try:
        return LENGTH_UNITS[unit]
    except KeyError:
        known = ", ".join(LENGTH_UNITS)
        msg = f"unknown unit of length {unit!r}; choose one of: {known}"
        raise ValueError(msg) from None


def thermal_energy(temperature: float) -> float:
    """Return k_B T in cm^-1 for a temperature in K."""
    if not (math.isfinite(temperature) and temperature > 0.0):
        msg = f"temperature must be positive and finite, got {temperature}"
        raise ValueError(msg)
    return BOLTZMANN * temperature


def nyquist_energy(timestep: float) -> float:
    """Return the highest resolvable hbar*w in cm^-1 for a frame spacing in fs."""
    return math.pi * HBAR / timestep
