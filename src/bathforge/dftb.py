"""Energies and forces from DFTB+ for atoms surrounded by point charges.

DFTB+ is called through its C interface, so nothing is written to disk between steps.
That interface returns the forces on the QM atoms, but not those on the point charges.
They follow from the net charges q_A of the QM atoms. DFTB+ couples a point charge Q_B
to them by the sum over A of q_A Q_B / r_AB, and its energy is stationary with respect
to the q_A, so the derivative of that sum with q_A held fixed is exact.

`bathforge.parameters` downloads the parameter files that DFTB+ needs.
"""

import ctypes
import sys
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import ClassVar, Self

import numpy as np

from .series import FloatArray
from .workers import Worker

_DOUBLES = ctypes.POINTER(ctypes.c_double)


@dataclass(frozen=True, eq=False)
class Embedded:
    """The result of a calculation with point charges, in atomic units.

    Attributes:
        energy: Energy in hartree. It leaves out the interaction of the point charges
            with each other.
        gradient: Derivative of the energy by each atom position, in hartree/bohr.
        charge_gradient: Derivative by the position of each point charge.
        charges: Net charge of each atom.
    """

    energy: float
    gradient: FloatArray
    charge_gradient: FloatArray
    charges: FloatArray


class DftbPlus:
    """A DFTB+ calculation that is repeated for new positions.

    DFTB+ stops the whole Python process if it finds a mistake in the input or if its
    charges do not converge. It then prints the reason. The package from conda-forge
    also allows only one calculation at a time in each process, so close one before
    opening the next. `isolated_dftb` avoids both limits.

    A context manager closes the calculation even on a Python exception::

        with DftbPlus(input_file, output) as engine:
            result = engine.compute(positions, charges, places)
    """

    _active: ClassVar[DftbPlus | None] = None

    def __init__(self, input_file: str | Path, output: str | Path) -> None:
        """Read an input file in the HSD format of DFTB+.

        Args:
            input_file: It sets the elements, the parameters and the Hamiltonian. The
                positions in it are replaced in every calculation. The system must not
                be periodic.
            output: File for the messages of DFTB+.
        """
        if DftbPlus._active is not None:
            msg = "close the other DFTB+ calculation in this process first"
            raise RuntimeError(msg)
        self._library = _load_library()
        self._handle = (ctypes.c_void_p * 1)()
        tree = (ctypes.c_void_p * 1)()
        name = ctypes.c_char_p(str(input_file).encode())
        log = str(output).encode()
        # __exit__ cannot clean up an exception raised during construction.
        with ExitStack() as cleanup:
            DftbPlus._active = self
            cleanup.callback(self.close)
            self._library.dftbp_init(self._handle, log)
            self._library.dftbp_get_input_from_file(self._handle, name, tree)
            try:
                self._library.dftbp_process_input(self._handle, tree)
            finally:
                self._library.dftbp_input_final(tree)
            self.atoms: int = self._library.dftbp_get_nr_atoms(self._handle)
            cleanup.pop_all()

    def __enter__(self) -> Self:
        """Return this calculation if it is still open."""
        self._check_open()
        return self

    def __exit__(self, *_: object) -> None:
        """Close the calculation on leaving the block."""
        self.close()

    def _check_open(self) -> None:
        if DftbPlus._active is not self:
            msg = "this DFTB+ calculation is closed"
            raise RuntimeError(msg)

    def compute(
        self, positions: FloatArray, charges: FloatArray, places: FloatArray
    ) -> Embedded:
        """Return the energy and its derivatives.

        Args:
            positions: Position of each atom in bohr, one per row.
            charges: Point charges in units of e.
            places: Position of each point charge in bohr, one per row.
        """
        self._check_open()
        if positions.shape != (self.atoms, 3) or places.shape != (charges.size, 3):
            msg = f"{self.atoms} atoms and {charges.size} charges need x, y, z rows"
            raise ValueError(msg)
        library, handle = self._library, self._handle
        library.dftbp_set_coords(handle, _pointer(_copy(positions)))
        # The header calls this function dftbp_set_external_charge, but the library
        # does not have that name.
        library.dftbp_set_external_charges(
            handle, charges.size, _pointer(_copy(places)), _pointer(_copy(charges))
        )
        energy = ctypes.c_double()
        gradient, net = np.zeros((self.atoms, 3)), np.zeros(self.atoms)
        library.dftbp_get_energy(handle, ctypes.byref(energy))
        library.dftbp_get_gradients(handle, _pointer(gradient))
        library.dftbp_get_gross_charges(handle, _pointer(net))
        return Embedded(
            energy.value, gradient, _pull(positions, net, charges, places), net
        )

    def close(self) -> None:
        """Free the memory held by DFTB+ if the calculation is still open."""
        if DftbPlus._active is self:
            if self._handle[0] is not None:
                self._library.dftbp_final(self._handle)
            DftbPlus._active = None


def isolated_dftb(
    input_file: str | Path, directory: str | Path
) -> Worker[[FloatArray, FloatArray, FloatArray], Embedded]:
    """Return a function like `DftbPlus.compute` that runs in a process of its own.

    Python goes on when DFTB+ fails, and several of them can work at the same time.

    Args:
        input_file: Input for DFTB+; see `DftbPlus`.
        directory: Directory for the process, different for each molecule. DFTB+
            writes its files there, and prints to ``engine.log``.
    """
    return Worker(partial(_create, Path(input_file).absolute()), directory)


def _create(
    input_file: Path,
) -> Callable[[FloatArray, FloatArray, FloatArray], Embedded]:
    """Open a calculation in the current directory."""
    return DftbPlus(input_file, "output.txt").compute


def _pull(
    positions: FloatArray, net: FloatArray, charges: FloatArray, places: FloatArray
) -> FloatArray:
    """Return the derivative of the Coulomb energy by the point charge positions."""
    apart = places[:, None, :] - positions[None, :, :]
    distance = np.sqrt((apart**2).sum(axis=2))
    strength = charges[:, None] * net / distance**3
    gradient: FloatArray = -np.einsum("ba,bax->bx", strength, apart)
    return gradient


def _load_library() -> ctypes.CDLL:
    """Load the DFTB+ library from the Conda environment."""
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    path = Path(sys.prefix) / "lib" / f"libdftbplus{suffix}"
    library = ctypes.CDLL(str(path))
    library.dftbp_get_nr_atoms.restype = ctypes.c_int
    return library


def _copy(values: FloatArray) -> FloatArray:
    """Return the values in the memory layout that C expects."""
    return np.ascontiguousarray(values, dtype=np.float64)


def _pointer(values: FloatArray) -> object:
    """Return a pointer to the first value."""
    return values.ctypes.data_as(_DOUBLES)
