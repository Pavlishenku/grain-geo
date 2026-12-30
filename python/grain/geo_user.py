"""Soil models of the user, laws of a shared library.

A library (.so, .dll) is written in C, C++ or Fortran against the plain C header of Grain
(:func:`interface_header`), or in the published convention of the user models of PLAXIS (``User_Mod``).
:class:`UserModelLibrary` opens it and tells its models, their parameters and their state variables;
:meth:`UserModelLibrary.model` gives the values of the parameters by their names, and the
:class:`UserModel` obtained goes in a :class:`grain.geo.SoilMaterial` of the model ``USER_DEFINED``.

Opening a library runs its code, with the rights of the program: open only the files you trust. Reading a
file of materials that names one does not open it; a calculation with the material does.

Conventions of a library of Grain: SI units, stresses tension positive, effective. A library in the
convention of PLAXIS is called in kPa and days, and its parameters are given in the units it declares.
"""

from __future__ import annotations

import dataclasses
import math
import os
import pathlib
from collections.abc import Iterator, Sequence
from typing import Any

from grain._enums import Choice, coerce
from grain._norms import call
from grain.errors import ModelError, NotFoundError
from grain.params import _strict

__all__ = ["UserConvention", "UserQuantity", "UserModel", "UserModelDescription", "UserModelLibrary", "interface_header"]

class UserConvention(Choice):
    """How a library of soil models is called."""

    GRAIN = "grain"
    PLAXIS = "plaxis"

@_strict
@dataclasses.dataclass(frozen=True)
class UserModel:
    """A model of a library with the values of its parameters.

    :meth:`UserModelLibrary.model` makes one from the names of the parameters.

    Attributes
    ----------
    library : str
        The path of the file; a relative one is taken from the working directory of the program.
    parameters : tuple of float
        In the order and the units of the library.
    number : int
        The number of the model in the library, from 1 (default).
    convention : UserConvention
        GRAIN (default) or PLAXIS.

    Examples
    --------
    >>> from grain import geo_user
    >>> geo_user.UserModel("lois.so", (30e6, 0.25)).number
    1
    """

    library: str
    parameters: Sequence[float]
    number: int = 1
    convention: UserConvention = UserConvention.GRAIN

    def __post_init__(self) -> None:
        object.__setattr__(self, "convention", coerce(UserConvention, self.convention, "UserModel.convention"))
        object.__setattr__(self, "library", os.fspath(self.library))
        object.__setattr__(self, "parameters", tuple(float(p) for p in self.parameters))
        if not self.library:
            raise ModelError("UserModel: library is the path of a file, got an empty one")
        if self.number < 1:
            raise ModelError(f"UserModel: number must be >= 1, got {self.number}")
        if not all(math.isfinite(p) for p in self.parameters):
            raise ModelError(f"UserModel: the parameters must be finite, got {self.parameters}")

    def _raw(self) -> dict[str, Any]:
        return {"library": self.library, "convention": self.convention.value, "number": int(self.number),
                "parameters": list(self.parameters)}

@_strict
@dataclasses.dataclass(frozen=True)
class UserQuantity:
    """A parameter or a state variable of a model, as its library describes it.

    Attributes
    ----------
    name : str
        Empty when the library does not say.
    unit : str
        As the library writes it.
    """

    name: str
    unit: str

@_strict
@dataclasses.dataclass(frozen=True)
class UserModelDescription:
    """A model of a library, as the library describes it.

    Attributes
    ----------
    number : int
        In the library, from 1.
    name : str
        Empty when the library does not say.
    parameters : tuple of UserQuantity
        Empty when the library does not describe them.
    state : tuple of UserQuantity
        The state variables, in the order of the columns of :attr:`grain.geo.StressPoints.user_state`.
    time_dependent : bool
        Whether its stresses depend on the duration of the phases.
    reduces_strength : bool
        Whether a safety phase may use it: the library reduces its own strengths.
    """

    number: int
    name: str
    parameters: tuple[UserQuantity, ...]
    state: tuple[UserQuantity, ...]
    time_dependent: bool
    reduces_strength: bool

class UserModelLibrary:
    """The soil models of a shared library.

    Opening it runs its code: open only the files you trust. It stays loaded until the program ends; a
    library compiled again is read by a new program, or under another name.

    Parameters
    ----------
    path : str or os.PathLike
        The file (.so, .dll).
    convention : UserConvention or str
        GRAIN (default) or PLAXIS.

    Raises
    ------
    ModelError
        A file that is not found, that the system refuses, or that has not the expected function.

    References
    ----------
    PLAXIS, Material Models Manual, chapter
    « User-defined soil models ».

    Examples
    --------
    >>> from grain import geo_user
    >>> try:
    ...     geo_user.UserModelLibrary("absente.so")
    ... except grain.ModelError as refused:
    ...     print("fichier introuvable" in str(refused))
    True
    """

    def __init__(self, path: str | os.PathLike[str], *, convention: UserConvention | str = UserConvention.GRAIN) -> None:
        self._path = os.fspath(path)
        self._convention = coerce(UserConvention, convention, "UserModelLibrary.convention")
        described = call("geo_user_models", self._path, self._convention.value)
        self._models = tuple(
            UserModelDescription(number, m["name"], tuple(UserQuantity(*q) for q in m["parameters"]),
                                 tuple(UserQuantity(*q) for q in m["state"]), m["time_dependent"], m["reduces_strength"])
            for number, m in enumerate(described, start=1))

    @property
    def path(self) -> str:
        """The path of the file."""
        return self._path

    @property
    def convention(self) -> UserConvention:
        """The convention in which the library is called."""
        return self._convention

    def __len__(self) -> int:
        return len(self._models)

    def __iter__(self) -> Iterator[UserModelDescription]:
        return iter(self._models)

    def __getitem__(self, name: str) -> UserModelDescription:
        """The description of a model, by its name."""
        for m in self._models:
            if m.name == name:
                return m
        raise NotFoundError(f"UserModelLibrary {self._path!r}: no model {name!r}; it has {[m.name for m in self._models]}")

    def __repr__(self) -> str:
        return f"UserModelLibrary({self._path!r}, convention={self._convention.value!r}, models={[m.name for m in self._models]})"

    def model(self, name: str, parameters: dict[str, float]) -> UserModel:
        """A model with the values of its parameters.

        Parameters
        ----------
        name : str
            Of the model.
        parameters : dict of str to float
            A value for each parameter, by its name in the library and in its unit.

        Returns
        -------
        UserModel
            To give to a :class:`grain.geo.SoilMaterial`.

        Raises
        ------
        NotFoundError
            No model of this name.
        ModelError
            A parameter missing, or not known.
        """
        described = self[name]
        names = [p.name for p in described.parameters]
        missing, unknown = [n for n in names if n not in parameters], [n for n in parameters if n not in names]
        if missing or unknown:
            raise ModelError(f"{name}: parameters missing {missing}, not known {unknown}; the model takes "
                             + ", ".join(f"{p.name} [{p.unit}]" for p in described.parameters))
        return UserModel(self._path, tuple(parameters[n] for n in names), described.number, self._convention)

def interface_header() -> pathlib.Path:
    """The C header a library of soil models is compiled against.

    Returns
    -------
    pathlib.Path
        The file ``udsm.h``, whose comments are the reference of the interface: tasks, order of the
        components, signs, units, state of a point, attributes of a model.

    Examples
    --------
    >>> from grain import geo_user
    >>> geo_user.interface_header().name
    'udsm.h'
    """
    return pathlib.Path(__file__).with_name("udsm.h")
