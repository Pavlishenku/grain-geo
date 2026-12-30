"""Consolidation at large strains of deposited slurries.

Tailings, dredged mud and waste clays settle by metres under their own weight: the thickness, the void
ratio and the permeability change with the consolidation. A :class:`Deposit` is a pile of :class:`Lift`,
put down at once or at a constant rate; :meth:`Deposit.consolidate` solves the equation of Gibson, England
and Hussey (1967) in the volume of solids, one-dimensional, the soil saturated.

- A :class:`Soil` is the density of its solids and two laws of the void ratio: :class:`Compressibility`
  (e = A (sigma' + Z)^B) or :class:`CompressibilityTable`, :class:`Permeability` (k = C e^D) or
  :class:`PermeabilityTable`.
- The surface is drained, the base impervious or drained.

SI units, times in seconds; compression positive. Sedimentation, creep and drying are not covered.

Examples
--------
The waste clay of the predictions gathered by Townsend and McVay (1990), 9.6 m at a void ratio of 14.8:
published programs find 6.7 m to 6.8 m after a year and 4.1 m to 4.2 m at the end:

>>> from grain import slurry
>>> year = 365 * 86400.0
>>> clay = slurry.Soil("waste clay", G_s=2.82, compressibility=slurry.Compressibility(A=7.72, B=-0.22),
...                    permeability=slurry.Permeability(C=2.931e-12, D=4.65))
>>> deposit = slurry.Deposit([slurry.Lift(clay, height=9.6, e_0=14.8)])
>>> result = deposit.consolidate(duration=year)
>>> round(result.history[-1].height, 1), round(result.final_height, 1)
(6.8, 4.1)
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

from grain import _grain
from grain.errors import _from_extension
from grain.params import _strict

__all__ = ["Compressibility", "CompressibilityTable", "Permeability", "PermeabilityTable", "Soil", "Lift", "Surcharge",
           "Control", "Deposit", "Point", "Profile", "State", "Consolidation"]

_GAMMA_W = 9.81e3

def _engine(function: Callable[..., Any], *arguments: Any) -> Any:
    try:
        return function(*arguments)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None

@_strict
@dataclasses.dataclass(frozen=True)
class Compressibility:
    """e = A ((sigma' + Z) / 1 kPa)^B (Liu and Znidarcic 1991); the power law when Z = 0.

    Attributes
    ----------
    A : float
        Void ratio at sigma' + Z = 1 kPa [-].
    B : float
        Exponent [-], negative.
    Z : float
        [Pa]; the void ratio under no stress is then A (Z / 1 kPa)^B.

    Examples
    --------
    >>> from grain import slurry
    >>> slurry.Compressibility(A=8.075, B=-0.234, Z=71.3).Z
    71.3
    """

    A: float
    B: float
    Z: float = 0.0

    def _raw(self) -> dict[str, Any]:
        return {"A": float(self.A), "B": float(self.B), "Z": float(self.Z), "table": []}

@_strict
@dataclasses.dataclass(frozen=True)
class CompressibilityTable:
    """Measured points of the compressibility, e linear in ln sigma' between two of them.

    Attributes
    ----------
    points : sequence of (sigma', e)
        [Pa], [-]; sigma' increasing, e decreasing. From a point at no stress, e is linear in sigma'. The end
        segments go on beyond the table.

    Examples
    --------
    >>> from grain import slurry
    >>> len(slurry.CompressibilityTable([(100.0, 9.0), (1e3, 6.0), (10e3, 4.0)]).points)
    3
    """

    points: Sequence[tuple[float, float]]

    def _raw(self) -> dict[str, Any]:
        return {"A": 0.0, "B": 0.0, "Z": 0.0, "table": [(float(s), float(e)) for s, e in self.points]}

@_strict
@dataclasses.dataclass(frozen=True)
class Permeability:
    """k = C e^D (Somogyi 1980).

    Attributes
    ----------
    C : float
        k at e = 1 [m/s].
    D : float
        Exponent [-].

    Examples
    --------
    >>> from grain import slurry
    >>> slurry.Permeability(C=2.931e-12, D=4.65).D
    4.65
    """

    C: float
    D: float

    def _raw(self) -> dict[str, Any]:
        return {"C": float(self.C), "D": float(self.D), "table": []}

@_strict
@dataclasses.dataclass(frozen=True)
class PermeabilityTable:
    """Measured points of the permeability, ln k linear in ln e between two of them.

    Attributes
    ----------
    points : sequence of (e, k)
        [-], [m/s], both increasing. The end segments go on beyond the table.

    Examples
    --------
    >>> from grain import slurry
    >>> len(slurry.PermeabilityTable([(4.0, 2e-9), (9.0, 8e-8)]).points)
    2
    """

    points: Sequence[tuple[float, float]]

    def _raw(self) -> dict[str, Any]:
        return {"C": 0.0, "D": 0.0, "table": [(float(e), float(k)) for e, k in self.points]}

@_strict
@dataclasses.dataclass(frozen=True)
class Soil:
    """A soil put down as a slurry.

    Attributes
    ----------
    name : str
    G_s : float
        Density of its solids over that of water [-].
    compressibility : Compressibility or CompressibilityTable
    permeability : Permeability or PermeabilityTable

    Examples
    --------
    >>> from grain import slurry
    >>> clay = slurry.Soil("clay", 2.82, slurry.Compressibility(7.72, -0.22), slurry.Permeability(2.931e-12, 4.65))
    >>> round(clay.void_ratio(1e3), 2), round(clay.effective_stress(7.72))
    (7.72, 1000)
    >>> clay.permeability_at(1.0)
    2.931e-12
    """

    name: str
    G_s: float
    compressibility: Compressibility | CompressibilityTable
    permeability: Permeability | PermeabilityTable

    def _raw(self) -> dict[str, Any]:
        return {"name": self.name, "G_s": float(self.G_s), "compressibility": self.compressibility._raw(),
                "permeability": self.permeability._raw()}

    def void_ratio(self, effective_stress: float) -> float:
        """The void ratio under an effective stress.

        Parameters
        ----------
        effective_stress : float
            [Pa].

        Returns
        -------
        float
        """
        return float(_engine(_grain.slurry_void_ratio, self._raw(), float(effective_stress)))

    def effective_stress(self, void_ratio: float) -> float:
        """The effective stress that gives a void ratio.

        Parameters
        ----------
        void_ratio : float

        Returns
        -------
        float
            [Pa].
        """
        return float(_engine(_grain.slurry_stress, self._raw(), float(void_ratio)))

    def permeability_at(self, void_ratio: float) -> float:
        """The permeability at a void ratio.

        Parameters
        ----------
        void_ratio : float

        Returns
        -------
        float
            [m/s].
        """
        return float(_engine(_grain.slurry_permeability, self._raw(), float(void_ratio)))

@_strict
@dataclasses.dataclass(frozen=True)
class Lift:
    """A layer put down.

    Attributes
    ----------
    soil : Soil
    height : float
        Of the slurry at e_0 [m].
    e_0 : float
        Void ratio as deposited [-], at most that of the soil under no stress.
    start : float
        [s].
    duration : float
        Of the deposition, at a constant rate of solids [s]; 0: at once.

    Examples
    --------
    >>> from grain import slurry
    >>> clay = slurry.Soil("clay", 2.82, slurry.Compressibility(7.72, -0.22), slurry.Permeability(2.931e-12, 4.65))
    >>> round(slurry.Lift(clay, height=9.6, e_0=14.8).solids, 4)
    0.6076
    """

    soil: Soil
    height: float
    e_0: float
    start: float = 0.0
    duration: float = 0.0

    @property
    def solids(self) -> float:
        """The volume of its solids per unit area [m]."""
        return self.height / (1 + self.e_0)

@_strict
@dataclasses.dataclass(frozen=True)
class Surcharge:
    """A pressure on the surface, from a time on until the next one.

    Attributes
    ----------
    time : float
        [s].
    pressure : float
        [Pa].

    Examples
    --------
    >>> from grain import slurry
    >>> slurry.Surcharge(time=0.0, pressure=5e3).pressure
    5000.0
    """

    time: float
    pressure: float

@_strict
@dataclasses.dataclass(frozen=True)
class Control:
    """The accuracy of the calculation.

    Attributes
    ----------
    cells : int
        Slices of equal solids in a lift.
    tolerance : float
        Of the void ratio over a time step, relative to 1 + e.
    max_steps : int

    Examples
    --------
    >>> from grain import slurry
    >>> slurry.Control(cells=200).tolerance
    0.0001
    """

    cells: int = 100
    tolerance: float = 1e-4
    max_steps: int = 100000

@dataclasses.dataclass(frozen=True)
class Point:
    """The soil at the middle of a slice.

    Attributes
    ----------
    lift : int
        Number of its lift, from 0.
    solids : float
        Volume of solids below, per unit area [m].
    elevation : float
        Above the base [m].
    e : float
        Void ratio [-].
    effective_stress, excess_pressure : float
        [Pa].
    k : float
        Permeability [m/s].
    """

    lift: int
    solids: float
    elevation: float
    e: float
    effective_stress: float
    excess_pressure: float
    k: float

@dataclasses.dataclass(frozen=True)
class Profile:
    """The soil over the height at a time.

    Attributes
    ----------
    time : float
        [s]; infinity at the end of the consolidation.
    points : tuple of Point
        From the base upwards.
    """

    time: float
    points: tuple[Point, ...] = dataclasses.field(repr=False)

    @classmethod
    def _of(cls, raw: dict[str, Any]) -> Profile:
        return cls(raw["time"], tuple(Point(*p) for p in raw["points"]))

@dataclasses.dataclass(frozen=True)
class State:
    """The deposit after a time step.

    Attributes
    ----------
    time : float
        [s].
    height : float
        [m].
    deposited_height : float
        Of the lifts put down so far, at their e_0 [m].
    base_excess_pressure : float
        [Pa].
    base_void_ratio : float
        [-].
    """

    time: float
    height: float
    deposited_height: float
    base_excess_pressure: float
    base_void_ratio: float

    @property
    def settlement(self) -> float:
        """What the height lost by the consolidation [m]."""
        return self.deposited_height - self.height

@dataclasses.dataclass(frozen=True)
class Consolidation:
    """What :meth:`Deposit.consolidate` gives.

    Attributes
    ----------
    history : tuple of State
        After each step; two at the instant of a lift or of a surcharge, before and after.
    profiles : tuple of Profile
        At the times asked for and at the end of the calculation.
    final_height : float
        Once consolidated [m], all the lifts down and under the last surcharge.
    final_profile : Profile
    """

    history: tuple[State, ...] = dataclasses.field(repr=False)
    profiles: tuple[Profile, ...] = dataclasses.field(repr=False)
    final_height: float
    final_profile: Profile = dataclasses.field(repr=False)

@_strict
@dataclasses.dataclass(frozen=True)
class Deposit:
    """Lifts put down one on the other.

    Attributes
    ----------
    lifts : sequence of Lift
        From the base upwards, each one after the end of the previous one.
    surcharge : sequence of Surcharge
        In the order of time; none by default.
    drained_base : bool
        No excess pressure at the base, instead of no flow.
    gamma_w : float
        Unit weight of water [N/m3].

    Examples
    --------
    Two lifts, the second one put down in 60 days and then loaded:

    >>> from grain import slurry
    >>> day = 86400.0
    >>> clay = slurry.Soil("clay", 2.82, slurry.Compressibility(7.72, -0.22), slurry.Permeability(2.931e-12, 4.65))
    >>> deposit = slurry.Deposit([slurry.Lift(clay, 3.0, 14.8), slurry.Lift(clay, 3.0, 14.8, start=90 * day, duration=60 * day)],
    ...                          surcharge=[slurry.Surcharge(400 * day, 5e3)])
    >>> result = deposit.consolidate(duration=800 * day, times=[90 * day])
    >>> [round(p.time / day) for p in result.profiles]
    [90, 800]
    >>> result.history[-1].settlement < 6.0 - deposit.consolidated_height()
    True
    """

    lifts: Sequence[Lift]
    surcharge: Sequence[Surcharge] = ()
    drained_base: bool = False
    gamma_w: float = _GAMMA_W

    def _raw(self, duration: float, times: Sequence[float]) -> dict[str, Any]:
        soils: list[Soil] = []
        lifts = []
        for lift in self.lifts:
            if lift.soil not in soils:
                soils.append(lift.soil)
            lifts.append({"material": soils.index(lift.soil), "e_0": float(lift.e_0), "height": float(lift.height),
                          "start": float(lift.start), "duration": float(lift.duration)})
        return {"materials": [s._raw() for s in soils], "lifts": lifts,
                "surcharge": [(float(s.time), float(s.pressure)) for s in self.surcharge], "drained_base": self.drained_base,
                "gamma_w": float(self.gamma_w), "duration": float(duration), "output_times": [float(t) for t in times]}

    def _consolidated(self, points: int) -> tuple[float, dict[str, Any]]:
        down = max((lift.start + lift.duration for lift in self.lifts), default=0.0)
        height, profile = _engine(_grain.slurry_consolidated, self._raw(down + 1.0, ()), points)
        return float(height), profile

    def consolidated_height(self) -> float:
        """The height once consolidated, all the lifts down and under the last surcharge.

        Returns
        -------
        float
            [m].
        """
        return self._consolidated(1)[0]

    def consolidated_profile(self, points: int = 100) -> Profile:
        """The soil once consolidated.

        Parameters
        ----------
        points : int
            Per lift.

        Returns
        -------
        Profile
        """
        return Profile._of(self._consolidated(points)[1])

    def consolidate(self, duration: float, *, times: Sequence[float] = (), control: Control | None = None) -> Consolidation:
        """The consolidation from the first lift on.

        Parameters
        ----------
        duration : float
            End of the calculation [s], after the last lift is down.
        times : sequence of float
            Increasing times of the profiles kept, besides the end [s].
        control : Control or None
            The accuracy.

        Returns
        -------
        Consolidation

        Raises
        ------
        grain.ModelError
            A deposit that does not hold together.
        grain.ConvergenceError
            No step converges.

        References
        ----------
        Gibson, England and Hussey (1967), Geotechnique 17(3), 261-273.
        """
        c = control or Control()
        raw = _engine(_grain.slurry_consolidate, self._raw(duration, times), c.cells, c.tolerance, c.max_steps)
        return Consolidation(tuple(State(*s) for s in raw["steps"]), tuple(Profile._of(p) for p in raw["profiles"]),
                             raw["final_height"], Profile._of(raw["final_profile"]))
