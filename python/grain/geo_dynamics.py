"""Dynamic phases of a 2D geotechnical project: earthquake, vibration, impact, and natural modes.

The parameters of a phase of kind :attr:`grain.geo.PhaseKind.DYNAMIC` (:class:`Dynamics`): how
long it lasts, the signals of its loads and motions, its boundaries, its time integration and
the histories it records. The equation of motion

    M a + C v + f_int(u) = f_ext(t)

is integrated by an implicit scheme from the state of the parent phase, with the consistent mass
of the soil and of the structures, the Rayleigh damping of each material
(:class:`RayleighDamping`) and the constitutive law of each soil.

A phase of kind :attr:`grain.geo.PhaseKind.MODAL` (:class:`ModalAnalysis`) gives the natural
frequencies and modes of the model in the state of its parent.

The time t of every signal counts from the start of the phase. SI units: m, s, m/s, m/s^2.

A layer of soil, 10 m thick, shaken at its base (its first natural frequency is V_s / 4 H = 5 Hz):

>>> from grain import geo, geo_dynamics as gd
>>> soil = geo.SoilMaterial("sable", model="linear_elastic", gamma_unsat=19.62e3, E=208e6, nu=0.3,
...                         rayleigh=gd.RayleighDamping.from_ratios(0.05, 5.0, 0.05, 20.0))
>>> mesh = geo.mesh_layered_rectangle((0, 2), (0, 10), element_size=1.0)
>>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: soil})
>>> shaking = gd.ImposedMotion(gd.HarmonicSignal(amplitude=1.0, frequency=5.0))
>>> quake = geo.Phase("seisme", kind="dynamic", parent=k0, soil={1: soil}, dynamics=gd.Dynamics(
...     duration=4.0, time_step=0.01, output=gd.DynamicOutput(points=[(1, 10)]),
...     boundaries=gd.DynamicBoundaries(x_min="tied", x_max="tied", base=gd.RigidBase(x=shaking))))
>>> result = geo.run(geo.Project("couche", mesh=mesh, phases=[k0, quake]))["seisme"]
>>> top = result.dynamics.nodes[0]
>>> 12 < float(abs(top.acceleration[-20:, 0]).max()) < 13  # amplification close to 2 / (pi 0.05) = 12.7
True
"""

from __future__ import annotations

import dataclasses
import math
import os
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from grain import _grain
from grain._enums import Choice, coerce
from grain._guard import keywords
from grain.errors import ModelError, _from_extension
from grain.params import _strict

if TYPE_CHECKING:
    from grain.geo import GeometryLine, LineLoad, LocalLineLoad, Mesh, ModelSide, PointLoad

__all__ = ["RayleighDamping", "HarmonicSignal", "TableSignal", "Signal", "MotionQuantity", "ImposedMotion",
           "MotionHistory", "SideBoundary", "RigidBase", "ViscousBase", "CompliantBase", "BaseBoundary",
           "DynamicBoundaries", "DynamicLoad", "LineMotion", "Newmark", "HilberHughesTaylor", "TimeIntegration",
           "DynamicOutput", "DynamicConsolidation", "AddedMassFormula",
           "ImmersedFace", "Dynamics", "NodeHistory", "StressHistory", "Snapshot", "DynamicResults",
           "ModalAnalysis", "ModalResults"]

FloatArray = npt.NDArray[np.float64]

def _finite(where: str, **values: float) -> None:
    for name, v in values.items():
        if not math.isfinite(v):
            raise ModelError(f"{where}: {name} must be finite, got {v}")

def _pair(where: str, value: Sequence[float]) -> tuple[float, float]:
    x = tuple(float(v) for v in value)
    if len(x) != 2 or not all(math.isfinite(v) for v in x):
        raise ModelError(f"{where} is a pair of finite numbers (x, y), got {value!r}")
    return (x[0], x[1])

@_strict
@dataclasses.dataclass(frozen=True)
class RayleighDamping:
    """The Rayleigh damping of a material, C = alpha M + beta K, K its
    elastic stiffness at the start of the dynamic phase.

    A vibration of frequency f is damped by the ratio xi(f) = alpha / (4 pi f) + beta pi f; the
    plasticity and the hysteresis of the soil's law add their own dissipation.

    Attributes
    ----------
    alpha : float
        [1/s], >= 0.
    beta : float
        [s], >= 0.

    Examples
    --------
    >>> from grain import geo_dynamics as gd
    >>> d = gd.RayleighDamping.from_ratios(0.05, 1.0, 0.05, 5.0)
    >>> round(d.ratio(1.0), 12), round(d.ratio(5.0), 12), d.ratio(2.0) < 0.05
    (0.05, 0.05, True)
    """

    alpha: float = 0.0
    beta: float = 0.0

    def __post_init__(self) -> None:
        _finite("RayleighDamping", alpha=self.alpha, beta=self.beta)
        if self.alpha < 0 or self.beta < 0:
            raise ModelError(f"RayleighDamping: alpha and beta must be >= 0, got {self.alpha}, {self.beta}")

    @classmethod
    def from_ratios(cls, ratio_1: float, frequency_1: float, ratio_2: float, frequency_2: float) -> RayleighDamping:
        """The damping whose ratio is ``ratio_1`` at ``frequency_1`` and ``ratio_2`` at ``frequency_2``.

        Parameters
        ----------
        ratio_1, ratio_2 : float
            The damping ratios xi [-], >= 0.
        frequency_1, frequency_2 : float
            The frequencies [Hz], 0 < frequency_1 < frequency_2: commonly the first natural
            frequency of the layer and that of the excitation.

        Returns
        -------
        RayleighDamping
            alpha = 2 w1 w2 (xi1 w2 - xi2 w1) / (w2^2 - w1^2), beta = 2 (xi2 w2 - xi1 w1) / (w2^2 - w1^2).

        Raises
        ------
        grain.ModelError
            Frequencies not in order, a negative ratio, or two targets that need a negative
            coefficient.
        """
        try:
            alpha, beta = _grain.geo_rayleigh_damping(float(ratio_1), float(frequency_1), float(ratio_2),
                                                      float(frequency_2))
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        return cls(alpha, beta)

    def ratio(self, frequency: float) -> float:
        """The damping ratio xi [-] at a frequency [Hz]."""
        return float(self.alpha / (4 * math.pi * frequency) + self.beta * math.pi * frequency)

    def _raw(self) -> tuple[float, float]:
        return (float(self.alpha), float(self.beta))

@_strict
@dataclasses.dataclass(frozen=True)
class HarmonicSignal:
    """A harmonic signal s(t) = amplitude sin(2 pi frequency t + phase).

    Attributes
    ----------
    frequency : float
        [Hz], > 0.
    amplitude : float
        A multiplier for a load, in the quantity's unit for a motion.
    phase : float
        [rad].

    Examples
    --------
    >>> from grain import geo_dynamics as gd
    >>> round(gd.HarmonicSignal(frequency=2.0, amplitude=3.0).at(0.125), 12)  # a quarter period
    3.0
    """

    frequency: float
    amplitude: float = 1.0
    phase: float = 0.0

    def __post_init__(self) -> None:
        _finite("HarmonicSignal", frequency=self.frequency, amplitude=self.amplitude, phase=self.phase)
        if not self.frequency > 0:
            raise ModelError(f"HarmonicSignal: frequency must be > 0 [Hz], got {self.frequency}")

    def at(self, time: float) -> float:
        """The value of the signal at the time t [s]."""
        return float(self.amplitude) * math.sin(2 * math.pi * float(self.frequency) * float(time) + float(self.phase))

    def _raw(self) -> dict[str, Any]:
        return {"kind": "harmonic", "amplitude": float(self.amplitude), "frequency": float(self.frequency),
                "phase": float(self.phase), "times": [], "values": []}

@_strict
@dataclasses.dataclass(frozen=True)
class TableSignal:
    """A tabulated signal, linear between its points, times ``factor``.

    Attributes
    ----------
    times : sequence of float
        [s], strictly increasing from 0.
    values : sequence of float
        The signal at these times; the last value is held after the end.
    factor : float
        Multiplies the values (a scaling, a change of unit).

    Examples
    --------
    >>> from grain import geo_dynamics as gd
    >>> s = gd.TableSignal(times=[0, 0.1, 0.2], values=[0, 4, 0], factor=9.81)
    >>> s.at(0.05)
    19.62
    """

    times: Sequence[float]
    values: Sequence[float]
    factor: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "times", tuple(float(v) for v in self.times))
        object.__setattr__(self, "values", tuple(float(v) for v in self.values))
        _finite("TableSignal", factor=self.factor)
        if len(self.times) < 2 or len(self.times) != len(self.values):
            raise ModelError("TableSignal: times and values must have the same length, at least 2")
        if not all(math.isfinite(v) for v in (*self.times, *self.values)):
            raise ModelError("TableSignal: the times and values must be finite")
        if self.times[0] != 0 or any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ModelError("TableSignal: the times must increase strictly from 0")

    @classmethod
    def sampled(cls, time_step: float, values: Sequence[float], *, factor: float = 1.0) -> TableSignal:
        """The signal of values sampled every ``time_step`` [s] from t = 0 (an accelerogram).

        Examples
        --------
        >>> from grain import geo_dynamics as gd
        >>> gd.TableSignal.sampled(0.01, [0.0, 0.3, 0.1]).times
        (0.0, 0.01, 0.02)
        """
        if not (math.isfinite(time_step) and time_step > 0):
            raise ModelError(f"TableSignal: time_step must be > 0 [s], got {time_step}")
        return cls([i * float(time_step) for i in range(len(values))], values, factor)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], *, factor: float = 1.0) -> TableSignal:
        """Read a signal from a text file of two columns, the time [s] and the value, separated by
        spaces, tabs, commas or semicolons (as :meth:`grain.geo.TableVariation.from_file`)."""
        from grain.geo import TableVariation

        table = TableVariation.from_file(path)
        return cls(table.times, table.values, factor)

    def at(self, time: float) -> float:
        """The value of the signal at the time t [s]."""
        return float(self.factor) * float(np.interp(float(time), self.times, self.values))

    def _raw(self) -> dict[str, Any]:
        return {"kind": "table", "amplitude": float(self.factor), "frequency": 1.0, "phase": 0.0,
                "times": list(self.times), "values": list(self.values)}

Signal = HarmonicSignal | TableSignal

def _check_signal(where: str, signal: object) -> None:
    if not isinstance(signal, (HarmonicSignal, TableSignal)):
        raise ModelError(f"{where}: signal is a HarmonicSignal or a TableSignal, got {signal!r}")

class MotionQuantity(Choice):
    """The quantity a motion is given by."""

    DISPLACEMENT = "displacement"
    VELOCITY = "velocity"
    ACCELERATION = "acceleration"

class MotionHistory(NamedTuple):
    """The three histories of an imposed motion at the same times.

    Attributes
    ----------
    times : ndarray, shape (n,)
        [s].
    displacement : ndarray, shape (n,)
        [m], 0 at t = 0.
    velocity : ndarray, shape (n,)
        [m/s].
    acceleration : ndarray, shape (n,)
        [m/s^2].
    """

    times: FloatArray
    displacement: FloatArray
    velocity: FloatArray
    acceleration: FloatArray

@_strict
@dataclasses.dataclass(frozen=True)
class ImposedMotion:
    """A motion imposed in time by its acceleration, its velocity or its displacement.

    The two other histories follow from it: exact for a harmonic signal; for a tabulated
    acceleration, the exact integrals of the linear interpolation, from rest, the velocity reached
    being kept after the end; for a tabulated velocity or displacement, a natural cubic spline, at
    rest after the end. An accelerogram that leaves a velocity needs a baseline correction first.

    Attributes
    ----------
    signal : HarmonicSignal or TableSignal
        In m/s^2, m/s or m according to ``quantity``.
    quantity : MotionQuantity
        ``ACCELERATION`` (default), ``VELOCITY`` or ``DISPLACEMENT``.

    Examples
    --------
    >>> from grain import geo_dynamics as gd
    >>> h = gd.ImposedMotion(gd.TableSignal([0, 1, 2], [2, 2, 2])).history([1.0, 2.0])
    >>> h.velocity.tolist(), h.displacement.tolist()
    ([2.0, 4.0], [1.0, 4.0])
    """

    signal: Signal
    quantity: MotionQuantity = MotionQuantity.ACCELERATION

    def __post_init__(self) -> None:
        _check_signal("ImposedMotion", self.signal)
        object.__setattr__(self, "quantity", coerce(MotionQuantity, self.quantity, "ImposedMotion: quantity"))

    def scaled(self, factor: float) -> ImposedMotion:
        """The same motion multiplied by ``factor``.

        The incident wave of a :class:`CompliantBase` is half of the motion recorded on a rock
        outcrop, whose free surface doubles it: ``outcrop.scaled(0.5)``.

        Examples
        --------
        >>> from grain import geo_dynamics as gd
        >>> outcrop = gd.ImposedMotion(gd.HarmonicSignal(amplitude=3.0, frequency=2.0))
        >>> outcrop.scaled(0.5).signal.amplitude
        1.5
        """
        s = self.signal
        scaled: Signal = (dataclasses.replace(s, amplitude=float(s.amplitude) * factor) if isinstance(s, HarmonicSignal)
                          else dataclasses.replace(s, factor=float(s.factor) * factor))
        return ImposedMotion(scaled, self.quantity)

    def history(self, times: Sequence[float] | FloatArray) -> MotionHistory:
        """The displacement, velocity and acceleration at ``times`` [s], as the calculation uses them."""
        t = np.asarray(times, dtype=np.float64)
        try:
            rows = _grain.geo_motion_history(self.quantity.value, self.signal._raw(), t.tolist())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        table = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
        return MotionHistory(t, table[:, 0], table[:, 1], table[:, 2])

    def _raw(self) -> tuple[str, dict[str, Any]]:
        return (self.quantity.value, self.signal._raw())

def _motion(where: str, motion: object) -> None:
    if motion is not None and not isinstance(motion, ImposedMotion):
        raise ModelError(f"{where} is an ImposedMotion or None, got {motion!r}")

class SideBoundary(Choice):
    """A lateral boundary of a dynamic phase."""

    SUPPORTED = "supported"
    VISCOUS = "viscous"
    FREE_FIELD = "free_field"
    TIED = "tied"

@_strict
@dataclasses.dataclass(frozen=True)
class RigidBase:
    """A base on a rigid bedrock, moved by an earthquake or fixed.

    Attributes
    ----------
    x, y : ImposedMotion or None
        The total motion at the level of the base ("within" motion), horizontal and vertical;
        None: fixed. The waves that come down are reflected.
    """

    x: ImposedMotion | None = None
    y: ImposedMotion | None = None

    def __post_init__(self) -> None:
        _motion("RigidBase: x", self.x)
        _motion("RigidBase: y", self.y)

@_strict
@dataclasses.dataclass(frozen=True)
class ViscousBase:
    """A base on dashpots, without motion: the waves of a surface source leave the model.

    Examples
    --------
    >>> from grain import geo_dynamics as gd
    >>> b = gd.DynamicBoundaries(x_min="viscous", x_max="viscous", base=gd.ViscousBase())
    >>> b.x_min.value, b.c1
    ('viscous', 1.0)
    """

@_strict
@dataclasses.dataclass(frozen=True)
class CompliantBase:
    """A base on an elastic half-space of the properties of the lowest soil: the incident wave enters
    and the waves that come down leave.

    Attributes
    ----------
    x, y : ImposedMotion or None
        The motion of the incident (upward) wave, horizontal and vertical: half of the motion of
        a rock outcrop (:meth:`ImposedMotion.scaled`); None: no wave.
    """

    x: ImposedMotion | None = None
    y: ImposedMotion | None = None

    def __post_init__(self) -> None:
        _motion("CompliantBase: x", self.x)
        _motion("CompliantBase: y", self.y)

BaseBoundary = RigidBase | ViscousBase | CompliantBase

@_strict
@dataclasses.dataclass(frozen=True)
class DynamicBoundaries:
    """The boundaries of a dynamic phase.

    The boundaries freed for the phase keep the static reactions they had. In an earthquake, the
    sides are free-field (far enough from the structure) or tied; under a surface source, viscous.

    Attributes
    ----------
    x_min, x_max : SideBoundary
        The lateral boundaries (default ``SUPPORTED``); ``TIED`` on both or none.
    base : RigidBase, ViscousBase or CompliantBase
        The boundary at y_min (default: a fixed rigid base).
    c1, c2 : float
        The relaxation coefficients of the dashpots, sigma_n = -c1 rho V_p v_n and
        tau = -c2 rho V_s v_t; 1 by default, >= 0.
    """

    x_min: SideBoundary = SideBoundary.SUPPORTED
    x_max: SideBoundary = SideBoundary.SUPPORTED
    base: BaseBoundary = RigidBase()
    c1: float = 1.0
    c2: float = 1.0

    def __post_init__(self) -> None:
        for name in ("x_min", "x_max"):
            object.__setattr__(self, name, coerce(SideBoundary, getattr(self, name), f"DynamicBoundaries: {name}"))
        if (self.x_min is SideBoundary.TIED) != (self.x_max is SideBoundary.TIED):
            raise ModelError("DynamicBoundaries: TIED is given to both sides")
        if not isinstance(self.base, (RigidBase, ViscousBase, CompliantBase)):
            raise ModelError(f"DynamicBoundaries: base is a RigidBase, ViscousBase or CompliantBase, got {self.base!r}")
        _finite("DynamicBoundaries", c1=self.c1, c2=self.c2)
        if self.c1 < 0 or self.c2 < 0:
            raise ModelError(f"DynamicBoundaries: c1 and c2 must be >= 0, got {self.c1}, {self.c2}")

    def _raw(self) -> dict[str, Any]:
        base = self.base
        kind = {RigidBase: "rigid", ViscousBase: "viscous", CompliantBase: "compliant"}[type(base)]
        x, y = (None, None) if isinstance(base, ViscousBase) else (base.x, base.y)
        return {"x_min": self.x_min.value, "x_max": self.x_max.value, "base": kind,
                "base_x": None if x is None else x._raw(), "base_y": None if y is None else y._raw(),
                "c1": float(self.c1), "c2": float(self.c2)}

@_strict
@dataclasses.dataclass(frozen=True)
class DynamicLoad:
    """A load that follows a signal: its value at t is signal(t) times the load.

    It adds to the static loads of the phase (``line_loads``, ``point_loads``), held constant.

    Attributes
    ----------
    load : LineLoad, LocalLineLoad or PointLoad
        The load at signal 1 (:mod:`grain.geo`).
    signal : HarmonicSignal or TableSignal
        The multiplier.
    """

    load: LineLoad | LocalLineLoad | PointLoad
    signal: Signal

    def __post_init__(self) -> None:
        from grain.geo import LineLoad, LocalLineLoad, PointLoad

        if not isinstance(self.load, (LineLoad, LocalLineLoad, PointLoad)):
            raise ModelError(f"DynamicLoad: load is a LineLoad, LocalLineLoad or PointLoad, got {self.load!r}")
        _check_signal("DynamicLoad", self.signal)

@_strict
@dataclasses.dataclass(frozen=True)
class LineMotion:
    """The nodes of a geometry line moved together in time: a vibrating plate, an impact.

    Attributes
    ----------
    line : GeometryLine
        A line of the mesh's geometry.
    motion : ImposedMotion
        The motion.
    direction : (float, float)
        The displacement is direction times the motion; a component without direction stays free
        (default: vertical, upwards).
    """

    line: GeometryLine
    motion: ImposedMotion
    direction: tuple[float, float] = (0.0, 1.0)

    def __post_init__(self) -> None:
        if not isinstance(self.motion, ImposedMotion):
            raise ModelError(f"LineMotion: motion is an ImposedMotion, got {self.motion!r}")
        object.__setattr__(self, "direction", _pair("LineMotion: direction", self.direction))
        if self.direction == (0.0, 0.0):
            raise ModelError("LineMotion: the direction must not be zero")

@_strict
@dataclasses.dataclass(frozen=True)
class Newmark:
    """The implicit scheme of Newmark.

    Attributes
    ----------
    beta, gamma : float
        The defaults 1/4 and 1/2 (average acceleration) damp no frequency; gamma > 1/2 damps the
        high ones (0.3025 and 0.6 for instance). Stable whatever the step when gamma >= 1/2 and
        beta >= (gamma + 1/2)^2 / 4, which is required.
    """

    beta: float = 0.25
    gamma: float = 0.5

    def __post_init__(self) -> None:
        _finite("Newmark", beta=self.beta, gamma=self.gamma)
        if self.gamma < 0.5 or self.beta < (self.gamma + 0.5)**2 / 4 * (1 - 1e-12):
            raise ModelError("Newmark: the scheme is stable for gamma >= 1/2 and beta >= (gamma + 1/2)^2 / 4, "
                             f"got beta = {self.beta}, gamma = {self.gamma}")

@_strict
@dataclasses.dataclass(frozen=True)
class HilberHughesTaylor:
    """The alpha method of Hilber, Hughes and Taylor: it damps the high
    frequencies, which the mesh does not carry, and little the low ones, with second-order accuracy.

    Attributes
    ----------
    alpha : float
        In [0, 1/3] (0: the average acceleration); beta = (1 + alpha)^2 / 4, gamma = 1/2 + alpha.
    """

    alpha: float = 0.1

    def __post_init__(self) -> None:
        if not 0 <= self.alpha <= 1 / 3:
            raise ModelError(f"HilberHughesTaylor: alpha must lie in [0, 1/3], got {self.alpha}")

TimeIntegration = Newmark | HilberHughesTaylor

@_strict
@dataclasses.dataclass(frozen=True)
class DynamicOutput:
    """The histories a dynamic phase records at each of its time steps.

    Attributes
    ----------
    points : sequence of (float, float)
        The displacement, velocity and acceleration are recorded at the nodes nearest to them.
    stress_points : sequence of (float, float)
        The stresses and strains are recorded at the stress points nearest to them.
    snapshot_interval : float or None
        The displacements of every node are kept every ``snapshot_interval`` [s] (an animation);
        None: not kept.
    """

    points: Sequence[tuple[float, float]] = ()
    stress_points: Sequence[tuple[float, float]] = ()
    snapshot_interval: float | None = None

    def __post_init__(self) -> None:
        for name in ("points", "stress_points"):
            object.__setattr__(self, name, tuple(_pair(f"DynamicOutput: a point of {name}", p)
                                                 for p in getattr(self, name)))
        dt = self.snapshot_interval
        if dt is not None and not (math.isfinite(dt) and dt > 0):
            raise ModelError(f"DynamicOutput: snapshot_interval must be > 0 [s], got {dt}")

@_strict
@dataclasses.dataclass(frozen=True)
class DynamicConsolidation:
    """The flow of the pore water during a dynamic phase.

    The excess pore pressures of every porous soil, whatever its drainage type, build up and
    dissipate during the motion, by Darcy's law with the permeabilities ``k_x``, ``k_y`` of the
    materials; their storage is that of a consolidation phase. Without it, no water flows: an
    undrained soil stays undrained, a drained one takes no excess pressure.

    Attributes
    ----------
    closed_sides : collection of ModelSide
        The sides of the model closed to the flow (default: the base and the two lateral sides,
        the ground going on beyond them); the other boundaries of the porous soils drain.
    theta : float
        The time integration of the flow, in [0.5, 1] (1: implicit, default; 0.5: Crank-Nicolson,
        more accurate for a given step).
    """

    closed_sides: Collection[ModelSide] = ("x_min", "x_max", "y_min")  # type: ignore[assignment]
    theta: float = 1.0

    def __post_init__(self) -> None:
        from grain.geo import ModelSide

        if not 0.5 <= self.theta <= 1:
            raise ModelError(f"DynamicConsolidation: theta must lie in [0.5, 1], got {self.theta}")
        sides = {coerce(ModelSide, side, "DynamicConsolidation: closed_sides") for side in self.closed_sides}
        object.__setattr__(self, "closed_sides", tuple(sorted(sides, key=lambda side: side.value)))

    def _raw(self) -> dict[str, Any]:
        from grain.geo import ModelSide

        return {"theta": float(self.theta),
                **{f"closed_{side.value}": side in self.closed_sides for side in ModelSide}}

class AddedMassFormula(Choice):
    """The mass of water moving with an immersed face."""

    WESTERGAARD = "westergaard"
    ZANGAR = "zangar"

@_strict
@dataclasses.dataclass(frozen=True)
class ImmersedFace:
    """A straight face of the model in front of open water: a dam, a quay wall.

    The water, taken as incompressible, resists the acceleration of the face along its normal: it
    acts as a mass per unit area on that normal, zero at the surface and largest at the bottom. The face is made of free edges of the soil or of active
    plates; only the water between ``bottom_level`` and ``water_level`` counts. This mass does not
    replace the static pressure of the water, that of the phase's phreatic level. Plane strain
    only.

    Attributes
    ----------
    start, end : (x, y)
        The ends of the face [m]; it may go on above the water and below its bottom.
    water_level : float
        The level of the free surface [m].
    bottom_level : float
        The level of the bottom of the water [m].
    formula : AddedMassFormula
        Westergaard (default, a vertical face) or Zangar (also an inclined one).

    Examples
    --------
    >>> from grain import geo_dynamics as gd
    >>> face = gd.ImmersedFace((0, 0), (0, 12), water_level=10.0, bottom_level=0.0)
    >>> shaken = gd.Dynamics(duration=10.0, immersed_faces=[face])
    """

    start: tuple[float, float]
    end: tuple[float, float]
    water_level: float
    bottom_level: float
    formula: AddedMassFormula = AddedMassFormula.WESTERGAARD

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _pair("ImmersedFace: start", self.start))
        object.__setattr__(self, "end", _pair("ImmersedFace: end", self.end))
        object.__setattr__(self, "formula", coerce(AddedMassFormula, self.formula, "ImmersedFace: formula"))
        _finite("ImmersedFace", water_level=self.water_level, bottom_level=self.bottom_level)
        if not self.water_level > self.bottom_level:
            raise ModelError(f"ImmersedFace: water_level must be above bottom_level, got {self.water_level} and "
                             f"{self.bottom_level}")
        if self.start[1] == self.end[1]:
            raise ModelError(f"ImmersedFace: a face is not horizontal, got {self.start} to {self.end}")

    def _raw(self) -> tuple[tuple[float, float], tuple[float, float], float, float, str]:
        return self.start, self.end, float(self.bottom_level), float(self.water_level), self.formula.value

def _faces(where: str, faces: Sequence[ImmersedFace]) -> tuple[ImmersedFace, ...]:
    for face in faces:
        if not isinstance(face, ImmersedFace):
            raise ModelError(f"{where}: immersed_faces takes ImmersedFace, got {face!r}")
    return tuple(faces)

@_strict
@dataclasses.dataclass(frozen=True)
class Dynamics:
    """The parameters of a dynamic phase.

    The changes of soil, structures and static loads of the phase act suddenly at t = 0. After a
    K0 procedure, whose stresses are not in equilibrium under a sloping ground, a plastic phase
    without change comes first.

    Attributes
    ----------
    duration : float
        [s], > 0.
    time_step : float or None
        The step of the records [s]; None: a tenth of the shortest harmonic period, the sampling
        of the tables, at most a hundredth of the duration.
    substeps : int or None
        The integration steps per record; None: as many as needed for a step at most equal to the
        time a compression wave takes to cross the smallest element. A step
        that does not converge is halved.
    boundaries : DynamicBoundaries
        The boundaries (default: those of the project, which reflect the waves).
    loads : sequence of DynamicLoad
        The loads that follow a signal.
    motions : sequence of LineMotion
        The lines moved in time.
    integration : Newmark or HilberHughesTaylor
        The time integration (default: average acceleration).
    initial_velocity : (float, float)
        The velocity of the whole model at t = 0 [m/s]; after another dynamic phase, the
        velocities continue and this one is not used.
    output : DynamicOutput
        The histories to record.
    consolidation : DynamicConsolidation or None
        The flow of the pore water during the motion (default None: no flow); its sides are not
        free-field.
    immersed_faces : sequence of ImmersedFace
        The faces of the model whose motion drives open water.
    """

    duration: float
    time_step: float | None = None
    substeps: int | None = None
    boundaries: DynamicBoundaries = DynamicBoundaries()
    loads: Sequence[DynamicLoad] = ()
    motions: Sequence[LineMotion] = ()
    integration: TimeIntegration = Newmark()
    initial_velocity: tuple[float, float] = (0.0, 0.0)
    output: DynamicOutput = DynamicOutput()
    consolidation: DynamicConsolidation | None = None
    immersed_faces: Sequence[ImmersedFace] = ()

    def __post_init__(self) -> None:
        if not (math.isfinite(self.duration) and self.duration > 0):
            raise ModelError(f"Dynamics: duration must be > 0 [s], got {self.duration}")
        if self.time_step is not None and not 0 < self.time_step <= self.duration:
            raise ModelError(f"Dynamics: time_step must lie in (0, duration] [s], got {self.time_step}")
        if self.substeps is not None and self.substeps < 1:
            raise ModelError(f"Dynamics: substeps must be >= 1, got {self.substeps}")
        object.__setattr__(self, "loads", tuple(self.loads))
        object.__setattr__(self, "motions", tuple(self.motions))
        object.__setattr__(self, "immersed_faces", _faces("Dynamics", self.immersed_faces))
        object.__setattr__(self, "initial_velocity", _pair("Dynamics: initial_velocity", self.initial_velocity))
        for name, value, kinds in (("boundaries", (self.boundaries,), (DynamicBoundaries,)),
                                   ("loads", self.loads, (DynamicLoad,)), ("motions", self.motions, (LineMotion,)),
                                   ("integration", (self.integration,), (Newmark, HilberHughesTaylor)),
                                   ("output", (self.output,), (DynamicOutput,))):
            for item in value:
                if not isinstance(item, kinds):
                    raise ModelError(f"Dynamics: {name} takes {' or '.join(k.__name__ for k in kinds)}, got {item!r}")
        if self.consolidation is not None:
            if not isinstance(self.consolidation, DynamicConsolidation):
                raise ModelError(f"Dynamics: consolidation takes DynamicConsolidation or None, got {self.consolidation!r}")
            if SideBoundary.FREE_FIELD in (self.boundaries.x_min, self.boundaries.x_max):
                raise ModelError("Dynamics: no free-field side with consolidation (viscous or tied sides)")

    def _raw(self, mesh: Mesh, phase: str) -> dict[str, Any]:
        from grain.geo import PointLoad

        scheme = self.integration
        integration = (0.25, 0.5, float(scheme.alpha)) if isinstance(scheme, HilberHughesTaylor) else (
            float(scheme.beta), float(scheme.gamma), 0.0)
        where = f"Phase {phase!r}: dynamics"
        lines = [(q.load._raw(), q.signal._raw()) for q in self.loads if not isinstance(q.load, PointLoad)]
        points = [((mesh._point_index(q.load.point, where), float(q.load.Fx), float(q.load.Fy)), q.signal._raw())
                  for q in self.loads if isinstance(q.load, PointLoad)]
        out = self.output
        return {"duration": float(self.duration), "time_step": self.time_step, "substeps": self.substeps,
                "integration": integration, "boundaries": self.boundaries._raw(), "line_loads": lines,
                "point_loads": points,
                "line_motions": [(mesh._line_index(m.line, where), m.direction, m.motion._raw()) for m in self.motions],
                "initial_velocity": self.initial_velocity, "output_points": list(out.points),
                "output_stress_points": list(out.stress_points),
                "snapshot_interval": 0.0 if out.snapshot_interval is None else float(out.snapshot_interval),
                "consolidation": None if self.consolidation is None else self.consolidation._raw()}

class NodeHistory(NamedTuple):
    """The motion of a node at the times of :class:`DynamicResults`, base motion included.

    Attributes
    ----------
    node : int
        Index of the node in the mesh.
    position : (float, float)
        Its position [m].
    displacement : ndarray, shape (n, 2)
        (u_x, u_y) [m], total or since the last reset.
    velocity : ndarray, shape (n, 2)
        (v_x, v_y) [m/s].
    acceleration : ndarray, shape (n, 2)
        (a_x, a_y) [m/s^2].
    """

    node: int
    position: tuple[float, float]
    displacement: FloatArray
    velocity: FloatArray
    acceleration: FloatArray

class StressHistory(NamedTuple):
    """The stresses and strains of a stress point at the times of :class:`DynamicResults`.

    Attributes
    ----------
    element : int
        Index of the element in the mesh.
    position : (float, float)
        Its position [m].
    sxx, syy, szz, sxy : ndarray, shape (n,)
        Effective stresses [Pa], tension positive.
    p_excess : ndarray, shape (n,)
        Excess pore pressure [Pa].
    exx, eyy, gxy : ndarray, shape (n,)
        Strains since the start of the phase [-], extension positive; gxy = 2 exy.
    """

    element: int
    position: tuple[float, float]
    sxx: FloatArray
    syy: FloatArray
    szz: FloatArray
    sxy: FloatArray
    p_excess: FloatArray
    exx: FloatArray
    eyy: FloatArray
    gxy: FloatArray

    @property
    def pore_pressure_ratio(self) -> FloatArray:
        """r_u = p_excess / |sigma'_yy,0| [-], the effective vertical stress being that of the start
        of the phase; close to 1, the soil has lost its confinement."""
        start = abs(float(self.syy[0]))
        if start == 0:
            raise ModelError("StressHistory: no effective vertical stress at the start of the phase, r_u has no meaning")
        return self.p_excess / start

class Snapshot(NamedTuple):
    """The displacements of the model at an instant.

    Attributes
    ----------
    time : float
        [s].
    displacement : ndarray, shape (nodes, 2)
        [m].
    """

    time: float
    displacement: FloatArray

@dataclasses.dataclass(frozen=True, eq=False)
class DynamicResults:
    """The records of a dynamic phase (``PhaseResults.dynamics``).

    Attributes
    ----------
    times : ndarray, shape (n,)
        The times of the records [s], 0 at the start of the phase.
    nodes : tuple of NodeHistory
        One per point of ``DynamicOutput.points``.
    stress_points : tuple of StressHistory
        One per point of ``DynamicOutput.stress_points``.
    snapshots : tuple of Snapshot
        The displacements kept every ``snapshot_interval``.
    velocity, acceleration : ndarray, shape (nodes, 2)
        At the end of the phase [m/s, m/s^2].
    peak_displacement, peak_velocity, peak_acceleration : ndarray, shape (nodes, 2)
        The largest absolute value of each component at ``times``.
    time_step : float
        The step of the records [s].
    substeps : int
        The integration steps per record.
    critical_time_step : float
        The shortest time a compression wave takes to cross an element [s].
    max_frequency : float
        The highest frequency the mesh carries [Hz], V_s / (8 l_e) at the least favourable element.
    """

    times: FloatArray
    nodes: tuple[NodeHistory, ...]
    stress_points: tuple[StressHistory, ...]
    snapshots: tuple[Snapshot, ...]
    velocity: FloatArray
    acceleration: FloatArray
    peak_displacement: FloatArray
    peak_velocity: FloatArray
    peak_acceleration: FloatArray
    time_step: float
    substeps: int
    critical_time_step: float
    max_frequency: float

    def __repr__(self) -> str:
        return (f"<grain.geo_dynamics.DynamicResults: {len(self.times)} records to t = {self.times[-1]:.4g} s, "
                f"{len(self.nodes)} node(s), {len(self.stress_points)} stress point(s)>")

    @classmethod
    def _of(cls, raw: dict[str, Any]) -> DynamicResults:
        def pairs(rows: Any) -> FloatArray:
            return np.asarray(rows, dtype=np.float64).reshape(-1, 2)

        nodes = tuple(NodeHistory(int(h["node"]), tuple(h["position"]), pairs(h["displacement"]), pairs(h["velocity"]),
                                  pairs(h["acceleration"])) for h in raw["nodes"])
        stresses = tuple(StressHistory(int(h["element"]), tuple(h["position"]),
                                       *(np.asarray(h[k], dtype=np.float64) for k in StressHistory._fields[2:]))
                         for h in raw["stresses"])
        return cls(times=np.asarray(raw["times"], dtype=np.float64), nodes=nodes, stress_points=stresses,
                   snapshots=tuple(Snapshot(float(t), pairs(u)) for t, u in raw["snapshots"]),
                   velocity=pairs(raw["velocity"]), acceleration=pairs(raw["acceleration"]),
                   peak_displacement=pairs(raw["peak_displacement"]), peak_velocity=pairs(raw["peak_velocity"]),
                   peak_acceleration=pairs(raw["peak_acceleration"]), time_step=float(raw["time_step"]),
                   substeps=int(raw["substeps"]), critical_time_step=float(raw["critical_time_step"]),
                   max_frequency=float(raw["max_frequency"]))

@_strict
@dataclasses.dataclass(frozen=True)
class ModalAnalysis:
    """The parameters of a modal phase: the natural modes about the state of its parent.

    The modes solve K phi = omega^2 M phi, with the consistent mass M of the dynamic phases and
    the elastic stiffness K of the soil at its current stresses:
    small vibrations, without damping, the undrained soils carrying their pore water.

    Attributes
    ----------
    modes : int
        The number of modes, the lowest ones, >= 1.
    tied_sides : bool
        True: the lateral sides are freed and their nodes at the same level tied (a layer without
        lateral limits, shaken in shear); False (default): the supports of the project.
    immersed_faces : sequence of ImmersedFace
        The faces of the model whose motion drives open water, counted in the masses.
    """

    modes: int = 10
    tied_sides: bool = False
    immersed_faces: Sequence[ImmersedFace] = ()

    def __post_init__(self) -> None:
        if self.modes < 1:
            raise ModelError(f"ModalAnalysis: modes must be >= 1, got {self.modes}")
        object.__setattr__(self, "immersed_faces", _faces("ModalAnalysis", self.immersed_faces))

    def _raw(self) -> tuple[int, bool]:
        return int(self.modes), bool(self.tied_sides)

@dataclasses.dataclass(frozen=True, eq=False)
class ModalResults:
    """The natural modes of a modal phase (``PhaseResults.modal``), by increasing frequency.

    Plane strain: the masses are per metre of thickness; axisymmetry: per radian, and only the
    vertical direction has a participation.

    Attributes
    ----------
    frequencies : ndarray, shape (k,)
        The natural frequencies f [Hz].
    shapes : ndarray, shape (k, nodes, 2)
        The mode shapes phi at the nodes of the mesh, normed by the mass: phi^T M phi = 1 [kg^-1/2].
    participation : ndarray, shape (k, 2)
        The participation factors Gamma = phi^T M r for a unit motion r of the supports along x and
        along y [kg^1/2]; their sign goes with that of the shape.
    effective_mass : ndarray, shape (k, 2)
        The effective modal masses Gamma^2 along x and y [kg].
    total_mass : ndarray, shape (2,)
        The sum of the effective masses over every mode of the model [kg]: the mass that a motion
        of the supports sets in motion.

    Examples
    --------
    >>> from grain import geo, geo_dynamics as gd
    >>> soil = geo.SoilMaterial("sable", model="linear_elastic", gamma_unsat=19.62e3, E=208e6, nu=0.3)
    >>> mesh = geo.mesh_layered_rectangle((0, 2), (0, 10), element_size=1.0)
    >>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: soil})
    >>> modes = geo.Phase("modes", kind="modal", parent=k0, modal=gd.ModalAnalysis(3, tied_sides=True))
    >>> layer = geo.run(geo.Project("couche", mesh=mesh, phases=[k0, modes]))["modes"].modal
    >>> round(float(layer.frequencies[0]), 2)  # V_s / 4 H, V_s = 200 m/s
    5.0
    >>> mass = 2000 * 2 * 10  # of the layer [kg/m]
    >>> round(float(layer.effective_mass[0, 0]) / mass, 2)  # 8 / pi^2
    0.81
    """

    frequencies: FloatArray
    shapes: FloatArray
    participation: FloatArray
    effective_mass: FloatArray
    total_mass: FloatArray

    @property
    def periods(self) -> FloatArray:
        """The natural periods 1 / f [s], shape (k,)."""
        return 1.0 / self.frequencies

    @property
    def effective_mass_ratio(self) -> FloatArray:
        """The effective masses over ``total_mass`` [-], shape (k, 2); 0 in a direction without mass."""
        ratio = np.zeros_like(self.effective_mass)
        np.divide(self.effective_mass, self.total_mass, out=ratio, where=self.total_mass > 0)
        return ratio

    def __len__(self) -> int:
        return len(self.frequencies)

    def __repr__(self) -> str:
        first = f", from {self.frequencies[0]:.4g} Hz" if len(self) else ""
        return f"<grain.geo_dynamics.ModalResults: {len(self)} mode(s){first}>"

    @classmethod
    def _of(cls, raw: dict[str, Any]) -> ModalResults:
        def table(name: str, *shape: int) -> FloatArray:
            return np.asarray(raw[name], dtype=np.float64).reshape(shape)

        k = len(raw["frequency"])
        nodes = len(raw["shape"][0]) if k else 0
        return cls(frequencies=table("frequency", k), shapes=table("shape", k, nodes, 2),
                   participation=table("participation", k, 2), effective_mass=table("effective_mass", k, 2),
                   total_mass=table("total_mass", 2))
