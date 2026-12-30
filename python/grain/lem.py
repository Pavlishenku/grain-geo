"""Limit equilibrium of 2D slopes: the factor of safety of a slip surface by the method of slices.

A :class:`SlopeModel` is a geometry (:class:`grain.geo.Geometry`) with one :class:`SlopeMaterial`
per soil polygon, a phreatic level and a pseudo-static earthquake. :func:`analyse` cuts the mass
above a :class:`CircularSurface` or a :class:`PolylineSurface` into slices and returns its factor
of safety by one of the classical methods (:class:`Method`): Fellenius, Bishop simplified, Janbu
(simplified, corrected, generalised), Spencer, Morgenstern-Price, Corps of Engineers, Lowe and
Karafiath, Sarma; the forces on every slice and between the slices come with it
(:class:`SlopeResult`). The slope carries surcharges, concentrated loads, reinforcements
(:class:`Reinforcement`) and a :class:`TensionCrack`; its strengths are linear or not
(:class:`MohrCoulomb`, :class:`StrengthEnvelope`, :class:`grain.geo.HoekBrown`,
:class:`AnisotropicStrength`). :func:`rapid_drawdown` follows the method of Duncan, Wright and Wong;
:func:`critical_acceleration` and :func:`newmark_displacement` give the displacement of the mass
under an earthquake. :func:`search` looks for the critical surface of a family (:class:`EntryExit`,
:class:`CircleGrid`, :class:`BlockSearch`, :class:`VertexSearch`, :class:`SwarmSearch`).
:func:`stress_field_factor` takes the stresses of a finite element calculation, and
:func:`reliability` draws random parameters (:class:`RandomParameter`).

Conventions: SI units (m, N, Pa, N/m^3), per metre out of plane; x horizontal, y vertical upwards;
angles in radians, as everywhere in grain; normal forces and pore pressures positive in
compression. The inclination ``alpha`` of the base of a slice is positive where the base descends
in the direction of sliding.

The theory (slices, equations of each method, verification) is in the principles manual, chapter
« Équilibre limite des pentes ».

Examples
--------
>>> import numpy as np
>>> from grain import geo, lem
>>> clay = lem.SlopeMaterial("argile", strength=lem.MohrCoulomb(c=30e3), gamma_unsat=18e3)
>>> slope = lem.SlopeModel(
...     geo.Geometry([geo.SoilPolygon([(-30, -20), (50, -20), (50, 0), (20, 0), (0, 10), (-30, 10)])]),
...     materials=[clay])
>>> result = lem.analyse(slope, lem.CircularSurface((12, 16), 20), method="bishop_simplified")
>>> round(result.factor, 3), str(result.direction)
(1.092, 'right')
>>> s = result.slices  # phi = 0: F = sum(c l) / sum(W sin alpha)
>>> bool(abs((s.c * s.length).sum() / (s.weight * np.sin(s.alpha)).sum() / result.factor - 1) < 1e-3)
True
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from grain import _grain
from grain._enums import Choice, coerce
from grain._guard import keywords
from grain.errors import ModelError, _from_extension
from grain.geo import (GAMMA_W, Geometry, HoekBrown, HydraulicModel, LineLoad, LocalLineLoad, Mesh, PhaseResults,
                       PhreaticLevel,
                       _point)
from grain.params import _strict

__all__ = ["FredlundSuction", "VanapalliSuction", "MohrCoulomb", "StrengthEnvelope", "AnisotropicStrength",
           "Impenetrable", "ConsolidatedUndrained", "PoreWater", "PorePressureRatio", "SlopeMaterial", "Earthquake",
           "ConcentratedLoad", "ReinforcementAction", "ReinforcementOrientation", "Reinforcement", "TensionCrack",
           "PorePressureField", "SlopeModel", "CircularSurface", "PolylineSurface", "Method", "Direction",
           "ConstantInterslice", "HalfSineInterslice", "TrapezoidInterslice", "TableInterslice", "SliceOptions",
           "Slices", "Interfaces", "ReinforcementLimit", "ReinforcementForce", "WarningKind", "SlopeWarning",
           "SlopeResult", "LambdaCurve", "DrawdownResult", "SlidingBlock", "Span", "CircleGrid", "EntryExit",
           "SearchWindow", "BlockSearch", "VertexSearch", "SwarmSearch", "SurfaceConstraints", "SearchProgress",
           "SearchResult", "analyse", "lambda_curve", "rapid_drawdown", "critical_acceleration",
           "newmark_displacement", "search", "StressFieldPoints", "StressFieldResult", "stress_field_factor", "Law",
           "Distribution", "RandomQuantity", "RandomParameter", "Sampling", "SamplingOptions", "ReliabilityResult",
           "reliability"]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

GRAVITY = 9.81

def _check_finite(where: str, **values: float) -> None:
    for name, v in values.items():
        if not math.isfinite(v):
            raise ModelError(f"{where}: {name} must be finite, got {v}")

def _check_not_negative(where: str, **values: float) -> None:
    for name, v in values.items():
        if not (math.isfinite(v) and v >= 0):
            raise ModelError(f"{where}: {name} must be finite and >= 0, got {v}")

def _check_friction(where: str, phi: float) -> None:
    if not 0 <= phi < math.pi / 2:
        raise ModelError(f"{where}: phi must lie in [0, pi/2) [rad], got {phi} (degrees? use math.radians)")

@_strict
@dataclasses.dataclass(frozen=True)
class FredlundSuction:
    """The suction s = -u adds s tan(phi_b) to the cohesion (Fredlund, Morgenstern and Widger 1978).

    Attributes
    ----------
    phi_b : float
        The angle phi^b [rad], in [0, pi/2).
    maximum : float or None
        The suction counted at most [Pa]; None: no bound.
    """

    phi_b: float
    maximum: float | None = None

    def __post_init__(self) -> None:
        _check_friction("FredlundSuction", self.phi_b)
        _check_maximum("FredlundSuction", self.maximum)

    def _raw(self) -> dict[str, Any]:
        return {"suction": "fredlund", "phi_b": math.degrees(self.phi_b), "max_suction": _bound(self.maximum),
                "retention": None}

@_strict
@dataclasses.dataclass(frozen=True)
class VanapalliSuction:
    """The suction s = -u adds s S_e tan(phi) to the cohesion, S_e = (S - S_res) / (S_sat - S_res) of
    the retention curve (Vanapalli, Fredlund, Pufahl and Clifton 1996).

    Attributes
    ----------
    retention : HydraulicModel
        The retention curve (:class:`grain.geo.VanGenuchten` and the others).
    maximum : float or None
        The suction counted at most [Pa]; None: no bound.
    """

    retention: HydraulicModel
    maximum: float | None = None

    def __post_init__(self) -> None:
        _check_maximum("VanapalliSuction", self.maximum)

    def _raw(self) -> dict[str, Any]:
        return {"suction": "vanapalli", "phi_b": 0.0, "max_suction": _bound(self.maximum),
                "retention": self.retention._raw()}

def _check_maximum(where: str, maximum: float | None) -> None:
    if maximum is not None and not maximum >= 0:
        raise ModelError(f"{where}: maximum must be >= 0 [Pa], got {maximum}")

def _bound(maximum: float | None) -> float:
    return math.inf if maximum is None else float(maximum)

@_strict
@dataclasses.dataclass(frozen=True)
class MohrCoulomb:
    """The strength tau_f = c + (sigma_n - u) tan(phi); undrained: c = s_u and phi = 0.

    Attributes
    ----------
    c : float
        Cohesion [Pa], >= 0.
    phi : float
        Friction angle [rad], in [0, pi/2).
    c_inc : float
        Increase of the cohesion with depth [Pa/m]: c(y) = c + c_inc (y_ref - y) below ``y_ref``.
    y_ref : float
        Height from which ``c_inc`` counts [m].
    suction : FredlundSuction, VanapalliSuction or None
        The strength given by the suction above the phreatic level or in the pore pressure field;
        None: none.
    """

    c: float = 0.0
    phi: float = 0.0
    c_inc: float = 0.0
    y_ref: float = 0.0
    suction: FredlundSuction | VanapalliSuction | None = None

    def __post_init__(self) -> None:
        _check_not_negative("MohrCoulomb", c=self.c, c_inc=self.c_inc)
        _check_friction("MohrCoulomb", self.phi)
        _check_finite("MohrCoulomb", y_ref=self.y_ref)

    def _raw(self) -> dict[str, Any]:
        return {"strength": "mohr_coulomb", "c": float(self.c), "phi": math.degrees(self.phi),
                "c_inc": float(self.c_inc), "y_ref": float(self.y_ref),
                **(self.suction._raw() if self.suction is not None else
                   {"suction": "ignored", "phi_b": 0.0, "max_suction": math.inf, "retention": None})}

@_strict
@dataclasses.dataclass(frozen=True)
class StrengthEnvelope:
    """A strength tau_f(sigma') given by a table, sigma' the effective normal stress, linear between
    the points and continued by the first and the last segments.

    Attributes
    ----------
    points : sequence of (sigma, tau)
        At least two points [Pa], sigma increasing from 0, tau not decreasing.
    """

    points: Sequence[tuple[float, float]]

    def __post_init__(self) -> None:
        pts = tuple(_point(p, "StrengthEnvelope") for p in self.points)
        if len(pts) < 2 or pts[0][0] != 0 or any(b[0] <= a[0] or b[1] < a[1] for a, b in zip(pts, pts[1:])):
            raise ModelError("StrengthEnvelope: at least two points (sigma, tau), sigma increasing from 0, "
                             "tau not decreasing")
        object.__setattr__(self, "points", pts)

    def _raw(self) -> dict[str, Any]:
        return {"strength": "envelope", "envelope": list(self.points)}

@_strict
@dataclasses.dataclass(frozen=True)
class AnisotropicStrength:
    """A Mohr-Coulomb strength that depends on the inclination of the base (bedded soils).

    Attributes
    ----------
    points : sequence of (angle, c, phi)
        The inclination of the base to the horizontal, counter-clockwise from +x [rad], increasing in
        [-pi/2, pi/2], with the cohesion [Pa] and the friction angle [rad]; linear between the values,
        constant beyond.
    """

    points: Sequence[tuple[float, float, float]]

    def __post_init__(self) -> None:
        pts = tuple((float(a), float(c), float(phi)) for a, c, phi in self.points)
        if not pts or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])) or abs(pts[0][0]) > math.pi / 2 \
                or abs(pts[-1][0]) > math.pi / 2:
            raise ModelError("AnisotropicStrength: angles increasing in [-pi/2, pi/2] [rad]")
        for _, c, phi in pts:
            _check_not_negative("AnisotropicStrength", c=c)
            _check_friction("AnisotropicStrength", phi)
        object.__setattr__(self, "points", pts)

    def _raw(self) -> dict[str, Any]:
        return {"strength": "anisotropic",
                "anisotropy": [(math.degrees(a), c, math.degrees(phi)) for a, c, phi in self.points]}

@_strict
@dataclasses.dataclass(frozen=True)
class Impenetrable:
    """A bedrock: a slip surface that would enter it follows its top (composite surface).

    Examples
    --------
    >>> from grain import lem
    >>> lem.SlopeMaterial("rocher", strength=lem.Impenetrable()).strength
    Impenetrable()
    """

    def _raw(self) -> dict[str, Any]:
        return {"strength": "impenetrable"}

@_strict
@dataclasses.dataclass(frozen=True)
class ConsolidatedUndrained:
    """The total stress envelope of isotropically consolidated undrained tests (R envelope), of a
    soil that does not drain during a rapid drawdown (:func:`rapid_drawdown`).

    Attributes
    ----------
    c_R : float
        Its intercept [Pa], >= 0.
    phi_R : float
        Its angle [rad], below the effective friction angle.
    """

    c_R: float  # noqa: N815
    phi_R: float  # noqa: N815

    def __post_init__(self) -> None:
        _check_not_negative("ConsolidatedUndrained", c_R=self.c_R)
        _check_friction("ConsolidatedUndrained", self.phi_R)

class PoreWater(Choice):
    """The origin of the pore pressure of a slope material."""

    MODEL = "model"
    NONE = "none"

@_strict
@dataclasses.dataclass(frozen=True)
class PorePressureRatio:
    """A pore pressure proportional to the overburden, u = r_u sigma_v.

    Attributes
    ----------
    r_u : float
        The ratio, in [0, 1).
    """

    r_u: float

    def __post_init__(self) -> None:
        if not 0 <= self.r_u < 1:
            raise ModelError(f"PorePressureRatio: r_u must lie in [0, 1), got {self.r_u}")

SlopeStrength = MohrCoulomb | StrengthEnvelope | AnisotropicStrength | HoekBrown | Impenetrable

def _strength_raw(strength: SlopeStrength) -> dict[str, Any]:
    if isinstance(strength, HoekBrown):
        return {"strength": "hoek_brown", "sigma_ci": float(strength.sigma_ci), "m_i": float(strength.m_i),
                "GSI": float(strength.GSI), "D": float(strength.D)}
    return strength._raw()

@_strict
@dataclasses.dataclass(frozen=True)
class SlopeMaterial:
    """A soil of a slope: its unit weights, its strength and its pore pressure.

    Attributes
    ----------
    name : str
        Name of the soil.
    strength : MohrCoulomb, StrengthEnvelope, AnisotropicStrength, grain.geo.HoekBrown or Impenetrable
        Its shear strength; that of a rock mass is the envelope of sigma_ci, m_i, GSI and D.
    gamma_unsat, gamma_sat : float
        Unit weight above and below the phreatic level [N/m^3]; ``gamma_sat`` None: gamma_unsat.
    pore_water : PoreWater or PorePressureRatio
        Origin of the pore pressure at the slip surface.
    undrained_envelope : ConsolidatedUndrained or None
        The soil does not drain during a rapid drawdown; read by :func:`rapid_drawdown` alone.
    """

    name: str
    strength: SlopeStrength
    gamma_unsat: float = 18e3
    gamma_sat: float | None = None
    pore_water: PoreWater | PorePressureRatio = PoreWater.MODEL
    undrained_envelope: ConsolidatedUndrained | None = None

    def __post_init__(self) -> None:
        where = f"SlopeMaterial {self.name!r}"
        if self.gamma_sat is None:
            object.__setattr__(self, "gamma_sat", self.gamma_unsat)
        _check_not_negative(where, gamma_unsat=self.gamma_unsat, gamma_sat=float(self.gamma_sat or 0.0))
        if not isinstance(self.strength, (MohrCoulomb, StrengthEnvelope, AnisotropicStrength, HoekBrown, Impenetrable)):
            raise ModelError(f"{where}: strength is a MohrCoulomb, StrengthEnvelope, AnisotropicStrength, "
                             f"grain.geo.HoekBrown or Impenetrable, got {self.strength!r}")
        if isinstance(self.strength, HoekBrown) and self.strength.softening is not None:
            raise ModelError(f"{where}: limit equilibrium has no plastic strain; give the peak or the residual "
                             "strength of the rock without softening")
        if not isinstance(self.pore_water, PorePressureRatio):
            object.__setattr__(self, "pore_water", coerce(PoreWater, self.pore_water, f"{where}.pore_water"))

    def _raw(self) -> dict[str, Any]:
        ratio = self.pore_water if isinstance(self.pore_water, PorePressureRatio) else None
        undrained = self.undrained_envelope
        return {"name": self.name, "gamma_unsat": float(self.gamma_unsat), "gamma_sat": float(self.gamma_sat or 0.0),
                "pore_water": "ratio" if ratio else str(self.pore_water), "r_u": ratio.r_u if ratio else 0.0,
                "undrained_envelope": None if undrained is None else (float(undrained.c_R), math.degrees(undrained.phi_R)),
                **_strength_raw(self.strength)}

@_strict
@dataclasses.dataclass(frozen=True)
class Earthquake:
    """A pseudo-static earthquake: on the weight W of every slice, at its centroid,
    k_h W in the direction of sliding and k_v W upwards.

    Attributes
    ----------
    k_h : float
        Horizontal seismic coefficient [-].
    k_v : float
        Vertical seismic coefficient [-], positive upwards (it lightens the mass).
    """

    k_h: float = 0.0
    k_v: float = 0.0

    def __post_init__(self) -> None:
        _check_finite("Earthquake", k_h=self.k_h, k_v=self.k_v)

@_strict
@dataclasses.dataclass(frozen=True)
class ConcentratedLoad:
    """A force on the ground, per metre out of plane.

    Attributes
    ----------
    position : (x, y)
        A point of the ground [m].
    Fx, Fy : float
        The force [N/m]; ``Fy < 0`` pushes downwards.
    """

    position: tuple[float, float]
    Fx: float = 0.0  # noqa: N815
    Fy: float = 0.0  # noqa: N815

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _point(self.position, "ConcentratedLoad.position"))
        _check_finite("ConcentratedLoad", Fx=self.Fx, Fy=self.Fy)

class ReinforcementAction(Choice):
    """How the tension of a reinforcement enters the equilibrium."""

    ACTIVE = "active"
    PASSIVE = "passive"

class ReinforcementOrientation(Choice):
    """The direction of the tension of a reinforcement at the slip surface."""

    AXIAL = "axial"
    TANGENT = "tangent"

@_strict
@dataclasses.dataclass(frozen=True)
class Reinforcement:
    """A bar or a sheet from its head to its tip, crossing the slip surface.

    Its tension at the crossing is, per metre out of plane, T = min(tensile_strength, bond_strength
    L_behind, head_strength + bond_strength L_front) / spacing, L_behind and L_front the bonded
    lengths beyond the surface and before it.

    Attributes
    ----------
    name : str
        Its name.
    head, tip : (x, y)
        Its ends [m], the head in the sliding mass or on the ground.
    tensile_strength : float
        Strength of a bar in tension [N] (of a sheet: per metre, with ``spacing`` 1).
    bond_strength : float
        Pull-out resistance per metre of bar [N/m].
    bonded_length : float or None
        Length bonded from the tip [m]; None: the whole bar.
    head_strength : float
        Strength of the plate or of the facing [N].
    spacing : float
        Between bars, out of plane [m].
    action : ReinforcementAction
        Active or passive.
    orientation : ReinforcementOrientation
        Axial or tangent to the slip surface.
    """

    name: str
    head: tuple[float, float]
    tip: tuple[float, float]
    tensile_strength: float
    bond_strength: float
    bonded_length: float | None = None
    head_strength: float = 0.0
    spacing: float = 1.0
    action: ReinforcementAction = ReinforcementAction.ACTIVE
    orientation: ReinforcementOrientation = ReinforcementOrientation.AXIAL

    def __post_init__(self) -> None:
        where = f"Reinforcement {self.name!r}"
        object.__setattr__(self, "head", _point(self.head, f"{where}.head"))
        object.__setattr__(self, "tip", _point(self.tip, f"{where}.tip"))
        object.__setattr__(self, "action", coerce(ReinforcementAction, self.action, f"{where}.action"))
        object.__setattr__(self, "orientation",
                           coerce(ReinforcementOrientation, self.orientation, f"{where}.orientation"))
        _check_not_negative(where, tensile_strength=self.tensile_strength, bond_strength=self.bond_strength,
                            head_strength=self.head_strength)
        length = math.dist(self.head, self.tip)
        if not length > 0:
            raise ModelError(f"{where}: head and tip coincide")
        if self.bonded_length is not None and not 0 < self.bonded_length <= length:
            raise ModelError(f"{where}: bonded_length must lie in (0, {length:g}] [m], got {self.bonded_length}")
        if not self.spacing > 0:
            raise ModelError(f"{where}: spacing must be > 0 [m], got {self.spacing}")

    def _raw(self) -> dict[str, Any]:
        return {"name": self.name, "head": self.head, "tip": self.tip, "tensile_strength": float(self.tensile_strength),
                "bond_strength": float(self.bond_strength),
                "bonded_length": 0.0 if self.bonded_length is None else float(self.bonded_length),
                "head_strength": float(self.head_strength), "spacing": float(self.spacing), "action": str(self.action),
                "orientation": str(self.orientation)}

@_strict
@dataclasses.dataclass(frozen=True)
class TensionCrack:
    """A vertical crack at the uphill end of the mass: the slip surface stops at its foot.

    Attributes
    ----------
    depth : float
        Its depth [m], > 0.
    water_height : float
        Height of the water in it [m], at most the depth; it pushes gamma_w h^2 / 2 on the mass.
    """

    depth: float
    water_height: float = 0.0

    def __post_init__(self) -> None:
        if not self.depth > 0:
            raise ModelError(f"TensionCrack: depth must be > 0 [m], got {self.depth}")
        if not 0 <= self.water_height <= self.depth:
            raise ModelError(f"TensionCrack: water_height must lie in [0, {self.depth}] [m], got {self.water_height}")

@_strict
@dataclasses.dataclass(frozen=True)
class PorePressureField:
    """Pore pressures at the nodes of a mesh, as a groundwater flow gives them
    (:class:`grain.geo.FlowResult`).

    Attributes
    ----------
    mesh : grain.geo.Mesh
        The mesh.
    p_w : ndarray
        Pore pressure per node [Pa], positive in compression.
    """

    mesh: Mesh
    p_w: FloatArray

    def __post_init__(self) -> None:
        object.__setattr__(self, "p_w", np.asarray(self.p_w, dtype=np.float64))
        if self.p_w.shape != (len(self.mesh.nodes),):
            raise ModelError(f"PorePressureField: one pressure per node, got {self.p_w.shape} for "
                             f"{len(self.mesh.nodes)} nodes")

    def _raw(self) -> dict[str, Any]:
        return {"mesh": self.mesh._raw(), "p_w": self.p_w.tolist()}

@_strict
@dataclasses.dataclass(frozen=True)
class SlopeModel:
    """A 2D slope.

    Attributes
    ----------
    geometry : grain.geo.Geometry
        Its soil polygons (the last drawn wins where they overlap); lines and points are ignored.
    materials : sequence of SlopeMaterial
        One per soil polygon, in the order of the geometry.
    phreatic_level : grain.geo.PhreaticLevel or None
        The phreatic level; the soil below it has the weight ``gamma_sat``, the free water above the
        ground presses on it. None: no water.
    earthquake : Earthquake
        The pseudo-static earthquake.
    line_loads : sequence of grain.geo.LineLoad or grain.geo.LocalLineLoad
        Surcharges on straight segments of the ground.
    concentrated_loads : sequence of ConcentratedLoad
        Forces on the ground.
    reinforcements : sequence of Reinforcement
        Anchors, nails, geosynthetics.
    tension_crack : TensionCrack or None
        The crack at the uphill end of the mass.
    pore_field : PorePressureField or None
        The pore pressures at the slip surface, in place of the hydrostatic ones; the phreatic level
        keeps giving the saturated weights and the free water.
    gamma_w : float
        Unit weight of water [N/m^3].
    """

    geometry: Geometry
    materials: Sequence[SlopeMaterial]
    phreatic_level: PhreaticLevel | None = None
    earthquake: Earthquake = Earthquake()
    line_loads: Sequence[LineLoad | LocalLineLoad] = ()
    concentrated_loads: Sequence[ConcentratedLoad] = ()
    reinforcements: Sequence[Reinforcement] = ()
    tension_crack: TensionCrack | None = None
    pore_field: PorePressureField | None = None
    gamma_w: float = GAMMA_W

    def __post_init__(self) -> None:
        for name in ("materials", "line_loads", "concentrated_loads", "reinforcements"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        n = len(self.geometry.polygons)
        if len(self.materials) != n:
            raise ModelError(f"SlopeModel: one material per soil polygon, got {len(self.materials)} for {n} polygons")
        if not self.gamma_w > 0:
            raise ModelError(f"SlopeModel: gamma_w must be > 0 [N/m^3], got {self.gamma_w}")

    def __repr__(self) -> str:
        return f"<grain.lem.SlopeModel: {len(self.materials)} soil polygon(s)>"

    def _raw(self) -> dict[str, Any]:
        level = self.phreatic_level.points if self.phreatic_level is not None else ()
        return {"geometry": self.geometry._raw(), "polygon_material": list(range(len(self.materials))),
                "materials": [m._raw() for m in self.materials], "phreatic": list(level),
                "gamma_w": float(self.gamma_w), "k_h": float(self.earthquake.k_h), "k_v": float(self.earthquake.k_v),
                "line_loads": [load._raw() for load in self.line_loads],
                "concentrated_loads": [(*p.position, float(p.Fx), float(p.Fy)) for p in self.concentrated_loads],
                "reinforcements": [r._raw() for r in self.reinforcements],
                "tension_crack": None if self.tension_crack is None else
                (float(self.tension_crack.depth), float(self.tension_crack.water_height)),
                "pore_field": None if self.pore_field is None else self.pore_field._raw()}

@_strict
@dataclasses.dataclass(frozen=True)
class CircularSurface:
    """The lower arc of a circle, between the two crossings of the ground that bound the heaviest mass.

    Attributes
    ----------
    centre : (x, y)
        The centre [m], axis of the moments.
    radius : float
        The radius [m], > 0.
    """

    centre: tuple[float, float]
    radius: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "centre", _point(self.centre, "CircularSurface.centre"))
        if not (math.isfinite(self.radius) and self.radius > 0):
            raise ModelError(f"CircularSurface: radius must be > 0 [m], got {self.radius}")

    def _raw(self) -> dict[str, Any]:
        return {"kind": "circle", "centre": self.centre, "radius": float(self.radius)}

@_strict
@dataclasses.dataclass(frozen=True)
class PolylineSurface:
    """A polyline slip surface, from left to right.

    Attributes
    ----------
    points : sequence of (x, y)
        The vertices [m], x strictly increasing, the ends on the ground or beyond it.
    moment_axis : (x, y) or None
        The axis of the moments of the methods of Fellenius and Bishop (composite surfaces), which are
        refused without it; the results of Spencer and Morgenstern-Price do not depend on it.
    side_angles : sequence of float
        Sarma's method with inclined sides: per vertex, the angle to the vertical of the slice side
        through it [rad], positive when its top leans towards +x; the slices are then the blocks
        between the vertices. Empty: vertical slices.
    """

    points: Sequence[tuple[float, float]]
    moment_axis: tuple[float, float] | None = None
    side_angles: Sequence[float] = ()

    def __post_init__(self) -> None:
        pts = tuple(_point(p, "PolylineSurface") for p in self.points)
        if len(pts) < 2 or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
            raise ModelError("PolylineSurface: at least two points, x strictly increasing")
        angles = tuple(float(a) for a in self.side_angles)
        if angles and len(angles) != len(pts):
            raise ModelError(f"PolylineSurface: one side angle per point, got {len(angles)} for {len(pts)} points")
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "side_angles", angles)
        if self.moment_axis is not None:
            object.__setattr__(self, "moment_axis", _point(self.moment_axis, "PolylineSurface.moment_axis"))

    def _raw(self) -> dict[str, Any]:
        return {"kind": "polyline", "points": list(self.points), "moment_axis": self.moment_axis,
                "side_angles": [math.degrees(a) for a in self.side_angles]}

class Method(Choice):
    """The method of slices."""

    FELLENIUS = "fellenius"
    BISHOP_SIMPLIFIED = "bishop_simplified"
    JANBU_SIMPLIFIED = "janbu_simplified"
    JANBU_CORRECTED = "janbu_corrected"
    JANBU_GENERALISED = "janbu_generalised"
    SPENCER = "spencer"
    MORGENSTERN_PRICE = "morgenstern_price"
    CORPS_OF_ENGINEERS_1 = "corps_of_engineers_1"
    CORPS_OF_ENGINEERS_2 = "corps_of_engineers_2"
    LOWE_KARAFIATH = "lowe_karafiath"
    SARMA = "sarma"

class Direction(Choice):
    """The direction of sliding."""

    AUTOMATIC = "automatic"
    LEFT = "left"
    RIGHT = "right"

def _interslice(kind: str, start: float = 1.0, end: float = 1.0, s: Sequence[float] = (),
                f: Sequence[float] = ()) -> dict[str, Any]:
    return {"kind": kind, "start": float(start), "end": float(end), "s": list(s), "f": list(f)}

@_strict
@dataclasses.dataclass(frozen=True)
class ConstantInterslice:
    """f(x) = 1, the assumption of Spencer.

    Examples
    --------
    >>> from grain import lem
    >>> lem.SliceOptions(interslice=lem.ConstantInterslice()).interslice
    ConstantInterslice()
    """

    def _raw(self) -> dict[str, Any]:
        return _interslice("constant")

@_strict
@dataclasses.dataclass(frozen=True)
class HalfSineInterslice:
    """f(x) = sin(pi s), s the fraction of the width of the mass from its uphill end.

    Examples
    --------
    >>> from grain import lem
    >>> lem.SliceOptions().interslice  # the default of Morgenstern-Price
    HalfSineInterslice()
    """

    def _raw(self) -> dict[str, Any]:
        return _interslice("half_sine")

@_strict
@dataclasses.dataclass(frozen=True)
class TrapezoidInterslice:
    """f(x) linear from ``start`` at the uphill end of the mass to ``end`` at its downhill end.

    Attributes
    ----------
    start, end : float
        The values at the ends.
    """

    start: float
    end: float

    def __post_init__(self) -> None:
        _check_finite("TrapezoidInterslice", start=self.start, end=self.end)

    def _raw(self) -> dict[str, Any]:
        return _interslice("trapezoid", self.start, self.end)

@_strict
@dataclasses.dataclass(frozen=True)
class TableInterslice:
    """f(x) linear between the points of a table, constant beyond them.

    Attributes
    ----------
    points : sequence of (s, f)
        s the fraction of the width of the mass from its uphill end, increasing in [0, 1].
    """

    points: Sequence[tuple[float, float]]

    def __post_init__(self) -> None:
        pts = tuple(_point(p, "TableInterslice") for p in self.points)
        if not pts or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])) or not 0 <= pts[0][0] <= pts[-1][0] <= 1:
            raise ModelError("TableInterslice: points (s, f), s strictly increasing in [0, 1]")
        object.__setattr__(self, "points", pts)

    def _raw(self) -> dict[str, Any]:
        return _interslice("table", s=[p[0] for p in self.points], f=[p[1] for p in self.points])

@_strict
@dataclasses.dataclass(frozen=True)
class SliceOptions:
    """The parameters of the methods of slices.

    Attributes
    ----------
    slices : int
        No slice is wider than the mass over this number, >= 3; more slices are cut at the vertices of
        the ground, of the layers and of the phreatic level.
    direction : Direction
        The direction of sliding.
    interslice : ConstantInterslice, HalfSineInterslice, TrapezoidInterslice or TableInterslice
        f(x) of Morgenstern-Price.
    thrust_ratio : float
        Janbu generalised: height of the line of thrust over that of the interface, in (0, 1).
    tolerance : float
        Relative change of the factor of safety at convergence.
    max_iterations : int
        Bound of each iteration.
    """

    slices: int = 50
    direction: Direction = Direction.AUTOMATIC
    interslice: ConstantInterslice | HalfSineInterslice | TrapezoidInterslice | TableInterslice = HalfSineInterslice()
    thrust_ratio: float = 1.0 / 3.0
    tolerance: float = 1e-9
    max_iterations: int = 200

    def __post_init__(self) -> None:
        object.__setattr__(self, "direction", coerce(Direction, self.direction, "SliceOptions.direction"))
        if self.slices < 3:
            raise ModelError(f"SliceOptions: at least 3 slices, got {self.slices}")
        if not 0 < self.thrust_ratio < 1:
            raise ModelError(f"SliceOptions: thrust_ratio must lie in (0, 1), got {self.thrust_ratio}")
        if not 0 < self.tolerance < 1e-2:
            raise ModelError(f"SliceOptions: tolerance must lie in (0, 0.01), got {self.tolerance}")
        if self.max_iterations < 1:
            raise ModelError(f"SliceOptions: max_iterations must be >= 1, got {self.max_iterations}")

    def _raw(self, method: Method) -> dict[str, Any]:
        return {"method": str(method), "interslice": self.interslice._raw(), "thrust_ratio": float(self.thrust_ratio),
                "slices": int(self.slices), "tolerance": float(self.tolerance),
                "max_iterations": int(self.max_iterations), "direction": str(self.direction)}

@dataclasses.dataclass(frozen=True, repr=False)
class Slices:
    """The slices of the sliding mass from left to right, one array per quantity (per metre out of plane).

    Attributes
    ----------
    x_left, x_right : ndarray
        Their sides [m].
    base_left, base_right : ndarray
        Heights of the base at the sides [m].
    top_left, top_right : ndarray
        Heights of the ground at the sides [m].
    alpha : ndarray
        Inclination of the base [rad], positive where it descends in the direction of sliding.
    length : ndarray
        Length of the base [m].
    material : ndarray of int
        Index in the materials of the model at the base.
    weight : ndarray
        Weight W [N/m].
    u : ndarray
        Pore pressure at the base [Pa].
    N, S : ndarray
        Total normal force and mobilised shear force on the base [N/m].
    c, phi : ndarray
        The strength tau_f = c + (sigma_n - u) tan(phi) in force on the base [Pa], [rad].
    """

    x_left: FloatArray
    x_right: FloatArray
    base_left: FloatArray
    base_right: FloatArray
    top_left: FloatArray
    top_right: FloatArray
    alpha: FloatArray
    length: FloatArray
    material: IntArray
    weight: FloatArray
    u: FloatArray
    N: FloatArray  # noqa: N815
    S: FloatArray  # noqa: N815
    c: FloatArray
    phi: FloatArray

    def __len__(self) -> int:
        return len(self.weight)

    def __repr__(self) -> str:
        return f"<grain.lem.Slices: {len(self)} slices>"

@dataclasses.dataclass(frozen=True, repr=False)
class Interfaces:
    """The sides of the slices from left to right, the two ends of the mass included.

    Attributes
    ----------
    x : ndarray
        Abscissa at the base [m].
    base, top : ndarray
        Heights of the slip surface and of the ground [m].
    E : ndarray
        Normal force [N/m], compression positive.
    X : ndarray
        The downward shear force that the uphill slice exerts on the downhill one [N/m].
    thrust : ndarray
        Height of the line of thrust [m]; NaN where the method does not give it or E is negligible.
    side_angle : ndarray
        Sarma: angle of the side to the vertical [rad], positive when its top leans towards +x.
    """

    x: FloatArray
    base: FloatArray
    top: FloatArray
    E: FloatArray  # noqa: N815
    X: FloatArray  # noqa: N815
    thrust: FloatArray
    side_angle: FloatArray

    def __len__(self) -> int:
        return len(self.x)

    def __repr__(self) -> str:
        return f"<grain.lem.Interfaces: {len(self)} interfaces>"

class ReinforcementLimit(Choice):
    """What limits the tension of a reinforcement at the slip surface."""

    TENSION = "tension"
    PULL_OUT = "pull_out"
    HEAD = "head"

@dataclasses.dataclass(frozen=True)
class ReinforcementForce:
    """The tension of a reinforcement that crosses the slip surface.

    Attributes
    ----------
    reinforcement : Reinforcement
        The reinforcement.
    position : (x, y)
        The crossing [m].
    tension : float
        T per metre out of plane [N/m]; a passive reinforcement acts by T / F.
    limit : ReinforcementLimit
        What limits it.
    """

    reinforcement: Reinforcement
    position: tuple[float, float]
    tension: float
    limit: ReinforcementLimit

class WarningKind(Choice):
    """What a :class:`SlopeWarning` reports."""

    NEGATIVE_NORMAL = "negative_normal"
    NEGATIVE_INTERSLICE = "negative_interslice"
    THRUST_OUTSIDE = "thrust_outside"

@dataclasses.dataclass(frozen=True)
class SlopeWarning:
    """A check that a result does not pass.

    Attributes
    ----------
    kind : WarningKind
        The check.
    where : tuple of int
        The slices (negative_normal) or the interfaces concerned, from 0.
    message : str
        In French.
    """

    kind: WarningKind
    where: tuple[int, ...]
    message: str

@dataclasses.dataclass(frozen=True, repr=False)
class SlopeResult:
    """The equilibrium of the mass above a slip surface.

    Attributes
    ----------
    factor : float
        The factor of safety F of the method.
    method : Method
        The method.
    direction : Direction
        The direction of sliding, left or right.
    F_moment, F_force : float or None
        F satisfying the moments and the forces, where the method uses them.
    scaling : float or None
        lambda of Spencer and Morgenstern-Price.
    janbu_factor : float or None
        f_0 of the corrected method of Janbu.
    critical_acceleration : float or None
        Sarma: the horizontal acceleration, a fraction of g, that brings the mass to its limit state.
    surface : ndarray, (n + 1, 2)
        The chords of the slip surface, from left to right [m].
    weight : float
        Weight of the sliding mass [N/m].
    depth : float
        Largest height of the mass [m].
    iterations : int
        Iterations of the solution.
    slices : Slices
        The slices.
    interfaces : Interfaces
        The interfaces between them.
    reinforcements : tuple of ReinforcementForce
        The reinforcements that cross the slip surface.
    warnings : tuple of SlopeWarning
        The checks not passed.
    """

    factor: float
    method: Method
    direction: Direction
    F_moment: float | None  # noqa: N815
    F_force: float | None  # noqa: N815
    scaling: float | None
    janbu_factor: float | None
    critical_acceleration: float | None
    surface: FloatArray
    weight: float
    depth: float
    iterations: int
    slices: Slices
    interfaces: Interfaces
    reinforcements: tuple[ReinforcementForce, ...]
    warnings: tuple[SlopeWarning, ...]

    def __repr__(self) -> str:
        return f"<grain.lem.SlopeResult: F = {self.factor:.4g}, {self.method}, {len(self.slices)} slices>"

@dataclasses.dataclass(frozen=True)
class LambdaCurve:
    """The curves F_m(lambda) and F_f(lambda), whose crossing is the solution.

    Attributes
    ----------
    scaling : ndarray
        The values of lambda.
    F_moment, F_force : ndarray
        The factors satisfying the moments and the forces; NaN where there is none.
    """

    scaling: FloatArray
    F_moment: FloatArray  # noqa: N815
    F_force: FloatArray  # noqa: N815

@dataclasses.dataclass(frozen=True, repr=False)
class DrawdownResult:
    """The three stages of a rapid drawdown, on the same slices.

    Attributes
    ----------
    factor : float
        The factor of safety of the method, that of the third stage.
    before : SlopeResult
        Stage 1: before the drawdown, effective strengths.
    undrained : SlopeResult
        Stage 2: after it, undrained strengths of the soils that do not drain.
    after : SlopeResult
        Stage 3: with the drained strength where it is the smaller.
    undrained_strength : ndarray
        The undrained strength of the base of each slice [Pa]; NaN in a soil that drains.
    drained : ndarray of bool
        The slices whose drained strength is used in the third stage.
    """

    factor: float
    before: SlopeResult
    undrained: SlopeResult
    after: SlopeResult
    undrained_strength: FloatArray
    drained: npt.NDArray[np.bool_]

    def __repr__(self) -> str:
        return f"<grain.lem.DrawdownResult: F = {self.factor:.4g}>"

@dataclasses.dataclass(frozen=True, repr=False)
class SlidingBlock:
    """The movement of a rigid block sliding on its base (Newmark 1965).

    Attributes
    ----------
    displacement : float
        The final displacement downhill [m].
    velocity : float
        The largest velocity relative to the ground [m/s].
    history : ndarray
        The displacement at the times of the accelerogram [m].
    """

    displacement: float
    velocity: float
    history: FloatArray

    def __repr__(self) -> str:
        return f"<grain.lem.SlidingBlock: d = {self.displacement:.4g} m>"

def _optional(value: float) -> float | None:
    return None if math.isnan(value) else float(value)

def _arrays(raw: dict[str, Any], angles: Sequence[str]) -> dict[str, Any]:
    out = {k: np.asarray(v, dtype=np.int64 if k == "material" else np.float64) for k, v in raw.items()}
    for k in angles:
        out[k] = np.radians(out[k])
    return out

def _result(slope: SlopeModel, raw: dict[str, Any]) -> SlopeResult:
    return SlopeResult(
        factor=float(raw["factor"]), method=Method(raw["method"]), direction=Direction(raw["direction"]),
        F_moment=_optional(raw["F_moment"]), F_force=_optional(raw["F_force"]), scaling=_optional(raw["lambda"]),
        janbu_factor=_optional(raw["janbu_f0"]), critical_acceleration=_optional(raw["critical_acceleration"]),
        surface=np.asarray(raw["surface"], dtype=np.float64), weight=float(raw["weight"]), depth=float(raw["depth"]),
        iterations=int(raw["iterations"]), slices=Slices(**_arrays(raw["slices"], ("alpha", "phi"))),
        interfaces=Interfaces(**_arrays(raw["interfaces"], ("side_angle",))),
        reinforcements=tuple(ReinforcementForce(slope.reinforcements[k], (float(at[0]), float(at[1])), float(T),
                                                ReinforcementLimit(limit)) for k, at, T, limit in raw["reinforcements"]),
        warnings=tuple(SlopeWarning(WarningKind(k), tuple(w), str(m)) for k, w, m in raw["warnings"]))

@keywords
def analyse(slope: SlopeModel, surface: CircularSurface | PolylineSurface, *,
            method: Method | str = Method.MORGENSTERN_PRICE, options: SliceOptions | None = None) -> SlopeResult:
    """The factor of safety of a slip surface by a method of slices.

    Parameters
    ----------
    slope : SlopeModel
        The slope.
    surface : CircularSurface or PolylineSurface
        The slip surface.
    method : Method
        The method.
    options : SliceOptions or None
        Its parameters (None: the defaults).

    Returns
    -------
    SlopeResult
        The factor of safety, the forces on the slices and the checks not passed.

    Raises
    ------
    grain.ModelError
        Invalid data, or a surface that cuts no mass from the soil.
    grain.ConvergenceError
        The equations of the method have no solution on this surface.

    References
    ----------
    Fredlund and Krahn (1977), Canadian
    Geotechnical Journal 14(3), 429-439; Sarma (1979), Journal of the Geotechnical Engineering
    Division 105(GT12), 1511-1524.

    Examples
    --------
    >>> import math  # a plane wedge: F = (c L + W cos(t) tan(phi)) / (W sin(t)), whatever the method
    >>> from grain import geo, lem
    >>> t, phi, c, gamma, H = math.radians(35), math.radians(25), 20e3, 20e3, 10.0
    >>> cut = geo.Geometry([geo.SoilPolygon([(30, 0), (30, -5), (-30, -5), (-30, H), (0, H), (0, 0)])])
    >>> soil = lem.SlopeMaterial("limon", strength=lem.MohrCoulomb(c=c, phi=phi), gamma_unsat=gamma)
    >>> plane = lem.PolylineSurface([(-H / math.tan(t), H), (0, 0)])
    >>> W, L = gamma * H**2 / (2 * math.tan(t)), H / math.sin(t)
    >>> F = (c * L + W * math.cos(t) * math.tan(phi)) / (W * math.sin(t))
    >>> r = lem.analyse(lem.SlopeModel(cut, [soil]), plane, method="spencer")
    >>> round(F, 6), round(r.factor, 6)
    (1.091627, 1.091627)
    """
    o = options if options is not None else SliceOptions()
    try:
        raw = _grain.lem_analyse(slope._raw(), surface._raw(), o._raw(coerce(Method, method, "analyse.method")))
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    return _result(slope, raw)

@keywords
def lambda_curve(slope: SlopeModel, surface: CircularSurface | PolylineSurface, scaling: Sequence[float], *,
                 method: Method | str = Method.MORGENSTERN_PRICE, options: SliceOptions | None = None) -> LambdaCurve:
    """The factors of safety of the moments and of the forces against lambda, for Spencer's or
    Morgenstern-Price's method; they exist where the curves do not cross.

    Parameters
    ----------
    slope : SlopeModel
        The slope.
    surface : CircularSurface or PolylineSurface
        The slip surface.
    scaling : sequence of float
        The values of lambda.
    method : Method
        ``spencer`` or ``morgenstern_price``.
    options : SliceOptions or None
        The parameters of the method (None: the defaults).

    Returns
    -------
    LambdaCurve
        The two curves.

    References
    ----------
    Fredlund and Krahn (1977), figure 13.

    Examples
    --------
    >>> from grain import geo, lem  # F_moment at lambda = 0 is that of Bishop
    >>> soil = lem.SlopeMaterial("limon", strength=lem.MohrCoulomb(c=10e3, phi=0.35))
    >>> slope = lem.SlopeModel(
    ...     geo.Geometry([geo.SoilPolygon([(-30, -20), (50, -20), (50, 0), (20, 0), (0, 10), (-30, 10)])]), [soil])
    >>> circle = lem.CircularSurface((12, 16), 20)
    >>> curve = lem.lambda_curve(slope, circle, [0.0, 0.2])
    >>> bishop = lem.analyse(slope, circle, method="bishop_simplified").factor
    >>> bool(abs(curve.F_moment[0] - bishop) < 1e-7)
    True
    """
    o = options if options is not None else SliceOptions()
    values = [float(v) for v in scaling]
    try:
        raw = _grain.lem_lambda_curve(slope._raw(), surface._raw(), o._raw(coerce(Method, method, "lambda_curve.method")),
                                      values)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    table = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
    return LambdaCurve(np.asarray(values, dtype=np.float64), table[:, 0], table[:, 1])

@keywords
def rapid_drawdown(slope: SlopeModel, after: PhreaticLevel, surface: CircularSurface | PolylineSurface, *,
                   method: Method | str = Method.SPENCER, options: SliceOptions | None = None) -> DrawdownResult:
    """The factor of safety after a rapid drawdown, by the three stage method of Duncan, Wright and
    Wong (1990).

    The soils with an ``undrained_envelope`` do not drain: their undrained strength follows from the
    stresses of their consolidation before the drawdown (stage 1), replaces the effective strength after
    it (stage 2), and gives way to the drained strength where that is the smaller (stage 3).

    Parameters
    ----------
    slope : SlopeModel
        The slope before the drawdown, with its phreatic level.
    after : grain.geo.PhreaticLevel
        The phreatic level after it.
    surface : CircularSurface or PolylineSurface
        The slip surface.
    method : Method
        A method of vertical slices.
    options : SliceOptions or None
        Its parameters (None: the defaults).

    Returns
    -------
    DrawdownResult
        The three stages and the undrained strengths.

    References
    ----------
    Duncan, Wright and Wong (1990), Slope stability
    during rapid drawdown, H. Bolton Seed Memorial Symposium; USACE (2003), EM 1110-2-1902, Appendix G.

    Examples
    --------
    >>> import math  # the example of EM 1110-2-1902, Appendix G (feet, pounds): F = 1.44
    >>> from grain import geo, lem
    >>> fill = lem.SlopeMaterial("remblai", lem.MohrCoulomb(phi=math.radians(30)), gamma_unsat=135,
    ...                          undrained_envelope=lem.ConsolidatedUndrained(1200, math.radians(16)))
    >>> dam = lem.SlopeModel(geo.Geometry([geo.SoilPolygon(
    ...     [(-100, -60), (500, -60), (500, 110), (312, 110), (222, 74), (0, 0), (-100, 0)])]), [fill],
    ...     phreatic_level=geo.PhreaticLevel([(0, 103)]), gamma_w=62.4)
    >>> r = lem.rapid_drawdown(dam, geo.PhreaticLevel([(0, 24)]), lem.CircularSurface((169.5, 210), 210))
    >>> bool(abs(r.factor - 1.44) < 0.01), bool(r.factor < r.undrained.factor)
    (True, True)
    """
    o = options if options is not None else SliceOptions()
    try:
        raw = _grain.lem_rapid_drawdown(slope._raw(), list(after.points), surface._raw(),
                                        o._raw(coerce(Method, method, "rapid_drawdown.method")))
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    return DrawdownResult(float(raw["factor"]), _result(slope, raw["before"]), _result(slope, raw["undrained"]),
                          _result(slope, raw["after"]), np.asarray(raw["undrained_strength"], dtype=np.float64),
                          np.asarray(raw["drained"], dtype=np.bool_))

@keywords
def critical_acceleration(slope: SlopeModel, surface: CircularSurface | PolylineSurface, *,
                          method: Method | str = Method.MORGENSTERN_PRICE,
                          options: SliceOptions | None = None) -> float:
    """The horizontal seismic coefficient k_c for which the factor of safety of a surface is 1.

    Parameters
    ----------
    slope : SlopeModel
        The slope; the ``k_h`` of its earthquake is replaced, its ``k_v`` kept.
    surface : CircularSurface or PolylineSurface
        The slip surface.
    method : Method
        The method.
    options : SliceOptions or None
        Its parameters (None: the defaults).

    Returns
    -------
    float
        k_c, a fraction of g; negative for a mass whose factor of safety is below 1.

    References
    ----------
    Newmark (1965), Effects of earthquakes on dams
    and embankments, Geotechnique 15(2), 139-160.

    Examples
    --------
    >>> import math  # a plane wedge: k_c = (c L + W (cos t tan phi - sin t)) / (W (cos t + sin t tan phi))
    >>> from grain import geo, lem
    >>> t, f, c, H = math.radians(35), math.tan(math.radians(25)), 25e3, 10.0
    >>> cut = geo.Geometry([geo.SoilPolygon([(30, 0), (30, -5), (-30, -5), (-30, H), (0, H), (0, 0)])])
    >>> slope = lem.SlopeModel(cut, [lem.SlopeMaterial("limon", lem.MohrCoulomb(c, math.atan(f)), gamma_unsat=20e3)])
    >>> k = lem.critical_acceleration(slope, lem.PolylineSurface([(-H / math.tan(t), H), (0, 0)]), method="sarma")
    >>> W, L = 20e3 * H**2 / (2 * math.tan(t)), H / math.sin(t)
    >>> round(k, 6) == round((c * L + W * (math.cos(t) * f - math.sin(t))) / (W * (math.cos(t) + math.sin(t) * f)), 6)
    True
    """
    o = options if options is not None else SliceOptions()
    try:
        return float(_grain.lem_critical_acceleration(slope._raw(), surface._raw(),
                                                      o._raw(coerce(Method, method, "critical_acceleration.method"))))
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None

@keywords
def newmark_displacement(time: Sequence[float] | FloatArray, acceleration: Sequence[float] | FloatArray,
                         critical: float, *, gravity: float = GRAVITY) -> SlidingBlock:
    """The displacement of a sliding mass during an earthquake: a rigid block that slides downhill
    while the acceleration of the ground exceeds the critical one.

    Parameters
    ----------
    time : sequence of float
        The times of the accelerogram [s], not decreasing; two equal times make a jump.
    acceleration : sequence of float
        The acceleration at these times [m/s^2], linear between them, positive when the inertia of the
        mass is directed downhill.
    critical : float
        The critical acceleration k_c >= 0, a fraction of g (:func:`critical_acceleration`).
    gravity : float
        g [m/s^2].

    Returns
    -------
    SlidingBlock
        The displacement, the largest velocity and the history.

    References
    ----------
    Newmark (1965), Geotechnique 15(2), 139-160.

    Examples
    --------
    >>> from grain import lem  # a rectangular pulse: d = (A - a_c) A t0^2 / (2 a_c)
    >>> A, a_c, t0 = 4.0, 0.981, 0.5
    >>> block = lem.newmark_displacement([0, 0, t0, t0, 10], [0, A, A, 0, 0], a_c / 9.81)
    >>> round(block.displacement, 9), round((A - a_c) * A * t0**2 / (2 * a_c), 9)
    (1.538735984, 1.538735984)
    """
    t, a = np.asarray(time, dtype=np.float64), np.asarray(acceleration, dtype=np.float64)
    try:
        d, v, history = _grain.lem_newmark(t.tolist(), a.tolist(), float(critical), float(gravity))
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    return SlidingBlock(float(d), float(v), np.asarray(history, dtype=np.float64))

@_strict
@dataclasses.dataclass(frozen=True)
class Span:
    """Values regularly spaced over an interval.

    Attributes
    ----------
    start, stop : float
        The ends, both included, in the unit of the quantity.
    count : int
        The number of values, >= 1; 1: the middle of the interval.
    """

    start: float
    stop: float
    count: int = 1

    def __post_init__(self) -> None:
        if not (math.isfinite(self.start) and math.isfinite(self.stop) and self.start <= self.stop):
            raise ModelError(f"Span: start <= stop expected, got {self.start} and {self.stop}")
        if self.count < 1:
            raise ModelError(f"Span: count must be >= 1, got {self.count}")

    def _raw(self) -> tuple[float, float, int]:
        return float(self.start), float(self.stop), int(self.count)

def _angles(where: str, span: Span) -> tuple[float, float, int]:
    if not (span.start > 0 and span.stop < math.pi / 2):
        raise ModelError(f"{where}: angles must lie in (0, pi/2) [rad], got {span.start} to {span.stop}")
    return math.degrees(span.start), math.degrees(span.stop), int(span.count)

def _check_count(where: str, minimum: int, **values: int) -> None:
    for name, value in values.items():
        if value < minimum:
            raise ModelError(f"{where}: {name} must be >= {minimum}, got {value}")

@_strict
@dataclasses.dataclass(frozen=True)
class CircleGrid:
    """Circles centred on a grid; the best one is then refined.

    Attributes
    ----------
    x, y : Span
        The abscissae and the ordinates of the centres [m].
    radius : Span or None
        The radii [m]; None with ``tangents``.
    tangents : sequence of ((x, y), (x, y))
        The lines the circles touch, by two points [m], in place of the radii.
    refinements : int
        The halvings of the steps of the final search around the best circle; 0: none.
    """

    x: Span
    y: Span
    radius: Span | None = None
    tangents: Sequence[tuple[tuple[float, float], tuple[float, float]]] = ()
    refinements: int = 12

    def __post_init__(self) -> None:
        lines = tuple((_point(a, "CircleGrid.tangents"), _point(b, "CircleGrid.tangents")) for a, b in self.tangents)
        object.__setattr__(self, "tangents", lines)
        if (self.radius is None) == (not lines):
            raise ModelError("CircleGrid: either radius or tangents")
        _check_count("CircleGrid", 0, refinements=self.refinements)

    def _raw(self) -> dict[str, Any]:
        radius = self.radius if self.radius is not None else Span(0, 0)
        return {"kind": "circle_grid", "x": self.x._raw(), "y": self.y._raw(), "radius": radius._raw(),
                "tangents": list(self.tangents), "refinements": int(self.refinements)}

@_strict
@dataclasses.dataclass(frozen=True)
class EntryExit:
    """Circles by their two ends on the ground; the best one is then refined.

    Attributes
    ----------
    left, right : Span
        The abscissae of the ends [m].
    radii : int
        The circles per pair of ends, from the flattest to that of vertical tangent at the higher end.
    refinements : int
        The halvings of the steps of the final search around the best circle; 0: none.
    """

    left: Span
    right: Span
    radii: int = 10
    refinements: int = 12

    def __post_init__(self) -> None:
        if not self.left.stop < self.right.start:
            raise ModelError("EntryExit: left must end before right starts")
        _check_count("EntryExit", 1, radii=self.radii)
        _check_count("EntryExit", 0, refinements=self.refinements)

    def _raw(self) -> dict[str, Any]:
        return {"kind": "entry_exit", "left": self.left._raw(), "right": self.right._raw(), "radii": int(self.radii),
                "refinements": int(self.refinements)}

@_strict
@dataclasses.dataclass(frozen=True)
class SearchWindow:
    """The positions of a vertex of :class:`BlockSearch`.

    Attributes
    ----------
    x, y : Span
        Its abscissae and ordinates [m].
    """

    x: Span
    y: Span

@_strict
@dataclasses.dataclass(frozen=True)
class BlockSearch:
    """Polylines through one point of each window, closed at both ends by a straight line up to the
    ground: one window, bilinear wedges; two, trilinear wedges; more, blocks along a seam.

    Attributes
    ----------
    windows : sequence of SearchWindow
        The windows, from left to right.
    left_angle, right_angle : Span
        The inclinations of the end lines to the horizontal [rad], in (0, pi/2), both rising from the
        window to the ground.
    """

    windows: Sequence[SearchWindow]
    left_angle: Span = Span(math.pi / 4, math.pi / 4)
    right_angle: Span = Span(math.pi / 4, math.pi / 4)

    def __post_init__(self) -> None:
        object.__setattr__(self, "windows", tuple(self.windows))
        if not self.windows:
            raise ModelError("BlockSearch: at least one window")
        self._raw()

    def _raw(self) -> dict[str, Any]:
        return {"kind": "blocks", "windows": [(w.x._raw(), w.y._raw()) for w in self.windows],
                "left_angle": _angles("BlockSearch.left_angle", self.left_angle),
                "right_angle": _angles("BlockSearch.right_angle", self.right_angle)}

@_strict
@dataclasses.dataclass(frozen=True)
class VertexSearch:
    """The vertices of a polyline moved at random, one after the other, then all together along the
    gain of the pass (in the manner of Greco 1996).

    Attributes
    ----------
    start : CircularSurface or PolylineSurface
        The first surface, resampled at equal steps of x; Bishop's and Fellenius' methods take their
        moments about its centre or its ``moment_axis``.
    vertices : int
        The vertices, ends included, >= 3.
    passes : int
        The largest number of passes over the vertices.
    tolerance : float
        The search stops when 15 passes in a row gain less than it, relative to F.
    seed : int
        The seed of the random numbers; the same seed gives the same surface.
    """

    start: CircularSurface | PolylineSurface
    vertices: int = 12
    passes: int = 200
    tolerance: float = 1e-5
    seed: int = 1

    def __post_init__(self) -> None:
        _check_count("VertexSearch", 3, vertices=self.vertices)
        _check_count("VertexSearch", 1, passes=self.passes)
        _check_count("VertexSearch", 0, seed=self.seed)
        _check_not_negative("VertexSearch", tolerance=self.tolerance)

    def _raw(self) -> dict[str, Any]:
        return {"kind": "vertices", "start": self.start._raw(), "vertices": int(self.vertices),
                "passes": int(self.passes), "tolerance": float(self.tolerance), "seed": int(self.seed)}

@_strict
@dataclasses.dataclass(frozen=True)
class SwarmSearch:
    """A particle swarm of convex polylines (Kennedy and Eberhart 1995; constriction of Clerc and
    Kennedy 2002).

    Attributes
    ----------
    left, right : Span
        The abscissae between which each end lies [m]; ``count`` is not read.
    depth : float
        The largest depth of the surface under the line of its ends [m].
    vertices : int
        The vertices, ends included, >= 3.
    particles, generations : int
        The surfaces that move and their moves.
    seed : int
        The seed of the random numbers; the same seed gives the same surface.
    """

    left: Span
    right: Span
    depth: float
    vertices: int = 10
    particles: int = 40
    generations: int = 100
    seed: int = 1

    def __post_init__(self) -> None:
        if not self.left.stop < self.right.start:
            raise ModelError("SwarmSearch: left must end before right starts")
        if not (math.isfinite(self.depth) and self.depth > 0):
            raise ModelError(f"SwarmSearch: depth must be > 0 [m], got {self.depth}")
        _check_count("SwarmSearch", 3, vertices=self.vertices)
        _check_count("SwarmSearch", 2, particles=self.particles)
        _check_count("SwarmSearch", 1, generations=self.generations)
        _check_count("SwarmSearch", 0, seed=self.seed)

    def _raw(self) -> dict[str, Any]:
        return {"kind": "swarm", "left": self.left._raw(), "right": self.right._raw(), "depth": float(self.depth),
                "vertices": int(self.vertices), "particles": int(self.particles),
                "generations": int(self.generations), "seed": int(self.seed)}

SearchFamily = CircleGrid | EntryExit | BlockSearch | VertexSearch | SwarmSearch

@_strict
@dataclasses.dataclass(frozen=True)
class SurfaceConstraints:
    """What a slip surface must meet to be taken by a search.

    Attributes
    ----------
    minimum_depth : float
        The least height of the mass, where it is the largest [m].
    minimum_weight : float
        The least weight of the mass [N/m].
    excluded_zones : sequence of sequences of (x, y)
        Polygons the surface may not enter [m].
    """

    minimum_depth: float = 0.0
    minimum_weight: float = 0.0
    excluded_zones: Sequence[Sequence[tuple[float, float]]] = ()

    def __post_init__(self) -> None:
        _check_not_negative("SurfaceConstraints", minimum_depth=self.minimum_depth, minimum_weight=self.minimum_weight)
        zones = tuple(tuple(_point(p, "SurfaceConstraints.excluded_zones") for p in zone) for zone in self.excluded_zones)
        if any(len(zone) < 3 for zone in zones):
            raise ModelError("SurfaceConstraints: an excluded zone has at least three vertices")
        object.__setattr__(self, "excluded_zones", zones)

    def _raw(self) -> dict[str, Any]:
        return {"minimum_depth": float(self.minimum_depth), "minimum_weight": float(self.minimum_weight),
                "excluded_zones": [list(zone) for zone in self.excluded_zones]}

@dataclasses.dataclass(frozen=True)
class SearchProgress:
    """The state passed to the progress callable of :func:`search`.

    Attributes
    ----------
    evaluated, planned : int
        The surfaces tried, and those planned at most.
    factor : float or None
        The lowest factor of safety so far; None: no admissible surface yet.
    """

    evaluated: int
    planned: int
    factor: float | None

@dataclasses.dataclass(frozen=True, repr=False)
class SearchResult:
    """The critical surface of a family.

    Attributes
    ----------
    surface : CircularSurface or PolylineSurface
        The critical surface.
    result : SlopeResult
        Its analysis.
    candidates : tuple of CircularSurface or PolylineSurface
        The admissible surfaces of a sweep, in its order, then the successive best ones of the
        refinement or of a random search.
    factors : ndarray
        The factor of safety of each candidate.
    evaluated : int
        The surfaces tried.
    without_mass : int
        Those that cut no admissible mass, or that the loads do not drive.
    constrained : int
        Those that break a constraint.
    not_converged : int
        Those for which the method has no solution.
    unsound : int
        Those whose solution has negative strengths on more than 1 % of the shear forces of the bases.
    interrupted : bool
        The search was stopped by its progress callable.
    """

    surface: CircularSurface | PolylineSurface
    result: SlopeResult
    candidates: tuple[CircularSurface | PolylineSurface, ...]
    factors: FloatArray
    evaluated: int
    without_mass: int
    constrained: int
    not_converged: int
    unsound: int
    interrupted: bool

    @property
    def factor(self) -> float:
        """The lowest factor of safety."""
        return self.result.factor

    def __repr__(self) -> str:
        return f"<grain.lem.SearchResult: F = {self.factor:.4g} among {self.evaluated} surfaces>"

def _surface(raw: tuple[Any, ...]) -> CircularSurface | PolylineSurface:
    if raw[0] == "circle":
        return CircularSurface(raw[1], raw[2])
    return PolylineSurface(raw[1], moment_axis=raw[2])

@keywords
def search(slope: SlopeModel, family: SearchFamily, *, method: Method | str = Method.MORGENSTERN_PRICE,
           options: SliceOptions | None = None, constraints: SurfaceConstraints | None = None,
           progress: Callable[[SearchProgress], bool | None] | None = None) -> SearchResult:
    """The slip surface of lowest factor of safety of a family.

    The surfaces without mass, without solution, or with negative strengths on their bases are counted
    and left out. The result does not depend on the number of threads.

    Parameters
    ----------
    slope : SlopeModel
        The slope.
    family : CircleGrid, EntryExit, BlockSearch, VertexSearch or SwarmSearch
        The surfaces tried.
    method : Method
        The method of slices; that of Fellenius and Bishop's take circles, or a :class:`VertexSearch`
        that starts from a circle.
    options : SliceOptions or None
        Its parameters (None: the defaults).
    constraints : SurfaceConstraints or None
        What the surfaces must meet (None: nothing).
    progress : callable or None
        Called from time to time with a :class:`SearchProgress`; a False result stops the search, whose
        best surface is returned (None or True continues). An exception raised by it stops the search
        and is raised again.

    Returns
    -------
    SearchResult
        The critical surface, its analysis and the surfaces tried.

    Raises
    ------
    grain.ModelError
        Invalid data, or no admissible surface.

    References
    ----------
    Greco (1996), Efficient Monte Carlo technique for
    locating critical slip surface, Journal of Geotechnical Engineering 122(7), 517-525.

    Examples
    --------
    >>> from grain import geo, lem  # Taylor (1937): c = 0.170 F gamma H for toe circles at 45 degrees
    >>> ground = geo.Geometry([geo.SoilPolygon([(-60, -15), (60, -15), (60, 0), (0, 0), (-10, 10), (-60, 10)])])
    >>> clay = lem.SlopeMaterial("argile", lem.MohrCoulomb(c=0.170 * 20e3 * 10), gamma_unsat=20e3)
    >>> toe = lem.EntryExit(left=lem.Span(-25, -10.5, 12), right=lem.Span(0, 0))
    >>> r = lem.search(lem.SlopeModel(ground, [clay]), toe, method="bishop_simplified")
    >>> bool(abs(r.factor - 1) < 0.005)
    True
    """
    o = options if options is not None else SliceOptions()
    c = constraints if constraints is not None else SurfaceConstraints()
    relay = None
    if progress is not None:
        user = progress

        def relay(evaluated: int, planned: int, factor: float) -> bool | None:
            return user(SearchProgress(evaluated, planned, _optional(factor)))
    try:
        raw = _grain.lem_search(slope._raw(), family._raw(), c._raw(), o._raw(coerce(Method, method, "search.method")),
                                relay)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    return SearchResult(
        surface=_surface(raw["surface"]), result=_result(slope, raw["result"]),
        candidates=tuple(_surface(s) for s in raw["candidates"]), factors=np.asarray(raw["factors"], dtype=np.float64),
        evaluated=int(raw["evaluated"]), without_mass=int(raw["without_mass"]), constrained=int(raw["constrained"]),
        not_converged=int(raw["not_converged"]), unsound=int(raw["unsound"]), interrupted=bool(raw["interrupted"]))

class StressFieldPoints(NamedTuple):
    """The middle of each interval of a slip surface in a stress field, from left to right.

    Attributes
    ----------
    x, y : ndarray
        Its position [m].
    length : ndarray
        The length of the interval [m].
    alpha : ndarray
        The inclination of the surface [rad], positive downhill.
    sigma_n : ndarray
        The effective normal stress [Pa], compression positive.
    u : ndarray
        The pore pressure of the field [Pa].
    tau_m, tau_f : ndarray
        The shear stress that holds the mass and the strength [Pa].
    material : ndarray of int
        The material, index in ``SlopeModel.materials``.
    """

    x: FloatArray
    y: FloatArray
    length: FloatArray
    alpha: FloatArray
    sigma_n: FloatArray
    u: FloatArray
    tau_m: FloatArray
    tau_f: FloatArray
    material: IntArray

@dataclasses.dataclass(frozen=True, repr=False)
class StressFieldResult:
    """The factor of safety of a slip surface on a stress field.

    Attributes
    ----------
    factor : float
        F = resisting / mobilised.
    direction : Direction
        The direction of sliding.
    resisting, mobilised : float
        The integrals of the strength and of the shear stress along the surface [N/m].
    points : StressFieldPoints
        The stresses and the strengths along the surface.
    """

    factor: float
    direction: Direction
    resisting: float
    mobilised: float
    points: StressFieldPoints

    def __repr__(self) -> str:
        return f"<grain.lem.StressFieldResult: F = {self.factor:.4g}>"

@keywords
def stress_field_factor(slope: SlopeModel, surface: CircularSurface | PolylineSurface, stresses: PhaseResults, *,
                        mesh: Mesh, intervals: int = 100,
                        direction: Direction | str = Direction.AUTOMATIC) -> StressFieldResult:
    """The factor of safety of a slip surface on the stresses of a finite element calculation,
    F = sum(tau_f dL) / sum(tau_m dL).

    The slope gives the ground and the strengths alone: its water, its loads and its reinforcements
    are already in the stresses and are not read. In each element the stresses are the linear field
    closest to those of its stress points.

    Parameters
    ----------
    slope : SlopeModel
        The ground and the strengths; a strength given by the suction is refused.
    surface : CircularSurface or PolylineSurface
        The slip surface.
    stresses : grain.geo.PhaseResults
        The final state of a phase.
    mesh : grain.geo.Mesh
        The mesh of its project.
    intervals : int
        No interval of the surface is wider than the mass over this number.
    direction : Direction
        The direction of sliding.

    Returns
    -------
    StressFieldResult
        The factor of safety, the stresses and the strengths along the surface.

    References
    ----------
    Kulhawy, Duncan and Seed (1969), Finite element
    analyses of stresses and movements in embankments during construction, USACE report S-69-8.

    Examples
    --------
    >>> import math  # phi = 0: the exact stresses balance the moment of the weight about the centre
    >>> import numpy as np
    >>> from grain import geo, lem
    >>> ground = geo.Geometry([geo.SoilPolygon([(-40, -20), (50, -20), (50, 0), (20, 0), (0, 10), (-40, 10)])])
    >>> mesh = geo.mesh_geometry(ground).mesh
    >>> soil = geo.SoilMaterial("argile", model="linear_elastic", gamma_unsat=20e3, E=20e6, nu=0.3)
    >>> loading = geo.Phase("poids propre", kind="gravity_loading", soil={1: soil})
    >>> state = geo.run(geo.Project("talus", mesh=mesh, phases=[loading]))[loading]
    >>> clay = lem.SlopeMaterial("argile", lem.MohrCoulomb(c=40e3), gamma_unsat=20e3)
    >>> circle, R = lem.CircularSurface((10, 16), 22), 22
    >>> r = lem.stress_field_factor(lem.SlopeModel(ground, [clay]), circle, state, mesh=mesh)
    >>> y = np.linspace(0, 10, 2001)  # the moment of the soil above y = 0
    >>> M = 20e3 * np.trapezoid(R**2 - (y - 16) ** 2 - (10 - 2 * y) ** 2, y) / 2
    >>> F = 40e3 * R**2 * (math.acos(6 / R) + math.acos(16 / R)) / M
    >>> bool(abs(r.factor / F - 1) < 0.02)
    True
    """
    s = stresses.stress_points
    field = {"mesh": mesh._raw(), "element": s.element.tolist(),
             **{name: getattr(s, name).tolist() for name in ("x", "y", "sxx", "syy", "sxy", "p_w")}}
    try:
        raw = _grain.lem_stress_field_factor(slope._raw(), surface._raw(), field, int(intervals),
                                             str(coerce(Direction, direction, "stress_field_factor.direction")))
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    return StressFieldResult(factor=float(raw["factor"]), direction=Direction(raw["direction"]),
                             resisting=float(raw["resisting"]), mobilised=float(raw["mobilised"]),
                             points=StressFieldPoints(**_arrays(raw["points"], ("alpha",))))

class Law(Choice):
    """The law of a random parameter."""

    NORMAL = "normal"
    LOGNORMAL = "lognormal"
    UNIFORM = "uniform"
    BETA = "beta"

@_strict
@dataclasses.dataclass(frozen=True)
class Distribution:
    """The distribution of a random parameter, in its unit.

    Attributes
    ----------
    law : Law
        The law, which tells the values read.
    mean, standard_deviation : float or None
        Of the parameter itself; normal, lognormal and beta laws.
    minimum, maximum : float or None
        Uniform and beta laws.
    """

    law: Law
    mean: float | None = None
    standard_deviation: float | None = None
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "law", coerce(Law, self.law, "Distribution.law"))
        moments, limits = self.law is not Law.UNIFORM, self.law in (Law.UNIFORM, Law.BETA)
        for names, read in ((("mean", "standard_deviation"), moments), (("minimum", "maximum"), limits)):
            for name in names:
                if (getattr(self, name) is not None) != read:
                    raise ModelError(f"Distribution: the {self.law} law {'needs' if read else 'does not take'} {name}")

    def _raw(self, scale: float) -> dict[str, Any]:
        values = {name: getattr(self, name) for name in ("mean", "standard_deviation", "minimum", "maximum")}
        return {"law": str(self.law), **{k: 0.0 if v is None else float(v) * scale for k, v in values.items()}}

class RandomQuantity(Choice):
    """What a random parameter replaces in the slope."""

    COHESION = "cohesion"
    FRICTION = "friction"
    UNIT_WEIGHT = "unit_weight"
    PORE_RATIO = "pore_ratio"
    PHREATIC_SHIFT = "phreatic_shift"
    SEISMIC_COEFFICIENT = "seismic_coefficient"

@_strict
@dataclasses.dataclass(frozen=True)
class RandomParameter:
    """A parameter of the slope drawn at random.

    Attributes
    ----------
    quantity : RandomQuantity
        What it replaces.
    distribution : Distribution
        Its distribution, in the unit of the quantity.
    material : SlopeMaterial or None
        The material, one of those of the slope; None for the phreatic level and the earthquake.
    """

    quantity: RandomQuantity
    distribution: Distribution
    material: SlopeMaterial | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "quantity", coerce(RandomQuantity, self.quantity, "RandomParameter.quantity"))
        needed = self.quantity not in (RandomQuantity.PHREATIC_SHIFT, RandomQuantity.SEISMIC_COEFFICIENT)
        if (self.material is not None) != needed:
            raise ModelError(f"RandomParameter: {self.quantity} {'needs' if needed else 'does not take'} a material")

    def _raw(self, slope: SlopeModel) -> dict[str, Any]:
        index = -1
        if self.material is not None:
            index = next((i for i, m in enumerate(slope.materials) if m is self.material), -1)
            if index < 0:
                raise ModelError(f"RandomParameter: {self.material.name!r} is not a material of the slope")
        scale = 180 / math.pi if self.quantity is RandomQuantity.FRICTION else 1.0
        return {"quantity": str(self.quantity), "material": index, **self.distribution._raw(scale)}

class Sampling(Choice):
    """How the parameters are drawn."""

    MONTE_CARLO = "monte_carlo"
    LATIN_HYPERCUBE = "latin_hypercube"

@_strict
@dataclasses.dataclass(frozen=True)
class SamplingOptions:
    """The draws of a reliability analysis.

    Attributes
    ----------
    sampling : Sampling
        Monte Carlo or Latin hypercube.
    samples : int
        The number of draws, >= 2.
    seed : int
        The seed of the random numbers; the same seed gives the same draws.
    correlation : sequence of sequences of float
        The matrix of the correlations of the parameters, in their order (Nataf's transformation);
        empty: independent.
    """

    sampling: Sampling = Sampling.LATIN_HYPERCUBE
    samples: int = 1000
    seed: int = 1
    correlation: Sequence[Sequence[float]] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "sampling", coerce(Sampling, self.sampling, "SamplingOptions.sampling"))
        object.__setattr__(self, "correlation", tuple(tuple(float(r) for r in row) for row in self.correlation))
        _check_count("SamplingOptions", 2, samples=self.samples)
        _check_count("SamplingOptions", 0, seed=self.seed)

    def _raw(self) -> dict[str, Any]:
        return {"sampling": str(self.sampling), "samples": int(self.samples), "seed": int(self.seed),
                "correlation": [list(row) for row in self.correlation]}

@dataclasses.dataclass(frozen=True, repr=False)
class ReliabilityResult:
    """The distribution of the factor of safety of a slip surface.

    Attributes
    ----------
    samples : ndarray, shape (n, parameters)
        The values drawn, in the unit of each parameter.
    factors : ndarray
        The factor of safety of each draw; NaN: the method has no solution.
    mean, standard_deviation : float
        Of the factors of safety.
    failure_probability : float
        P_f = P(F < 1).
    coefficient_of_variation : float
        Of the Monte Carlo estimator of P_f, sqrt((1 - P_f) / (n P_f)); infinite when P_f is 0.
    beta : float
        The reliability index -Phi^-1(P_f); infinite when P_f is 0.
    failed : int
        The draws without solution, left out of the previous results.
    bounded : int
        The values out of the domain of their parameter (a negative cohesion), brought back to its bound.
    interrupted : bool
        The analysis was stopped by its progress callable: the first draws alone.
    """

    samples: FloatArray
    factors: FloatArray
    mean: float
    standard_deviation: float
    failure_probability: float
    coefficient_of_variation: float
    beta: float
    failed: int
    bounded: int
    interrupted: bool

    def __repr__(self) -> str:
        return (f"<grain.lem.ReliabilityResult: P_f = {self.failure_probability:.4g}, beta = {self.beta:.4g} "
                f"over {len(self.factors)} draws>")

@keywords
def reliability(slope: SlopeModel, surface: CircularSurface | PolylineSurface, parameters: Sequence[RandomParameter], *,
                sampling: SamplingOptions | None = None, method: Method | str = Method.MORGENSTERN_PRICE,
                options: SliceOptions | None = None,
                progress: Callable[[int, int], bool | None] | None = None) -> ReliabilityResult:
    """The probability of failure of a slip surface for random parameters of the slope.

    The surface is the same for every draw. The result does not depend on the number of threads.

    Parameters
    ----------
    slope : SlopeModel
        The slope.
    surface : CircularSurface or PolylineSurface
        The slip surface, for instance the critical one of :func:`search`.
    parameters : sequence of RandomParameter
        The random parameters; the others keep their value.
    sampling : SamplingOptions or None
        The draws and the correlations (None: a Latin hypercube of 1000 draws).
    method : Method
        The method of slices.
    options : SliceOptions or None
        Its parameters (None: the defaults).
    progress : callable or None
        Called with the draws done and their total; a False result stops the analysis (None or True
        continues). An exception raised by it stops the analysis and is raised again.

    Returns
    -------
    ReliabilityResult
        P_f, beta, the draws and their factors of safety.

    References
    ----------
    Iman and Conover (1982), A distribution-free
    approach to inducing rank correlation among input variables, Communications in Statistics 11(3), 311-334;
    Liu and Der Kiureghian (1986), Probabilistic Engineering Mechanics 1(2), 105-112.

    Examples
    --------
    >>> import math  # a plane wedge, F = A c + B: beta = (c - c1) / s for a normal cohesion, F(c1) = 1
    >>> from grain import geo, lem
    >>> t, H, f = math.radians(35), 10.0, math.tan(math.radians(25))
    >>> W = 20e3 * H**2 / (2 * math.tan(t))
    >>> c1, s = W * (math.sin(t) - math.cos(t) * f) * math.sin(t) / H, 2e3
    >>> soil = lem.SlopeMaterial("limon", lem.MohrCoulomb(c1, math.radians(25)), gamma_unsat=20e3)
    >>> cut = lem.SlopeModel(geo.Geometry([geo.SoilPolygon(
    ...     [(30, 0), (30, -5), (-30, -5), (-30, H), (0, H), (0, 0)])]), [soil])
    >>> cohesion = lem.RandomParameter("cohesion", lem.Distribution("normal", c1 + 2 * s, s), soil)
    >>> r = lem.reliability(cut, lem.PolylineSurface([(-H / math.tan(t), H), (0, 0)]), [cohesion])
    >>> bool(abs(r.beta - 2) < 0.03)
    True
    """
    o = options if options is not None else SliceOptions()
    s = sampling if sampling is not None else SamplingOptions()
    try:
        raw = _grain.lem_reliability(slope._raw(), surface._raw(), [p._raw(slope) for p in parameters], s._raw(),
                                     o._raw(coerce(Method, method, "reliability.method")), progress)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    samples = np.asarray(raw["samples"], dtype=np.float64)
    for j, p in enumerate(parameters):
        if p.quantity is RandomQuantity.FRICTION:
            samples[:, j] = np.radians(samples[:, j])
    return ReliabilityResult(
        samples=samples, factors=np.asarray(raw["factors"], dtype=np.float64), mean=float(raw["mean"]),
        standard_deviation=float(raw["standard_deviation"]), failure_probability=float(raw["failure_probability"]),
        coefficient_of_variation=float(raw["coefficient_of_variation"]), beta=float(raw["beta"]),
        failed=int(raw["failed"]), bounded=int(raw["bounded"]), interrupted=bool(raw["interrupted"]))
