"""Tunnels in a 2D geotechnical project.

A :class:`TunnelSection` is the shape of the excavation: a chain of straight and curved segments,
its lining, the lines that divide it into parts, its bolts. A :class:`Tunnel` places it in a
project with its supports (:class:`TunnelSupports`): :meth:`Tunnel.added_to` completes a geometry,
and :meth:`Tunnel.phases` writes the phases of a construction method:

- :class:`Deconfinement`, the convergence-confinement method: the excavation stopped at a
  deconfinement ratio, then the supports (sprayed concrete, bolts, ribs, temporary floors);
- :class:`LiningContraction`: the volume loss of a lining already in place;
- :class:`ShieldTunnelling`: the shield, the grout of the tail void, the segments.

:func:`combined_lining` makes one plate of ribs and sprayed concrete working together, and
:func:`lining_part_forces` gives back what each carries.

SI units: m, N, Pa; angles in degrees, counter-clockwise positive. Plane strain.

A circular tunnel 15 m deep, excavated with a deconfinement ratio of 30 % before its lining:

>>> from grain import geo, geo_tunnel as tn
>>> soil = geo.SoilMaterial("marne", model="linear_elastic", gamma_unsat=20e3, E=60e6, nu=0.3)
>>> shell = geo.PlateMaterial("béton projeté", EA=3e9, EI=10e6)
>>> section = tn.TunnelSection([tn.Arc(4, 180)], start=(0, 4), origin=(0, -15), symmetry="mirrored")
>>> tunnel = tn.Tunnel("T1", section, tn.TunnelSupports(lining=shell))
>>> ground = geo.Geometry([geo.SoilPolygon([(-30, -40), (30, -40), (30, 0), (-30, 0)])])
>>> meshed = geo.mesh_geometry(tunnel.added_to(ground), options=geo.MeshOptions(element_type="t6"))
>>> clusters = meshed.partition.clusters
>>> k0 = geo.Phase("K0", kind="k0_procedure", soil={c.number: soil for c in clusters})
>>> phases = tunnel.phases(meshed.partition, k0, tn.Deconfinement(0.3))
>>> [p.name for p in phases]
['T1, excavation', 'T1, soutènement']
>>> r = geo.run(geo.Project("tunnel", mesh=meshed.mesh, phases=[k0, *phases], structures=tunnel.structures))
>>> N = [r[phases[-1]].structures.plate_forces(p).N for p in tunnel.lining_plates]
>>> max(float(n.max()) for n in N) < 0  # the lining is compressed all around
True
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

from grain import _grain
from grain._enums import Choice, coerce
from grain._guard import MODULUS, check_units, keywords
from grain.errors import ModelError, _from_extension
from grain.geo import (Anchor, AnchorMaterial, CableMaterial, Cluster, EmbeddedBeam, EmbeddedBeamConnection,
                       EmbeddedBeamMaterial, Geometry, GeometryLine, GeometryPoint, Interface, InterfaceSide, LocalLineLoad, Partition, Phase, Plate, PlateMaterial,
                       PointSpring, SoilMaterial, SoilPolygon, Structure, _point)
from grain.params import _strict

__all__ = ["Symmetry", "Line", "Arc", "RadialBolts", "TunnelSection", "TunnelSide", "TunnelLayout", "TunnelSupports", "Tunnel",
           "TunnelRegion", "Deconfinement", "LiningContraction", "ShieldTunnelling", "TunnelMethod", "panet_deconfinement",
           "LiningPart", "LiningPartForces", "combined_lining", "lining_part_forces"]

class Symmetry(Choice):
    """How the segments of a section close its contour."""

    NONE = "none"
    MIRRORED = "mirrored"
    HALF_MODEL = "half_model"

def _numbers(where: str, **values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value):
            raise ModelError(f"{where}: {name} must be finite, got {value}")

@_strict
@dataclasses.dataclass(frozen=True)
class Line:
    """A straight segment of a section.

    Attributes
    ----------
    length : float
        Its length [m], > 0.
    turn : float
        The change of direction at its start [degrees]; 0 (default): tangent to the segment before.
    """

    length: float
    turn: float = 0.0

    def __post_init__(self) -> None:
        _numbers("Line", length=self.length, turn=self.turn)

    def _raw(self) -> dict[str, float]:
        return {"length": float(self.length), "turn": float(self.turn)}

@_strict
@dataclasses.dataclass(frozen=True)
class Arc:
    """A segment along a circle.

    Attributes
    ----------
    radius : float
        Its radius [m], > 0.
    angle : float
        The angle it turns through [degrees], counter-clockwise positive (its centre on the left).
    turn : float
        The change of direction at its start [degrees]; 0 (default): tangent to the segment before.
    """

    radius: float
    angle: float
    turn: float = 0.0

    def __post_init__(self) -> None:
        _numbers("Arc", radius=self.radius, angle=self.angle, turn=self.turn)

    def _raw(self) -> dict[str, float]:
        return {"radius": float(self.radius), "angle": float(self.angle), "turn": float(self.turn)}

@_strict
@dataclasses.dataclass(frozen=True)
class RadialBolts:
    """A row of bolts, normal to the contour, their heads equally spaced seen from the origin of the section.

    Attributes
    ----------
    count : int
        The number of bolts, >= 1; one bolt is half-way between the two angles.
    length : float
        The length of each [m], > 0.
    start_angle, end_angle : float
        The directions of the first and last heads from the origin [degrees from the x axis]
        (default 0 to 180: the vault). Over a full turn the last would be the first, and is left out.
    """

    count: int
    length: float
    start_angle: float = 0.0
    end_angle: float = 180.0

    def __post_init__(self) -> None:
        _numbers("RadialBolts", length=self.length, start_angle=self.start_angle, end_angle=self.end_angle)

@_strict
@dataclasses.dataclass(frozen=True)
class TunnelSection:
    """The shape of a tunnel, in its own axes.

    The segments follow one another from ``start``, each tangent to the one before unless it turns;
    the ground is outside. With the default direction a symmetric section goes from its crown
    towards the left down to its invert.

    Attributes
    ----------
    segments : sequence of Line or Arc
        The contour in contact with the ground, whole or by half (``symmetry``).
    start : (x, y)
        Where the segments start, in the section's axes [m]; on the axis x = 0 for a half.
    origin : (x, y)
        The origin of the section's axes in the model [m].
    symmetry : Symmetry
        ``NONE`` (default), ``MIRRORED`` or ``HALF_MODEL``.
    start_direction : float
        The direction of the first segment [degrees from the x axis] (default 180: to the left).
    lining_thickness : float
        The thickness [m] of a lining modelled by soil elements, inside the contour; 0 (default):
        a thin lining, a plate on the contour.
    dividers : sequence of ((x, y), (x, y))
        Lines that cut the section into parts excavated apart (top heading, bench, invert), in the
        section's axes; what lies outside the section is left out.
    bolts : sequence of RadialBolts
        The rows of bolts.
    refinement : float
        Local element size factor along the contour, > 0 (< 1: finer).

    Examples
    --------
    A vault of radius 5 m on walls of 2 m, its flat floor closed by symmetry:

    >>> from grain import geo_tunnel as tn
    >>> vault = tn.TunnelSection([tn.Arc(5, 90), tn.Line(2), tn.Line(5, turn=90)], start=(0, 5), symmetry="mirrored")
    >>> layout = vault.layout()
    >>> round(layout.area, 3), round(layout.lining_length, 3)  # pi 5^2 / 2 + 2 x 10; pi 5 + 2 x 2 + 10
    (59.27, 29.708)
    """

    segments: Sequence[Line | Arc]
    start: tuple[float, float] = (0.0, 0.0)
    origin: tuple[float, float] = (0.0, 0.0)
    symmetry: Symmetry = Symmetry.NONE
    start_direction: float = 180.0
    lining_thickness: float = 0.0
    dividers: Sequence[tuple[tuple[float, float], tuple[float, float]]] = ()
    bolts: Sequence[RadialBolts] = ()
    refinement: float = 1.0

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "segments", tuple(self.segments))
        for s in self.segments:
            if not isinstance(s, (Line, Arc)):
                raise ModelError(f"TunnelSection: segments holds Line or Arc, got {s!r}")
        set_(self, "start", _point(self.start, "TunnelSection.start"))
        set_(self, "origin", _point(self.origin, "TunnelSection.origin"))
        set_(self, "symmetry", coerce(Symmetry, self.symmetry, "TunnelSection.symmetry"))
        set_(self, "dividers", tuple((_point(a, "TunnelSection.dividers"), _point(b, "TunnelSection.dividers"))
                                     for a, b in self.dividers))
        set_(self, "bolts", tuple(self.bolts))
        for row in self.bolts:
            if not isinstance(row, RadialBolts):
                raise ModelError(f"TunnelSection: bolts holds RadialBolts, got {row!r}")
        _numbers("TunnelSection", start_direction=self.start_direction, lining_thickness=self.lining_thickness,
                 refinement=self.refinement)

    def closed_by_tangent_arc(self) -> TunnelSection:
        """This section with one more segment: the arc tangent to the last one that meets the axis
        x = 0 at a right angle, the usual invert of a symmetric section."""
        try:
            radius, angle, turn = _grain.geo_tunnel_closing_arc(self._raw())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        return dataclasses.replace(self, segments=(*self.segments, Arc(radius, angle, turn)))

    def layout(self) -> TunnelLayout:
        """The section drawn in the axes of the model; ModelError on a section that does not close."""
        try:
            raw = _grain.geo_tunnel("section", self._raw(), TunnelSupports(
                bolt=EmbeddedBeamMaterial("boulon", E=1.0, A=1.0, I=1.0, gamma=0.0, D=1.0))._raw())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        return TunnelLayout._from_raw(raw["layout"])

    def _raw(self) -> dict[str, Any]:
        return {"origin": self.origin, "start": self.start, "start_direction": float(self.start_direction),
                "segments": [s._raw() for s in self.segments], "symmetry": self.symmetry.value,
                "lining_thickness": float(self.lining_thickness), "dividers": list(self.dividers),
                "bolts": [(int(r.count), float(r.length), float(r.start_angle), float(r.end_angle)) for r in self.bolts],
                "refinement": float(self.refinement)}

@dataclasses.dataclass(frozen=True)
class TunnelSide:
    """A side of the contour of a tunnel, in the axes of the model.

    Attributes
    ----------
    start, end : (x, y)
        Its ends [m]; the excavation is on its left.
    arc_angle : float
        The angle of its arc [degrees], counter-clockwise positive; 0: straight.
    on_axis : bool
        Half model: the side is the axis of symmetry, without lining.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    arc_angle: float
    on_axis: bool

@dataclasses.dataclass(frozen=True)
class TunnelLayout:
    """A section drawn in the axes of the model.

    Attributes
    ----------
    contour, intrados : tuple of TunnelSide
        The outer contour and, for a thick lining, the inner one, counter-clockwise, cut where a
        divider or a bolt meets them.
    dividers : tuple of ((x, y), (x, y))
        The dividers inside the section, cut where they cross.
    bolts : tuple of ((x, y), (x, y))
        The head and the foot of each bolt.
    area, inner_area : float
        The areas within the contour and within the lining [m^2].
    lining_length : float
        The length of the contour without the axis [m].
    y_min, y_max : float
        The levels of its lowest and highest points [m].
    """

    contour: tuple[TunnelSide, ...]
    intrados: tuple[TunnelSide, ...]
    dividers: tuple[tuple[tuple[float, float], tuple[float, float]], ...]
    bolts: tuple[tuple[tuple[float, float], tuple[float, float]], ...]
    area: float
    inner_area: float
    lining_length: float
    y_min: float
    y_max: float

    @classmethod
    def _from_raw(cls, d: Mapping[str, Any]) -> TunnelLayout:
        return cls(tuple(TunnelSide(*s) for s in d["contour"]), tuple(TunnelSide(*s) for s in d["intrados"]),
                   tuple((a, b) for a, b, _ in d["dividers"]), tuple((a, b) for a, b, _ in d["bolts"]),
                   d["area"], d["inner_area"], d["lining_length"], d["y_min"], d["y_max"])

@_strict
@dataclasses.dataclass(frozen=True)
class TunnelSupports:
    """What supports the ground around a tunnel; what is None is not modelled.

    Attributes
    ----------
    lining : PlateMaterial or None
        The plate along the contour (sprayed concrete, segments, ribs and concrete together:
        :func:`combined_lining`).
    interface_factor : float or None
        R_inter of an interface between the lining and the ground, in ]0, 1].
    temporary : PlateMaterial or None
        The plate along the dividers: a temporary floor or wall, removed with the ground beyond it.
    bolt : EmbeddedBeamMaterial, CableMaterial or None
        The bolts, or their grouted part when they have a free part.
    bolt_connection : EmbeddedBeamConnection
        ``HINGED`` (default) or ``RIGID`` connection of the head of a bolt in one part.
    free_length : float
        The length [m] of the free part of a bolt, from its head; 0 (default): none.
    free_part : AnchorMaterial or None
        The bar of the free part; the bolt's material is then a grout body or a cable.
    """

    lining: PlateMaterial | None = None
    interface_factor: float | None = None
    temporary: PlateMaterial | None = None
    bolt: EmbeddedBeamMaterial | CableMaterial | None = None
    bolt_connection: EmbeddedBeamConnection = EmbeddedBeamConnection.HINGED
    free_length: float = 0.0
    free_part: AnchorMaterial | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bolt_connection",
                           coerce(EmbeddedBeamConnection, self.bolt_connection, "TunnelSupports.bolt_connection"))

    def _raw(self) -> dict[str, Any]:
        def raw(material: Any) -> Any:
            return None if material is None else material._raw()
        return {"lining": raw(self.lining), "temporary": raw(self.temporary), "bolt": raw(self.bolt),
                "free_part": raw(self.free_part), "bolt_connection": self.bolt_connection.value,
                "free_length": float(self.free_length),
                "interface_factor": None if self.interface_factor is None else float(self.interface_factor)}

@_strict
@dataclasses.dataclass(frozen=True)
class Deconfinement:
    """The convergence-confinement method: for each part, the
    excavation stopped at Sum M_stage = ``ratio``, then its supports, which take the rest.

    Attributes
    ----------
    ratio : float
        The deconfinement ratio lambda_d at the installation of the supports, in ]0, 1]
        (:func:`panet_deconfinement` for a distance to the face).
    """

    ratio: float = 0.3

    def _raw(self) -> tuple[Any, ...]:
        return ("deconfinement", float(self.ratio))

@_strict
@dataclasses.dataclass(frozen=True)
class LiningContraction:
    """The contraction of the lining: each part excavated with its
    supports in place, then, the ring closed, the volume loss of the lining.

    Attributes
    ----------
    loss : float
        The volume loss C = Delta A / A [-], in ]-1, 1[, positive when the section shrinks.
    """

    loss: float = 0.005

    def _raw(self) -> tuple[Any, ...]:
        return ("contraction", float(self.loss))

@_strict
@dataclasses.dataclass(frozen=True)
class ShieldTunnelling:
    """A shield, the whole section at once: the excavation held by the lining's plates
    with the volume loss of the shield; the plates removed, the grout of the tail void pressing on
    the ground; the lining, the pressure removed.

    Attributes
    ----------
    loss : float
        The volume loss along the shield [-], in ]-1, 1[.
    grout_pressure : float
        The pressure of the grout at the top of the contour [Pa], >= 0.
    grout_pressure_inc : float
        Its increase with depth [Pa/m].
    """

    loss: float = 0.005
    grout_pressure: float = 0.0
    grout_pressure_inc: float = 0.0

    def _raw(self) -> tuple[Any, ...]:
        return ("shield", float(self.loss), float(self.grout_pressure), float(self.grout_pressure_inc))

TunnelMethod = Deconfinement | LiningContraction | ShieldTunnelling

@dataclasses.dataclass(frozen=True)
class TunnelRegion:
    """A part of the excavation, between the dividers of the section.

    Attributes
    ----------
    core : tuple of Cluster
        The clusters inside the lining.
    lining : tuple of Cluster
        The clusters of a thick lining.
    centre : (x, y)
        The mean of its vertices [m].
    """

    core: tuple[Cluster, ...]
    lining: tuple[Cluster, ...]
    centre: tuple[float, float]

@_strict
@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Tunnel:
    """A section placed in a project with its supports.

    Attributes
    ----------
    name : str
        The tunnel's name, at the head of those of its supports and phases.
    section : TunnelSection
        Its shape and place.
    supports : TunnelSupports
        What supports the ground (default: nothing).
    layout : TunnelLayout
        The section drawn in the model.
    polygons, lines, points : tuple
        What the tunnel adds to a geometry (:meth:`added_to`).
    lining_plates, interfaces, divider_plates, bolts, free_parts, axis_springs : tuple
        Its supports, in the order of the sides of the contour, of the dividers and of the bolts.
        In a half model, the springs of the axis hold the rotation of the plates that end on it.
    """

    name: str
    section: TunnelSection
    supports: TunnelSupports = TunnelSupports()
    layout: TunnelLayout = dataclasses.field(init=False)
    polygons: tuple[SoilPolygon, ...] = dataclasses.field(init=False)
    lines: tuple[GeometryLine, ...] = dataclasses.field(init=False)
    points: tuple[GeometryPoint, ...] = dataclasses.field(init=False)
    lining_plates: tuple[Plate, ...] = dataclasses.field(init=False)
    interfaces: tuple[Interface, ...] = dataclasses.field(init=False)
    divider_plates: tuple[Plate, ...] = dataclasses.field(init=False)
    bolts: tuple[EmbeddedBeam, ...] = dataclasses.field(init=False)
    free_parts: tuple[Anchor, ...] = dataclasses.field(init=False)
    axis_springs: tuple[PointSpring, ...] = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        try:
            raw = _grain.geo_tunnel(self.name, self.section._raw(), self.supports._raw())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        g, s = raw["geometry"], self.supports
        lines = tuple(GeometryLine(**line) for line in g["lines"])
        points = tuple(GeometryPoint(**point) for point in g["points"])
        bolts = tuple(EmbeddedBeam(name, head, foot, _given(s.bolt), None if at is None else points[at],
                                   s.bolt_connection) for name, head, foot, at in raw["bolts"])
        drawn: dict[str, Any] = {
            "layout": TunnelLayout._from_raw(raw["layout"]),
            "polygons": tuple(SoilPolygon(**p) for p in g["polygons"]), "lines": lines, "points": points,
            "lining_plates": tuple(Plate(p[0], lines[p[1]], _given(s.lining)) for p in raw["lining"] if p),
            "interfaces": tuple(Interface(i[0], lines[i[1]], side=InterfaceSide.RIGHT, R_inter=i[2])
                                for i in raw["interfaces"] if i),
            "divider_plates": tuple(Plate(p[0], lines[p[1]], _given(s.temporary)) for p in raw["dividers"] if p),
            "bolts": bolts,
            "free_parts": tuple(Anchor(a[0], points[a[1]], bolt, _given(s.free_part))
                                for a, bolt in zip(raw["free_parts"], bolts, strict=True) if a),
            "axis_springs": tuple(PointSpring(name, points[at], k_phi=k_phi) for name, at, k_phi in raw["springs"])}
        for name, value in drawn.items():
            object.__setattr__(self, name, value)

    def __repr__(self) -> str:
        return f"<grain.geo_tunnel.Tunnel {self.name!r}: {self.layout.area:.6g} m^2, {len(self.bolts)} bolt(s)>"

    @property
    def structures(self) -> tuple[Structure, ...]:
        """All its supports, for ``Project.structures``."""
        return (*self._plates, *self.interfaces, *self.bolts, *self.free_parts, *self.axis_springs)

    @property
    def _plates(self) -> tuple[Plate, ...]:
        """The plates in the kernel's order: those of the lining, then those of the dividers."""
        return (*self.lining_plates, *self.divider_plates)

    def added_to(self, geometry: Geometry) -> Geometry:
        """The geometry with the tunnel drawn over its soil; its own lines and points come first."""
        return Geometry([*geometry.polygons, *self.polygons], [*geometry.lines, *self.lines], [*geometry.points, *self.points])

    def regions(self, partition: Partition) -> tuple[TunnelRegion, ...]:
        """The parts of the excavation in a partition, from the top, then from the left: the
        order in which :meth:`phases` takes them.

        Parameters
        ----------
        partition : Partition
            That of the geometry with the tunnel (``partition(...)`` or ``GeometryMesh.partition``).
        """
        clusters = partition.clusters
        try:
            regions = _grain.geo_tunnel_regions(self.name, self.section._raw(), self.supports._raw(), _interiors(partition))
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        return tuple(TunnelRegion(tuple(clusters[c] for c in r["core"]), tuple(clusters[c] for c in r["lining"]), r["centre"])
                     for r in regions)

    @keywords
    def phases(self, partition: Partition, parent: Phase, method: TunnelMethod, *, stages: Sequence[Sequence[int]] = (),
               lining_soil: SoilMaterial | None = None) -> tuple[Phase, ...]:
        """The phases of the construction, each the parent of the next.

        They keep the ground, the water, the loads and the structures of ``parent``, and change
        what the tunnel changes.

        Parameters
        ----------
        partition : Partition
            That of the geometry with the tunnel.
        parent : Phase
            The phase before the tunnel, in balance (not a safety or modal phase).
        method : Deconfinement, LiningContraction or ShieldTunnelling
            The construction method.
        stages : sequence of sequence of int
            The parts excavated together, in order, numbered from 0 as in :meth:`regions`;
            empty (default): one after the other. A shield takes the whole section at once.
        lining_soil : SoilMaterial or None
            The material of a thick lining, required with one.
        """
        if not isinstance(method, (Deconfinement, LiningContraction, ShieldTunnelling)):
            raise ModelError(f"Tunnel {self.name!r}: method is a Deconfinement, a LiningContraction or a ShieldTunnelling, "
                             f"got {method!r}")
        if parent._keeps_construction or parent.sum_m_stage < 1:
            raise ModelError(f"Tunnel {self.name!r}: no excavation starts from the phase {parent.name!r}, "
                             "which is not in balance or changes nothing")
        active = [c.number in parent.soil for c in partition.clusters]
        try:
            raw = _grain.geo_tunnel_phases(self.name, self.section._raw(), self.supports._raw(), _interiors(partition), active,
                                           method._raw(), [[int(r) for r in stage] for stage in stages], lining_soil is not None)
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        phases: list[Phase] = []
        for d in raw:
            phases.append(self._phase(d, partition, parent, phases[-1] if phases else parent, lining_soil))
        return tuple(phases)

    def _phase(self, d: Mapping[str, Any], partition: Partition, before: Phase, parent: Phase,
               lining_soil: SoilMaterial | None) -> Phase:
        """The phase described by ``d``; ``before`` is the one before the tunnel."""
        soil = dict(before.soil)
        for cluster, active, lined in zip(partition.clusters, d["cluster_active"], d["cluster_lined"], strict=True):
            if not active:
                soil.pop(cluster.number, None)
            elif lined and lining_soil is not None:
                soil[cluster.number] = lining_soil
        active_supports = (*d["plates"], *d["interfaces"], *d["bolts"], *d["free_parts"], *d["springs"])
        supports = [s for s, active in zip(self.structures, active_supports, strict=True) if active]
        grout = [LocalLineLoad(a, b, arc_angle=angle, q_normal=q, q_normal_inc=inc, y_ref=level)
                 for a, b, angle, q, inc, level in d["grout"]]
        contraction = {p: c for p, c in zip(self._plates, d["contraction"], strict=True) if c} if d["contraction"] else {}
        return Phase(d["name"], parent=parent, soil=soil, phreatic_level=before.phreatic_level,
                     groundwater_flow=before.groundwater_flow, line_loads=[*before.line_loads, *grout],
                     point_loads=before.point_loads, prescribed_displacements=before.prescribed_displacements,
                     structures=[*before.structures, *supports], ignore_undrained=before.ignore_undrained,
                     arc_length=before.arc_length, contraction=contraction, sum_m_stage=d["sum_m_stage"],
                     updated_mesh=before.updated_mesh, updated_water_pressures=before.updated_water_pressures)

def _given(material: Any) -> Any:
    """The material of a support the kernel has drawn, hence not None."""
    assert material is not None
    return material

def _interiors(partition: Partition) -> list[tuple[float, float]]:
    return [c.interior for c in partition.clusters]

def panet_deconfinement(distance: float, radius: float) -> float:
    """The deconfinement ratio at a distance behind the face, 0.25 + 0.75 (1 - (0.75 R / (0.75 R + x))^2)
    (Panet, 1995): a circular tunnel without support in an elastic ground.

    Parameters
    ----------
    distance : float
        The distance x to the face where the supports are placed [m], >= 0.
    radius : float
        The radius R of the tunnel [m], > 0.

    Returns
    -------
    float
        lambda_d [-], from 0.25 at the face to 1 far behind it.

    References
    ----------
    Panet, M. (1995). Le calcul des tunnels par la méthode convergence-confinement. Presses de l'ENPC.

    Examples
    --------
    >>> from grain import geo_tunnel as tn
    >>> round(tn.panet_deconfinement(1.0, 5.0), 3)
    0.533
    """
    try:
        return _grain.geo_panet_deconfinement(float(distance), float(radius))
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None

@_strict
@dataclasses.dataclass(frozen=True)
class LiningPart:
    """A part of a lining: ribs repeated along the tunnel, or a strip of sprayed concrete.

    Attributes
    ----------
    name : str
        Its name.
    E : float
        Young's modulus [Pa].
    A : float
        Its section [m^2].
    I : float
        Its second moment of area about the axis of the lining [m^4].
    height : float
        The distance between its outer fibres [m].
    spacing : float
        The distance between two of them along the tunnel [m] (default 1: a strip of 1 m).
    nu : float
        Poisson's ratio, for a part held by its neighbours along the tunnel (a layer of concrete);
        0 (default) for a rib.
    gamma : float
        Its unit weight [N/m^3].
    """

    name: str
    E: float
    A: float
    I: float  # noqa: E741
    height: float
    spacing: float = 1.0
    nu: float = 0.0
    gamma: float = 0.0

    def __post_init__(self) -> None:
        check_units(f"LiningPart {self.name!r}", {"E": MODULUS}, {"E": self.E})

    @classmethod
    @keywords
    def layer(cls, name: str, E: float, thickness: float, *, nu: float = 0.2, gamma: float = 0.0) -> LiningPart:  # noqa: N803
        """A continuous layer of a thickness [m], per metre of tunnel."""
        return cls(name, E=E, A=thickness, I=thickness ** 3 / 12, height=thickness, nu=nu, gamma=gamma)

    def _raw(self) -> tuple[str, float, float, float, float, float, float, float]:
        return (self.name, float(self.E), float(self.nu), float(self.A), float(self.I), float(self.height),
                float(self.spacing), float(self.gamma))

@dataclasses.dataclass(frozen=True)
class LiningPartForces:
    """What a part of a lining carries: one rib, or the strip of its spacing.

    Attributes
    ----------
    N, Q : float
        Its axial (tension positive) and shear forces [N].
    M : float
        Its bending moment [N m].
    sigma_left, sigma_right : float
        The stresses of its outer fibres on the left and on the right of the plate's line [Pa],
        tension positive. M > 0 stretches the right fibre: the outer one for the plates of a
        :class:`Tunnel`.
    """

    N: float
    Q: float
    M: float
    sigma_left: float
    sigma_right: float

def combined_lining(name: str, parts: Sequence[LiningPart]) -> PlateMaterial:
    """The plate of several parts working together: EA = sum E A / ((1 - nu^2) s),
    EI = sum E I / ((1 - nu^2) s), w = sum gamma A / s.

    The parts have the same strain and curvature and are symmetric about the same axis: ribs
    embedded in the middle of their concrete.

    Parameters
    ----------
    name : str
        The name of the plate.
    parts : sequence of LiningPart
        Its parts.

    Returns
    -------
    PlateMaterial
        An elastic plate, nu = 0: the parts' own ratios are in EA and EI.

    References
    ----------
    Carranza-Torres, C. and Diederichs, M. (2009). Mechanical analysis of circular liners with particular
    reference to composite supports. Tunnelling and Underground Space Technology 24(5), 506-532: the
    equivalent section.

    Examples
    --------
    >>> from grain import geo_tunnel as tn
    >>> ribs = tn.LiningPart("HEB 160", E=210e9, A=54.3e-4, I=2492e-8, height=0.16, spacing=1.5)
    >>> concrete = tn.LiningPart.layer("béton projeté", E=15e9, thickness=0.25)
    >>> plate = tn.combined_lining("soutènement", [ribs, concrete])
    >>> round(plate.EA / 1e6), round(plate.EI / 1e6, 2)
    (4666, 23.83)
    >>> [round(f.sigma_right / 1e6, 2) for f in tn.lining_part_forces([ribs, concrete], N=-800e3, Q=0, M=0)]
    [-36.0, -2.68]
    """
    try:
        EA, EI, w = _grain.geo_combined_lining(name, [p._raw() for p in parts])  # noqa: N806
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    return PlateMaterial(name, EA=EA, EI=EI, w=w)

def lining_part_forces(parts: Sequence[LiningPart], N: float, Q: float, M: float) -> tuple[LiningPartForces, ...]:  # noqa: N803
    """The share of each part in the forces of the plate of :func:`combined_lining`.

    Parameters
    ----------
    parts : sequence of LiningPart
        The parts of the lining.
    N, Q : float
        The axial (tension positive) and shear forces of the plate, per metre of tunnel [N/m].
    M : float
        Its bending moment, per metre of tunnel [N m/m].

    Returns
    -------
    tuple of LiningPartForces
        One per part: the forces of one rib, or of the strip of its spacing.

    References
    ----------
    Carranza-Torres, C. and Diederichs, M. (2009). Mechanical analysis of circular liners with particular
    reference to composite supports. Tunnelling and Underground Space Technology 24(5), 506-532: the
    equivalent section.

    Examples
    --------
    >>> from grain import geo_tunnel as tn
    >>> ribs = tn.LiningPart("HEB 160", E=210e9, A=54.3e-4, I=2492e-8, height=0.16, spacing=1.5)
    >>> concrete = tn.LiningPart.layer("béton projeté", E=15e9, thickness=0.25)
    >>> rib, strip = tn.lining_part_forces([ribs, concrete], N=-800e3, Q=0, M=0)
    >>> round(rib.N / 1e3), round(strip.N / 1e3)  # -800 = -195 / 1.5 - 670
    (-195, -670)
    """
    try:
        return tuple(LiningPartForces(*f) for f in _grain.geo_lining_part_forces([p._raw() for p in parts], float(N),
                                                                                float(Q), float(M)))
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
