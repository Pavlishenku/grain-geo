"""Ultimate limit states by partial factors.

A :class:`DesignApproach` is a named set of partial factors: on the loads, by category
(:class:`grain.geo.LoadCategory`), on the strengths of the ground, on the resistances of the
structures and on the effects of the actions. The four approaches of Eurocode 7 are given by
:meth:`DesignApproach.eurocode_7`.

The serviceability phases are calculated with the characteristic values. :meth:`DesignApproach.phase`
writes, after one of them, the design phase: the same construction with the design strengths and
the design loads. When it completes, the ground carries the design loads with its design
strengths; when it does not, it collapses before them. :meth:`DesignApproach.structure_checks` then
compares the design forces of the structures with their design resistances.

SI units: m, N, Pa; angles in radians.

A strip of 2 m under 180 kPa of permanent load and 60 kPa of variable load, with the approach 1,
combination 2:

>>> import math
>>> from grain import geo, geo_design
>>> sand = geo.SoilMaterial("sable", E=40e6, nu=0.3, c=5e3, phi=math.radians(35))
>>> mesh = geo.mesh_layered_rectangle((0, 8), (0, 5), element_size=1.0)
>>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: sand})
>>> loads = [geo.LineLoad((0, 5), (1, 5), qy=-180e3),
...          geo.LineLoad((0, 5), (1, 5), qy=-60e3, category="variable_unfavourable")]
>>> service = geo.Phase("semelle", parent=k0, soil={1: sand}, line_loads=loads)
>>> approach = geo_design.DesignApproach.eurocode_7("da1_2")
>>> design = approach.phase(service)
>>> design.name, [round(q.qy / 1e3) for q in design.line_loads]
('semelle (EC7 AC1-2)', [-180, -78])
>>> round(math.degrees(design.soil[1].phi), 2), round(design.soil[1].c)
(29.26, 4000)
>>> r = geo.run(geo.Project("semelle", mesh=mesh, phases=[k0, service, design]))
>>> r[design].completed
True
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, TypeVar

from grain import _grain
from grain._enums import Choice, coerce
from grain._guard import keywords
from grain.errors import ModelError, NotFoundError, _from_extension
from grain.geo import (Anchor, EmbeddedBeam, Geogrid, Interface, JointSet, LineLoad, LoadCategory, LocalLineLoad, Phase, PhaseKind, Plate,
                       PointLoad, ProjectResults, RockMatrix, SoilMaterial)
from grain.params import _strict

__all__ = ["ActionFactors", "MaterialFactors", "ResistanceFactors", "Eurocode7", "DesignApproach", "StructureCheck"]

_KINDS: dict[str, type] = {"plate": Plate, "geogrid": Geogrid, "anchor": Anchor, "embedded_beam": EmbeddedBeam}
_Surface = TypeVar("_Surface", JointSet, RockMatrix)
_Load = TypeVar("_Load", bound=LineLoad | LocalLineLoad | PointLoad)
_LOAD_VALUES: dict[type, tuple[str, ...]] = {
    LineLoad: ("qx", "qy", "qx_end", "qy_end", "qx_inc", "qy_inc"),
    LocalLineLoad: ("q_tangential", "q_normal", "q_tangential_end", "q_normal_end", "q_tangential_inc", "q_normal_inc"),
    PointLoad: ("Fx", "Fy")}

def _with_strength(surface: _Surface, strength: tuple[float, float, float, float | None]) -> _Surface:
    """A joint set, or the rock between the joints, with the design strength of the kernel (c, phi, psi, tensile)."""
    c, phi, _, tensile = strength
    return dataclasses.replace(surface, c=c, phi=math.radians(phi), psi=min(surface.psi, math.radians(phi)),
                               tensile_strength=tensile)

@_strict
@dataclasses.dataclass(frozen=True)
class ActionFactors:
    """The partial factors gamma_F of the loads, by category: F_d = gamma_F F_k.

    Attributes
    ----------
    permanent_unfavourable, permanent_favourable : float
        gamma_G,sup and gamma_G,inf (default 1).
    variable_unfavourable, variable_favourable : float
        gamma_Q of a variable load (default 1); 0 for a favourable one in Eurocode 7.
    accidental : float
        gamma_A (default 1).
    """

    permanent_unfavourable: float = 1.0
    permanent_favourable: float = 1.0
    variable_unfavourable: float = 1.0
    variable_favourable: float = 1.0
    accidental: float = 1.0

@_strict
@dataclasses.dataclass(frozen=True)
class MaterialFactors:
    """The partial factors gamma_M of the ground.

    Attributes
    ----------
    tan_phi : float
        tan phi_d = tan phi_k / tan_phi (default 1); the dilatancy angle is bounded by phi_d.
    cohesion : float
        c_d = c_k / cohesion, the tensile strength with it (default 1).
    undrained_strength : float
        c_u,d = c_u,k / undrained_strength (default 1): the cohesion of the undrained B and C soils, the
        active strength of the NGI-ADP, S and s_u,min of SHANSEP.
    unit_weight : float
        gamma_d = unit_weight gamma_k (default 1).
    intact_rock_strength : float
        sigma_ci of the Hoek-Brown divided by it (default 1).
    """

    tan_phi: float = 1.0
    cohesion: float = 1.0
    undrained_strength: float = 1.0
    unit_weight: float = 1.0
    intact_rock_strength: float = 1.0

@_strict
@dataclasses.dataclass(frozen=True)
class ResistanceFactors:
    """The partial factors gamma_R of the structures: R_d = R_k / gamma_R.

    Attributes
    ----------
    plate, geogrid, anchor : float
        On the plastic limits of the plates, the tensile strength of the geogrids, the limits of
        the anchors (default 1: the strengths of the materials are design ones already).
    pile_skin, pile_base : float
        On the skin friction and the base resistance of the embedded beams (default 1).
    """

    plate: float = 1.0
    geogrid: float = 1.0
    anchor: float = 1.0
    pile_skin: float = 1.0
    pile_base: float = 1.0

class Eurocode7(Choice):
    """The design approaches of Eurocode 7 (EN 1997-1:2004, 2.4.7.3.4)."""

    DA1_1 = "da1_1"
    DA1_2 = "da1_2"
    DA2 = "da2"
    DA3 = "da3"

@dataclasses.dataclass(frozen=True)
class StructureCheck:
    """The design forces of a structure against its design resistance.

    Attributes
    ----------
    structure : Plate, Geogrid, Anchor or EmbeddedBeam
        The structure.
    N, Q, M : float
        The largest design axial force, shear force and bending moment along it, signed: per metre out
        of plane [N/m, N m/m] for a plate or a geogrid, per anchor and per pile [N, N m] for the others.
    utilisation : float or None
        E_d / R_d [-]: of (N, M) on the interaction surface of a plate, of the tension of a geogrid, of the
        force of an anchor, of the skin friction and the base of an embedded beam together; None when its
        material has no limit.
    position : (float, float) or None
        Where the utilisation is reached (without limit: the largest \\|M\\|, or \\|N\\|) [m]; None for an anchor.
    skin, base : float or None
        Embedded beams: the shares E_d / R_d of the skin friction and of the base; one may exceed 1
        while the pile, by the other, is verified.
    """

    structure: Plate | Geogrid | Anchor | EmbeddedBeam
    N: float  # noqa: N815
    Q: float  # noqa: N815
    M: float  # noqa: N815
    utilisation: float | None
    position: tuple[float, float] | None
    skin: float | None = None
    base: float | None = None

    @property
    def verified(self) -> bool | None:
        """E_d <= R_d; None without a limit to compare with."""
        return None if self.utilisation is None else self.utilisation <= 1

@_strict
@dataclasses.dataclass(frozen=True)
class DesignApproach:
    """A named set of partial factors.

    Attributes
    ----------
    name : str
        Its name, added to those of its phases and materials.
    actions : ActionFactors
        On the loads, by category.
    materials : MaterialFactors
        On the strengths of the ground.
    resistances : ResistanceFactors
        On the resistances of the structures.
    effects : float
        gamma_E, on the forces of the structures (default 1).

    Notes
    -----
    Modified Cam-Clay and Sekiguchi-Ohta have no strength apart from their yield surface: a ModelError
    with a factor on tan phi', c' or c_u. The stiffnesses, the water levels, the prescribed displacements
    and the prestress keep their characteristic values.

    Examples
    --------
    >>> from grain import geo_design as gd
    >>> own = gd.DesignApproach("projet", actions=gd.ActionFactors(variable_unfavourable=1.4),
    ...                         materials=gd.MaterialFactors(tan_phi=1.2, cohesion=1.2))
    >>> own.materials.tan_phi
    1.2
    """

    name: str
    actions: ActionFactors = ActionFactors()
    materials: MaterialFactors = MaterialFactors()
    resistances: ResistanceFactors = ResistanceFactors()
    effects: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ModelError("DesignApproach: a name is needed")
        for field, kind in (("actions", ActionFactors), ("materials", MaterialFactors), ("resistances", ResistanceFactors)):
            if not isinstance(getattr(self, field), kind):
                raise ModelError(f"DesignApproach {self.name!r}: {field} is a {kind.__name__}, got {getattr(self, field)!r}")
        try:
            _grain.geo_check_design_approach(self._raw())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None

    @classmethod
    @keywords
    def eurocode_7(cls, approach: Eurocode7 | str, *, resistances: ResistanceFactors | None = None) -> DesignApproach:
        """A design approach of Eurocode 7, with the recommended values of EN 1997-1:2004.

        Parameters
        ----------
        approach : Eurocode7
            ``DA1_1``, ``DA1_2``, ``DA2`` or ``DA3``.
        resistances : ResistanceFactors, optional
            The factors of the structures, which depend on their material and on the kind of pile or
            anchor (default: 1).

        Returns
        -------
        DesignApproach

        Notes
        -----
        A national annex may change the values: write then the approach with its own factors. With the
        consequence factors k_F = k_M = 1, ``DA1_2`` has the factors of the input factoring of EN 1997-1:2024
        (VC3 + M2) and ``DA2`` those of its output factoring (VC4 + M1).

        References
        ----------
        EN 1997-1:2004, tables A.3 (actions) and A.4 (soil parameters).

        Examples
        --------
        >>> from grain import geo_design
        >>> a = geo_design.DesignApproach.eurocode_7("da3")
        >>> a.actions.variable_unfavourable, a.materials.undrained_strength
        (1.5, 1.4)
        """
        choice = coerce(Eurocode7, approach, "DesignApproach.eurocode_7: approach")
        raw = _grain.geo_eurocode_7_approach(choice.value)
        return cls(raw["name"], ActionFactors(**raw["actions"]), MaterialFactors(**raw["materials"]),
                   ResistanceFactors(**raw["resistances"]) if resistances is None else resistances, raw["effects"])

    def material(self, material: SoilMaterial) -> SoilMaterial:
        """The material with its design values.

        Parameters
        ----------
        material : SoilMaterial
            The material with its characteristic values.

        Returns
        -------
        SoilMaterial
            Its strengths and unit weights factored, its stiffnesses unchanged; K0^nc of a Hardening Soil or
            a Soft Soil keeps the value 1 - sin phi_k when it follows from phi.

        Examples
        --------
        >>> from grain import geo, geo_design
        >>> clay = geo.SoilMaterial("argile", E=10e6, E_u=12e6, c=42e3, phi=0, drainage="undrained_c")
        >>> round(geo_design.DesignApproach.eurocode_7("da1_2").material(clay).c)
        30000
        """
        try:
            d = _grain.geo_design_material(material._raw(), self._raw())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        phi = math.radians(d["phi"])
        changes: dict[str, Any] = {"name": d["name"], "gamma_unsat": d["gamma_unsat"], "gamma_sat": d["gamma_sat"], "c": d["c"],
                                   "c_inc": d["c_inc"], "phi": phi, "psi": min(material.psi, phi),
                                   "tensile_strength": d["tensile_strength"]}
        if material.hardening is not None:
            changes["hardening"] = dataclasses.replace(material.hardening, K0_nc=d["hardening_K0_nc"])
        if material.soft_soil is not None:
            changes["soft_soil"] = dataclasses.replace(material.soft_soil, K0_nc=d["soft_soil_K0_nc"])
        if material.hoek_brown is not None:
            changes["hoek_brown"] = dataclasses.replace(material.hoek_brown, sigma_ci=d["sigma_ci"])
        if material.jointed_rock is not None:
            jr = material.jointed_rock
            joints = [_with_strength(j, s) for j, s in zip(jr.joints, d["joints"], strict=True)]
            matrix = None if jr.matrix is None else _with_strength(jr.matrix, d["rock_matrix"])
            changes["jointed_rock"] = dataclasses.replace(jr, joints=joints, matrix=matrix)
        if material.shansep is not None:
            S, s_u_min = d["shansep"]
            changes["shansep"] = dataclasses.replace(material.shansep, S=S, minimum_strength=s_u_min)
        return dataclasses.replace(material, **changes)

    @keywords
    def phase(self, service: Phase, *, parent: Phase | None = None) -> Phase:
        """The design phase of a serviceability phase, to add to the project after it.

        Parameters
        ----------
        service : Phase
            A K0, gravity loading, plastic or consolidation phase, with characteristic values.
        parent : Phase, optional
            The phase it starts from: ``service`` itself (default), or the design phase of an earlier
            stage, to follow the construction with the design values throughout. In that case the
            prestress, the volumetric strains, the contractions and the changes of temperature of the
            stage are applied in it;
            after ``service``, which has applied them, they are not applied again.

        Returns
        -------
        Phase
            A plastic phase: the soil, water, structures and prescribed displacements of ``service``, with the
            design materials and the design loads.

        Examples
        --------
        >>> from grain import geo, geo_design
        >>> clay = geo.SoilMaterial("argile", E=10e6, E_u=12e6, c=42e3, phi=0, drainage="undrained_c")
        >>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: clay, 2: clay})
        >>> dug = geo.Phase("fouille", parent=k0, soil={1: clay})
        >>> geo_design.DesignApproach.eurocode_7("da1_2").phase(dug)
        <grain.geo.Phase 'fouille (EC7 AC1-2)': plastic, 1 active cluster(s)>
        """
        if service.kind not in (PhaseKind.K0_PROCEDURE, PhaseKind.GRAVITY_LOADING, PhaseKind.PLASTIC, PhaseKind.CONSOLIDATION):
            raise ModelError(f"DesignApproach {self.name!r}: the {service.kind.value} phase {service.name!r} has no design phase; "
                             "it takes a K0, gravity loading, plastic or consolidation phase")
        start = service if parent is None else parent
        interfaces = {}
        for st in service.structures:
            if isinstance(st, Interface):
                own = service.interface_materials.get(st, st.material)
                if own is not None:
                    interfaces[st] = self.material(own)
        stage: dict[str, Any] = {} if start is service else {
            "prestress": service.prestress, "volumetric_strain": service.volumetric_strain, "contraction": service.contraction,
            "temperature": service.temperature, "heating": service.heating}
        return Phase(f"{service.name} ({self.name})", parent=start,
                     soil={cluster: self.material(m) for cluster, m in service.soil.items()},
                     phreatic_level=service.phreatic_level, groundwater_flow=service.groundwater_flow,
                     line_loads=[self._load(ld) for ld in service.line_loads],
                     point_loads=[self._load(ld) for ld in service.point_loads],
                     prescribed_displacements=service.prescribed_displacements, structures=service.structures,
                     interface_materials=interfaces, ignore_undrained=service.ignore_undrained, control=service.control,
                     updated_mesh=service.updated_mesh, updated_water_pressures=service.updated_water_pressures, **stage)

    def structure_checks(self, results: ProjectResults, phase: Phase) -> tuple[StructureCheck, ...]:
        """The design forces of the structures of a phase against their design resistances.

        Parameters
        ----------
        results : ProjectResults
            The results of the project (:func:`grain.geo.run`).
        phase : Phase
            The phase, usually a design one.

        Returns
        -------
        tuple of StructureCheck
            One per plate, geogrid, anchor and embedded beam active in the phase, in this order:
            E_d = effects E, R_d = R_k / gamma_R.

        Examples
        --------
        >>> from grain import geo, geo_design
        >>> soil = geo.SoilMaterial("remblai", model="linear_elastic", gamma_unsat=20e3, E=20e6, nu=0.3)
        >>> sheet = geo.GeometryLine((0, 1), (4, 1))
        >>> ground = geo.Geometry([geo.SoilPolygon([(0, 0), (4, 0), (4, 2), (0, 2)])], lines=[sheet])
        >>> meshed = geo.mesh_geometry(ground, options=geo.MeshOptions(element_type="t6"))
        >>> floor = geo.Plate("radier", sheet, geo.PlateMaterial("béton", EA=9e9, EI=70e6))
        >>> soils = {c.number: soil for c in meshed.partition.clusters}
        >>> k0 = geo.Phase("K0", kind="k0_procedure", soil=soils)
        >>> loaded = geo.Phase("charge", parent=k0, soil=soils, structures=[floor],
        ...                    line_loads=[geo.LineLoad((0, 2), (2, 2), qy=-100e3)])
        >>> r = geo.run(geo.Project("radier", mesh=meshed.mesh, phases=[k0, loaded], structures=[floor]))
        >>> check, = geo_design.DesignApproach.eurocode_7("da2").structure_checks(r, loaded)
        >>> check.structure is floor, check.utilisation is None
        (True, True)
        """
        ranks = [i for i, res in enumerate(results) if res.phase is phase]
        if not ranks:
            raise NotFoundError(f"DesignApproach.structure_checks: phase {phase.name!r} is not in the results")
        try:
            raw = _grain.geo_check_structures(results._calculation, ranks[0], self._raw())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        structures = results[phase].structures._structures
        return tuple(self._check(c, [st for st in structures if isinstance(st, _KINDS[c["kind"]])][c["index"]]) for c in raw)

    @staticmethod
    def _check(raw: dict[str, Any], structure: Any) -> StructureCheck:
        return StructureCheck(structure, raw["N"], raw["Q"], raw["M"], raw["utilisation"],
                              None if isinstance(structure, Anchor) else tuple(raw["at"]), raw["skin"], raw["base"])

    def _load(self, load: _Load) -> _Load:
        """The load times the factor of its category."""
        gamma = getattr(self.actions, load.category.value)
        given = {name: getattr(load, name) for name in _LOAD_VALUES[type(load)]}
        changes: dict[str, Any] = {name: None if v is None else gamma * v for name, v in given.items()}
        return dataclasses.replace(load, **changes)

    def _raw(self) -> dict[str, Any]:
        def factors(group: Any) -> dict[str, float]:
            return {f.name: float(getattr(group, f.name)) for f in dataclasses.fields(group)}

        return {"name": self.name, "actions": factors(self.actions), "materials": factors(self.materials),
                "resistances": factors(self.resistances), "effects": float(self.effects)}
