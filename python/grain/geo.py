"""2D geotechnical project: free geometry and mesh, soil clusters, Mohr-Coulomb soil (drained,
undrained A, B, C or non-porous), phreatic level, initial stresses (K0 procedure with
overconsolidation, or gravity loading), staged construction and safety calculation by strength
reduction in plane strain.

A geometry is a list of soil polygons, lines and points (:class:`Geometry`); :func:`partition`
cuts it into clusters (soil regions) and :func:`mesh_geometry` meshes it in 6-node (T6) or
15-node (T15) triangles by a constrained Delaunay triangulation refined by Ruppert's algorithm.
A layered rectangle can also be meshed directly (:func:`mesh_layered_rectangle`). A project is a
mesh whose elements belong to clusters, and a list of phases; each phase states which clusters
are active and with which material, the phreatic level and the line loads. :func:`run`
calculates the phases in order, each from the final state of its parent, and returns the
displacements and the stresses at the stress points (3 per T6, 12 per T15). A plastic phase is
followed by arc-length control past the limit load; a safety phase reduces the strength of its
parent's state until a mechanism forms (factor of safety); a consolidation phase
(:class:`Consolidation`) couples the excess pore pressures to the displacements in time and lets
them dissipate (Biot, Terzaghi); a dynamic phase integrates the equation of motion in time
(:mod:`grain.geo_dynamics`). A progress callable follows the calculation and the mesher, and
can stop them.

Structures lie on the lines and points of the geometry and share the soil's nodes: plates
(:class:`Plate`, Mindlin beams with a rotation per node, elastic or elastoplastic), geogrids
(:class:`Geogrid`, tension only), interfaces (:class:`Interface`, on a side of a line whose soil
nodes the mesher doubles) and anchors (:class:`Anchor`, node-to-node or fixed-end, with
prestress). A phase names the structures active in it, its point loads (:class:`PointLoad`) and
its prescribed displacements (:class:`PrescribedDisplacement`); the results carry their forces
(:class:`StructureResults`).

Conventions: SI units (m, N, Pa, N/m^3); x horizontal, y vertical upwards, gravity along -y;
stresses tension positive (a compression is negative); pore pressure ``p_w`` positive in
compression; effective stress ``sigma' = sigma + p_w m`` (saturated below the phreatic level,
dry above). Angles in radians, as everywhere in grain. Clusters are numbered from 1; the mesh
arrays are positional (row ``i`` of ``nodes`` is node ``i``).

The theory (partition, Delaunay refinement, T15 element, K0 procedure, phase loading,
Mohr-Coulomb return, structures and interfaces, verification) is in the principles manual,
chapters « Géotechnique 2D », « Géotechnique 2D : comportement non drainé, sécurité et longueur
d'arc » and « Géotechnique 2D : structures et interfaces ».

Examples
--------
>>> import grain, math
>>> from grain import geo
>>> sand = geo.SoilMaterial("sable", gamma_unsat=18e3, gamma_sat=20e3, E=30e6, nu=0.3, c=0.0,
...                         phi=math.radians(30))
>>> mesh = geo.mesh_layered_rectangle((0, 10), (-10, 0), element_size=1.0)
>>> k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sand},
...                phreatic_level=geo.PhreaticLevel([(0, -2)]))
>>> res = geo.run(geo.Project("talus", mesh=mesh, phases=[k0]))
>>> s = res["K0"].stress_points
>>> i = 0  # a stress point and its closed form below
>>> depth, pw = -s.y[i], 9.81e3 * max(0.0, -2 - s.y[i])
>>> sv = -(18e3 * min(depth, 2) + 20e3 * max(0, depth - 2)) + pw
>>> bool(abs(s.syy[i] - sv) < 1e-6), bool(abs(s.sxx[i] - (1 - math.sin(math.radians(30))) * sv) < 1e-6)
(True, True)
"""

from __future__ import annotations

import dataclasses
import enum
import itertools
import math
import os
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

import numpy as np
import numpy.typing as npt

from grain import _grain
from grain._enums import Choice, coerce
from grain._guard import MODULUS, STRENGTH, check_units, keywords
from grain.errors import ModelError, NotFoundError, _from_extension
from grain.geo_dynamics import DynamicResults, Dynamics, ModalAnalysis, ModalResults, RayleighDamping, _pair
from grain.geo_journal import PhaseJournal
from grain.geo_user import UserModel
from grain.params import _strict

if TYPE_CHECKING:
    from grain.geo_thermal import ConstantWater, Ice, PhaseTemperature, PhaseTemperatures, ThermalMaterial

__all__ = ["SoilModel", "Drainage", "PhaseKind", "PlasticStatus", "ElementType", "Coarseness", "SmallStrainStiffness", "HardeningSoil",
           "Creep", "SoftSoil", "ModifiedCamClay", "HoekBrown", "HoekBrownConstants", "RockSoftening", "ResidualStrength", "rock_mass_modulus", "TransverseIsotropy",
           "Orthotropy", "JointSet", "RockMatrix", "JointedRock", "NgiAdp", "Viscosity", "SekiguchiOhta", "Pm4Sand", "Pm4Silt", "NorSand", "SanisandMs", "Ubc3dPlm",
           "Hypoplastic", "HypoplasticClay", "IntergranularStrain", "StrainMobilisation", "Barcelona", "SuctionIncrease", "UnsaturatedStress",
           "Casm", "CasmDilatancy",
           "Concrete", "ConcreteAging", "ConcreteCreep", "ConcreteShrinkage", "StrengthGrowth", "ConcretePoints",
           "CreepMechanism", "RockCreep", "RockSwelling", "KelvinUnit", "Viscoelasticity", "LongTermElasticity", "Shansep",
           "SoilMaterial",
           "PhreaticLevel", "LoadCategory", "LineLoad", "LocalLineLoad", "Mesh", "SoilPolygon", "LineEnd", "GeometryLine", "GeometryPoint",
           "Geometry", "Cluster",
           "Partition", "MeshOptions", "MeshReport", "GeometryMesh", "TemperatureChange", "Phase", "Project",
           "CalculationOptions",
           "CalculationProgress", "StressMeasures", "StrainMeasures", "StressPoints", "StepRecord",
           "TrackedPoints", "TrackedNode", "TrackedStressPoint", "PhaseResults", "ProjectResults",
           "InterfaceSide", "InterfaceStatus", "LineEdge", "PlateInteraction", "PlateStrength", "PlateMaterial", "GeogridMaterial",
           "AnchorMaterial", "Hinge", "Plate", "Geogrid", "Interface", "FixedEnd", "Anchor", "PointLoad",
           "EmbeddedBeamConnection", "EmbeddedBeamBehaviour", "PileResistance", "TabulatedPileResistance", "SoilPileResistance",
           "BondResistance", "PileInterfaceStiffness", "EmbeddedBeamMaterial", "CableMaterial",
           "EmbeddedBeam", "EmbeddedBeamForces", "PointSpring", "LineSpring", "SpringForce",
           "LineSpringTractions",
           "PrescribedDisplacement", "IterationMatrix", "PhaseControl", "UnrestrainedPart", "PlateForces", "PlateHoopForces", "HingeState", "PlateHinges",
           "GeogridForces", "InterfaceStresses",
           "StructureResults", "Fixity", "BoundaryConditions", "ModelType",
           "ModelSide", "TimeInterval", "MinimumExcessPressure", "DegreeOfConsolidation", "ConsolidationStop",
           "Consolidation", "FlowDeformation",
           "Borehole", "Stratigraphy", "DxfDrawing", "import_dxf",
           "Saturated", "VanGenuchten", "LinearisedVanGenuchten", "Gardner", "RetentionTable", "HydraulicModel",
           "HydraulicSet", "hydraulic_sets",
           "FlowMaterial", "HeadBoundary", "FluxBoundary", "InfiltrationBoundary", "SeepageBoundary", "Drain", "Well",
           "FlowCondition", "FlowInterface", "Atmosphere", "ClimateBoundary",
           "LinearVariation", "HarmonicVariation", "TableVariation", "TimeVariation",
           "FlowOptions", "FlowPoints", "FlowResult", "GroundwaterFlow",
           "TransportMaterial", "ConcentrationBoundary", "MassFluxBoundary", "TransportCondition",
           "TransportOptions", "TransportResult", "SoluteTransport",
           "mesh_layered_rectangle", "partition", "mesh_geometry", "run"]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

GAMMA_W = 9.81e3

class SoilModel(Choice):
    """The constitutive model of a soil material."""

    LINEAR_ELASTIC = "linear_elastic"
    MOHR_COULOMB = "mohr_coulomb"
    HARDENING_SOIL = "hardening_soil"
    SOFT_SOIL = "soft_soil"
    MODIFIED_CAM_CLAY = "modified_cam_clay"
    HOEK_BROWN = "hoek_brown"
    JOINTED_ROCK = "jointed_rock"
    NGI_ADP = "ngi_adp"
    SEKIGUCHI_OHTA = "sekiguchi_ohta"
    PM4SILT = "pm4silt"
    CONCRETE = "concrete"
    PM4SAND = "pm4sand"
    NORSAND = "norsand"
    HYPOPLASTIC = "hypoplastic"
    BARCELONA = "barcelona"
    SANISAND_MS = "sanisand_ms"
    CASM = "casm"
    USER_DEFINED = "user_defined"
    UBC3D_PLM = "ubc3d_plm"

class Drainage(Choice):
    """The drainage type of a soil material.

    ``UNDRAINED_A`` and ``UNDRAINED_B`` add the water stiffness
    K_w/n = 3 (nu_u - nu) / ((1 - 2 nu_u)(1 + nu)) K' to the skeleton and compute the excess pore
    pressure dp_excess = -(K_w/n) d(eps_v); ``UNDRAINED_B`` and ``UNDRAINED_C`` use the undrained
    strength s_u = c(y) with phi = psi = 0 (Tresca); ``UNDRAINED_C`` is a total stress analysis
    with E_u, nu_u and no pore pressure; ``NON_POROUS`` holds no water.
    """

    DRAINED = "drained"
    UNDRAINED_A = "undrained_a"
    UNDRAINED_B = "undrained_b"
    UNDRAINED_C = "undrained_c"
    NON_POROUS = "non_porous"

class PhaseKind(Choice):
    """The calculation type of a phase."""

    K0_PROCEDURE = "k0_procedure"
    GRAVITY_LOADING = "gravity_loading"
    PLASTIC = "plastic"
    SAFETY = "safety"
    CONSOLIDATION = "consolidation"
    FULLY_COUPLED = "fully_coupled"
    DYNAMIC = "dynamic"
    MODAL = "modal"
    THERMAL = "thermal"

class ElementType(Choice):
    """The element of a mesh."""

    T6 = "T6"
    T15 = "T15"

class Coarseness(Choice):
    """The global coarseness of a free mesh: element size l_e = 0.06 r_e L_model.

    r_e = 2, 4/3, 1, 2/3, 1/2 from ``VERY_COARSE`` to ``VERY_FINE``; L_model is the diagonal of the
    bounding box of the geometry.
    """

    VERY_COARSE = "very_coarse"
    COARSE = "coarse"
    MEDIUM = "medium"
    FINE = "fine"
    VERY_FINE = "very_fine"

class PlasticStatus(enum.IntEnum):
    """The state of a stress point at the end of a phase (``StressPoints.status``).

    Examples
    --------
    >>> from grain import geo
    >>> geo.PlasticStatus(1).name, int(geo.PlasticStatus.APEX)
    ('MOHR_COULOMB', 3)
    """

    ELASTIC = 0
    MOHR_COULOMB = 1
    TENSION_CUT_OFF = 2
    APEX = 3
    SHEAR_HARDENING = 4
    CAP = 5

def _thermal_types() -> Any:
    """The module of the thermal objects, which imports this one."""
    from grain import geo_thermal

    return geo_thermal

def _check_expansion(where: str, alpha: float) -> None:
    if not (alpha >= 0 and math.isfinite(alpha)):
        raise ModelError(f"{where}: expansion must be finite and >= 0 [1/K], got {alpha}")

def _check_rayleigh(where: str, damping: object) -> None:
    if not isinstance(damping, RayleighDamping):
        raise ModelError(f"{where}: rayleigh is a grain.geo_dynamics.RayleighDamping, got {damping!r}")

@_strict
@dataclasses.dataclass(frozen=True)
class SmallStrainStiffness:
    """The small-strain stiffness of HSsmall, given to
    :class:`HardeningSoil`.

    The shear modulus starts from G_0 at each reversal of the strain path and decreases with the shear
    strain down to the G_ur of Hardening Soil (Benz, 2007); the hysteresis loop dissipates energy.
    G_0 depends on the stress as the other stiffnesses do.

    Attributes
    ----------
    G0_ref : float
        Shear modulus at very small strains, at ``p_ref`` [Pa], above
        G_ur^ref = Eur_ref / (2 (1 + nu_ur)).
    gamma_07 : float
        Shear strain at which the secant modulus of the first loading has decreased to 0.722 G_0
        [-], > 0.

    Examples
    --------
    >>> from grain import geo
    >>> geo.HardeningSoil(E50_ref=30e6, Eoed_ref=30e6, Eur_ref=90e6,
    ...                   small_strain=geo.SmallStrainStiffness(G0_ref=120e6, gamma_07=1.5e-4)).small_strain.gamma_07
    0.00015
    """

    G0_ref: float  # noqa: N815
    gamma_07: float

    def __post_init__(self) -> None:
        where = "SmallStrainStiffness"
        for name in ("G0_ref", "gamma_07"):
            if not getattr(self, name) > 0:
                raise ModelError(f"{where}: {name} must be > 0, got {getattr(self, name)}")
        check_units(where, {"G0_ref": MODULUS}, {"G0_ref": self.G0_ref})
        if self.gamma_07 >= 0.1:
            raise ModelError(f"{where}: gamma_07 is a strain (about 1e-4), got {self.gamma_07}")

    def _raw(self) -> dict[str, Any]:
        return {"G0_ref": float(self.G0_ref), "gamma_07": float(self.gamma_07)}

@_strict
@dataclasses.dataclass(frozen=True)
class HardeningSoil:
    """The stiffness parameters of the Hardening Soil model, and of
    HSsmall with ``small_strain`` (7.5).

    The stiffnesses depend on the minor principal effective stress sigma'_3 through
    ((c cos phi - sigma'_3 sin phi) / (c cos phi + p_ref sin phi))^m; the strength (c, phi, psi,
    tensile_strength) is that of the :class:`SoilMaterial`. The internal constants of the cap
    are fitted so that an oedometer test reproduces ``K0_nc`` and ``Eoed_ref``.

    Attributes
    ----------
    E50_ref : float
        Secant stiffness of the drained triaxial test at 50 % of the failure deviator, at
        ``p_ref`` [Pa].
    Eoed_ref : float
        Tangent oedometric stiffness at a vertical stress ``p_ref`` [Pa].
    Eur_ref : float
        Unloading-reloading stiffness at ``p_ref`` [Pa], above E_i^ref = 2 E50_ref / (2 - R_f).
    m : float
        Stress exponent of the stiffnesses, in [0, 1].
    nu_ur : float
        Unloading-reloading Poisson's ratio, in [0, 0.5).
    p_ref : float
        Reference stress of the stiffnesses [Pa], > 0.
    K0_nc : float or None
        K0 of normal consolidation, in (0, 1); None: 1 - sin(phi).
    R_f : float
        Failure ratio q_f / q_a, in (0, 1).
    e_init, e_max : float
        Initial and maximum void ratios of the dilatancy cut-off; e_init = 0: no cut-off.
    small_strain : SmallStrainStiffness or None
        The stiffness at small strains (HSsmall); None: Hardening Soil. A safety phase does not use
        it.

    Examples
    --------
    >>> from grain import geo
    >>> geo.HardeningSoil(E50_ref=30e6, Eoed_ref=30e6, Eur_ref=90e6).m
    0.5
    """

    E50_ref: float  # noqa: N815
    Eoed_ref: float  # noqa: N815
    Eur_ref: float  # noqa: N815
    m: float = 0.5
    nu_ur: float = 0.2
    p_ref: float = 100e3
    K0_nc: float | None = None  # noqa: N815
    R_f: float = 0.9  # noqa: N815
    e_init: float = 0.0
    e_max: float = math.inf
    small_strain: SmallStrainStiffness | None = None

    def __post_init__(self) -> None:
        where = "HardeningSoil"
        for name in ("E50_ref", "Eoed_ref", "Eur_ref", "p_ref"):
            if not getattr(self, name) > 0:
                raise ModelError(f"{where}: {name} must be > 0 [Pa], got {getattr(self, name)}")
        check_units(where, {"E50_ref": MODULUS, "Eoed_ref": MODULUS, "Eur_ref": MODULUS},
                    {"E50_ref": self.E50_ref, "Eoed_ref": self.Eoed_ref, "Eur_ref": self.Eur_ref})
        if not 0 <= self.m <= 1:
            raise ModelError(f"{where}: m must lie in [0, 1], got {self.m}")
        if not 0 <= self.nu_ur < 0.5:
            raise ModelError(f"{where}: nu_ur must lie in [0, 0.5), got {self.nu_ur}")
        if self.K0_nc is not None and not 0 < self.K0_nc < 1:
            raise ModelError(f"{where}: K0_nc must lie in (0, 1), got {self.K0_nc}")
        if not 0 < self.R_f < 1:
            raise ModelError(f"{where}: R_f must lie in (0, 1), got {self.R_f}")
        if not self.Eur_ref > 2 * self.E50_ref / (2 - self.R_f):
            raise ModelError(f"{where}: Eur_ref must exceed E_i^ref = 2 E50_ref / (2 - R_f) = "
                             f"{2 * self.E50_ref / (2 - self.R_f)}, got {self.Eur_ref}")
        if self.e_init < 0 or (self.e_init > 0 and not self.e_max > self.e_init):
            raise ModelError(f"{where}: e_init must be >= 0 and e_max > e_init, got {self.e_init}, {self.e_max}")
        if self.small_strain is not None:
            if not isinstance(self.small_strain, SmallStrainStiffness):
                raise ModelError(f"{where}: small_strain is a SmallStrainStiffness, got {self.small_strain!r}")
            G_ur = self.Eur_ref / (2 * (1 + self.nu_ur))  # noqa: N806
            if not self.small_strain.G0_ref > G_ur:
                raise ModelError(f"{where}: small_strain.G0_ref must exceed G_ur^ref = Eur_ref / (2 (1 + nu_ur)) = "
                                 f"{G_ur}, got {self.small_strain.G0_ref}")

    def _raw(self) -> dict[str, Any]:
        return {"E50_ref": float(self.E50_ref), "Eoed_ref": float(self.Eoed_ref), "Eur_ref": float(self.Eur_ref),
                "m": float(self.m), "nu_ur": float(self.nu_ur), "p_ref": float(self.p_ref), "K0_nc": self.K0_nc,
                "R_f": float(self.R_f), "e_init": float(self.e_init), "e_max": float(self.e_max),
                "small_strain": None if self.small_strain is None else self.small_strain._raw()}

@_strict
@dataclasses.dataclass(frozen=True)
class Creep:
    """The creep of the Soft Soil Creep model, given to
    :class:`SoftSoil`.

    The soil creeps at every stress, at the volumetric rate (mu_star / tau) (p_eq / p_p)^((lambda* -
    kappa*) / mu_star), over the ``duration`` of the plastic phases and the time of the consolidation
    and fully coupled ones. Under a constant stress on the cap, the strain is mu_star ln(1 + t / tau).

    Attributes
    ----------
    mu_star : float
        Modified creep index mu* = C_alpha / (2.3 (1 + e)), in (0, lambda_star - kappa_star).
    tau : float
        Reference time [s], > 0: the duration of the load steps of the oedometer test the
        preconsolidation is read on, one day by default.

    Examples
    --------
    >>> from grain import geo
    >>> geo.SoftSoil(lambda_star=0.1, kappa_star=0.02, creep=geo.Creep(mu_star=0.004)).creep.tau
    86400.0
    """

    mu_star: float
    tau: float = 86400.0

    def __post_init__(self) -> None:
        for name in ("mu_star", "tau"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0):
                raise ModelError(f"Creep: {name} must be > 0, got {getattr(self, name)}")

    def _raw(self) -> dict[str, Any]:
        return {"mu_star": float(self.mu_star), "tau": float(self.tau)}

@_strict
@dataclasses.dataclass(frozen=True)
class SoftSoil:
    """The compressibility parameters of the Soft Soil model, and of
    Soft Soil Creep with ``creep`` (7.7).

    The unloading-reloading bulk modulus is K_ur = (p' + c cot phi) / kappa_star, so that the
    volumetric strain is -kappa_star ln(p') in unloading and -lambda_star ln(p') in normally
    consolidated loading; the strength (c, phi > 0, psi, tensile_strength) is that of the
    :class:`SoilMaterial`. The slope M of the cap is fitted so that an oedometer test reproduces
    ``K0_nc``.

    Attributes
    ----------
    lambda_star : float
        Modified compression index lambda* = lambda / (1 + e), > kappa_star.
    kappa_star : float
        Modified swelling index kappa* = kappa / (1 + e), > 0.
    nu_ur : float
        Unloading-reloading Poisson's ratio, in [0, 0.5).
    K0_nc : float or None
        K0 of normal consolidation, in (0, 1); None: 1 - sin(phi).
    creep : Creep or None
        The creep of Soft Soil Creep; None: Soft Soil, without creep. A creeping soil starts from a
        K0 procedure, its preconsolidation given by ``OCR`` or ``POP``.

    Examples
    --------
    >>> from grain import geo
    >>> geo.SoftSoil(lambda_star=0.1, kappa_star=0.02).nu_ur
    0.15
    """

    lambda_star: float
    kappa_star: float
    nu_ur: float = 0.15
    K0_nc: float | None = None  # noqa: N815
    creep: Creep | None = None

    def __post_init__(self) -> None:
        where = "SoftSoil"
        if not self.kappa_star > 0:
            raise ModelError(f"{where}: kappa_star must be > 0, got {self.kappa_star}")
        if not self.lambda_star > self.kappa_star:
            raise ModelError(f"{where}: lambda_star must exceed kappa_star = {self.kappa_star}, "
                             f"got {self.lambda_star}")
        if not 0 <= self.nu_ur < 0.5:
            raise ModelError(f"{where}: nu_ur must lie in [0, 0.5), got {self.nu_ur}")
        if self.K0_nc is not None and not 0 < self.K0_nc < 1:
            raise ModelError(f"{where}: K0_nc must lie in (0, 1), got {self.K0_nc}")
        if self.creep is not None:
            if not isinstance(self.creep, Creep):
                raise ModelError(f"{where}: creep is a Creep, got {self.creep!r}")
            if not self.creep.mu_star < self.lambda_star - self.kappa_star:
                raise ModelError(f"{where}: creep.mu_star must be below lambda_star - kappa_star = "
                                 f"{self.lambda_star - self.kappa_star}, got {self.creep.mu_star}")

    def _raw(self) -> dict[str, Any]:
        return {"lambda_star": float(self.lambda_star), "kappa_star": float(self.kappa_star),
                "nu_ur": float(self.nu_ur), "K0_nc": self.K0_nc,
                "creep": None if self.creep is None else self.creep._raw()}

@_strict
@dataclasses.dataclass(frozen=True)
class ModifiedCamClay:
    """The parameters of the Modified Cam-Clay model.

    The bulk modulus is K = (1 + e) p' / kappa, with the Poisson's ratio ``nu`` of the
    :class:`SoilMaterial`; the yield surface is the ellipse q^2 / M^2 + p' (p' - p_c) = 0 with
    associated flow, and p_c hardens with the plastic volumetric strain, dp_c / p_c = -(1 + e)
    d eps_v^p / (lambda - kappa); the void ratio e is updated at each step. The deviatoric
    section is a circle: the strength in triaxial extension is that of compression, q = M p'.

    Attributes
    ----------
    lambda_ : float
        Slope of the normal compression line in e - ln p', > kappa (the trailing underscore:
        ``lambda`` is a Python keyword).
    kappa : float
        Slope of the swelling lines in e - ln p', > 0.
    M : float
        Slope of the critical state line q = M p', > 0.
    e0 : float
        Void ratio of the state the calculation starts from (the K0 procedure's, or the unloaded
        one of a gravity loading), > 0.

    Examples
    --------
    >>> from grain import geo
    >>> geo.ModifiedCamClay(lambda_=0.2, kappa=0.04, M=1.2, e0=1.0).M
    1.2
    """

    lambda_: float
    kappa: float
    M: float  # noqa: N815
    e0: float

    def __post_init__(self) -> None:
        where = "ModifiedCamClay"
        if not self.kappa > 0:
            raise ModelError(f"{where}: kappa must be > 0, got {self.kappa}")
        if not self.lambda_ > self.kappa:
            raise ModelError(f"{where}: lambda_ must exceed kappa = {self.kappa}, got {self.lambda_}")
        if not self.M > 0:
            raise ModelError(f"{where}: M must be > 0, got {self.M}")
        if not self.e0 > 0:
            raise ModelError(f"{where}: e0 must be > 0, got {self.e0}")

    def _raw(self) -> dict[str, Any]:
        return {"lambda": float(self.lambda_), "kappa": float(self.kappa), "M": float(self.M), "e0": float(self.e0)}

@_strict
@dataclasses.dataclass(frozen=True)
class HoekBrownConstants:
    """The rock mass constants of the generalised Hoek-Brown criterion.

    Attributes
    ----------
    m_b : float
        m_i exp((GSI - 100) / (28 - 14 D)).
    s : float
        exp((GSI - 100) / (9 - 3 D)).
    a : float
        1/2 + (exp(-GSI / 15) - exp(-20 / 3)) / 6.
    sigma_t : float
        The tensile strength s sigma_ci / m_b [Pa], where the criterion meets the hydrostatic axis.
    """

    m_b: float
    s: float
    a: float
    sigma_t: float

@_strict
@dataclasses.dataclass(frozen=True)
class ResidualStrength:
    """The residual constants of a broken rock mass, for a :class:`RockSoftening`.

    Attributes
    ----------
    m_b : float
        In ]0, m_b of the rock mass].
    s : float
        In [0, s of the rock mass].
    a : float
        In [a of the rock mass, 1].
    """

    m_b: float
    s: float
    a: float

    def __post_init__(self) -> None:
        if not self.m_b > 0 or not self.s >= 0 or not 0.5 <= self.a <= 1:
            raise ModelError(f"ResidualStrength: m_b > 0, s >= 0 and a in [0.5, 1], got m_b = {self.m_b}, "
                             f"s = {self.s}, a = {self.a}")

@_strict
@dataclasses.dataclass(frozen=True)
class RockSoftening:
    """The strength of a brittle rock mass falling with its plastic strain.

    The plastic shear strain eta sums the largest minus the smallest principal plastic strain
    increment. Up to ``plastic_strain`` either the index GSI goes linearly to ``residual_GSI``, m_b, s
    and a following, or m_b, s and a go each linearly to ``residual_strength``: exactly one is given.

    A softening rock breaks along bands one element wide. With ``band_length`` the energy lost in a
    band depends little on the size of the elements: ``plastic_strain`` is then that of a band of this
    length. Without it the result depends on the mesh as soon as a band forms.

    Attributes
    ----------
    plastic_strain : float
        eta where the residual strength is reached, > 0.
    residual_GSI : float or None
        Geological strength index of the broken rock mass, in [0, GSI].
    residual_strength : ResidualStrength or None
        Its constants m_b, s and a.
    residual_dilatancy : float or None
        ``psi_max`` of the broken rock mass [rad], in [0, psi_max]; None: unchanged.
    band_length : float or None
        Length to which ``plastic_strain`` refers [m], > 0; None: no reference to the mesh.

    References
    ----------
    Alonso, E., Alejano, L. R., Varas, F., Fdez-Manin, G., Carranza-Torres, C. (2003), Ground response
    curves for rock masses exhibiting strain-softening behaviour, Int. J. Numer. Anal. Methods Geomech.
    27, 1153-1185.

    Examples
    --------
    >>> from grain import geo
    >>> softening = geo.RockSoftening(plastic_strain=0.01, residual_GSI=30)
    >>> rock = geo.HoekBrown(sigma_ci=40e6, m_i=10, GSI=60, softening=softening)
    >>> round(rock.constants(plastic_strain=0.005).m_b, 3)  # GSI 45
    1.403
    """

    plastic_strain: float
    residual_GSI: float | None = None  # noqa: N815
    residual_strength: ResidualStrength | None = None
    residual_dilatancy: float | None = None
    band_length: float | None = None

    def __post_init__(self) -> None:
        where = "RockSoftening"
        if not self.plastic_strain > 0:
            raise ModelError(f"{where}: plastic_strain must be > 0, got {self.plastic_strain}")
        if (self.residual_GSI is None) == (self.residual_strength is None):
            raise ModelError(f"{where}: give either residual_GSI or residual_strength")
        if self.residual_strength is not None and not isinstance(self.residual_strength, ResidualStrength):
            raise ModelError(f"{where}: residual_strength is a ResidualStrength, got {self.residual_strength!r}")
        if self.band_length is not None and not self.band_length > 0:
            raise ModelError(f"{where}: band_length must be > 0 [m], got {self.band_length}")

    def _raw(self) -> dict[str, Any]:
        r = self.residual_strength
        return {"eta_r": float(self.plastic_strain),
                "GSI": None if self.residual_GSI is None else float(self.residual_GSI),
                "strength": None if r is None else {"m_b": float(r.m_b), "s": float(r.s), "a": float(r.a)},
                "psi_max": None if self.residual_dilatancy is None else math.degrees(self.residual_dilatancy),
                "length": None if self.band_length is None else float(self.band_length)}

@_strict
@dataclasses.dataclass(frozen=True)
class HoekBrown:
    """The parameters of the generalised Hoek-Brown model.

    Perfectly plastic unless it has a ``softening``, with the linear elasticity ``E``, ``nu`` of the :class:`SoilMaterial` (the
    rock mass modulus E_rm, see :func:`rock_mass_modulus`). The criterion, compression negative,
    sigma'_1 <= sigma'_3 the extreme principal stresses, is sigma'_3 - sigma'_1 - sigma_ci (m_b
    (-sigma'_3) / sigma_ci + s)^a <= 0; the plastic potential is of the Mohr-Coulomb type in
    transformed stresses, with the dilatancy psi_mob mobilised at sigma'_3: 0 below -sigma_psi,
    psi_max (1 + sigma'_3 / sigma_psi) up to 0, then rising to 90 degrees at sigma_t.

    Attributes
    ----------
    sigma_ci : float
        Uniaxial compressive strength of the intact rock [Pa], > 0.
    m_i : float
        Intact rock constant, > 0.
    GSI : float
        Geological strength index, in [0, 100].
    D : float
        Disturbance factor, in [0, 1] (0 by default).
    psi_max : float
        Dilatancy angle at zero confinement [rad], in [0, pi/2) (0 by default).
    sigma_psi : float or None
        Confinement at which the dilatancy vanishes [Pa], > 0; required when psi_max > 0.
    softening : RockSoftening or None
        The fall of the strength of a brittle rock mass with its plastic strain.

    Examples
    --------
    >>> from grain import geo
    >>> rock = geo.HoekBrown(sigma_ci=50e6, m_i=10, GSI=100)
    >>> rock.constants().a
    0.5
    """

    sigma_ci: float
    m_i: float
    GSI: float  # noqa: N815
    D: float = 0.0  # noqa: N815
    psi_max: float = 0.0
    sigma_psi: float | None = None
    softening: RockSoftening | None = None

    def __post_init__(self) -> None:
        where = "HoekBrown"
        if not self.sigma_ci > 0:
            raise ModelError(f"{where}: sigma_ci must be > 0 [Pa], got {self.sigma_ci}")
        check_units(where, {"sigma_ci": STRENGTH}, {"sigma_ci": self.sigma_ci})
        if not self.m_i > 0:
            raise ModelError(f"{where}: m_i must be > 0, got {self.m_i}")
        if not 0 <= self.GSI <= 100:
            raise ModelError(f"{where}: GSI must lie in [0, 100], got {self.GSI}")
        if not 0 <= self.D <= 1:
            raise ModelError(f"{where}: D must lie in [0, 1], got {self.D}")
        if not 0 <= self.psi_max < math.pi / 2:
            raise ModelError(f"{where}: psi_max must lie in [0, pi/2) [rad], got {self.psi_max} "
                             "(degrees? use math.radians)")
        if self.sigma_psi is not None and not self.sigma_psi > 0:
            raise ModelError(f"{where}: sigma_psi must be > 0 [Pa], got {self.sigma_psi}")
        if self.psi_max > 0 and self.sigma_psi is None:
            raise ModelError(f"{where}: psi_max > 0 needs sigma_psi, the confinement at which it vanishes")
        self._check_softening(where)

    def _check_softening(self, where: str) -> None:
        q = self.softening
        if q is None:
            return
        if not isinstance(q, RockSoftening):
            raise ModelError(f"{where}: softening is a RockSoftening, got {q!r}")
        if q.residual_GSI is not None and not 0 <= q.residual_GSI <= self.GSI:
            raise ModelError(f"{where}: residual_GSI must lie in [0, GSI], got {q.residual_GSI}")
        if q.residual_dilatancy is not None and not 0 <= q.residual_dilatancy <= self.psi_max:
            raise ModelError(f"{where}: residual_dilatancy must lie in [0, psi_max] [rad], got {q.residual_dilatancy}")
        if q.residual_strength is not None:
            peak, r = self.constants(), q.residual_strength
            if not (r.m_b <= peak.m_b and r.s <= peak.s and r.a >= peak.a):
                raise ModelError(f"{where}: residual_strength is at most the peak's (m_b = {peak.m_b:.6g}, "
                                 f"s = {peak.s:.6g}) and its a at least {peak.a:.6g}")

    def constants(self, plastic_strain: float = 0.0) -> HoekBrownConstants:
        """The rock mass constants m_b, s, a and sigma_t, at a plastic shear strain of the softening."""
        raw = _grain.geo_hoek_brown_constants(float(self.sigma_ci), float(self.m_i), float(self.GSI),
                                               float(self.D), None if self.softening is None else self.softening._raw(),
                                               float(plastic_strain))
        return HoekBrownConstants(raw["m_b"], raw["s"], raw["a"], raw["sigma_t"])

    def _raw(self) -> dict[str, Any]:
        return {"sigma_ci": float(self.sigma_ci), "m_i": float(self.m_i), "GSI": float(self.GSI),
                "D": float(self.D), "psi_max": math.degrees(self.psi_max),
                "sigma_psi": float(self.sigma_psi if self.sigma_psi is not None else self.sigma_ci),
                "softening": None if self.softening is None else self.softening._raw()}

def rock_mass_modulus(E_i: float, GSI: float, D: float = 0.0) -> float:  # noqa: N803
    """The rock mass modulus of Hoek & Diederichs (2006).

    E_rm = E_i (0.02 + (1 - D/2) / (1 + exp((60 + 15 D - GSI) / 11))).

    Parameters
    ----------
    E_i : float
        Young's modulus of the intact rock [Pa], > 0.
    GSI : float
        Geological strength index, in [0, 100].
    D : float
        Disturbance factor, in [0, 1].

    Returns
    -------
    float
        E_rm [Pa].

    References
    ----------
    Hoek, E., Diederichs, M. S. (2006),
    Empirical estimation of rock mass modulus, Int. J. Rock Mech. Min. Sci. 43(2), 203-215.

    Examples
    --------
    >>> from grain import geo
    >>> round(geo.rock_mass_modulus(30e9, GSI=60) / 30e9, 12)
    0.52
    """
    if not E_i > 0:
        raise ModelError(f"rock_mass_modulus: E_i must be > 0 [Pa], got {E_i}")
    if not 0 <= GSI <= 100 or not 0 <= D <= 1:
        raise ModelError(f"rock_mass_modulus: GSI in [0, 100] and D in [0, 1], got GSI = {GSI}, D = {D}")
    return float(_grain.geo_hoek_diederichs_modulus(float(E_i), float(GSI), float(D)))

@_strict
@dataclasses.dataclass(frozen=True)
class TransverseIsotropy:
    """Transversely isotropic linear elasticity.

    The isotropy plane (bedding, foliation) contains the out-of-plane axis z and the direction at the
    angle ``dip`` from x. With 1 in the plane, 2 along its normal and 3 = z: eps_1 = (sigma_1 - nu1
    sigma_3) / E1 - nu2 sigma_2 / E2, eps_2 = (sigma_2 - nu2 (sigma_1 + sigma_3)) / E2, gamma_12 =
    sigma_12 / G2.

    Attributes
    ----------
    E1 : float
        Young's modulus in the isotropy plane [Pa], > 0.
    nu1 : float
        Contraction in the plane under a stress in the plane [-], in (-1, 1).
    E2 : float
        Young's modulus along the normal of the plane [Pa], > 0.
    nu2 : float
        Contraction in the plane under a stress along its normal [-], nu2^2 < (E2 / E1) (1 - nu1) / 2.
    G2 : float
        Shear modulus between the plane and its normal [Pa], > 0.
    dip : float
        Angle of the plane from x, counterclockwise [rad] (0 by default: horizontal bedding). In a
        :class:`JointedRock` the plane is that of the first joint set, and ``dip`` stays 0.

    Examples
    --------
    >>> from grain import geo
    >>> shale = geo.TransverseIsotropy(E1=20e9, nu1=0.2, E2=8e9, nu2=0.25, G2=3e9)
    >>> round(shale.nu2 * shale.E1 / (shale.E2 * (1 - shale.nu1)), 5)  # K0 without lateral strain
    0.78125
    """

    E1: float  # noqa: N815
    nu1: float
    E2: float  # noqa: N815
    nu2: float
    G2: float  # noqa: N815
    dip: float = 0.0

    def __post_init__(self) -> None:
        where = "TransverseIsotropy"
        _check_moduli(where, {"E1": self.E1, "E2": self.E2, "G2": self.G2})
        _check_dip(where, self.dip)
        if not -1 < self.nu1 < 1:
            raise ModelError(f"{where}: nu1 must lie in (-1, 1), got {self.nu1}")
        bound = math.sqrt(self.E2 / self.E1 * (1 - self.nu1) / 2)
        if not abs(self.nu2) < bound:
            raise ModelError(f"{where}: |nu2| must be < sqrt((E2 / E1) (1 - nu1) / 2) = {bound:.4g}, got {self.nu2}")

    @classmethod
    def isotropic(cls, E: float, nu: float) -> TransverseIsotropy:  # noqa: N803
        """The isotropic elasticity, the same in the plane and along its normal.

        Parameters
        ----------
        E : float
            Young's modulus [Pa], > 0.
        nu : float
            Poisson's ratio [-], in (-1, 0.5).

        Returns
        -------
        TransverseIsotropy
            E1 = E2 = E, nu1 = nu2 = nu, G2 = E / (2 (1 + nu)).

        Examples
        --------
        >>> from grain import geo
        >>> geo.TransverseIsotropy.isotropic(E=5e9, nu=0.25).G2
        2000000000.0
        """
        if not -1 < nu < 0.5:
            raise ModelError(f"TransverseIsotropy.isotropic: nu must lie in (-1, 0.5), got {nu}")
        return cls(E1=E, nu1=nu, E2=E, nu2=nu, G2=E / (2 * (1 + nu)))

    def _raw_rock(self) -> dict[str, Any]:
        return {name: float(getattr(self, name)) for name in ("E1", "nu1", "E2", "nu2", "G2")}

    def _raw(self) -> dict[str, Any]:
        return {"law": "transverse_isotropy", "dip": math.degrees(self.dip), **self._raw_rock()}

@_strict
@dataclasses.dataclass(frozen=True)
class Orthotropy:
    """Orthotropic linear elasticity, in a plane model.

    Axis 1 in the drawing at the angle ``dip`` from x, axis 2 its normal in the drawing, axis 3 = z;
    nu_ij is the contraction along j under a stress along i, nu_ij / E_i = nu_ji / E_j. The shear moduli
    G13 and G23 act on strains that are zero in a plane model: they are not parameters.

    Attributes
    ----------
    E1, E2, E3 : float
        Young's moduli along the three axes [Pa], > 0.
    nu12, nu13, nu23 : float
        Poisson's ratios [-]; the strain energy must be positive definite.
    G12 : float
        Shear modulus in the drawing [Pa], > 0.
    dip : float
        Angle of the axis 1 from x, counterclockwise [rad] (0 by default).

    Examples
    --------
    >>> from grain import geo
    >>> geo.Orthotropy(E1=12e6, E2=30e6, E3=20e6, nu12=0.15, nu13=0.22, nu23=0.3, G12=7e6).dip
    0.0
    """

    E1: float  # noqa: N815
    E2: float  # noqa: N815
    E3: float  # noqa: N815
    nu12: float
    nu13: float
    nu23: float
    G12: float  # noqa: N815
    dip: float = 0.0

    def __post_init__(self) -> None:
        where = "Orthotropy"
        _check_moduli(where, {"E1": self.E1, "E2": self.E2, "E3": self.E3, "G12": self.G12})
        _check_dip(where, self.dip)
        a12 = -self.nu12 * math.sqrt(self.E2 / self.E1)
        a13 = -self.nu13 * math.sqrt(self.E3 / self.E1)
        a23 = -self.nu23 * math.sqrt(self.E3 / self.E2)
        determinant = 1 + 2 * a12 * a13 * a23 - a12 ** 2 - a13 ** 2 - a23 ** 2
        if not (max(abs(a12), abs(a13), abs(a23)) < 1 and determinant > 0):
            raise ModelError(f"{where}: nu12, nu13, nu23 = {self.nu12}, {self.nu13}, {self.nu23} are too large for "
                             "these moduli (strain energy not positive definite)")

    def _raw(self) -> dict[str, Any]:
        names = ("E1", "E2", "E3", "nu12", "nu13", "nu23", "G12")
        return {"law": "orthotropy", "dip": math.degrees(self.dip),
                **{name: float(getattr(self, name)) for name in names}}

def _check_coulomb(where: str, s: JointSet | RockMatrix) -> None:
    """The bounds of the strength of a joint set, or of the rock between the joints."""
    if not (math.isfinite(s.c) and s.c >= 0):
        raise ModelError(f"{where}: c must be >= 0 [Pa], got {s.c}")
    if not 0 <= s.phi < math.pi / 2:
        raise ModelError(f"{where}: phi must lie in [0, pi/2) [rad], got {s.phi} (degrees? use math.radians)")
    if not 0 <= s.psi <= s.phi:
        raise ModelError(f"{where}: psi must lie in [0, phi] [rad], got {s.psi}")
    if not (s.c > 0 or s.phi > 0):
        raise ModelError(f"{where}: c > 0 or phi > 0 is needed")
    if s.tensile_strength is None:
        return
    apex = s.c / math.tan(s.phi) if s.phi > 0 else math.inf
    if not 0 <= s.tensile_strength <= apex * (1 + 1e-9):
        raise ModelError(f"{where}: tensile_strength must lie in [0, c cot(phi)] = [0, {apex:.6g}] [Pa], "
                         f"got {s.tensile_strength}")

def _raw_coulomb(s: JointSet | RockMatrix) -> dict[str, Any]:
    return {"c": float(s.c), "phi": math.degrees(s.phi), "psi": math.degrees(s.psi),
            "tensile_strength": None if s.tensile_strength is None else float(s.tensile_strength)}

@_strict
@dataclasses.dataclass(frozen=True)
class JointSet:
    """A set of parallel joints of a :class:`JointedRock`.

    On the joints, of normal stress sigma_n (tension positive) and shear stress tau: |tau| + sigma_n
    tan(phi) - c <= 0 and sigma_n <= tensile_strength; the slip has the dilatancy ``psi``.

    Attributes
    ----------
    dip : float
        Angle of the joints from x, counterclockwise [rad]; their strike is z.
    c : float
        Cohesion [Pa], >= 0.
    phi : float
        Friction angle [rad], in [0, pi/2).
    psi : float
        Dilatancy angle [rad], in [0, phi] (0 by default).
    tensile_strength : float or None
        Tensile strength across the joints [Pa], in [0, c cot(phi)]; None: c cot(phi), the apex of the
        criterion (no limit when phi = 0).

    Examples
    --------
    >>> import math
    >>> from grain import geo
    >>> geo.JointSet(dip=math.radians(60), c=50e3, phi=math.radians(25)).psi
    0.0
    """

    dip: float
    c: float
    phi: float
    psi: float = 0.0
    tensile_strength: float | None = None

    def __post_init__(self) -> None:
        where = "JointSet"
        _check_dip(where, self.dip)
        _check_coulomb(where, self)

    def _raw(self) -> dict[str, Any]:
        return {"dip": math.degrees(self.dip), **_raw_coulomb(self)}

@_strict
@dataclasses.dataclass(frozen=True)
class RockMatrix:
    """The Mohr-Coulomb strength of the rock between the joints of a :class:`JointedRock`
    (7.11 and 7.3 together).

    Between the largest and the smallest principal stress, sigma_1 the most compressive: (sigma_3 -
    sigma_1) / 2 + sin(phi) (sigma_1 + sigma_3) / 2 - c cos(phi) <= 0 (tension positive), and sigma_3 <=
    tensile_strength; the plastic flow has the dilatancy ``psi``.

    Attributes
    ----------
    c : float
        Cohesion [Pa], >= 0.
    phi : float
        Friction angle [rad], in [0, pi/2).
    psi : float
        Dilatancy angle [rad], in [0, phi] (0 by default).
    tensile_strength : float or None
        Tensile strength [Pa], in [0, c cot(phi)]; None: c cot(phi), the apex of the criterion (no limit
        when phi = 0).

    Examples
    --------
    >>> import math
    >>> from grain import geo
    >>> marl = geo.RockMatrix(c=300e3, phi=math.radians(35))
    >>> round(2 * marl.c * math.tan(math.pi / 4 + marl.phi / 2) / 1e6, 3)  # its unconfined strength [MPa]
    1.153
    """

    c: float
    phi: float
    psi: float = 0.0
    tensile_strength: float | None = None

    def __post_init__(self) -> None:
        _check_coulomb("RockMatrix", self)

    def _raw(self) -> dict[str, Any]:
        return _raw_coulomb(self)

@_strict
@dataclasses.dataclass(frozen=True)
class JointedRock:
    """The parameters of the Jointed Rock model.

    An elastic, transversely isotropic intact rock cut by one to three joint sets on which it slides or
    opens. The isotropy plane of the elasticity is that of the first set. With ``matrix``, the rock
    between the joints breaks too, by the Mohr-Coulomb criterion (7.21).

    Attributes
    ----------
    rock : TransverseIsotropy
        The elasticity of the intact rock, its ``dip`` left at 0 (that of the first set is used).
    joints : sequence of JointSet
        The joint sets, one to three.
    matrix : RockMatrix or None
        The strength of the rock between the joints; None (by default): it stays elastic.

    Examples
    --------
    >>> import math
    >>> from grain import geo
    >>> shale = geo.TransverseIsotropy(E1=20e9, nu1=0.2, E2=8e9, nu2=0.25, G2=3e9)
    >>> bedding = geo.JointSet(dip=math.radians(30), c=50e3, phi=math.radians(25))
    >>> len(geo.JointedRock(shale, [bedding]).joints)
    1
    """

    rock: TransverseIsotropy
    joints: Sequence[JointSet]
    matrix: RockMatrix | None = None

    def __post_init__(self) -> None:
        where = "JointedRock"
        if not isinstance(self.rock, TransverseIsotropy):
            raise ModelError(f"{where}: rock is a TransverseIsotropy, got {self.rock!r}")
        if self.rock.dip != 0:
            raise ModelError(f"{where}: leave rock.dip at 0, the isotropy plane is that of the first joint set")
        joints = tuple(self.joints)
        if not 1 <= len(joints) <= 3:
            raise ModelError(f"{where}: one to three joint sets, got {len(joints)}")
        for j in joints:
            if not isinstance(j, JointSet):
                raise ModelError(f"{where}: joints holds JointSet objects, got {j!r}")
        if self.matrix is not None and not isinstance(self.matrix, RockMatrix):
            raise ModelError(f"{where}: matrix is a RockMatrix, got {self.matrix!r}")
        object.__setattr__(self, "joints", joints)

    def _raw(self) -> dict[str, Any]:
        return {"rock": self.rock._raw_rock(), "joints": [j._raw() for j in self.joints],
                "matrix": None if self.matrix is None else self.matrix._raw()}

@_strict
@dataclasses.dataclass(frozen=True)
class NgiAdp:
    """The parameters of the NGI-ADP model.

    An undrained clay, in total stresses, whose strength and shear strain at failure depend on the
    direction of shearing: active (A), direct simple shear (DSS), passive (P). The active strength
    s_u^A is ``c`` of the material (with ``c_inc`` and ``y_ref``); the other strengths and the shear
    modulus are ratios to it, the same at every depth.

    Attributes
    ----------
    shear_modulus_ratio : float
        G_ur / s_u^A [-], > 0.
    failure_strain_compression, failure_strain_extension, failure_strain_simple_shear : float
        Shear strains at failure in triaxial compression, triaxial extension and simple shear [-] (0.02
        is 2 %), counted from a zero shear stress: each exceeds its elastic part s_u / G_ur.
    passive_ratio : float
        s_u^P / s_u^A [-], in (0, 1].
    simple_shear_ratio : float
        s_u^DSS / s_u^A [-], > 0.
    compression_ratio : float
        Strength in triaxial compression over s_u^A [-], < 1 (0.99 by default): it rounds the corners of
        the Tresca surface. At least (1 - r + (1 + r) sqrt(3) / 2) / 2, r = ``passive_ratio``.
    mobilisation : float
        tau_0 / s_u^A [-], the shear stress in place, (sigma_v - sigma_h) / 2 in compression (0.7 by
        default); between the strengths in triaxial extension and compression.

    Examples
    --------
    >>> from grain import geo
    >>> clay = geo.NgiAdp(shear_modulus_ratio=400, failure_strain_compression=0.01,
    ...                   failure_strain_extension=0.05, failure_strain_simple_shear=0.03,
    ...                   passive_ratio=0.4, simple_shear_ratio=0.65)
    >>> round(clay.extension_ratio, 3)
    0.39
    """

    shear_modulus_ratio: float
    failure_strain_compression: float
    failure_strain_extension: float
    failure_strain_simple_shear: float
    passive_ratio: float
    simple_shear_ratio: float
    compression_ratio: float = 0.99
    mobilisation: float = 0.7

    def __post_init__(self) -> None:
        where = "NgiAdp"
        _finite(where, {f.name: getattr(self, f.name) for f in dataclasses.fields(self)})
        if not self.shear_modulus_ratio > 0:
            raise ModelError(f"{where}: shear_modulus_ratio = G_ur / s_u^A must be > 0, got {self.shear_modulus_ratio}")
        if not 0 < self.passive_ratio <= 1:
            raise ModelError(f"{where}: passive_ratio = s_u^P / s_u^A must lie in (0, 1], got {self.passive_ratio}")
        if not self.simple_shear_ratio > 0:
            raise ModelError(f"{where}: simple_shear_ratio = s_u^DSS / s_u^A must be > 0, got {self.simple_shear_ratio}")
        r = self.passive_ratio
        least = (1 - r + (1 + r) * math.sqrt(3) / 2) / 2
        if not least <= self.compression_ratio < 1:
            raise ModelError(f"{where}: compression_ratio must lie in [{least:.4f}, 1) for passive_ratio = {r}, "
                             f"got {self.compression_ratio}")
        if not -self.extension_ratio < self.mobilisation < self.compression_ratio:
            raise ModelError(f"{where}: mobilisation = tau_0 / s_u^A must lie in ({-self.extension_ratio:.4g}, "
                             f"{self.compression_ratio}), got {self.mobilisation}")
        for name, ratio in (("compression", self.compression_ratio), ("extension", self.extension_ratio),
                            ("simple_shear", self.simple_shear_ratio)):
            strain, elastic = getattr(self, f"failure_strain_{name}"), ratio / self.shear_modulus_ratio
            if not strain > elastic:
                raise ModelError(f"{where}: failure_strain_{name} must exceed its elastic part s_u / G_ur = "
                                 f"{elastic:.4g}, got {strain}")

    @property
    def extension_ratio(self) -> float:
        """The strength in triaxial extension over s_u^A that the model gives [-]."""
        return self.compression_ratio - 1 + self.passive_ratio

    def _raw(self) -> dict[str, Any]:
        return {f.name: float(getattr(self, f.name)) for f in dataclasses.fields(self)}

@_strict
@dataclasses.dataclass(frozen=True)
class Viscosity:
    """The creep of the viscid Sekiguchi-Ohta model, given to
    :class:`SekiguchiOhta`.

    The volumetric creep rate is reference_rate (p_eq / p_p)^((lambda* - kappa*) / alpha_star), over the
    ``duration`` of the plastic phases and the time of the consolidation and fully coupled ones. The
    normally consolidated clay under a constant stress creeps by alpha_star ln(1 + reference_rate t /
    alpha_star).

    Attributes
    ----------
    alpha_star : float
        Coefficient of secondary compression, d eps_v / d ln t [-], in (0, lambda_star - kappa_star).
    reference_rate : float
        Volumetric strain rate of the normally consolidated clay [1/s], > 0: alpha_star / t_c, t_c the
        time of the end of the primary consolidation.

    Examples
    --------
    >>> from grain import geo
    >>> day = 86400.0
    >>> geo.Viscosity(alpha_star=0.004, reference_rate=0.004 / day).alpha_star
    0.004
    """

    alpha_star: float
    reference_rate: float

    def __post_init__(self) -> None:
        for name in ("alpha_star", "reference_rate"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0):
                raise ModelError(f"Viscosity: {name} must be > 0, got {getattr(self, name)}")

    def _raw(self) -> dict[str, Any]:
        return {"alpha_star": float(self.alpha_star), "reference_rate": float(self.reference_rate)}

@_strict
@dataclasses.dataclass(frozen=True)
class SekiguchiOhta:
    """The parameters of the Sekiguchi-Ohta model, inviscid, or viscid with
    ``viscosity``.

    A clay whose yield surface is centred on its K0 consolidation along y: p' exp(eta* / M) = p_p, eta*
    the distance of the stress ratio s / p' to that of K0nc. The bulk modulus is p' / kappa_star; the
    volumetric strain is -lambda_star ln(p') in normally consolidated loading. Failure is the critical
    state, q = M p' in triaxial compression and extension: the material takes neither cohesion nor
    friction angle.

    Attributes
    ----------
    lambda_star : float
        Modified compression index lambda* = lambda / (1 + e), > kappa_star.
    kappa_star : float
        Modified swelling index kappa* = kappa / (1 + e), > 0.
    M : float
        Slope of the critical state line, in (0, 3); from the friction angle: 6 sin(phi) / (3 - sin(phi)).
    nu_ur : float
        Unloading-reloading Poisson's ratio, in [0, 0.5).
    K0_nc : float or None
        K0 of the consolidation, in (0, 1], its stress ratio 3 (1 - K0_nc) / (1 + 2 K0_nc) below M; None:
        1 - 3 M / (6 + M).
    viscosity : Viscosity or None
        The creep of the viscid version; None: inviscid. A creeping soil starts from a K0 procedure, its
        preconsolidation given by ``OCR`` or ``POP``.

    Examples
    --------
    >>> from grain import geo
    >>> geo.SekiguchiOhta(lambda_star=0.1, kappa_star=0.02, M=1.2, K0_nc=0.55).nu_ur
    0.15
    """

    lambda_star: float
    kappa_star: float
    M: float  # noqa: N815
    nu_ur: float = 0.15
    K0_nc: float | None = None  # noqa: N815
    viscosity: Viscosity | None = None

    def __post_init__(self) -> None:
        where = "SekiguchiOhta"
        if not self.kappa_star > 0:
            raise ModelError(f"{where}: kappa_star must be > 0, got {self.kappa_star}")
        if not self.lambda_star > self.kappa_star:
            raise ModelError(f"{where}: lambda_star must exceed kappa_star = {self.kappa_star}, "
                             f"got {self.lambda_star}")
        if not 0 < self.M < 3:
            raise ModelError(f"{where}: M must lie in (0, 3) (3: a friction angle of 90 degrees), got {self.M}")
        if not 0 <= self.nu_ur < 0.5:
            raise ModelError(f"{where}: nu_ur must lie in [0, 0.5), got {self.nu_ur}")
        if self.K0_nc is not None:
            if not 0 < self.K0_nc <= 1:
                raise ModelError(f"{where}: K0_nc must lie in (0, 1], got {self.K0_nc}")
            ratio = 3 * (1 - self.K0_nc) / (1 + 2 * self.K0_nc)
            if not ratio < self.M:
                raise ModelError(f"{where}: the K0_nc state is at failure, 3 (1 - K0_nc) / (1 + 2 K0_nc) = "
                                 f"{ratio:.4g} must be below M = {self.M}")
        if self.viscosity is not None:
            if not isinstance(self.viscosity, Viscosity):
                raise ModelError(f"{where}: viscosity is a Viscosity, got {self.viscosity!r}")
            if not self.viscosity.alpha_star < self.lambda_star - self.kappa_star:
                raise ModelError(f"{where}: viscosity.alpha_star must be below lambda_star - kappa_star = "
                                 f"{self.lambda_star - self.kappa_star}, got {self.viscosity.alpha_star}")

    def _raw(self) -> dict[str, Any]:
        return {"lambda_star": float(self.lambda_star), "kappa_star": float(self.kappa_star), "M": float(self.M),
                "nu_ur": float(self.nu_ur), "K0_nc": self.K0_nc,
                "viscosity": None if self.viscosity is None else self.viscosity._raw()}

@_strict
@dataclasses.dataclass(frozen=True)
class Pm4Sand:
    """The parameters of the PM4Sand model, version 3.3: a sand under
    cyclic undrained loading, its liquefaction and its strains after it, in plane strain.

    Three parameters are calibrated for a soil; the others keep the values of the report, ``None``
    standing for a formula of the report. :func:`grain.liquefaction.pm4sand_of_blow_count` gives the
    three of them from a penetration test, :func:`grain.liquefaction.strength_curve` the cyclic
    strength that results.

    Attributes
    ----------
    relative_density : float
        Apparent relative density D_R at the start [-], in (0, 1.2): sqrt((N1)60 / 46).
    shear_coefficient : float
        G_0 [-], > 0: the shear modulus is G_0 p_A sqrt(p / p_A) at small strains; 167 sqrt((N1)60 + 2.5).
    contraction_rate : float
        h_p0 [-], > 0: the larger, the more cycles to liquefaction. Set last, on the cyclic strength.
    p_A : float
        Atmospheric pressure [Pa].
    h_0 : float or None
        Ratio of the plastic to the elastic modulus; None: (0.25 + D_R) / 2, at least 0.3.
    e_max, e_min : float
        Void ratios of the loosest and of the densest states, 0 < e_min < e_max.
    n_b, n_d : float
        Exponents of the bounding and of the dilatancy surfaces, >= 0.
    A_d0 : float or None
        Dilatancy parameter; None: Bolton's relation.
    z_max : float or None
        Largest fabric; None: 0.7 exp(-6.1 xi_R0), at most 20.
    c_z : float
        Rate of growth of the fabric, > 0.
    C_eps : float or None
        Rate of accumulation of the strains after liquefaction, >= 0; None: 0.5 below D_R = 0.55, 0.2
        above 0.75, linear between.
    phi_cv : float
        Friction angle of the critical state [rad].
    nu : float
        Poisson's ratio, in [0, 0.5).
    C_GD : float
        Largest reduction of the shear modulus by the fabric, >= 1.
    C_DR : float or None
        Reduction of the dilatancy of the rotated surface, > 0; None: 5 + 25 (D_R - 0.35), at most 10.
    C_Kaf : float or None
        Effect of a static shear stress, >= 0; None: 5 + 220 (D_R - 0.26)^3, from 4 to 35.
    Q, R : float
        Parameters of the critical state line (Bolton), > 0.
    m : float
        Size of the elastic domain, a stress ratio in (0, 0.1).
    C_D : float
        Range over which the contraction fades near the dilatancy surface, > 0. The report's equations,
        0.1, build the pore pressure up some 15 % faster than its FLAC examples; 0.16 makes up for it
        (Chen & Arduino, PEER 2021/02).

    Examples
    --------
    >>> from grain import geo
    >>> loose = geo.Pm4Sand(relative_density=0.35, shear_coefficient=477, contraction_rate=0.52)
    >>> loose.nu
    0.3
    """

    relative_density: float
    shear_coefficient: float
    contraction_rate: float
    p_A: float = 101.3e3  # noqa: N815
    h_0: float | None = None
    e_max: float = 0.8
    e_min: float = 0.5
    n_b: float = 0.5
    n_d: float = 0.1
    A_d0: float | None = None  # noqa: N815
    z_max: float | None = None
    c_z: float = 250.0
    C_eps: float | None = None  # noqa: N815
    phi_cv: float = math.radians(33)
    nu: float = 0.3
    C_GD: float = 2.0  # noqa: N815
    C_DR: float | None = None  # noqa: N815
    C_Kaf: float | None = None  # noqa: N815
    Q: float = 10.0  # noqa: N815
    R: float = 1.5  # noqa: N815
    m: float = 0.01
    C_D: float = 0.1  # noqa: N815

    def __post_init__(self) -> None:
        where = "Pm4Sand"
        _finite(where, {f.name: getattr(self, f.name) for f in dataclasses.fields(self)})
        if not 0 < self.relative_density < 1.2:
            raise ModelError(f"{where}: relative_density must lie in (0, 1.2), got {self.relative_density}")
        for name in ("shear_coefficient", "contraction_rate", "p_A", "h_0", "A_d0", "z_max", "c_z", "C_DR", "Q", "R", "C_D"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                raise ModelError(f"{where}: {name} must be > 0, got {value}")
        for name in ("n_b", "n_d", "C_eps", "C_Kaf"):
            value = getattr(self, name)
            if value is not None and not value >= 0:
                raise ModelError(f"{where}: {name} must be >= 0, got {value}")
        if not 0 < self.e_min < self.e_max:
            raise ModelError(f"{where}: 0 < e_min < e_max, got {self.e_min} and {self.e_max}")
        if not 0 < self.phi_cv < math.pi / 2:
            raise ModelError(f"{where}: phi_cv must lie in (0, pi/2) [rad], got {self.phi_cv} (degrees? use math.radians)")
        if not 0 <= self.nu < 0.5:
            raise ModelError(f"{where}: nu must lie in [0, 0.5), got {self.nu}")
        if not self.C_GD >= 1:
            raise ModelError(f"{where}: C_GD must be >= 1, got {self.C_GD}")
        if not 0 < self.m < 0.1:
            raise ModelError(f"{where}: m must lie in (0, 0.1), got {self.m}")

    def _raw(self) -> dict[str, Any]:
        names = {"relative_density": "D_R", "shear_coefficient": "G_0", "contraction_rate": "h_p0"}
        return {names.get(f.name, f.name): getattr(self, f.name) for f in dataclasses.fields(self)}

    @classmethod
    def _of_raw(cls, raw: Mapping[str, Any]) -> Pm4Sand:
        names = {"D_R": "relative_density", "G_0": "shear_coefficient", "h_p0": "contraction_rate"}
        return cls(**{names.get(name, name): value for name, value in raw.items()})

@_strict
@dataclasses.dataclass(frozen=True)
class Pm4Silt:
    """The parameters of the PM4Silt model, version 1: a clay or a plastic
    silt of given undrained strength under an earthquake, in plane strain.

    The strength is that of the critical state, ``strength`` or ``strength_ratio``; the two others to
    calibrate are the modulus and the contraction rate, which
    :func:`grain.liquefaction.contraction_rate` sets on the cyclic strength. The law gives neither the
    consolidation settlement nor the strength it brings.

    Attributes
    ----------
    shear_coefficient : float
        G_0 [-], > 0: the shear modulus is G_0 p_A (p / p_A)^n_G at small strains and small stress ratios.
    contraction_rate : float
        h_p0 [-], > 0: the larger, the more cycles to failure. Set last, on the cyclic strength.
    strength : float or None
        Undrained strength s_u at critical state, at the rate of the earthquake [Pa], > 0.
    strength_ratio : float or None
        The same over the vertical effective stress in place where the law starts [-], > 0; one of the
        two is given.
    strength_reduction : float
        F_su, in (0, 1]: the strength is multiplied by it, after the earthquake.
    p_A : float
        Atmospheric pressure [Pa].
    n_G : float
        Exponent of the shear modulus with the pressure, in [0, 1].
    h_0 : float
        Ratio of the plastic to the elastic modulus, > 0.
    void_ratio : float
        Void ratio in place e_0, > 0.
    lambda_ : float
        Slope of the critical state line with the natural logarithm, > 0.
    phi_cv : float
        Friction angle of the critical state [rad], below 60 degrees.
    n_b_wet : float
        Exponent of the bounding surface of a soil loose of critical, in [0.01, 1]: the lower, the higher the
        peak above s_u.
    n_b_dry, n_d : float
        Exponents of the bounding surface of a soil dense of critical, > 0, and of the dilatancy surface, >= 0.
    A_d0 : float
        Dilatancy parameter, > 0.
    largest_pressure_ratio : float or None
        r_u,max, on the mean pressure, in [0, 1); None: from the strength.
    z_max : float or None
        Largest fabric, > 0; None: 40 s_u / sigma'_v, from 10 to 20.
    c_z : float
        Rate of growth of the fabric, > 0.
    C_eps : float or None
        Rate of accumulation of the strains, >= 0; None: 0.5 + 1.2 (s_u / sigma'_v - 0.25), from 0.5 to 1.3.
    C_GD : float
        Largest reduction of the shear modulus by the fabric, >= 1.
    C_Kaf : float
        Effect of a static shear stress, >= 0.
    nu : float
        Poisson's ratio, in [0, 0.5).
    m : float
        Size of the elastic domain, a stress ratio in (0, 0.1).

    Examples
    --------
    >>> from grain import geo
    >>> silt = geo.Pm4Silt(strength_ratio=0.25, shear_coefficient=588, contraction_rate=20)
    >>> silt.nu
    0.3
    """

    shear_coefficient: float
    contraction_rate: float
    strength: float | None = None
    strength_ratio: float | None = None
    strength_reduction: float = 1.0
    p_A: float = 101.3e3  # noqa: N815
    n_G: float = 0.75  # noqa: N815
    h_0: float = 0.5
    void_ratio: float = 0.9
    lambda_: float = 0.06
    phi_cv: float = math.radians(32)
    n_b_wet: float = 0.8
    n_b_dry: float = 0.5
    n_d: float = 0.3
    A_d0: float = 0.8  # noqa: N815
    largest_pressure_ratio: float | None = None
    z_max: float | None = None
    c_z: float = 100.0
    C_eps: float | None = None  # noqa: N815
    C_GD: float = 3.0  # noqa: N815
    C_Kaf: float = 4.0  # noqa: N815
    nu: float = 0.3
    m: float = 0.01

    def __post_init__(self) -> None:
        where = "Pm4Silt"
        _finite(where, {f.name: getattr(self, f.name) for f in dataclasses.fields(self)})
        if (self.strength is None) == (self.strength_ratio is None):
            raise ModelError(f"{where}: give either strength or strength_ratio")
        for name in ("shear_coefficient", "contraction_rate", "strength", "strength_ratio", "p_A", "h_0", "void_ratio",
                     "lambda_", "n_b_dry", "A_d0", "z_max", "c_z"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                raise ModelError(f"{where}: {name} must be > 0, got {value}")
        for name in ("n_d", "C_eps", "C_Kaf"):
            value = getattr(self, name)
            if value is not None and not value >= 0:
                raise ModelError(f"{where}: {name} must be >= 0, got {value}")
        if not 0 < self.strength_reduction <= 1:
            raise ModelError(f"{where}: strength_reduction must lie in (0, 1], got {self.strength_reduction}")
        if not 0 <= self.n_G <= 1:
            raise ModelError(f"{where}: n_G must lie in [0, 1], got {self.n_G}")
        if not 0.01 <= self.n_b_wet <= 1:
            raise ModelError(f"{where}: n_b_wet must lie in [0.01, 1], got {self.n_b_wet}")
        if not 0 < self.phi_cv < math.pi / 3:
            raise ModelError(f"{where}: phi_cv must lie in (0, pi/3) [rad], got {self.phi_cv} (degrees? use math.radians)")
        if self.largest_pressure_ratio is not None and not 0 <= self.largest_pressure_ratio < 1:
            raise ModelError(f"{where}: largest_pressure_ratio must lie in [0, 1), got {self.largest_pressure_ratio}")
        if not 0 <= self.nu < 0.5:
            raise ModelError(f"{where}: nu must lie in [0, 0.5), got {self.nu}")
        if not self.C_GD >= 1:
            raise ModelError(f"{where}: C_GD must be >= 1, got {self.C_GD}")
        if not 0 < self.m < 0.1:
            raise ModelError(f"{where}: m must lie in (0, 0.1), got {self.m}")

    def _raw(self) -> dict[str, Any]:
        return {_PM4SILT_RAW.get(f.name, f.name): getattr(self, f.name) for f in dataclasses.fields(self)}

_PM4SILT_RAW = {"shear_coefficient": "G_0", "contraction_rate": "h_p0", "strength": "s_u", "strength_ratio": "s_u_ratio",
                "strength_reduction": "F_su", "void_ratio": "e_0", "lambda_": "lambda", "largest_pressure_ratio": "r_u_max"}

class StrengthGrowth(Choice):
    """How the compressive strength of a :class:`Concrete` grows with its age."""

    CEB_FIP = "ceb_fip"
    J1 = "j1"
    J2 = "j2"
    J3 = "j3"

@_strict
@dataclasses.dataclass(frozen=True)
class ConcreteAging:
    """The growth of the stiffness and of the strength of a :class:`Concrete` with its age.

    Attributes
    ----------
    modulus_ratio : float
        E at one day over E at the end of the hydration, in (0, 1].
    strength_ratio : float
        f_c at one day over f_c at the end of the hydration, in (0, 1]; ``CEB_FIP`` only.
    strength_growth : StrengthGrowth
        ``CEB_FIP`` (default) or a class of young sprayed concrete, whose strength is followed for 24 h.
    hydration_time : float
        Age from which E and f_c no longer change [s], > 1 day (default 28 days).
    peak_strains : (float, float, float)
        Plastic strain at the peak in uniaxial compression at 1 h, 8 h and 24 h [-], not increasing.

    Examples
    --------
    >>> from grain import geo
    >>> geo.ConcreteAging(modulus_ratio=0.6, strength_growth=geo.StrengthGrowth.J2).strength_growth.value
    'j2'
    """

    modulus_ratio: float = 1.0
    strength_ratio: float = 1.0
    strength_growth: StrengthGrowth = StrengthGrowth.CEB_FIP
    hydration_time: float = 28 * 86400.0
    peak_strains: tuple[float, float, float] = (1e-3, 1e-3, 1e-3)

    def __post_init__(self) -> None:
        where = "ConcreteAging"
        object.__setattr__(self, "strength_growth", coerce(StrengthGrowth, self.strength_growth, f"{where}.strength_growth"))
        strains = tuple(float(e) for e in self.peak_strains)
        object.__setattr__(self, "peak_strains", strains)
        if len(strains) != 3 or not strains[0] >= strains[1] >= strains[2] > 0:
            raise ModelError(f"{where}: peak_strains are three strains > 0, at 1 h, 8 h and 24 h, that do not grow, got {strains}")
        for name in ("modulus_ratio", "strength_ratio"):
            if not 0 < getattr(self, name) <= 1:
                raise ModelError(f"{where}: {name} must lie in (0, 1], got {getattr(self, name)}")
        if not (math.isfinite(self.hydration_time) and self.hydration_time > 86400):
            raise ModelError(f"{where}: hydration_time must exceed one day [s], got {self.hydration_time}")

@_strict
@dataclasses.dataclass(frozen=True)
class ConcreteCreep:
    """The creep of a :class:`Concrete`: under a stress applied at the age t_0, the creep strain is
    ``factor`` (t - t_0) / (t + ``half_time``) times the elastic strain, more above 45 % of f_c.

    Attributes
    ----------
    factor : float
        Ratio phi_cr of the last creep strain to the elastic strain [-], > 0.
    half_time : float
        Time at which half of it has come [s], > 0.

    Examples
    --------
    >>> from grain import geo
    >>> geo.ConcreteCreep(factor=2.6, half_time=1.5 * 86400).factor
    2.6
    """

    factor: float
    half_time: float

    def __post_init__(self) -> None:
        _positive("ConcreteCreep", {"factor": self.factor, "half_time": self.half_time})

@_strict
@dataclasses.dataclass(frozen=True)
class ConcreteShrinkage:
    """The shrinkage of a :class:`Concrete`: a shortening ``strain`` t / (t + ``half_time``) at the age t.

    Attributes
    ----------
    strain : float
        Last shortening, positive [-], > 0.
    half_time : float
        Age at which half of it has come [s], > 0.

    Examples
    --------
    >>> from grain import geo
    >>> geo.ConcreteShrinkage(strain=5e-4, half_time=45 * 86400).strain
    0.0005
    """

    strain: float
    half_time: float

    def __post_init__(self) -> None:
        _positive("ConcreteShrinkage", {"strain": self.strain, "half_time": self.half_time})

@_strict
@dataclasses.dataclass(frozen=True)
class Concrete:
    """The parameters of the Concrete model: concrete or sprayed concrete
    whose compression hardens to f_c then softens, whose tension cracks, and which ages, creeps and shrinks.

    The softening follows the fracture energies over a length drawn from the size of each element, so that
    the energy spent does not depend on the mesh.

    Attributes
    ----------
    E : float
        Young's modulus at the end of the hydration (28 days) [Pa], > 0.
    compressive_strength, tensile_strength : float
        Uniaxial strengths f_c and f_t at the same age [Pa], > 0; f_t grows in proportion to f_c.
    compressive_energy, tensile_energy : float
        Fracture energies G_c and G_t at the same age [N/m], > 0.
    nu : float
        Poisson's ratio, in [0, 0.5).
    first_yield_ratio : float
        Stress of the first yield over f_c, in (0, 1].
    failure_ratio, residual_ratio : float
        Strengths at the end of the softening and at last over f_c, 0 <= residual <= failure <= 1; below
        0.05 the calculation keeps 0.05.
    residual_tension_ratio : float
        Tensile strength at last over f_t, in [0, 1].
    friction_angle : float
        Friction angle phi_max at the peak [rad] (default 40 degrees).
    psi : float
        Dilatancy angle [rad], in [0, friction_angle].
    confinement_factor : float
        Growth a of the strain at the peak with the confinement, >= 0.
    aging : ConcreteAging
        Growth of E and f_c with the age, and strains at the peak; default: none, 0.1 %.
    creep : ConcreteCreep or None
        The creep; None: none.
    shrinkage : ConcreteShrinkage or None
        The shrinkage; None: none.
    compression_factor, tension_factor : float
        Partial factors that divide f_c and G_c, f_t and G_t, >= 1.
    initial_age : float
        Age when the concrete is placed [s], >= 0.
    equivalent_length : float or None
        Length over which the fracture energies are spread [m], > 0; None: from the size of each element.

    Examples
    --------
    >>> from grain import geo
    >>> shotcrete = geo.Concrete(E=30e9, compressive_strength=30e6, tensile_strength=3e6, compressive_energy=50e3,
    ...                          tensile_energy=100, aging=geo.ConcreteAging(modulus_ratio=0.6, strength_ratio=0.4))
    >>> shotcrete.nu
    0.2
    """

    E: float  # noqa: N815
    compressive_strength: float
    tensile_strength: float
    compressive_energy: float
    tensile_energy: float
    nu: float = 0.2
    first_yield_ratio: float = 0.15
    failure_ratio: float = 0.1
    residual_ratio: float = 0.1
    residual_tension_ratio: float = 0.0
    friction_angle: float = math.radians(40)
    psi: float = 0.0
    confinement_factor: float = 18.0
    aging: ConcreteAging = ConcreteAging()
    creep: ConcreteCreep | None = None
    shrinkage: ConcreteShrinkage | None = None
    compression_factor: float = 1.0
    tension_factor: float = 1.0
    initial_age: float = 0.0
    equivalent_length: float | None = None

    def __post_init__(self) -> None:
        where = "Concrete"
        for name, kind in (("aging", ConcreteAging), ("creep", ConcreteCreep), ("shrinkage", ConcreteShrinkage)):
            value = getattr(self, name)
            if not isinstance(value, kind) and (value is not None or name == "aging"):
                raise ModelError(f"{where}: {name} is a {kind.__name__}, got {value!r}")
        _positive(where, {name: getattr(self, name) for name in (
            "E", "compressive_strength", "tensile_strength", "compressive_energy", "tensile_energy")})
        if self.equivalent_length is not None:
            _positive(where, {"equivalent_length": self.equivalent_length})
        if not self.tensile_strength < self.compressive_strength:
            raise ModelError(f"{where}: tensile_strength must be below compressive_strength, got {self.tensile_strength}")
        if not 0 <= self.nu < 0.5:
            raise ModelError(f"{where}: nu must lie in [0, 0.5), got {self.nu}")
        if not 0 < self.friction_angle < math.pi / 2:
            raise ModelError(f"{where}: friction_angle must lie in (0, pi/2) [rad], got {self.friction_angle} (degrees? use math.radians)")
        if not 0 <= self.psi <= self.friction_angle:
            raise ModelError(f"{where}: psi must lie in [0, friction_angle] [rad], got {self.psi}")
        if not 0 < self.first_yield_ratio <= 1:
            raise ModelError(f"{where}: first_yield_ratio must lie in (0, 1], got {self.first_yield_ratio}")
        if not 0 <= self.residual_ratio <= self.failure_ratio <= 1:
            raise ModelError(f"{where}: 0 <= residual_ratio <= failure_ratio <= 1 is needed, got {self.residual_ratio} "
                             f"and {self.failure_ratio}")
        if not 0 <= self.residual_tension_ratio <= 1:
            raise ModelError(f"{where}: residual_tension_ratio must lie in [0, 1], got {self.residual_tension_ratio}")
        for name in ("confinement_factor", "initial_age"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) >= 0):
                raise ModelError(f"{where}: {name} must be >= 0, got {getattr(self, name)}")
        for name in ("compression_factor", "tension_factor"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) >= 1):
                raise ModelError(f"{where}: {name} must be >= 1, got {getattr(self, name)}")

    def _raw(self) -> dict[str, Any]:
        raw = {kernel: getattr(self, name) for name, kernel in _CONCRETE_RAW.items()}
        one, eight, day = self.aging.peak_strains
        creep, shrinkage = self.creep, self.shrinkage
        return raw | {"eps_cp_1h": one, "eps_cp_8h": eight, "eps_cp_24h": day, "t_hydr": self.aging.hydration_time,
                      "E_ratio": self.aging.modulus_ratio, "f_c_ratio": self.aging.strength_ratio,
                      "strength": self.aging.strength_growth.value,
                      "phi_cr": creep.factor if creep else 0.0, "t50_cr": creep.half_time if creep else 0.0,
                      "eps_shr": shrinkage.strain if shrinkage else 0.0, "t50_shr": shrinkage.half_time if shrinkage else 0.0}

_CONCRETE_RAW = {"E": "E_28", "nu": "nu", "compressive_strength": "f_c28", "tensile_strength": "f_t28",
                 "compressive_energy": "G_c28", "tensile_energy": "G_t28", "first_yield_ratio": "f_c0n",
                 "failure_ratio": "f_cfn", "residual_ratio": "f_cun", "residual_tension_ratio": "f_tun",
                 "friction_angle": "phi_max", "psi": "psi", "confinement_factor": "a", "compression_factor": "gamma_fc",
                 "tension_factor": "gamma_ft", "initial_age": "initial_age", "equivalent_length": "L_eq"}

@_strict
@dataclasses.dataclass(frozen=True)
class NorSand:
    """The parameters of the NorSand model: a sand of any density by its
    state parameter, dense and dilatant or loose and liquefied by a monotonic undrained loading.

    The critical state line is e_c = Gamma - lambda ln(p / 1 kPa), natural logarithm; the state parameter
    psi = e - e_c is negative for a dense sand, positive for a loose one.

    Attributes
    ----------
    Gamma : float
        Critical void ratio at p = 1 kPa [-], > 0.
    lambda_ : float
        Slope of the critical state line with the natural logarithm [-], > 0 (that with log10 over 2.303).
    G_ref : float
        Shear modulus at the pressure ``p_ref`` [Pa]: G = G_ref (p / p_ref)^n_G.
    H_0 : float
        Hardening modulus H = H_0 - H_psi psi [-], fitted on triaxial tests; H > 0 at the start.
    state_parameter : float
        psi at the start [-], the same in the whole soil.
    M_tc : float
        Critical stress ratio q / p in triaxial compression [-], in (0, 3): 6 sin(phi) / (3 - sin(phi)).
    N : float
        Volumetric coupling of the stress-dilatancy relation [-], in [0, 1).
    chi_tc : float
        Largest dilatancy over the state parameter in triaxial compression [-], > 0.
    H_psi : float
        Variation of the hardening modulus with the state parameter [-].
    p_ref : float
        Pressure of ``G_ref`` [Pa], > 0.
    n_G : float
        Exponent of the shear modulus with the pressure [-], in [0, 1].
    nu : float
        Poisson's ratio, in [0, 0.5).
    R : float
        Overconsolidation [-], >= 1: the size of the yield surface over that of the one through the
        stress in place.
    cap_softening : bool
        The yield surface follows the mean pressure at constant volume, the softening of loose sands in
        undrained tests; for undrained loading only.

    Examples
    --------
    >>> from grain import geo
    >>> loose = geo.NorSand(Gamma=0.86, lambda_=0.022, G_ref=55e6, H_0=140, state_parameter=0.076)
    >>> loose.chi_tc
    4.0
    """

    Gamma: float  # noqa: N815
    lambda_: float
    G_ref: float  # noqa: N815
    H_0: float  # noqa: N815
    state_parameter: float
    M_tc: float = 1.25  # noqa: N815
    N: float = 0.3  # noqa: N815
    chi_tc: float = 4.0
    H_psi: float = 0.0  # noqa: N815
    p_ref: float = 100e3
    n_G: float = 0.5  # noqa: N815
    nu: float = 0.2
    R: float = 1.0  # noqa: N815
    cap_softening: bool = False

    def __post_init__(self) -> None:
        where = "NorSand"
        _finite(where, {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.name != "cap_softening"})
        for name in ("Gamma", "lambda_", "G_ref", "chi_tc", "p_ref"):
            if not getattr(self, name) > 0:
                raise ModelError(f"{where}: {name} must be > 0, got {getattr(self, name)}")
        if not 0 < self.M_tc < 3:
            raise ModelError(f"{where}: M_tc must lie in (0, 3), got {self.M_tc}")
        if not 0 <= self.N < 1:
            raise ModelError(f"{where}: N must lie in [0, 1), got {self.N}")
        if not self.lambda_ * self.chi_tc < self.M_tc:
            raise ModelError(f"{where}: lambda_ chi_tc must stay below M_tc, got {self.lambda_ * self.chi_tc} and {self.M_tc}")
        if not self.H_0 - self.H_psi * self.state_parameter > 0:
            raise ModelError(f"{where}: the hardening modulus H_0 - H_psi state_parameter must be > 0")
        if not 0 <= self.n_G <= 1:
            raise ModelError(f"{where}: n_G must lie in [0, 1], got {self.n_G}")
        if not 0 <= self.nu < 0.5:
            raise ModelError(f"{where}: nu must lie in [0, 0.5), got {self.nu}")
        if not self.R >= 1:
            raise ModelError(f"{where}: R must be >= 1, got {self.R}")

    def _raw(self) -> dict[str, Any]:
        names = {"lambda_": "lambda", "state_parameter": "psi_0"}
        return {names.get(f.name, f.name): getattr(self, f.name) for f in dataclasses.fields(self)}

@_strict
@dataclasses.dataclass(frozen=True)
class SanisandMs:
    """The parameters of SANISAND-MS: a sand under a large number of drained
    cycles, whose ratcheting slows down as the memory surface of the past loading grows.

    The names are those of Liu, Abell, Diambra & Pisano (2019) but ``void_ratio``. The critical state line is
    e_c = e_0 - lambda_c (p / p_atm)^xi.

    Attributes
    ----------
    G_0 : float
        Shear modulus coefficient [-], > 0: G = G_0 p_atm (2.97 - e)^2 / (1 + e) sqrt(p / p_atm).
    lambda_c, e_0, xi : float
        The critical state line [-]: its slope, its void ratio at p = 0, its exponent.
    h_0, c_h : float
        The plastic modulus and its variation with the void ratio [-].
    n_b : float
        Effect of the state parameter on the peak strength [-], >= 0.
    A_0, n_d : float
        The dilatancy and the effect of the state parameter on it [-], >= 0.
    mu_0 : float
        Ratcheting parameter [-], >= 0: the larger, the smaller the strain accumulated by the cycles; fitted
        on a drained cyclic triaxial test. 0: the memory does not stiffen the sand.
    void_ratio : float
        Void ratio in place [-]; the strains change it.
    M : float
        Critical stress ratio q / p in triaxial compression [-], in (0, 3).
    c : float
        Strength in extension over that in compression [-], in [0.7, 1].
    nu : float
        Poisson's ratio, in [0, 0.5).
    m : float
        Opening of the yield surface [-], in (0, 0.1].
    zeta : float
        Shrinkage of the memory surface when the sand dilates [-], > 0: the smaller, the faster.
    beta : float
        Contraction after a reversal that follows a dilation [-], >= 0; for undrained loading mostly.
    p_atm : float
        Atmospheric pressure of the formulas [Pa].

    References
    ----------
    H. Y. Liu, J. A. Abell, A. Diambra, F. Pisano (2019). Modelling the cyclic ratcheting of sands through
    memory-enhanced bounding surface plasticity. Geotechnique 69(9), 783-800.

    Examples
    --------
    >>> from grain import geo
    >>> quartz = geo.SanisandMs(G_0=110, lambda_c=0.049, e_0=0.845, xi=0.27, h_0=5.95, c_h=1.01, n_b=2.0,
    ...                         A_0=1.06, n_d=1.17, mu_0=260, void_ratio=0.684, M=1.27, beta=1.0)
    >>> quartz.critical_void_ratio(200e3) > quartz.void_ratio  # dense: it dilates
    True
    """

    G_0: float  # noqa: N815
    lambda_c: float
    e_0: float
    xi: float
    h_0: float
    c_h: float
    n_b: float
    A_0: float  # noqa: N815
    n_d: float
    mu_0: float
    void_ratio: float
    M: float = 1.25  # noqa: N815
    c: float = 0.712
    nu: float = 0.05
    m: float = 0.01
    zeta: float = 5e-4
    beta: float = 0.0
    p_atm: float = 101.3e3

    def __post_init__(self) -> None:
        where = "SanisandMs"
        _finite(where, {f.name: getattr(self, f.name) for f in dataclasses.fields(self)})
        for name in ("G_0", "xi", "h_0", "zeta", "p_atm"):
            if not getattr(self, name) > 0:
                raise ModelError(f"{where}: {name} must be > 0, got {getattr(self, name)}")
        for name in ("lambda_c", "n_b", "A_0", "n_d", "mu_0", "beta"):
            if not getattr(self, name) >= 0:
                raise ModelError(f"{where}: {name} must be >= 0, got {getattr(self, name)}")
        if not 0 < self.M < 3:
            raise ModelError(f"{where}: M must lie in (0, 3), got {self.M}")
        if not 0.7 <= self.c <= 1:
            raise ModelError(f"{where}: c must lie in [0.7, 1], got {self.c}")
        if not 0 <= self.nu < 0.5:
            raise ModelError(f"{where}: nu must lie in [0, 0.5), got {self.nu}")
        if not 0 < self.void_ratio < 2:
            raise ModelError(f"{where}: void_ratio must lie in (0, 2), got {self.void_ratio}")
        if not 0 < self.m <= 0.1:
            raise ModelError(f"{where}: m must lie in (0, 0.1], got {self.m}")
        if not self.c_h * self.void_ratio < 1:
            raise ModelError(f"{where}: c_h void_ratio must stay below 1, got {self.c_h * self.void_ratio}")

    def critical_void_ratio(self, pressure: float) -> float:
        """The void ratio of the critical state e_c = e_0 - lambda_c (p / p_atm)^xi.

        Parameters
        ----------
        pressure : float
            Mean effective stress p [Pa], > 0, compression positive.

        Returns
        -------
        float
            e_c [-]: a sand below it is dense and dilates, above it is loose and contracts.

        Examples
        --------
        >>> from grain import geo
        >>> sand = geo.SanisandMs(G_0=110, lambda_c=0.049, e_0=0.845, xi=0.27, h_0=5.95, c_h=1.01, n_b=2.0,
        ...                       A_0=1.06, n_d=1.17, mu_0=260, void_ratio=0.684)
        >>> round(sand.critical_void_ratio(101.3e3), 3)
        0.796
        """
        if not pressure > 0:
            raise ModelError(f"SanisandMs: pressure must be > 0 [Pa], got {pressure}")
        return self.e_0 - self.lambda_c * float((pressure / self.p_atm) ** self.xi)

    def _raw(self) -> dict[str, Any]:
        return {"e_in" if f.name == "void_ratio" else f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

class StrainMobilisation(Choice):
    """The intergranular strain of a hypoplastic soil in place.

    Examples
    --------
    >>> from grain import geo
    >>> geo.StrainMobilisation("vertical").name
    'VERTICAL'
    """

    NONE = "none"
    ISOTROPIC = "isotropic"
    VERTICAL = "vertical"

@_strict
@dataclasses.dataclass(frozen=True)
class IntergranularStrain:
    """The stiffness of a hypoplastic soil at small strains and after a change of the direction of strain
    (Niemunis & Herle 1997).

    Attributes
    ----------
    R : float
        Size of the range of small strains [-], > 0.
    m_R : float
        Stiffness after a full reversal over that of a monotonic loading [-], >= ``m_T``.
    m_T : float
        The same after a turn of 90 degrees [-], >= 1.
    beta_R : float
        Exponent of the evolution of the intergranular strain [-], > 0.
    chi : float
        Exponent of the return of the stiffness to that of a monotonic loading [-], > 0.

    Examples
    --------
    >>> from grain import geo
    >>> geo.IntergranularStrain(m_T=2.5, beta_R=0.1, chi=4).m_R
    5.0
    """

    R: float = 1e-4  # noqa: N815
    m_R: float = 5.0  # noqa: N815
    m_T: float = 2.0  # noqa: N815
    beta_R: float = 0.5  # noqa: N815
    chi: float = 6.0

    def __post_init__(self) -> None:
        where = "IntergranularStrain"
        _finite(where, {f.name: getattr(self, f.name) for f in dataclasses.fields(self)})
        for name in ("R", "beta_R", "chi"):
            if not getattr(self, name) > 0:
                raise ModelError(f"{where}: {name} must be > 0, got {getattr(self, name)}")
        if not 1 <= self.m_T <= self.m_R:
            raise ModelError(f"{where}: 1 <= m_T <= m_R is needed, got m_T = {self.m_T} and m_R = {self.m_R}")

@_strict
@dataclasses.dataclass(frozen=True)
class Hypoplastic:
    """The parameters of the hypoplasticity of sands of von Wolffersdorff (1996), with the intergranular
    strain of Niemunis & Herle (1997): one set of parameters for a sand
    at any density and pressure, its density given by the void ratio.

    The void ratios of the loosest, critical and densest states fall with the pressure,
    e_i / e_i0 = e_c / e_c0 = e_d / e_d0 = exp(-(3 p / h_s)^n).

    Attributes
    ----------
    phi_c : float
        Critical state friction angle [rad], in (0, pi/2).
    h_s : float
        Granular hardness [Pa], > 0.
    n : float
        Exponent of the compression [-], in (0, 1).
    e_d0, e_c0, e_i0 : float
        Void ratios at zero pressure of the densest, critical and loosest states [-], 0 < e_d0 < e_c0 < e_i0.
    alpha : float
        Exponent of the relative density in the peak strength and the dilatancy [-], > 0.
    beta : float
        Exponent of the density in the stiffness [-], > 0.
    void_ratio : float or None
        Initial void ratio brought to zero pressure [-], in [e_d0, e_i0]: that in place follows from the
        pressure, the relative density is the same over the depth.
    void_ratio_in_place : float or None
        Initial void ratio at the stress in place [-], > 0; one of the two is given, not both.
    apparent_cohesion : float
        Pressure p_t added to the stresses in the equations [Pa], >= 0.
    intergranular : IntergranularStrain or None
        The stiffness at small strains and after reversals; None: the law of 1996 alone, for monotonic loadings.
    mobilisation : StrainMobilisation
        The intergranular strain in place, ``NONE`` by default.

    Examples
    --------
    >>> from math import radians
    >>> from grain import geo
    >>> zbraslav = geo.Hypoplastic(phi_c=radians(34), h_s=111.746e6, n=0.346, e_d0=0.520, e_c0=0.893, e_i0=1.027,
    ...                            alpha=0.15, beta=2.2, void_ratio=0.65)
    >>> round(zbraslav.nu, 3)
    0.307
    """

    phi_c: float
    h_s: float
    n: float
    e_d0: float
    e_c0: float
    e_i0: float
    alpha: float
    beta: float
    void_ratio: float | None = None
    void_ratio_in_place: float | None = None
    apparent_cohesion: float = 0.0
    intergranular: IntergranularStrain | None = None
    mobilisation: StrainMobilisation = StrainMobilisation.NONE

    def __post_init__(self) -> None:
        where = "Hypoplastic"
        _check_hypoplastic_common(self, where)
        _finite(where, {name: getattr(self, name) for name in ("h_s", "n", "e_d0", "e_c0", "e_i0", "alpha", "beta")})
        if not 0 < self.n < 1:
            raise ModelError(f"{where}: n must lie in (0, 1), got {self.n}")
        for name in ("h_s", "alpha", "beta"):
            if not getattr(self, name) > 0:
                raise ModelError(f"{where}: {name} must be > 0, got {getattr(self, name)}")
        if not 0 < self.e_d0 < self.e_c0 < self.e_i0:
            raise ModelError(f"{where}: 0 < e_d0 < e_c0 < e_i0 is needed, got {self.e_d0}, {self.e_c0} and {self.e_i0}")
        if (self.void_ratio is None) == (self.void_ratio_in_place is None):
            raise ModelError(f"{where}: give void_ratio or void_ratio_in_place, one of the two")
        if self.void_ratio is not None and not self.e_d0 <= self.void_ratio <= self.e_i0:
            raise ModelError(f"{where}: void_ratio must lie in [e_d0, e_i0] = [{self.e_d0}, {self.e_i0}], got {self.void_ratio}")
        if self.void_ratio_in_place is not None and not (math.isfinite(self.void_ratio_in_place) and self.void_ratio_in_place > 0):
            raise ModelError(f"{where}: void_ratio_in_place must be > 0, got {self.void_ratio_in_place}")

    @property
    def nu(self) -> float:
        """Poisson's ratio of the stiffness at small strains under an isotropic stress [-], a^2 / (2 a^2 + 9)."""
        a2 = 3 / 8 * (3 / math.sin(self.phi_c) - 1) ** 2
        return a2 / (2 * a2 + 9)

    def _raw(self) -> dict[str, Any]:
        raw: dict[str, Any] = {name: float(getattr(self, name)) for name in ("phi_c", "h_s", "n", "e_d0", "e_c0", "e_i0", "alpha", "beta")}
        in_place = self.void_ratio_in_place is not None
        return raw | {"e_0": self.void_ratio_in_place if in_place else self.void_ratio, "e_0_given": "in_place" if in_place else "zero_pressure",
                      "clay": None} | _hypoplastic_common(self)

def _check_hypoplastic_common(law: Hypoplastic | HypoplasticClay, where: str) -> None:
    """What the hypoplastic laws of sands and clays share: phi_c, the apparent cohesion, the small strains."""
    object.__setattr__(law, "mobilisation", coerce(StrainMobilisation, law.mobilisation, f"{where}.mobilisation"))
    _finite(where, {"phi_c": law.phi_c, "apparent_cohesion": law.apparent_cohesion})
    if not 0 < law.phi_c < math.pi / 2:
        raise ModelError(f"{where}: phi_c must lie in (0, pi/2) [rad], got {law.phi_c}")
    if not law.apparent_cohesion >= 0:
        raise ModelError(f"{where}: apparent_cohesion must be >= 0 [Pa], got {law.apparent_cohesion}")
    if law.intergranular is not None and not isinstance(law.intergranular, IntergranularStrain):
        raise ModelError(f"{where}: intergranular is an IntergranularStrain, got {law.intergranular!r}")
    if law.intergranular is None and law.mobilisation is not StrainMobilisation.NONE:
        raise ModelError(f"{where}: mobilisation is that of the intergranular strain, not given")

def _hypoplastic_common(law: Hypoplastic | HypoplasticClay) -> dict[str, Any]:
    grains = law.intergranular
    return {"p_t": float(law.apparent_cohesion), "mobilised": law.mobilisation.value,
            "intergranular": None if grains is None else dataclasses.asdict(grains)}

@_strict
@dataclasses.dataclass(frozen=True)
class HypoplasticClay:
    """The parameters of the hypoplasticity of clays of Masin (2005), with the
    intergranular strain of Niemunis & Herle (1997): five parameters, those of a critical state law, and the
    density of the clay in place.

    In isotropic compression ln(1 + e) = N - lambda_star ln p (p in kPa); the critical state is at p = p_e / 2,
    p_e the pressure of that compression at the same void ratio.

    Attributes
    ----------
    phi_c : float
        Critical state friction angle [rad], in (0, pi/2).
    lambda_star : float
        Slope of the isotropic compression in ln(1 + e) - ln p [-], > ``kappa_star``.
    kappa_star : float
        Slope of the isotropic unloading as it starts from that compression [-], > 0; the authors advise
        kappa_star < lambda_star / 4.
    N : float
        ln(1 + e) of the isotropic compression at 1 kPa [-], > 0.
    r : float
        Bulk modulus of the isotropic compression over the shear modulus of an undrained shear started from
        it [-], > 0.
    OCR : float or None
        Overconsolidation ratio in place p_e / p [-], >= 1, of the mean pressures.
    void_ratio_in_place : float or None
        Void ratio at the stress in place [-], > 0; one of the two is given, not both.
    apparent_cohesion : float
        Pressure p_t added to the stresses in the equations [Pa], >= 0.
    intergranular : IntergranularStrain or None
        The stiffness at small strains and after reversals; None: the law of 2005 alone, for monotonic loadings.
    mobilisation : StrainMobilisation
        The intergranular strain in place, ``NONE`` by default.

    Examples
    --------
    >>> from math import radians
    >>> from grain import geo
    >>> london = geo.HypoplasticClay(phi_c=radians(22.6), lambda_star=0.11, kappa_star=0.016, N=1.375, r=0.4, OCR=2)
    >>> round(london.void_ratio(100e3), 3)  # at a mean pressure of 100 kPa
    1.208
    >>> round(london.undrained_strength(100e3) / 1e3, 1)
    44.1
    """

    phi_c: float
    lambda_star: float
    kappa_star: float
    N: float  # noqa: N815
    r: float
    OCR: float | None = None  # noqa: N815
    void_ratio_in_place: float | None = None
    apparent_cohesion: float = 0.0
    intergranular: IntergranularStrain | None = None
    mobilisation: StrainMobilisation = StrainMobilisation.NONE

    def __post_init__(self) -> None:
        where = "HypoplasticClay"
        _check_hypoplastic_common(self, where)
        _finite(where, {name: getattr(self, name) for name in ("lambda_star", "kappa_star", "N", "r")})
        if not 0 < self.kappa_star < self.lambda_star:
            raise ModelError(f"{where}: 0 < kappa_star < lambda_star is needed, got {self.kappa_star} and {self.lambda_star}")
        for name in ("N", "r"):
            if not getattr(self, name) > 0:
                raise ModelError(f"{where}: {name} must be > 0, got {getattr(self, name)}")
        if self._density_factor() <= 1:
            raise ModelError(f"{where}: phi_c, lambda_star and kappa_star give a negative exponent alpha; lower kappa_star")
        if (self.OCR is None) == (self.void_ratio_in_place is None):
            raise ModelError(f"{where}: give OCR or void_ratio_in_place, one of the two")
        if self.OCR is not None and not (math.isfinite(self.OCR) and self.OCR >= 1):
            raise ModelError(f"{where}: OCR must be >= 1, got {self.OCR}")
        if self.void_ratio_in_place is not None and not (math.isfinite(self.void_ratio_in_place) and self.void_ratio_in_place > 0):
            raise ModelError(f"{where}: void_ratio_in_place must be > 0, got {self.void_ratio_in_place}")

    def _a2(self) -> float:
        return 3 / 8 * (3 / math.sin(self.phi_c) - 1) ** 2

    def _density_factor(self) -> float:
        """2^alpha, the density factor f_d of the isotropic compression."""
        a2, slopes = self._a2(), (self.lambda_star - self.kappa_star) / (self.lambda_star + self.kappa_star)
        return slopes * (3 + a2) / math.sqrt(3 * a2)

    @property
    def nu(self) -> float:
        """Poisson's ratio of the stiffness at small strains under an isotropic stress [-]."""
        a2 = self._a2()
        bulk = 3 + a2
        shear = 2 * (bulk - self._density_factor() * math.sqrt(3 * a2)) / (3 * self.r)
        return (bulk - shear) / (2 * bulk + shear)

    @property
    def M(self) -> float:  # noqa: N802
        """Critical stress ratio q / p in triaxial compression [-], 6 sin(phi_c) / (3 - sin(phi_c))."""
        return 6 * math.sin(self.phi_c) / (3 - math.sin(self.phi_c))

    def void_ratio(self, pressure: float) -> float:
        """The void ratio in place at a mean effective pressure.

        Parameters
        ----------
        pressure : float
            Mean effective pressure in place, ``apparent_cohesion`` included [Pa], > 0.

        Returns
        -------
        float
            e [-].

        Examples
        --------
        >>> from grain import geo
        >>> geo.HypoplasticClay(0.394, 0.11, 0.016, 1.375, 0.4, void_ratio_in_place=1.1).void_ratio(100e3)
        1.1
        """
        if not (math.isfinite(pressure) and pressure > 0):
            raise ModelError(f"HypoplasticClay.void_ratio: pressure must be > 0 [Pa], got {pressure}")
        if self.void_ratio_in_place is not None:
            return self.void_ratio_in_place
        assert self.OCR is not None
        return math.expm1(self.N - self.lambda_star * math.log(self.OCR * pressure / 1e3))

    def undrained_strength(self, pressure: float) -> float:
        """The undrained shear strength in triaxial compression, at the critical state: s_u = M p_e / 4.

        Parameters
        ----------
        pressure : float
            Mean effective pressure in place [Pa], > 0.

        Returns
        -------
        float
            s_u [Pa], without the part of ``apparent_cohesion``.

        Examples
        --------
        >>> from math import radians
        >>> from grain import geo
        >>> clay = geo.HypoplasticClay(phi_c=radians(22.6), lambda_star=0.11, kappa_star=0.016, N=1.375, r=0.4, OCR=1)
        >>> round(clay.undrained_strength(100e3) / 1e3, 1)
        22.0
        """
        equivalent = 1e3 * math.exp((self.N - math.log1p(self.void_ratio(pressure))) / self.lambda_star)
        return self.M * equivalent / 4

    def normally_consolidated_ratio(self, K0: float) -> float:  # noqa: N803
        """The ratio p_e / p of the normally consolidated clay, on its state surface.

        A lower ``OCR`` places the clay outside of its surface: a first loading makes it collapse.

        Parameters
        ----------
        K0 : float
            Earth pressure ratio of the stresses in place [-], > 0.

        Returns
        -------
        float
            p_e / p [-]: 1 under an isotropic stress, 2 at the critical state.

        References
        ----------
        Masin, D. & Herle, I. (2005). State boundary surface of a hypoplastic model for clays. Comput. Geotech.
        32(6), 400-410, eq. 29 and 36.

        Examples
        --------
        >>> from math import radians
        >>> from grain import geo
        >>> clay = geo.HypoplasticClay(phi_c=radians(22.6), lambda_star=0.11, kappa_star=0.014, N=1.375, r=0.4, OCR=1)
        >>> round(clay.normally_consolidated_ratio(0.692), 2)
        1.14
        """
        if not (math.isfinite(K0) and K0 > 0):
            raise ModelError(f"HypoplasticClay.normally_consolidated_ratio: K0 must be > 0, got {K0}")
        return float(_grain.geo_normal_consolidation_ratio(self._raw(), float(K0)))

    def _raw(self) -> dict[str, Any]:
        sand = {"h_s": 1.0, "n": 0.5, "e_d0": 0.0, "e_c0": 0.0, "e_i0": 0.0, "alpha": 0.0, "beta": 0.0}
        return {"phi_c": float(self.phi_c), "e_0": float(self.void_ratio_in_place or 0), "e_0_given": "in_place",
                "clay": {"lambda": float(self.lambda_star), "kappa": float(self.kappa_star), "N": float(self.N), "r": float(self.r),
                         "ocr": None if self.OCR is None else float(self.OCR)}} | sand | _hypoplastic_common(self)

class CasmDilatancy(Choice):
    """The stress-dilatancy of CASM, D = d eps_v^p / d eps_q^p against eta = q / p'.

    Examples
    --------
    >>> from grain import geo
    >>> geo.CasmDilatancy("yu").name
    'YU'
    """

    ROWE = "rowe"
    YU = "yu"

@_strict
@dataclasses.dataclass(frozen=True)
class Casm:
    """The parameters of CASM, the Clay And Sand Model of Yu (1998): a
    critical state law whose yield surface takes the shape of a clay or of a sand,
    (eta / M)^n + ln(p' / p_0) / ln r = 0, with a flow that is not associated.

    With v = 1 + e: the critical state line is v = Gamma - lambda ln p' (p' in kPa); K = v p' / kappa;
    d p_0 / p_0 = v d eps_v^p / (lambda - kappa). The critical ratio in extension is that of ``M_e``.
    The soil is put in place by a K0 procedure. Under the flow of Rowe, a compression without lateral
    strain leads to K0 = 1 when (lambda - kappa) / lambda > 2 M / (3 + M), and a normally consolidated
    layer of such a clay loses its stability on the way: keep that of Yu there.

    Attributes
    ----------
    lambda_, kappa : float
        Slopes of the normal compression and swelling lines in v - ln p' [-], 0 < kappa < lambda_.
    M : float
        Critical stress ratio q / p' in triaxial compression [-], in (0, 3).
    n : float
        Stress-state coefficient, the shape of the yield surface [-], >= 1.
    r : float
        Spacing ratio, p_0 over the p' of the critical state on the same surface [-], > 1; n = 1 and
        r = e give the original Cam-Clay.
    void_ratio : float
        Void ratio at the start of the calculation [-], > 0.
    nu : float
        Poisson's ratio [-], in [0, 0.5).
    M_e : float or None
        Critical stress ratio in triaxial extension [-], in [0.6 M, M]; None: that of the friction angle of ``M``.
    Gamma : float or None
        v of the critical state line at p' = 1 kPa [-], > 1: p_0 then follows from ``void_ratio`` and the
        stress in place, and the material takes neither ``OCR`` nor ``POP``; None: from those.
    dilatancy : CasmDilatancy
        The stress-dilatancy, ``YU`` by default.
    flow_constant : float or None
        m of ``CasmDilatancy.YU`` [-], > 0; None: the value that keeps the K0 of Jaky.

    Examples
    --------
    >>> from grain import geo
    >>> weald = geo.Casm(lambda_=0.093, kappa=0.025, M=0.9, n=4.5, r=2.714, void_ratio=0.632, Gamma=2.06)
    >>> round(weald.undrained_strength / 1e3, 1)
    44.9
    """

    lambda_: float
    kappa: float
    M: float  # noqa: N815
    n: float
    r: float
    void_ratio: float
    nu: float = 0.3
    M_e: float | None = None
    Gamma: float | None = None
    dilatancy: CasmDilatancy = CasmDilatancy.YU
    flow_constant: float | None = None

    def __post_init__(self) -> None:
        where = "Casm"
        object.__setattr__(self, "dilatancy", coerce(CasmDilatancy, self.dilatancy, "Casm.dilatancy"))
        _finite(where, {name: value for name in ("lambda_", "kappa", "M", "n", "r", "void_ratio", "nu", "M_e", "Gamma", "flow_constant")
                        if (value := getattr(self, name)) is not None})
        if not 0 < self.kappa < self.lambda_:
            raise ModelError(f"{where}: 0 < kappa < lambda_ is needed, got {self.kappa} and {self.lambda_}")
        if not 0 < self.M < 3:
            raise ModelError(f"{where}: M must lie in (0, 3), got {self.M}")
        if not self.n >= 1:
            raise ModelError(f"{where}: n must be >= 1, got {self.n}")
        if not self.r > 1:
            raise ModelError(f"{where}: r must be > 1, got {self.r}")
        if not self.void_ratio > 0:
            raise ModelError(f"{where}: void_ratio must be > 0, got {self.void_ratio}")
        if not 0 <= self.nu < 0.5:
            raise ModelError(f"{where}: nu must lie in [0, 0.5), got {self.nu}")
        if self.M_e is not None and not 0.6 * self.M <= self.M_e <= self.M:
            raise ModelError(f"{where}: M_e must lie in [0.6 M, M] = [{0.6 * self.M:g}, {self.M:g}], got {self.M_e}")
        if self.Gamma is not None and not self.Gamma > 1:
            raise ModelError(f"{where}: Gamma is v = 1 + e at 1 kPa, > 1, got {self.Gamma}")
        if self.flow_constant is not None:
            if self.dilatancy is not CasmDilatancy.YU:
                raise ModelError(f"{where}: flow_constant is that of CasmDilatancy.YU")
            if not self.flow_constant > 0:
                raise ModelError(f"{where}: flow_constant must be > 0, got {self.flow_constant}")

    @property
    def undrained_strength(self) -> float:
        """s_u = M / 2 exp((Gamma - v) / lambda) kPa in undrained triaxial compression at the critical state [Pa].

        Raises
        ------
        ModelError
            Without ``Gamma``.
        """
        if self.Gamma is None:
            raise ModelError("Casm: undrained_strength needs Gamma, the position of the critical state line")
        return 1e3 * self.M / 2 * math.exp((self.Gamma - 1 - self.void_ratio) / self.lambda_)

    def _raw(self) -> dict[str, Any]:
        return {"lambda": float(self.lambda_), "kappa": float(self.kappa), "nu": float(self.nu), "M": float(self.M), "n": float(self.n),
                "r": float(self.r), "M_e": self.M_e, "dilatancy": self.dilatancy.value, "m": self.flow_constant,
                "e_0": float(self.void_ratio), "Gamma": self.Gamma}

class UnsaturatedStress(Choice):
    """The stress the Barcelona Basic Model is written in.

    Examples
    --------
    >>> from grain import geo
    >>> geo.UnsaturatedStress("net").name
    'NET'
    """

    BISHOP = "bishop"
    NET = "net"

@_strict
@dataclasses.dataclass(frozen=True)
class SuctionIncrease:
    """The second yield surface of the Barcelona Basic Model: beyond the largest suction
    the soil has seen, a drying leaves plastic strains and hardens the soil.

    Attributes
    ----------
    lambda_s : float
        Compression index of the suction beyond that surface [-], > ``kappa_s``.
    s_0 : float
        The largest suction the soil has seen [Pa], >= 0; the suction in place if it is larger.

    Examples
    --------
    >>> from grain import geo
    >>> geo.SuctionIncrease(0.08, s_0=50e3).lambda_s
    0.08
    """

    lambda_s: float
    s_0: float = 0.0

    def __post_init__(self) -> None:
        _finite("SuctionIncrease", {"lambda_s": self.lambda_s, "s_0": self.s_0})
        if not self.lambda_s > 0:
            raise ModelError(f"SuctionIncrease: lambda_s must be > 0, got {self.lambda_s}")
        if not self.s_0 >= 0:
            raise ModelError(f"SuctionIncrease: s_0 must be >= 0 [Pa], got {self.s_0}")

@_strict
@dataclasses.dataclass(frozen=True)
class Barcelona:
    """The parameters of the Barcelona Basic Model of unsaturated soils of Alonso, Gens & Josa (1990): a Modified Cam-Clay whose strength, stiffness and preconsolidation grow
    with the suction, so that a wetting under load collapses.

    The compression index at a suction s is lambda(s) = lambda_0 ((1 - r) exp(-beta s) + r), and the yield
    pressure p_0 follows p_0 / p_c = (p_0* / p_c)^((lambda_0 - kappa) / (lambda(s) - kappa)), p_0* being the
    preconsolidation pressure of the saturated soil.

    Attributes
    ----------
    lambda_0, kappa : float
        Compression index of the saturated soil and swelling index, in v - ln p [-], ``lambda_0`` > ``kappa`` > 0.
    M : float
        Slope of the critical state line in p-q [-], in (0, 3).
    r : float
        lambda at a very large suction over ``lambda_0`` [-], ``r`` ``lambda_0`` > ``kappa``.
    beta : float
        Rate of the fall of lambda with the suction [1/Pa], >= 0.
    p_c : float
        Reference pressure p^c [Pa], > 0.
    void_ratio : float
        Void ratio of the soil put in place [-], > 0.
    G : float or None
        Constant shear modulus [Pa], > 0; None: that of a constant Poisson's ratio ``nu``.
    nu : float
        Poisson's ratio [-], in [0, 0.5); with a constant ``G``, that of the K0 procedure only.
    k : float
        Cohesion brought by the suction, p_s = k s [-], >= 0.
    kappa_s : float
        Swelling index of the suction, in v - ln(s + p_atm) [-], >= 0.
    p_atm : float
        Atmospheric pressure [Pa], > 0.
    alpha : float or None
        Coefficient of q^2 in the plastic potential [-], > 0; None: that of the publication, for which
        a compression without lateral strain keeps close to Jaky's K0.
    saturated_preconsolidation : float or None
        p_0* of the soil put in place [Pa], > 0, for a compacted soil; None: that of the stress in place, with
        the ``OCR`` or ``POP`` of the material. The larger of the two is taken, and at least ``p_c``.
    suction_increase : SuctionIncrease or None
        The yield surface on the suction itself; None: a drying stays elastic.
    stress : UnsaturatedStress
        The stress of the law, ``BISHOP`` by default.

    Examples
    --------
    >>> from grain import geo
    >>> silt = geo.Barcelona(0.2, 0.02, M=1.0, r=0.75, beta=12.5e-6, p_c=10e3, void_ratio=0.9)
    >>> round(silt.compressibility(100e3), 4)
    0.1643
    >>> round(silt.yield_pressure(60e3, suction=100e3))
    93432
    """

    lambda_0: float
    kappa: float
    M: float  # noqa: N815
    r: float
    beta: float
    p_c: float
    void_ratio: float
    G: float | None = None
    nu: float = 0.3
    k: float = 0.0
    kappa_s: float = 0.0
    p_atm: float = 100e3
    alpha: float | None = None
    saturated_preconsolidation: float | None = None
    suction_increase: SuctionIncrease | None = None
    stress: UnsaturatedStress = UnsaturatedStress.BISHOP

    def __post_init__(self) -> None:
        where = "Barcelona"
        object.__setattr__(self, "stress", coerce(UnsaturatedStress, self.stress, "Barcelona.stress"))
        _finite(where, {name: getattr(self, name) for name in
                        ("lambda_0", "kappa", "M", "r", "beta", "p_c", "void_ratio", "nu", "k", "kappa_s", "p_atm")})
        for name in ("kappa", "p_c", "void_ratio", "p_atm"):
            if not getattr(self, name) > 0:
                raise ModelError(f"{where}: {name} must be > 0, got {getattr(self, name)}")
        for name in ("beta", "k", "kappa_s"):
            if not getattr(self, name) >= 0:
                raise ModelError(f"{where}: {name} must be >= 0, got {getattr(self, name)}")
        for name in ("G", "alpha", "saturated_preconsolidation"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ModelError(f"{where}: {name} must be > 0, got {value}")
        if not self.lambda_0 > self.kappa:
            raise ModelError(f"{where}: lambda_0 must exceed kappa = {self.kappa}, got {self.lambda_0}")
        if not self.r * self.lambda_0 > self.kappa:
            raise ModelError(f"{where}: r lambda_0 must exceed kappa = {self.kappa}, got {self.r * self.lambda_0}")
        if not 0 < self.M < 3:
            raise ModelError(f"{where}: M must lie in (0, 3), got {self.M}")
        if not 0 <= self.nu < 0.5:
            raise ModelError(f"{where}: nu must lie in [0, 0.5), got {self.nu}")
        if self.suction_increase is None:
            return
        if not isinstance(self.suction_increase, SuctionIncrease):
            raise ModelError(f"{where}: suction_increase is a SuctionIncrease, got {self.suction_increase!r}")
        if not self.suction_increase.lambda_s > self.kappa_s:
            raise ModelError(f"{where}: lambda_s of suction_increase must exceed kappa_s = {self.kappa_s}, "
                             f"got {self.suction_increase.lambda_s}")

    def compressibility(self, suction: float) -> float:
        """The compression index lambda(s) at a suction s [Pa] [-]."""
        return self.lambda_0 * ((1 - self.r) * math.exp(-self.beta * suction) + self.r)

    def yield_pressure(self, saturated: float, suction: float) -> float:
        """The isotropic yield pressure p_0 at a suction [Pa], from that of the saturated soil p_0* [Pa]."""
        return self.p_c * math.pow(saturated / self.p_c, (self.lambda_0 - self.kappa) / (self.compressibility(suction) - self.kappa))

    def _raw(self) -> dict[str, Any]:
        raw: dict[str, Any] = {name: float(getattr(self, name)) for name in
                               ("lambda_0", "kappa", "M", "r", "beta", "p_c", "nu", "k", "kappa_s", "p_atm")}
        si = self.suction_increase
        return raw | {"G": float(self.G or 0.0), "e_0": float(self.void_ratio), "alpha": self.alpha, "stress": self.stress.value,
                      "p_0_star": self.saturated_preconsolidation, "suction_increase": None if si is None else dataclasses.asdict(si)}

@_strict
@dataclasses.dataclass(frozen=True)
class Ubc3dPlm:
    """The parameters of the UBC3D-PLM model: a sand that builds up pore
    pressure under cyclic undrained loading, densifies with the cycles and softens once liquefied.

    :func:`grain.liquefaction.ubc3d_of_blow_count` gives them from a penetration test,
    :func:`grain.liquefaction.strength_curve` the cyclic strength that results.

    Attributes
    ----------
    K_G, K_B : float
        Numbers of the elastic shear and bulk moduli K_G^e and K_B^e [-], > 0, K_B >= 2/3 K_G:
        G = K_G p_A (p / p_A)^n_e, K = K_B p_A (p / p_A)^m_e.
    K_Gp : float
        Number of the plastic shear modulus K_G^p [-], > 0: the larger, the less the sand contracts.
    phi_p : float
        Peak friction angle [rad], at least ``phi_cv``.
    phi_cv : float
        Friction angle at constant volume [rad]: the sand contracts below it, dilates above.
    c : float
        Cohesion [Pa], >= 0.
    R_f : float
        Failure ratio of the hardening [-], in [0, 1).
    m_e, n_e, n_p : float
        Exponents of the bulk, shear and plastic moduli with the pressure [-], in [0, 1].
    p_A : float
        Reference pressure [Pa], > 0.
    blow_count : float
        (N1)60 of the penetration test [-], > 0: it slows the densification of the loose sands.
    densification_factor : float
        f_dens [-], > 0: the stiffening of the plastic modulus with the cycles is multiplied by it.
    post_liquefaction_factor : float
        f_Epost [-], in (0, 1]: least ratio of the plastic modulus after the peak strength has been met.

    Examples
    --------
    >>> import math
    >>> from grain import geo
    >>> loose = geo.Ubc3dPlm(K_G=845, K_B=592, K_Gp=239, phi_p=math.radians(33.7), R_f=0.81, blow_count=7.4)
    >>> round(loose.nu, 3)
    0.016
    """

    K_G: float  # noqa: N815
    K_B: float  # noqa: N815
    K_Gp: float  # noqa: N815
    phi_p: float
    phi_cv: float = math.radians(33)
    c: float = 0.0
    R_f: float = 0.9  # noqa: N815
    m_e: float = 0.5
    n_e: float = 0.5
    n_p: float = 0.4
    p_A: float = 100e3  # noqa: N815
    blow_count: float = 10.0
    densification_factor: float = 1.0
    post_liquefaction_factor: float = 1.0

    def __post_init__(self) -> None:
        where = "Ubc3dPlm"
        _finite(where, {f.name: getattr(self, f.name) for f in dataclasses.fields(self)})
        for name in ("K_G", "K_B", "K_Gp", "p_A", "blow_count", "densification_factor"):
            if not getattr(self, name) > 0:
                raise ModelError(f"{where}: {name} must be > 0, got {getattr(self, name)}")
        if not self.K_B >= 2 * self.K_G / 3:
            raise ModelError(f"{where}: K_B must be at least 2/3 K_G (Poisson's ratio >= 0), got {self.K_B} and {self.K_G}")
        for name in ("m_e", "n_e", "n_p"):
            if not 0 <= getattr(self, name) <= 1:
                raise ModelError(f"{where}: {name} must lie in [0, 1], got {getattr(self, name)}")
        if not 0 < self.phi_cv <= self.phi_p < math.pi / 2:
            raise ModelError(f"{where}: 0 < phi_cv <= phi_p < pi/2 [rad], got {self.phi_cv} and {self.phi_p} "
                             "(degrees? use math.radians)")
        if not self.c >= 0:
            raise ModelError(f"{where}: c must be >= 0, got {self.c}")
        if not 0 <= self.R_f < 1:
            raise ModelError(f"{where}: R_f must lie in [0, 1), got {self.R_f}")
        if not 0 < self.post_liquefaction_factor <= 1:
            raise ModelError(f"{where}: post_liquefaction_factor must lie in (0, 1], got {self.post_liquefaction_factor}")

    @property
    def nu(self) -> float:
        """Poisson's ratio of the numbers ``K_B`` and ``K_G`` [-], that of the soil where ``m_e = n_e``."""
        return (3 * self.K_B - 2 * self.K_G) / (6 * self.K_B + 2 * self.K_G)

    def _raw(self) -> dict[str, Any]:
        return {_UBC3D_RAW.get(f.name, f.name): getattr(self, f.name) for f in dataclasses.fields(self)}

    @classmethod
    def _of_raw(cls, raw: Mapping[str, Any]) -> Ubc3dPlm:
        names = {kernel: name for name, kernel in _UBC3D_RAW.items()}
        return cls(**{names.get(name, name): value for name, value in raw.items()})

_UBC3D_RAW = {"blow_count": "N1_60", "densification_factor": "f_dens", "post_liquefaction_factor": "f_Epost"}

@_strict
@dataclasses.dataclass(frozen=True)
class Shansep:
    """The undrained strength of a clay from its consolidation, s_u = S sigma'_v OCR^m (Ladd & Foott 1974).

    sigma'_v is the vertical effective stress of the last consolidation of the point and OCR the ratio to
    it of the largest one: the strength is constant over a phase and renewed after each phase over which
    the soil consolidates, a drained one (or with ``ignore_undrained``), a :class:`Consolidation` or a
    fully coupled one. An undrained loading leaves it unchanged.

    Attributes
    ----------
    S : float
        s_u / sigma'_v of the normally consolidated clay [-], in (0, 1]; of the active strength for NGI-ADP.
    minimum_strength : float
        The least undrained strength [Pa], > 0: that of a soil placed during the construction and not yet
        consolidated.
    m : float
        Exponent of the overconsolidation ratio [-], in [0, 1].

    Examples
    --------
    >>> from grain import geo
    >>> clay = geo.SoilMaterial("clay", drainage=geo.Drainage.UNDRAINED_B, E=5e6,
    ...                         shansep=geo.Shansep(S=0.22, minimum_strength=2e3), OCR=1.5)
    >>> clay.shansep.m
    0.8
    """

    S: float  # noqa: N815
    minimum_strength: float
    m: float = 0.8

    def __post_init__(self) -> None:
        if not 0 < self.S <= 1:
            raise ModelError(f"Shansep: S must lie in (0, 1], got {self.S}")
        if not 0 <= self.m <= 1:
            raise ModelError(f"Shansep: m must lie in [0, 1], got {self.m}")
        if not (math.isfinite(self.minimum_strength) and self.minimum_strength > 0):
            raise ModelError(f"Shansep: minimum_strength must be > 0 [Pa], got {self.minimum_strength}")

    def _raw(self) -> dict[str, Any]:
        return {"S": float(self.S), "m": float(self.m), "minimum_strength": float(self.minimum_strength)}

@_strict
@dataclasses.dataclass(frozen=True)
class CreepMechanism:
    """A power law of the steady creep of a rock (Norton), one mechanism of a :class:`RockCreep`.

    The equivalent creep strain rate is rate (<q - threshold> / reference_stress)^exponent
    exp(-activation_energy / (R T)), q the deviatoric stress sqrt(3 J_2), T the absolute temperature and
    R = 8.314 J/(mol K).

    Attributes
    ----------
    rate : float
        A [1/s], > 0: the rate at the reference stress, without the effect of the temperature.
    exponent : float
        n [-], >= 1.
    reference_stress : float
        sigma* [Pa], > 0.
    activation_energy : float
        Q [J/mol], >= 0; 0 (default): the temperature has no effect.
    threshold : float
        The deviatoric stress [Pa] under which the mechanism is at rest, >= 0 (default 0).

    Examples
    --------
    >>> from grain import geo
    >>> geo.CreepMechanism(rate=2e-10, exponent=5, reference_stress=10e6).activation_energy
    0.0
    """

    rate: float
    exponent: float
    reference_stress: float
    activation_energy: float = 0.0
    threshold: float = 0.0

    def __post_init__(self) -> None:
        for name in ("rate", "reference_stress"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ModelError(f"CreepMechanism: {name} must be > 0, got {value}")
        if not (math.isfinite(self.exponent) and self.exponent >= 1):
            raise ModelError(f"CreepMechanism: exponent must be >= 1, got {self.exponent}")
        for name in ("activation_energy", "threshold"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ModelError(f"CreepMechanism: {name} must be >= 0, got {value}")

    def _raw(self) -> dict[str, float]:
        return {"A": float(self.rate), "n": float(self.exponent), "sigma_ref": float(self.reference_stress),
                "Q": float(self.activation_energy), "threshold": float(self.threshold)}

@_strict
@dataclasses.dataclass(frozen=True)
class RockCreep:
    """The creep of a rock or of a rock salt, of constant volume, beside its elasticity and its strength.

    The steady creep alone: no primary creep, no damage. It runs with the time of the phases: the
    ``duration`` of a plastic one, that of a :class:`Consolidation`, of a fully coupled or of a dynamic one.

    Attributes
    ----------
    first : CreepMechanism
        The mechanism, or the first of two.
    second : CreepMechanism or None
        A second one, whose rate is added: at low stresses, or above a threshold.
    temperature : float
        T [degrees C] (default 20) in the phases without temperature and in the laboratory tests; the others
        take the temperature calculated in the soil.

    Examples
    --------
    >>> from grain import geo
    >>> creep = geo.RockCreep(geo.CreepMechanism(rate=2e-10, exponent=5, reference_stress=10e6))
    >>> f"{creep.strain_rate(20e6):.2e}"
    '6.40e-09'
    """

    first: CreepMechanism
    second: CreepMechanism | None = None
    temperature: float = 20.0

    def __post_init__(self) -> None:
        for name in ("first", "second"):
            value = getattr(self, name)
            if not isinstance(value, CreepMechanism) and (name == "first" or value is not None):
                raise ModelError(f"RockCreep: {name} is a CreepMechanism, got {value!r}")
        if not (math.isfinite(self.temperature) and self.temperature > -273.15):
            raise ModelError(f"RockCreep: temperature must be > -273.15 [degrees C], got {self.temperature}")

    def strain_rate(self, q: float, *, temperature: float | None = None) -> float:
        """The equivalent creep strain rate under a deviatoric stress.

        Parameters
        ----------
        q : float
            The deviatoric stress sqrt(3 J_2) [Pa], >= 0.
        temperature : float or None
            [degrees C]; None: that of the material.

        Returns
        -------
        float
            [1/s].
        """
        if not (math.isfinite(q) and q >= 0):
            raise ModelError(f"RockCreep.strain_rate: q must be >= 0 [Pa], got {q}")
        return float(_grain.geo_creep_rate(self._raw(), float(q), float(self.temperature if temperature is None else temperature)))

    def _raw(self) -> dict[str, Any]:
        return {"first": self.first._raw(), "second": None if self.second is None else self.second._raw(),
                "temperature": float(self.temperature)}

@_strict
@dataclasses.dataclass(frozen=True)
class RockSwelling:
    """The swelling of an argillaceous rock, beside its elasticity and its strength.

    Grob's law along each principal direction of the stress, reached as an exponential of time: under a
    compression p the final strain is ``potential`` log10(``largest_pressure`` / p), and its rate is the part that
    remains times ``rate`` + ``elastic_volume_rate`` eps_v,el + ``plastic_volume_rate`` eps_v,pl. A rock
    loaded after it has swollen does not shrink back. The swelling runs with the time of the phases: the
    ``duration`` of a plastic one, that of a :class:`Consolidation`, of a fully coupled or of a dynamic one. It
    concerns every zone of this material: one that receives water from a phase on is given it at that phase.

    Attributes
    ----------
    potential : float
        k_q [-], the strain gained when the stress falls tenfold, > 0.
    largest_pressure : float
        sigma_q0 [Pa], the compression that prevents the swelling, > ``lowest_stress``.
    rate : float
        A_0 [1/s] (default 0), >= 0: the inverse of the time of the swelling.
    elastic_volume_rate, plastic_volume_rate : float
        A_el and A_pl [1/s] (default 0), >= 0: the rate added per unit of elastic and of plastic volume
        strain since the end of the initial phase or since the rock was placed. One of the three is > 0.
    lowest_stress : float
        The compression [Pa] (default 10 kPa) below which the final strain no longer grows, > 0.

    References
    ----------
    Schaedlich, Marcher & Schweiger (2013), Geotechnical Engineering (SEAGS & AGSSEA) 44(3), 47-54.

    Examples
    --------
    >>> from grain import geo
    >>> marl = geo.RockSwelling(potential=0.03, largest_pressure=1e6, rate=5e-3 / 86400)
    >>> f"{marl.final_strain(100e3):.3f} {marl.final_strain(2e6):.3f}"
    '0.030 0.000'
    """

    potential: float
    largest_pressure: float
    rate: float = 0.0
    elastic_volume_rate: float = 0.0
    plastic_volume_rate: float = 0.0
    lowest_stress: float = 10e3

    def __post_init__(self) -> None:
        for name in ("potential", "lowest_stress"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ModelError(f"RockSwelling: {name} must be > 0, got {value}")
        if not (math.isfinite(self.largest_pressure) and self.largest_pressure > self.lowest_stress):
            raise ModelError(f"RockSwelling: largest_pressure must be > lowest_stress [Pa], got {self.largest_pressure}")
        rates = {name: getattr(self, name) for name in ("rate", "elastic_volume_rate", "plastic_volume_rate")}
        for name, value in rates.items():
            if not (math.isfinite(value) and value >= 0):
                raise ModelError(f"RockSwelling: {name} must be >= 0 [1/s], got {value}")
        if not any(rates.values()):
            raise ModelError("RockSwelling: one of rate, elastic_volume_rate and plastic_volume_rate must be > 0 [1/s]")

    def final_strain(self, pressure: float) -> float:
        """The swelling strain reached with time in a direction under a constant stress.

        Parameters
        ----------
        pressure : float
            The effective compression in this direction [Pa]; negative: a tension.

        Returns
        -------
        float
            [-], >= 0.
        """
        if not math.isfinite(pressure):
            raise ModelError(f"RockSwelling.final_strain: pressure must be finite [Pa], got {pressure}")
        return float(_grain.geo_final_swelling(self._raw(), float(pressure)))

    def _raw(self) -> dict[str, float]:
        return {"k_q": float(self.potential), "sigma_q0": float(self.largest_pressure), "A_0": float(self.rate),
                "A_el": float(self.elastic_volume_rate), "A_pl": float(self.plastic_volume_rate), "sigma_min": float(self.lowest_stress)}

@_strict
@dataclasses.dataclass(frozen=True)
class KelvinUnit:
    """A Kelvin-Voigt unit of a :class:`Viscoelasticity`: a spring beside a dashpot.

    Attributes
    ----------
    G : float
        G_i [Pa], the shear modulus of the spring, > 0.
    viscosity : float
        eta_i [Pa s] of the dashpot, in shear, > 0.
    K : float or None
        K_i [Pa], the bulk modulus of the spring, > 0, its dashpot of the same retardation time; None: the
        delayed strain keeps the volume.

    Examples
    --------
    >>> from grain import geo
    >>> unit = geo.KelvinUnit(G=400e6, viscosity=400e6 * 20 * 86400)
    >>> unit.retardation_time / 86400
    20.0
    """

    G: float
    viscosity: float
    K: float | None = None

    def __post_init__(self) -> None:
        for name in ("G", "viscosity", "K"):
            value = getattr(self, name)
            if not (name == "K" and value is None) and not (math.isfinite(value) and value > 0):
                raise ModelError(f"KelvinUnit: {name} must be > 0, got {value}")

    @property
    def retardation_time(self) -> float:
        """tau_i = eta_i / G_i [s]: 63 % of the delayed strain is reached after it under a stress held."""
        return self.viscosity / self.G

    def _raw(self) -> dict[str, float | None]:
        return {"G": float(self.G), "eta": float(self.viscosity), "K": None if self.K is None else float(self.K)}

@dataclasses.dataclass(frozen=True)
class LongTermElasticity:
    """The elasticity of a rock once its delayed strains are reached (:meth:`Viscoelasticity.long_term`).

    Attributes
    ----------
    E : float
        Young's modulus [Pa].
    nu : float
        Poisson's ratio [-].
    """

    E: float
    nu: float

@_strict
@dataclasses.dataclass(frozen=True)
class Viscoelasticity:
    """The delayed elasticity of a rock, beside its elasticity and its strength.

    One to four Kelvin-Voigt units in series with the spring of E and nu: with Mohr-Coulomb, the viscoelastic
    perfectly plastic model. Under a stress held the delayed strain tends to a limit, unlike the steady creep
    of :class:`RockCreep`. It is that of the stress added to the one in place, of the end of the initial phase
    or of the placing of the rock, and it runs with the time of the phases: the ``duration`` of a plastic one,
    that of a :class:`Consolidation`, of a fully coupled or of a dynamic one.

    Attributes
    ----------
    units : sequence of KelvinUnit
        One to four.

    Examples
    --------
    >>> from grain import geo
    >>> day = 86400.0
    >>> rock = geo.Viscoelasticity([geo.KelvinUnit(G=400e6, viscosity=400e6 * 20 * day)])
    >>> after = rock.long_term(E=2e9, nu=0.25)
    >>> f"{after.E / 1e9:.3f} {after.nu:.3f}"
    '0.750 0.406'
    """

    units: Sequence[KelvinUnit]

    def __post_init__(self) -> None:
        units = tuple(self.units)
        object.__setattr__(self, "units", units)
        if not 1 <= len(units) <= 4 or not all(isinstance(unit, KelvinUnit) for unit in units):
            raise ModelError(f"Viscoelasticity: units are one to four KelvinUnit, got {units!r}")

    def long_term(self, E: float, nu: float) -> LongTermElasticity:
        """The elasticity once every unit is relaxed: 1 / G_inf = 1 / G + sum 1 / G_i, likewise K.

        Parameters
        ----------
        E : float
            Young's modulus of the rock [Pa], > 0.
        nu : float
            Its Poisson's ratio [-], in (-1, 0.5).

        Returns
        -------
        LongTermElasticity
        """
        if not (math.isfinite(E) and E > 0) or not -1 < nu < 0.5:
            raise ModelError(f"Viscoelasticity.long_term: E must be > 0 [Pa] and nu in (-1, 0.5), got {E} and {nu}")
        return LongTermElasticity(*_grain.geo_long_term_elasticity(self._raw(), float(E), float(nu)))

    def _raw(self) -> list[dict[str, float | None]]:
        return [unit._raw() for unit in self.units]

def _check_moduli(where: str, moduli: Mapping[str, float]) -> None:
    """Moduli finite, > 0, and in pascals."""
    for name, value in moduli.items():
        if not (math.isfinite(value) and value > 0):
            raise ModelError(f"{where}: {name} must be > 0 [Pa], got {value}")
    check_units(where, {name: MODULUS for name in moduli}, dict(moduli))

def _check_dip(where: str, dip: float) -> None:
    """An orientation in radians: a plane is described by an angle within [-pi, pi]."""
    if not (math.isfinite(dip) and abs(dip) <= math.pi):
        raise ModelError(f"{where}: dip must lie in [-pi, pi] [rad], got {dip} (degrees? use math.radians)")

@_strict
@dataclasses.dataclass(frozen=True)
class SoilMaterial:
    """A soil material: Mohr-Coulomb, Hardening Soil, Soft Soil, Modified Cam-Clay, Hoek-Brown, Jointed
    Rock, NGI-ADP, Sekiguchi-Ohta, PM4Sand, PM4Silt, NorSand, UBC3D-PLM, SANISAND-MS, hypoplasticity,
    Barcelona Basic Model, CASM, Concrete or linear elastic, with its drainage type.

    Attributes
    ----------
    name : str
        The material's name.
    model : SoilModel
        ``MOHR_COULOMB`` (default), ``HARDENING_SOIL`` (with ``hardening``), ``SOFT_SOIL``
        (with ``soft_soil``), ``MODIFIED_CAM_CLAY`` (with ``modified_cam_clay``), ``HOEK_BROWN``
        (with ``hoek_brown``), ``JOINTED_ROCK`` (with ``jointed_rock``), ``NGI_ADP`` (with
        ``ngi_adp`` and the drainage ``UNDRAINED_C``), ``SEKIGUCHI_OHTA`` (with ``sekiguchi_ohta``),
        ``PM4SAND`` (with ``pm4sand``), ``PM4SILT`` (with ``pm4silt``), ``NORSAND`` (with ``norsand``), ``UBC3D_PLM`` (with ``ubc3d``),
        ``HYPOPLASTIC`` (with ``hypoplastic``), ``BARCELONA`` (with ``barcelona``),
        ``CASM`` (with ``casm``), ``SANISAND_MS`` (with ``sanisand_ms``), ``CONCRETE`` (with ``concrete``)
        or ``LINEAR_ELASTIC`` (isotropic, or with ``anisotropy``).
    gamma_unsat, gamma_sat : float
        Unit weights above and below the phreatic level [N/m^3].
    E : float
        Drained Young's modulus [Pa] (not used by ``HARDENING_SOIL``, ``SOFT_SOIL`` and
        ``MODIFIED_CAM_CLAY``).
    nu : float
        Drained Poisson's ratio [-] (not used by ``HARDENING_SOIL`` and ``SOFT_SOIL``).
    c : float
        Cohesion [Pa], >= 0.
    phi : float
        Friction angle [rad], in [0, pi/2).
    psi : float
        Dilatancy angle [rad], in [0, phi].
    tensile_strength : float
        Tension cut-off on the major principal effective stress [Pa]; 0: the Mohr-Coulomb apex
        only.
    K0 : float or None
        Earth pressure coefficient at rest of the K0 procedure; None: Jaky's 1 - sin(phi)
        (Mohr-Coulomb; ``MODIFIED_CAM_CLAY``: sin phi_cs = 3 M / (6 + M)) or nu / (1 - nu)
        (linear elastic, ``HOEK_BROWN``, ``CONCRETE``), or the ratio without lateral strain of an anisotropic
        elasticity; with ``OCR`` or ``POP``, the normally consolidated K0nc. ``NGI_ADP``: a ratio of
        total stresses; None: the shear stress in place of its ``mobilisation``. ``SEKIGUCHI_OHTA``:
        None: the ``K0_nc`` of its parameters; ``PM4SAND``, ``PM4SILT`` and ``UBC3D_PLM``:
        1 - sin(phi_cv); ``NORSAND``: the same with the angle of ``M_tc``, ``HYPOPLASTIC`` with ``phi_c``,
        ``BARCELONA``, ``CASM`` and ``SANISAND_MS`` with that of ``M`` in triaxial compression.
    drainage : Drainage
        ``DRAINED`` (default), ``UNDRAINED_A``, ``UNDRAINED_B`` (Mohr-Coulomb, Hardening Soil
        with m = 0 and no cap), ``UNDRAINED_C`` (not Hardening Soil) or ``NON_POROUS``;
        ``SOFT_SOIL``, ``MODIFIED_CAM_CLAY``, ``SEKIGUCHI_OHTA``, ``PM4SAND``, ``PM4SILT``, ``NORSAND``, ``UBC3D_PLM``,
        ``HYPOPLASTIC``, ``CASM``, ``SANISAND_MS``, ``HOEK_BROWN`` and ``JOINTED_ROCK`` take
        ``DRAINED``, ``UNDRAINED_A`` and ``NON_POROUS`` only, an anisotropic elasticity all but B and C,
        ``NGI_ADP`` ``UNDRAINED_C`` only, ``BARCELONA`` ``DRAINED`` only, ``CONCRETE`` ``DRAINED`` and ``NON_POROUS`` only. The water stiffness of ``SOFT_SOIL``,
        ``MODIFIED_CAM_CLAY``, ``SEKIGUCHI_OHTA``, ``PM4SAND``, ``PM4SILT``, ``NORSAND``, ``UBC3D_PLM``, ``HYPOPLASTIC``, ``SANISAND_MS`` and ``CASM`` is that of
        their elastic modulus at the stress of the start of each phase.
    nu_u : float
        Undrained Poisson's ratio [-]: in (nu, 0.5) for A and B (water stiffness; nu_ur for
        Hardening Soil and Soft Soil), in (-1, 0.5) for C (total stress).
    E_u : float or None
        Undrained Young's modulus [Pa] of ``UNDRAINED_C`` (required there but for ``NGI_ADP``, unused
        otherwise).
    c_inc, y_ref : float
        Strength increasing with depth: c(y) = c + c_inc (y_ref - y) below y_ref, c above it
        (also s_u of B and C) [Pa/m], [m].
    OCR, POP : float
        Overconsolidation of the K0 procedure: sigma'_p = OCR sigma'_v0 (OCR >= 1) or
        sigma'_v0 - POP (POP >= 0 [Pa]); sigma'_h0 = K0nc sigma'_p - nu / (1 - nu)
        (sigma'_p - sigma'_v0). Not both.
    K0_z : float or None
        Out-of-plane K0 of the K0 procedure, sigma'_zz = K0_z sigma'_v0; None: sigma'_zz =
        sigma'_h0.
    E_inc : float
        Stiffness increasing with depth: the modulus of the
        calculation (E, or E_u for ``UNDRAINED_C``) is E(y) = E + E_inc (y_ref - y) below y_ref,
        E above it [Pa/m], >= 0; the water stiffness of A and B follows E(y).
    skempton_B : float or None
        Skempton's pore pressure coefficient B of ``UNDRAINED_A`` and ``UNDRAINED_B``, in (0, 1); when given it replaces ``nu_u`` by
        (3 nu + B (1 - 2 nu)) / (3 - B (1 - 2 nu)), so that K_w/n = B K' / (1 - B).
    k_x : float
        Horizontal saturated permeability of the consolidation phases [m/s], >= 0 (default 0:
        impermeable).
    k_y : float or None
        Vertical saturated permeability [m/s], >= 0; None: ``k_x``.
    hydraulic : Saturated, VanGenuchten, LinearisedVanGenuchten, Gardner or RetentionTable
        The retention curve S(p_w) and the relative permeability k_rel(p_w) of the fully coupled
        phases; default ``Saturated()``: S = S_sat, k_rel = 1.
    porosity : float
        The porosity n, in (0, 1), of the storage n dS/dp_w of the fully coupled phases.
    hardening : HardeningSoil or None
        The stiffness parameters of ``HARDENING_SOIL``, required there and only there. The model
        admits neither ``E_inc`` nor ``c_inc`` (except ``c_inc`` of ``UNDRAINED_B``, s_u growing
        with depth).
    soft_soil : SoftSoil or None
        The compressibility parameters of ``SOFT_SOIL``, required there and only there. The model
        admits neither ``E_inc`` nor ``c_inc``, needs phi > 0, and is refused at an interface without
        its own material and around an embedded beam.
    modified_cam_clay : ModifiedCamClay or None
        The parameters of ``MODIFIED_CAM_CLAY``, required there and only there; ``nu`` is the
        material's, ``E``, ``c``, ``phi``, ``psi`` and ``tensile_strength`` are not used. The model
        takes neither ``E_inc`` nor ``c_inc``, and is refused in safety phases, at an interface
        without its own material and around an embedded beam.
    hoek_brown : HoekBrown or None
        The parameters of ``HOEK_BROWN``, required there and only there; ``E`` and ``nu`` are those
        of the rock mass, ``c``, ``phi``, ``psi`` and ``tensile_strength`` are not used. The model
        takes neither ``E_inc`` nor ``c_inc``, and is refused in safety phases and at an interface
        without its own material.
    anisotropy : TransverseIsotropy or Orthotropy or None
        The anisotropic elasticity of a ``LINEAR_ELASTIC`` material, in place of ``E`` and ``nu``;
        ``E_inc`` is then refused, as are an interface without its own material and an embedded beam.
        The water stiffness of ``UNDRAINED_A`` uses the isotropic material of the same mean extension
        and contraction (exact for an isotropic stress).
    jointed_rock : JointedRock or None
        The parameters of ``JOINTED_ROCK``, required there and only there; ``E``, ``nu``, ``c``,
        ``phi``, ``psi`` and ``tensile_strength`` are not used. Same refusals as ``anisotropy``, and
        ``c_inc``; a safety phase reduces the strengths of the joints.
    ngi_adp : NgiAdp or None
        The parameters of ``NGI_ADP``, required there and only there; ``c`` > 0 and ``c_inc`` give the
        active strength s_u^A, ``nu_u`` the Poisson's ratio; ``E``, ``E_u``, ``nu``, ``phi``, ``psi`` and
        ``tensile_strength`` are not used. No ``E_inc``, ``OCR`` nor ``POP``; refused at an interface
        without its own material.
    sekiguchi_ohta : SekiguchiOhta or None
        The parameters of ``SEKIGUCHI_OHTA``, required there and only there; ``E``, ``nu``, ``c``, ``phi``,
        ``psi`` and ``tensile_strength`` are not used. Same refusals as ``modified_cam_clay``.
    pm4sand : Pm4Sand or None
        The parameters of ``PM4SAND``, required there and only there; ``E``, ``nu``, ``c``, ``phi``, ``psi``
        and ``tensile_strength`` are not used. Plane strain only. The memory of the law starts from the
        stress of the first phase that calculates it (or of a phase with ``reset_small_strain``): put the
        soil in place by a K0 procedure or with another law, then give it this one. Neither ``OCR`` nor
        ``POP``; refused in a gravity loading, for a cluster newly placed, and as ``modified_cam_clay``.
    pm4silt : Pm4Silt or None
        The parameters of ``PM4SILT``, required there and only there; ``E``, ``nu``, ``c``, ``phi``, ``psi``
        and ``tensile_strength`` are not used. Its memory and its critical state line, placed for the
        strength given, start as the memory of ``pm4sand``, with the same refusals, the plane strain included.
    norsand : NorSand or None
        The parameters of ``NORSAND``, required there and only there; ``E``, ``nu``, ``c``, ``phi``, ``psi``
        and ``tensile_strength`` are not used. Its memory, the size of the yield surface and the void
        ratio, starts as that of ``pm4sand``, with the same refusals, the plane strain excepted.
    ubc3d : Ubc3dPlm or None
        The parameters of ``UBC3D_PLM``, required there and only there; ``E``, ``nu``, ``c``, ``phi``, ``psi``
        and ``tensile_strength`` are not used. Its memory, the reversals of the loading and the dilation,
        starts as that of ``pm4sand``, with the same refusals, the plane strain excepted.
    hypoplastic : Hypoplastic or HypoplasticClay or None
        The parameters of ``HYPOPLASTIC``, required there and only there; ``E``, ``nu``, ``c``, ``phi``, ``psi``
        and ``tensile_strength`` are not used. Its memory, the void ratio and the intergranular strain,
        starts as that of ``pm4sand``, with the same refusals, the plane strain excepted.
    barcelona : Barcelona or None
        The parameters of ``BARCELONA``, required there and only there; ``E``, ``nu``, ``c``, ``phi``, ``psi``
        and ``tensile_strength`` are not used. The suction is that of the water conditions of the phase
        (gamma_w times the height above the phreatic level, or the flow), or that of :attr:`Phase.suction`. No
        safety phase, no updated mesh, not at an interface without its own material nor around an embedded beam.
    sanisand_ms : SanisandMs or None
        The parameters of ``SANISAND_MS``, required there and only there; ``E``, ``nu``, ``c``, ``phi``, ``psi``
        and ``tensile_strength`` are not used, ``E_inc``, ``c_inc``, ``OCR`` and ``POP`` are refused.
    casm : Casm or None
        The parameters of ``CASM``, required there and only there; ``E``, ``nu``, ``c``, ``phi``, ``psi`` and
        ``tensile_strength`` are not used. No safety phase, not at an interface without its own material nor
        around an embedded beam.
    concrete : Concrete or None
        The parameters of ``CONCRETE``, required there and only there; ``E``, ``nu``, ``c``, ``phi``, ``psi`` and
        ``tensile_strength`` are not used. Its age starts when the cluster is placed or takes this material and
        runs with the ``duration`` of the plastic phases and that of the consolidation and coupled ones. A
        safety phase and a design approach leave its strengths as they are: it has its own factors. No
        ``E_inc``, ``c_inc``, ``OCR`` nor ``POP``; refused at an interface without its own material and around
        an embedded beam.
    shansep : Shansep or None
        The undrained strength from the consolidation, in place of ``c``: for ``MOHR_COULOMB`` with
        ``UNDRAINED_B`` or ``UNDRAINED_C``, and for ``NGI_ADP``. No ``c_inc``. The history starts from the K0
        procedure, with the ``OCR`` or ``POP`` of the material of that phase; with ``UNDRAINED_C`` these act on
        the strength alone. Refused from a gravity loading, at an interface without its own material and,
        for ``NGI_ADP``, around an embedded beam.
    rayleigh : RayleighDamping
        The damping of the soil in the dynamic phases (default: none).
    thermal : ThermalMaterial or None
        The thermal properties (:class:`grain.geo_thermal.ThermalMaterial`), required of the active
        clusters of the phases with temperatures; the porosity and the retention curve are the above.
    permeability_change_index : float or None
        The index c_k [-] of a permeability that follows the void ratio: log10(k / k_0) = Delta e / c_k, > 0; k_0 is (``k_x``, ``k_y``) at the void ratio
        in place e_0 = n / (1 - n), n the ``porosity``, and Delta e = (1 + e_0) eps_v since the end
        of the initial phase or since the soil was placed. It acts in the consolidation, fully
        coupled and dynamic phases with consolidation; not with temperatures. None: constant.
    rock_creep : RockCreep or None
        The creep of a rock, of an isotropic ``LINEAR_ELASTIC``, a
        ``MOHR_COULOMB`` or a ``HOEK_BROWN`` material, with ``DRAINED``, ``UNDRAINED_A`` or ``NON_POROUS``.
        The interfaces and the skin friction of the embedded beams do not creep.
    rock_swelling : RockSwelling or None
        The swelling of an argillaceous rock, of the same models and drainages
        as ``rock_creep`` and without it; no updated mesh. The interfaces and the skin friction of the
        embedded beams do not swell.
    viscoelasticity : Viscoelasticity or None
        The delayed elasticity of a rock, of the same models and drainages as
        ``rock_creep``, without it nor ``rock_swelling``; no updated mesh. The interfaces and the skin friction
        of the embedded beams have none.
    user_model : grain.geo_user.UserModel or None
        The law of a library of the user and its parameters, with
        ``USER_DEFINED``. c, phi, psi and tensile_strength are then not used, nor E; nu serves the
        stiffness of the water alone, unless the library gives its own. ``DRAINED``, ``UNDRAINED_A`` or
        ``NON_POROUS``. A K0 procedure needs K0. An interface along this soil needs its own material; an
        embedded beam in it and an updated mesh are refused, and a safety phase too unless the library
        reduces its strengths. A calculation runs the code of the library.
    """

    name: str
    model: SoilModel = SoilModel.MOHR_COULOMB
    gamma_unsat: float = 18e3
    gamma_sat: float = 20e3
    E: float = 20e6  # noqa: N815
    nu: float = 0.3
    c: float = 1e3
    phi: float = math.radians(30)
    psi: float = 0.0
    tensile_strength: float = 0.0
    K0: float | None = None  # noqa: N815
    drainage: Drainage = Drainage.DRAINED
    nu_u: float = 0.495
    E_u: float | None = None  # noqa: N815
    c_inc: float = 0.0
    y_ref: float = 0.0
    OCR: float = 1.0  # noqa: N815
    POP: float = 0.0  # noqa: N815
    K0_z: float | None = None  # noqa: N815
    E_inc: float = 0.0  # noqa: N815
    skempton_B: float | None = None  # noqa: N815
    k_x: float = 0.0
    k_y: float | None = None
    hydraulic: HydraulicModel = dataclasses.field(default_factory=lambda: Saturated())
    porosity: float = 0.3
    hardening: HardeningSoil | None = None
    soft_soil: SoftSoil | None = None
    modified_cam_clay: ModifiedCamClay | None = None
    hoek_brown: HoekBrown | None = None
    anisotropy: TransverseIsotropy | Orthotropy | None = None
    jointed_rock: JointedRock | None = None
    ngi_adp: NgiAdp | None = None
    sekiguchi_ohta: SekiguchiOhta | None = None
    pm4sand: Pm4Sand | None = None
    norsand: NorSand | None = None
    ubc3d: Ubc3dPlm | None = None
    pm4silt: Pm4Silt | None = None
    concrete: Concrete | None = None
    shansep: Shansep | None = None
    rayleigh: RayleighDamping = RayleighDamping()
    thermal: ThermalMaterial | None = None
    permeability_change_index: float | None = None
    rock_creep: RockCreep | None = None
    user_model: UserModel | None = None
    hypoplastic: Hypoplastic | HypoplasticClay | None = None
    barcelona: Barcelona | None = None
    casm: Casm | None = None
    sanisand_ms: SanisandMs | None = None
    rock_swelling: RockSwelling | None = None
    viscoelasticity: Viscoelasticity | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", coerce(SoilModel, self.model, "SoilMaterial.model"))
        object.__setattr__(self, "drainage", coerce(Drainage, self.drainage, "SoilMaterial.drainage"))
        where = f"SoilMaterial {self.name!r}"
        if not self.E > 0:
            raise ModelError(f"{where}: E must be > 0 [Pa], got {self.E}")
        check_units(where, {"E": MODULUS}, {"E": self.E})
        if not -1 < self.nu < 0.5:
            raise ModelError(f"{where}: nu must lie in (-1, 0.5), got {self.nu}")
        if self.gamma_unsat < 0 or self.gamma_sat < 0:
            raise ModelError(f"{where}: unit weights must be >= 0 [N/m^3]")
        if self.c < 0 or self.tensile_strength < 0:
            raise ModelError(f"{where}: c and tensile_strength must be >= 0 [Pa]")
        if not 0 <= self.phi < math.pi / 2:
            raise ModelError(f"{where}: phi must lie in [0, pi/2) [rad], got {self.phi} (degrees? use math.radians)")
        if not 0 <= self.psi <= self.phi:
            raise ModelError(f"{where}: psi must lie in [0, phi] [rad], got {self.psi}")
        if self.K0 is not None and not self.K0 > 0:
            raise ModelError(f"{where}: K0 must be > 0, got {self.K0}")
        _check_rayleigh(where, self.rayleigh)
        if self.thermal is not None and not isinstance(self.thermal, _thermal_types().ThermalMaterial):
            raise ModelError(f"{where}: thermal is a grain.geo_thermal.ThermalMaterial, got {self.thermal!r}")
        self._check_hardening(where)
        self._check_soft_soil(where)
        self._check_cam_clay(where)
        self._check_hoek_brown(where)
        self._check_anisotropy(where)
        self._check_jointed_rock(where)
        self._check_ngi_adp(where)
        self._check_sekiguchi_ohta(where)
        self._check_pm4sand(where)
        self._check_pm4silt(where)
        self._check_concrete(where)
        self._check_norsand(where)
        self._check_ubc3d(where)
        self._check_hypoplastic(where)
        self._check_barcelona(where)
        self._check_casm(where)
        self._check_sanisand_ms(where)
        self._check_shansep(where)
        self._check_drainage(where)
        self._check_overconsolidation(where)
        for name in ("k_x", "k_y"):
            k = getattr(self, name)
            if k is not None and not (math.isfinite(k) and k >= 0):
                raise ModelError(f"{where}: {name} must be finite and >= 0 [m/s], got {k}")
        if not isinstance(self.hydraulic, (Saturated, VanGenuchten, LinearisedVanGenuchten, Gardner, RetentionTable)):
            raise ModelError(f"{where}: hydraulic is a Saturated, VanGenuchten, LinearisedVanGenuchten, Gardner or "
                             f"RetentionTable, got {self.hydraulic!r}")
        if not 0 < self.porosity < 1:
            raise ModelError(f"{where}: porosity must lie in (0, 1), got {self.porosity}")
        c_k = self.permeability_change_index
        if c_k is not None and not (math.isfinite(c_k) and c_k > 0):
            raise ModelError(f"{where}: permeability_change_index must be > 0, got {c_k}")
        self._check_time_law(where, "rock_creep", RockCreep)
        self._check_time_law(where, "rock_swelling", RockSwelling)
        if self.rock_creep is not None and self.rock_swelling is not None:
            raise ModelError(f"{where}: rock_creep and rock_swelling do not go together")
        self._check_time_law(where, "viscoelasticity", Viscoelasticity)
        if self.viscoelasticity is not None and (self.rock_creep is not None or self.rock_swelling is not None):
            raise ModelError(f"{where}: viscoelasticity goes neither with rock_creep nor with rock_swelling")
        self._check_user_model(where)

    def _check_time_law(self, where: str, name: str, kind: type) -> None:
        """The creep, the swelling or the viscoelasticity of a rock against the model and its drainage (7.19, 7.21)."""
        law = getattr(self, name)
        if law is None:
            return
        if not isinstance(law, kind):
            raise ModelError(f"{where}: {name} is a {kind.__name__}, got {law!r}")
        if self.model not in (SoilModel.LINEAR_ELASTIC, SoilModel.MOHR_COULOMB, SoilModel.HOEK_BROWN) or self.anisotropy is not None:
            raise ModelError(f"{where}: {name} goes with an isotropic LINEAR_ELASTIC, a MOHR_COULOMB or a HOEK_BROWN material")
        if self.drainage in (Drainage.UNDRAINED_B, Drainage.UNDRAINED_C):
            raise ModelError(f"{where}: {name} takes the drainages DRAINED, UNDRAINED_A and NON_POROUS only")

    def _check_user_model(self, where: str) -> None:
        """The law of the user against the model and its depth laws."""
        user = self.model is SoilModel.USER_DEFINED
        if user != (self.user_model is not None):
            raise ModelError(f"{where}: USER_DEFINED needs user_model=grain.geo_user.UserModel(...), and only it takes one")
        if self.user_model is not None and not isinstance(self.user_model, UserModel):
            raise ModelError(f"{where}: user_model is a grain.geo_user.UserModel, got {self.user_model!r}")
        if user and (self.E_inc != 0 or self.c_inc != 0):
            raise ModelError(f"{where}: USER_DEFINED takes neither E_inc nor c_inc")

    def _check_hardening(self, where: str) -> None:
        """The Hardening Soil parameters against the model and its depth laws."""
        hs = self.model is SoilModel.HARDENING_SOIL
        if hs != (self.hardening is not None):
            raise ModelError(f"{where}: HARDENING_SOIL needs hardening=HardeningSoil(...), and only it takes one")
        if self.hardening is not None and not isinstance(self.hardening, HardeningSoil):
            raise ModelError(f"{where}: hardening is a HardeningSoil, got {self.hardening!r}")
        if hs and self.E_inc != 0:
            raise ModelError(f"{where}: HARDENING_SOIL takes no E_inc (its stiffness depends on the stress)")
        if hs and self.c_inc != 0 and self.drainage is not Drainage.UNDRAINED_B:
            raise ModelError(f"{where}: HARDENING_SOIL takes c_inc with UNDRAINED_B only")
        if hs and self.drainage is Drainage.UNDRAINED_C:
            raise ModelError(f"{where}: HARDENING_SOIL does not admit UNDRAINED_C (total stress parameters)")
        if hs and not (self.c > 0 or self.phi > 0 or self.c_inc > 0):
            raise ModelError(f"{where}: HARDENING_SOIL needs c > 0 or phi > 0")

    def _check_soft_soil(self, where: str) -> None:
        """The Soft Soil parameters against the model, its drainage and depth laws."""
        ss = self.model is SoilModel.SOFT_SOIL
        if ss != (self.soft_soil is not None):
            raise ModelError(f"{where}: SOFT_SOIL needs soft_soil=SoftSoil(...), and only it takes one")
        if self.soft_soil is not None and not isinstance(self.soft_soil, SoftSoil):
            raise ModelError(f"{where}: soft_soil is a SoftSoil, got {self.soft_soil!r}")
        if not ss:
            return
        if self.E_inc != 0 or self.c_inc != 0:
            raise ModelError(f"{where}: SOFT_SOIL takes neither E_inc nor c_inc")
        if not self.phi > 0:
            raise ModelError(f"{where}: SOFT_SOIL needs phi > 0 (shape of the cap)")

    def _check_cam_clay(self, where: str) -> None:
        """The Modified Cam-Clay parameters against the model, its drainage and depth laws."""
        mcc = self.model is SoilModel.MODIFIED_CAM_CLAY
        if mcc != (self.modified_cam_clay is not None):
            raise ModelError(f"{where}: MODIFIED_CAM_CLAY needs modified_cam_clay=ModifiedCamClay(...), "
                             "and only it takes one")
        if self.modified_cam_clay is not None and not isinstance(self.modified_cam_clay, ModifiedCamClay):
            raise ModelError(f"{where}: modified_cam_clay is a ModifiedCamClay, got {self.modified_cam_clay!r}")
        if not mcc:
            return
        if self.E_inc != 0 or self.c_inc != 0:
            raise ModelError(f"{where}: MODIFIED_CAM_CLAY takes neither E_inc nor c_inc")

    def _check_hoek_brown(self, where: str) -> None:
        """The Hoek-Brown parameters against the model, its drainage and depth laws."""
        hb = self.model is SoilModel.HOEK_BROWN
        if hb != (self.hoek_brown is not None):
            raise ModelError(f"{where}: HOEK_BROWN needs hoek_brown=HoekBrown(...), and only it takes one")
        if self.hoek_brown is not None and not isinstance(self.hoek_brown, HoekBrown):
            raise ModelError(f"{where}: hoek_brown is a HoekBrown, got {self.hoek_brown!r}")
        if not hb:
            return
        if self.E_inc != 0 or self.c_inc != 0:
            raise ModelError(f"{where}: HOEK_BROWN takes neither E_inc nor c_inc")
        if not 0 <= self.nu < 0.5:
            raise ModelError(f"{where}: HOEK_BROWN needs nu in [0, 0.5), got {self.nu}")

    def _check_anisotropy(self, where: str) -> None:
        """The anisotropic elasticity against the model, its drainage and depth law."""
        if self.anisotropy is None:
            return
        if not isinstance(self.anisotropy, (TransverseIsotropy, Orthotropy)):
            raise ModelError(f"{where}: anisotropy is a TransverseIsotropy or an Orthotropy, got {self.anisotropy!r}")
        if self.model is not SoilModel.LINEAR_ELASTIC:
            raise ModelError(f"{where}: anisotropy applies to LINEAR_ELASTIC only, got {self.model.name}")
        if self.E_inc != 0:
            raise ModelError(f"{where}: an anisotropic elasticity takes no E_inc")
        if self.drainage is Drainage.UNDRAINED_C:
            raise ModelError(f"{where}: an anisotropic elasticity does not admit UNDRAINED_C (isotropic E_u, nu_u)")

    def _check_jointed_rock(self, where: str) -> None:
        """The Jointed Rock parameters against the model and its depth laws."""
        jr = self.model is SoilModel.JOINTED_ROCK
        if jr != (self.jointed_rock is not None):
            raise ModelError(f"{where}: JOINTED_ROCK needs jointed_rock=JointedRock(...), and only it takes one")
        if self.jointed_rock is not None and not isinstance(self.jointed_rock, JointedRock):
            raise ModelError(f"{where}: jointed_rock is a JointedRock, got {self.jointed_rock!r}")
        if jr and (self.E_inc != 0 or self.c_inc != 0):
            raise ModelError(f"{where}: JOINTED_ROCK takes neither E_inc nor c_inc")

    def _check_ngi_adp(self, where: str) -> None:
        """The NGI-ADP parameters against the model, its drainage, depth laws and history."""
        adp = self.model is SoilModel.NGI_ADP
        if adp != (self.ngi_adp is not None):
            raise ModelError(f"{where}: NGI_ADP needs ngi_adp=NgiAdp(...), and only it takes one")
        if self.ngi_adp is not None and not isinstance(self.ngi_adp, NgiAdp):
            raise ModelError(f"{where}: ngi_adp is an NgiAdp, got {self.ngi_adp!r}")
        if not adp:
            return
        if self.drainage is not Drainage.UNDRAINED_C:
            raise ModelError(f"{where}: NGI_ADP takes UNDRAINED_C only (total stresses), got {self.drainage.name}")
        if self.shansep is None and not self.c > 0:
            raise ModelError(f"{where}: NGI_ADP needs c > 0, its active strength s_u^A at y_ref")
        if self.E_inc != 0:
            raise ModelError(f"{where}: NGI_ADP takes no E_inc (G_ur is proportional to s_u^A)")
        if self.shansep is None and (self.OCR != 1 or self.POP != 0):
            raise ModelError(f"{where}: NGI_ADP takes neither OCR nor POP without shansep (its strengths hold the history)")

    def _check_sekiguchi_ohta(self, where: str) -> None:
        """The Sekiguchi-Ohta parameters against the model and its depth laws."""
        so = self.model is SoilModel.SEKIGUCHI_OHTA
        if so != (self.sekiguchi_ohta is not None):
            raise ModelError(f"{where}: SEKIGUCHI_OHTA needs sekiguchi_ohta=SekiguchiOhta(...), and only it takes one")
        if self.sekiguchi_ohta is not None and not isinstance(self.sekiguchi_ohta, SekiguchiOhta):
            raise ModelError(f"{where}: sekiguchi_ohta is a SekiguchiOhta, got {self.sekiguchi_ohta!r}")
        if so and (self.E_inc != 0 or self.c_inc != 0):
            raise ModelError(f"{where}: SEKIGUCHI_OHTA takes neither E_inc nor c_inc")

    def _check_pm4sand(self, where: str) -> None:
        """The PM4Sand parameters against the model, its depth laws and its history."""
        pm4 = self.model is SoilModel.PM4SAND
        if pm4 != (self.pm4sand is not None):
            raise ModelError(f"{where}: PM4SAND needs pm4sand=Pm4Sand(...), and only it takes one")
        if self.pm4sand is not None and not isinstance(self.pm4sand, Pm4Sand):
            raise ModelError(f"{where}: pm4sand is a Pm4Sand, got {self.pm4sand!r}")
        if pm4:
            self._check_starts_in_place(where)

    def _check_pm4silt(self, where: str) -> None:
        """The PM4Silt parameters against the model, its depth laws and its history."""
        silt = self.model is SoilModel.PM4SILT
        if silt != (self.pm4silt is not None):
            raise ModelError(f"{where}: PM4SILT needs pm4silt=Pm4Silt(...), and only it takes one")
        if self.pm4silt is not None and not isinstance(self.pm4silt, Pm4Silt):
            raise ModelError(f"{where}: pm4silt is a Pm4Silt, got {self.pm4silt!r}")
        if silt:
            self._check_starts_in_place(where)

    def _check_concrete(self, where: str) -> None:
        """The Concrete parameters against the model, its drainage and its depth laws."""
        concrete = self.model is SoilModel.CONCRETE
        if concrete != (self.concrete is not None):
            raise ModelError(f"{where}: CONCRETE needs concrete=Concrete(...), and only it takes one")
        if self.concrete is not None and not isinstance(self.concrete, Concrete):
            raise ModelError(f"{where}: concrete is a Concrete, got {self.concrete!r}")
        if not concrete:
            return
        if self.drainage not in (Drainage.DRAINED, Drainage.NON_POROUS):
            raise ModelError(f"{where}: CONCRETE takes the drainages DRAINED and NON_POROUS only")
        if self.E_inc != 0 or self.c_inc != 0 or self.OCR != 1 or self.POP != 0:
            raise ModelError(f"{where}: CONCRETE takes neither E_inc, c_inc, OCR nor POP")

    def _check_norsand(self, where: str) -> None:
        """The NorSand parameters against the model, its depth laws and its history."""
        nor = self.model is SoilModel.NORSAND
        if nor != (self.norsand is not None):
            raise ModelError(f"{where}: NORSAND needs norsand=NorSand(...), and only it takes one")
        if self.norsand is not None and not isinstance(self.norsand, NorSand):
            raise ModelError(f"{where}: norsand is a NorSand, got {self.norsand!r}")
        if nor:
            self._check_starts_in_place(where)

    def _check_sanisand_ms(self, where: str) -> None:
        """The SANISAND-MS parameters against the model, its depth laws and its history."""
        memory = self.model is SoilModel.SANISAND_MS
        if memory != (self.sanisand_ms is not None):
            raise ModelError(f"{where}: SANISAND_MS needs sanisand_ms=SanisandMs(...), and only it takes one")
        if self.sanisand_ms is not None and not isinstance(self.sanisand_ms, SanisandMs):
            raise ModelError(f"{where}: sanisand_ms is a SanisandMs, got {self.sanisand_ms!r}")
        if memory:
            self._check_starts_in_place(where)

    def _check_ubc3d(self, where: str) -> None:
        """The UBC3D-PLM parameters against the model, its depth laws and its history."""
        ubc = self.model is SoilModel.UBC3D_PLM
        if ubc != (self.ubc3d is not None):
            raise ModelError(f"{where}: UBC3D_PLM needs ubc3d=Ubc3dPlm(...), and only it takes one")
        if self.ubc3d is not None and not isinstance(self.ubc3d, Ubc3dPlm):
            raise ModelError(f"{where}: ubc3d is a Ubc3dPlm, got {self.ubc3d!r}")
        if ubc:
            self._check_starts_in_place(where)

    def _check_hypoplastic(self, where: str) -> None:
        """The hypoplastic parameters against the model, its depth laws and its history."""
        hypo = self.model is SoilModel.HYPOPLASTIC
        if hypo != (self.hypoplastic is not None):
            raise ModelError(f"{where}: HYPOPLASTIC needs hypoplastic=Hypoplastic(...) or HypoplasticClay(...), and only it takes one")
        if self.hypoplastic is not None and not isinstance(self.hypoplastic, (Hypoplastic, HypoplasticClay)):
            raise ModelError(f"{where}: hypoplastic is a Hypoplastic or a HypoplasticClay, got {self.hypoplastic!r}")
        if hypo:
            self._check_starts_in_place(where)

    def _check_barcelona(self, where: str) -> None:
        """The Barcelona parameters against the model, its drainage and its depth laws."""
        unsaturated = self.model is SoilModel.BARCELONA
        if unsaturated != (self.barcelona is not None):
            raise ModelError(f"{where}: BARCELONA needs barcelona=Barcelona(...), and only it takes one")
        if self.barcelona is not None and not isinstance(self.barcelona, Barcelona):
            raise ModelError(f"{where}: barcelona is a Barcelona, got {self.barcelona!r}")
        if not unsaturated:
            return
        if self.drainage is not Drainage.DRAINED:
            raise ModelError(f"{where}: BARCELONA takes DRAINED only, got {self.drainage.name}")
        if self.E_inc != 0 or self.c_inc != 0:
            raise ModelError(f"{where}: BARCELONA takes neither E_inc nor c_inc")

    def _check_casm(self, where: str) -> None:
        """The CASM parameters against the model, its depth laws and its history."""
        unified = self.model is SoilModel.CASM
        if unified != (self.casm is not None):
            raise ModelError(f"{where}: CASM needs casm=Casm(...), and only it takes one")
        if self.casm is None:
            return
        if not isinstance(self.casm, Casm):
            raise ModelError(f"{where}: casm is a Casm, got {self.casm!r}")
        if self.E_inc != 0 or self.c_inc != 0:
            raise ModelError(f"{where}: CASM takes neither E_inc nor c_inc")
        if self.casm.Gamma is not None and (self.OCR != 1 or self.POP != 0):
            raise ModelError(f"{where}: CASM: the preconsolidation follows from Gamma and void_ratio, neither OCR nor POP")

    def _check_starts_in_place(self, where: str) -> None:
        """A law whose memory starts from the stress in place: no depth law, no given history."""
        if self.E_inc != 0 or self.c_inc != 0:
            raise ModelError(f"{where}: {self.model.name} takes neither E_inc nor c_inc")
        if self.OCR != 1 or self.POP != 0:
            raise ModelError(f"{where}: {self.model.name} takes neither OCR nor POP (its memory starts from the stress in place)")

    def _check_shansep(self, where: str) -> None:
        """The SHANSEP strength against the model, its drainage and the strength with depth."""
        if self.shansep is None:
            return
        if not isinstance(self.shansep, Shansep):
            raise ModelError(f"{where}: shansep is a Shansep, got {self.shansep!r}")
        tresca = self.model is SoilModel.MOHR_COULOMB and self.drainage in (Drainage.UNDRAINED_B, Drainage.UNDRAINED_C)
        if not (tresca or self.model is SoilModel.NGI_ADP):
            raise ModelError(f"{where}: shansep needs MOHR_COULOMB with UNDRAINED_B or UNDRAINED_C, or NGI_ADP")
        if self.c_inc != 0:
            raise ModelError(f"{where}: shansep takes no c_inc (the strength follows the consolidation stress)")

    def _skeleton_poisson(self) -> float | None:
        """The Poisson's ratio of the elastic skeleton: nu_ur of the models that have one; None for an
        anisotropic elasticity, whose equivalent ratio is that of the kernel."""
        if self.anisotropy is not None or self.jointed_rock is not None:
            return None
        if self.hardening is not None:
            return self.hardening.nu_ur
        if self.sekiguchi_ohta is not None:
            return self.sekiguchi_ohta.nu_ur
        if self.pm4sand is not None:
            return self.pm4sand.nu
        if self.pm4silt is not None:
            return self.pm4silt.nu
        if self.concrete is not None:
            return self.concrete.nu
        if self.norsand is not None:
            return self.norsand.nu
        if self.ubc3d is not None:
            return self.ubc3d.nu
        if self.hypoplastic is not None:
            return self.hypoplastic.nu
        if self.casm is not None:
            return self.casm.nu
        if self.sanisand_ms is not None:
            return self.sanisand_ms.nu
        return self.soft_soil.nu_ur if self.soft_soil is not None else self.nu

    def _check_drainage(self, where: str) -> None:
        """The drainage type against the model and the undrained parameters."""
        d = self.drainage
        if d is Drainage.UNDRAINED_B and self.model is SoilModel.LINEAR_ELASTIC:
            raise ModelError(f"{where}: UNDRAINED_B (strength s_u) needs an elastoplastic model")
        effective_only = (SoilModel.SOFT_SOIL, SoilModel.MODIFIED_CAM_CLAY, SoilModel.HOEK_BROWN,
                          SoilModel.JOINTED_ROCK, SoilModel.SEKIGUCHI_OHTA, SoilModel.PM4SAND, SoilModel.NORSAND,
                          SoilModel.UBC3D_PLM, SoilModel.PM4SILT, SoilModel.USER_DEFINED, SoilModel.HYPOPLASTIC, SoilModel.CASM,
                          SoilModel.SANISAND_MS)
        if d in (Drainage.UNDRAINED_B, Drainage.UNDRAINED_C) and self.model in effective_only:
            raise ModelError(f"{where}: {self.model.name} takes DRAINED, UNDRAINED_A and NON_POROUS only, "
                             f"got {d.name}")
        if self.skempton_B is not None:
            if d not in (Drainage.UNDRAINED_A, Drainage.UNDRAINED_B):
                raise ModelError(f"{where}: skempton_B applies to UNDRAINED_A and UNDRAINED_B only")
            if not 0 < self.skempton_B < 1:
                raise ModelError(f"{where}: skempton_B must lie in (0, 1), got {self.skempton_B}")
        elif d in (Drainage.UNDRAINED_A, Drainage.UNDRAINED_B):
            nu = self._skeleton_poisson()
            if nu is not None and not nu < self.nu_u < 0.5:
                raise ModelError(f"{where}: nu_u must lie in (nu, 0.5) = ({nu}, 0.5), got {self.nu_u}")
        if d is Drainage.UNDRAINED_C:
            if self.model is not SoilModel.NGI_ADP:
                if self.E_u is None or not self.E_u > 0:
                    raise ModelError(f"{where}: UNDRAINED_C needs E_u > 0 [Pa], got {self.E_u}")
                check_units(where, {"E_u": MODULUS}, {"E_u": self.E_u})
            if not -1 < self.nu_u < 0.5:
                raise ModelError(f"{where}: nu_u must lie in (-1, 0.5), got {self.nu_u}")
        if self.c_inc < 0:
            raise ModelError(f"{where}: c_inc must be >= 0 [Pa/m], got {self.c_inc}")
        if not (math.isfinite(self.E_inc) and self.E_inc >= 0):
            raise ModelError(f"{where}: E_inc must be >= 0 [Pa/m], got {self.E_inc}")
        tresca = d in (Drainage.UNDRAINED_B, Drainage.UNDRAINED_C) and self.model is not SoilModel.LINEAR_ELASTIC
        if tresca and self.shansep is None and not (self.c > 0 or self.c_inc > 0):
            raise ModelError(f"{where}: the undrained strength s_u = c(y) is zero (c = 0 and c_inc = 0)")

    def _check_overconsolidation(self, where: str) -> None:
        """OCR, POP and K0_z of the K0 procedure."""
        if not self.OCR >= 1:
            raise ModelError(f"{where}: OCR must be >= 1, got {self.OCR}")
        if self.POP < 0:
            raise ModelError(f"{where}: POP must be >= 0 [Pa], got {self.POP}")
        if self.OCR != 1 and self.POP != 0:
            raise ModelError(f"{where}: give OCR or POP, not both")
        if self.K0_z is not None and not self.K0_z > 0:
            raise ModelError(f"{where}: K0_z must be > 0, got {self.K0_z}")

    def _raw(self) -> dict[str, Any]:
        return {"name": self.name, "model": self.model.value, "gamma_unsat": float(self.gamma_unsat),
                "gamma_sat": float(self.gamma_sat), "E": float(self.E), "nu": float(self.nu), "c": float(self.c),
                "phi": math.degrees(self.phi), "psi": math.degrees(self.psi),
                "tensile_strength": float(self.tensile_strength), "K0": self.K0, "drainage": self.drainage.value,
                "nu_u": float(self.nu_u), "E_u": float(self.E_u or 0.0), "c_inc": float(self.c_inc),
                "y_ref": float(self.y_ref), "OCR": float(self.OCR), "POP": float(self.POP), "K0_z": self.K0_z,
                "E_inc": float(self.E_inc), "skempton_B": self.skempton_B, "k_x": float(self.k_x),
                "k_y": float(self.k_x if self.k_y is None else self.k_y), "hydraulic": self.hydraulic._raw(),
                "porosity": float(self.porosity), "c_k": self.permeability_change_index,
                "hardening": None if self.hardening is None else self.hardening._raw(),
                "soft_soil": None if self.soft_soil is None else self.soft_soil._raw(),
                "modified_cam_clay": None if self.modified_cam_clay is None else self.modified_cam_clay._raw(),
                "hoek_brown": None if self.hoek_brown is None else self.hoek_brown._raw(),
                "anisotropy": None if self.anisotropy is None else self.anisotropy._raw(),
                "jointed_rock": None if self.jointed_rock is None else self.jointed_rock._raw(),
                "ngi_adp": None if self.ngi_adp is None else self.ngi_adp._raw(),
                "sekiguchi_ohta": None if self.sekiguchi_ohta is None else self.sekiguchi_ohta._raw(),
                "pm4sand": None if self.pm4sand is None else self.pm4sand._raw(),
                "norsand": None if self.norsand is None else self.norsand._raw(),
                "pm4silt": None if self.pm4silt is None else self.pm4silt._raw(),
                "concrete": None if self.concrete is None else self.concrete._raw(),
                "ubc3d": None if self.ubc3d is None else self.ubc3d._raw(),
                "hypoplastic": None if self.hypoplastic is None else self.hypoplastic._raw(),
                "barcelona": None if self.barcelona is None else self.barcelona._raw(),
                "casm": None if self.casm is None else self.casm._raw(),
                "sanisand_ms": None if self.sanisand_ms is None else self.sanisand_ms._raw(),
                "shansep": None if self.shansep is None else self.shansep._raw(), "rayleigh": self.rayleigh._raw(),
                "thermal": None if self.thermal is None else self.thermal._raw(),
                "rock_creep": None if self.rock_creep is None else self.rock_creep._raw(),
                "swelling": None if self.rock_swelling is None else self.rock_swelling._raw(),
                "viscoelasticity": None if self.viscoelasticity is None else self.viscoelasticity._raw(),
                "user_model": None if self.user_model is None else self.user_model._raw()}

@_strict
@dataclasses.dataclass(frozen=True)
class PhreaticLevel:
    """A phreatic level: a polyline in x, constant beyond its ends.

    Below it ``p_w = gamma_w (y_phr(x) - y)``; above it ``p_w = 0``.

    Attributes
    ----------
    points : sequence of (x, y)
        The vertices [m], x strictly increasing; one point gives a horizontal level.
    """

    points: Sequence[tuple[float, float]]

    def __post_init__(self) -> None:
        pts = tuple((float(x), float(y)) for x, y in self.points)
        if not pts:
            raise ModelError("PhreaticLevel: at least one point (no water: phreatic_level=None)")
        if any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
            raise ModelError("PhreaticLevel: x must increase strictly along the points")
        object.__setattr__(self, "points", pts)

def _segment(where: str, start: Sequence[float], end: Sequence[float]) -> tuple[tuple[float, float],
                                                                               tuple[float, float]]:
    """The ends of a load segment as floats; distinct."""
    a, b = (float(start[0]), float(start[1])), (float(end[0]), float(end[1]))
    if a == b:
        raise ModelError(f"{where}: start and end coincide")
    return a, b

def _arc_angle(value: float, where: str) -> float:
    """An arc angle [degrees]: finite, |angle| < 360 (0: straight), else a ModelError."""
    angle = float(value)
    if not (math.isfinite(angle) and abs(angle) < 360.0):
        raise ModelError(f"{where}: an arc angle lies in ]-360, 360[ degrees (0: straight), got {value}")
    return angle

def _positive(where: str, values: Mapping[str, float]) -> None:
    for name, v in values.items():
        if not (math.isfinite(v) and v > 0):
            raise ModelError(f"{where}: {name} must be > 0, got {v}")

def _finite(where: str, values: Mapping[str, float | None]) -> None:
    for name, v in values.items():
        if v is not None and not math.isfinite(v):
            raise ModelError(f"{where}: {name} must be finite, got {v}")

class LoadCategory(Choice):
    """The category of a load, which chooses its partial factor in a design phase
    (:mod:`grain.geo_design`); the calculation of the other phases ignores it."""

    PERMANENT_UNFAVOURABLE = "permanent_unfavourable"
    PERMANENT_FAVOURABLE = "permanent_favourable"
    VARIABLE_UNFAVOURABLE = "variable_unfavourable"
    VARIABLE_FAVOURABLE = "variable_favourable"
    ACCIDENTAL = "accidental"

@_strict
@dataclasses.dataclass(frozen=True)
class LineLoad:
    """A traction along the axes x, y on the element edges lying on a straight segment or an arc.

    The traction varies linearly along the segment from (``qx``, ``qy``) at ``start`` to
    (``qx_end``, ``qy_end``) at ``end``; it is uniform when the end values are None. At a point of
    an edge it takes the value at the point's projection on the segment (on an arc: at the
    fraction of the arc's angle from ``start``).

    Attributes
    ----------
    start, end : (x, y)
        The ends of the segment [m].
    qx, qy : float
        The traction at ``start`` [Pa] (force per unit length of edge and per metre out of plane);
        ``qy < 0`` pushes downwards.
    qx_end, qy_end : float or None
        The traction at ``end`` [Pa]; None: the value at ``start``.
    qx_inc, qy_inc : float
        Vertical gradient of the traction [Pa/m] (front and
        grouting pressures): ``qx_inc (y_ref - y)`` and ``qy_inc (y_ref - y)`` are added at the
        height y, over the whole segment.
    y_ref : float
        The height [m] from which the gradient counts.
    arc_angle : float
        0 (default): the support is the segment; otherwise the support is the arc of that angle
        [degrees] from ``start`` to ``end``, counter-clockwise positive (see
        :class:`GeometryLine`): it carries the load of the element edges lying on that arc.
    category : LoadCategory
        Which partial factor it takes in a design phase (default: permanent, unfavourable).
    """

    start: tuple[float, float]
    end: tuple[float, float]
    qx: float = 0.0
    qy: float = 0.0
    qx_end: float | None = None
    qy_end: float | None = None
    qx_inc: float = 0.0
    qy_inc: float = 0.0
    y_ref: float = 0.0
    arc_angle: float = 0.0
    category: LoadCategory = LoadCategory.PERMANENT_UNFAVOURABLE

    def __post_init__(self) -> None:
        a, b = _segment("LineLoad", self.start, self.end)
        object.__setattr__(self, "category", coerce(LoadCategory, self.category, "LineLoad.category"))
        object.__setattr__(self, "start", a)
        object.__setattr__(self, "end", b)
        object.__setattr__(self, "arc_angle", _arc_angle(self.arc_angle, "LineLoad"))
        _finite("LineLoad", {"qx": self.qx, "qy": self.qy, "qx_end": self.qx_end, "qy_end": self.qy_end,
                             "qx_inc": self.qx_inc, "qy_inc": self.qy_inc, "y_ref": self.y_ref})

    def _raw(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "qx": float(self.qx), "qy": float(self.qy),
                "qx_end": self.qx_end, "qy_end": self.qy_end, "frame": "global", "qx_inc": float(self.qx_inc),
                "qy_inc": float(self.qy_inc), "y_ref": float(self.y_ref), "arc_angle": self.arc_angle,
                "category": self.category.value}

@_strict
@dataclasses.dataclass(frozen=True)
class LocalLineLoad:
    """A traction along the axes of its segment or arc on the element edges lying on it.

    The axes of the segment are t = (end - start) / L and n, t turned by +90 degrees
    (n = (-t_y, t_x)); the traction is ``q_tangential t + q_normal n``. On an arc, t is the arc's
    unit tangent at the point, from ``start`` towards ``end``. On a boundary run with the soil on
    its right (a ground surface from left to right, a tunnel wall counter-clockwise) n points out
    of the soil, and ``q_normal < 0`` presses on it. The values vary linearly from ``start`` to
    ``end`` as in :class:`LineLoad`.

    Attributes
    ----------
    start, end : (x, y)
        The ends of the segment [m].
    q_tangential, q_normal : float
        The traction at ``start`` along t and n [Pa].
    q_tangential_end, q_normal_end : float or None
        The traction at ``end`` [Pa]; None: the value at ``start``.
    q_tangential_inc, q_normal_inc : float
        Vertical gradient of the traction along t and n [Pa/m], added as
        ``(y_ref - y)`` times it at the height y, as in :class:`LineLoad`; a tunnel face or a
        grouting pressure is ``q_normal`` with ``q_normal_inc``.
    y_ref : float
        The height [m] from which the gradient counts.
    arc_angle : float
        0 (default): the support is the segment; otherwise the arc of that angle [degrees] from
        ``start`` to ``end``, counter-clockwise positive (see :class:`GeometryLine`).
    category : LoadCategory
        Which partial factor it takes in a design phase (default: permanent, unfavourable).
    """

    start: tuple[float, float]
    end: tuple[float, float]
    q_tangential: float = 0.0
    q_normal: float = 0.0
    q_tangential_end: float | None = None
    q_normal_end: float | None = None
    q_tangential_inc: float = 0.0
    q_normal_inc: float = 0.0
    y_ref: float = 0.0
    arc_angle: float = 0.0
    category: LoadCategory = LoadCategory.PERMANENT_UNFAVOURABLE

    def __post_init__(self) -> None:
        a, b = _segment("LocalLineLoad", self.start, self.end)
        object.__setattr__(self, "category", coerce(LoadCategory, self.category, "LocalLineLoad.category"))
        object.__setattr__(self, "start", a)
        object.__setattr__(self, "end", b)
        object.__setattr__(self, "arc_angle", _arc_angle(self.arc_angle, "LocalLineLoad"))
        _finite("LocalLineLoad", {"q_tangential": self.q_tangential, "q_normal": self.q_normal,
                                  "q_tangential_end": self.q_tangential_end, "q_normal_end": self.q_normal_end,
                                  "q_tangential_inc": self.q_tangential_inc, "q_normal_inc": self.q_normal_inc,
                                  "y_ref": self.y_ref})

    def _raw(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "qx": float(self.q_tangential), "qy": float(self.q_normal),
                "qx_end": self.q_tangential_end, "qy_end": self.q_normal_end, "frame": "local",
                "qx_inc": float(self.q_tangential_inc), "qy_inc": float(self.q_normal_inc), "y_ref": float(self.y_ref),
                "arc_angle": self.arc_angle, "category": self.category.value}

class LineEdge(NamedTuple):
    """A mesh edge on a line of the geometry (``Mesh.line_edges``).

    Attributes
    ----------
    line : int
        The line's row in ``Geometry.lines``.
    nodes : ndarray of int, shape (3,) or (5,)
        The line's own nodes (plates and geogrids), from the line's start towards its end.
    left, right : ndarray of int
        The nodes of the soil element on each side: ``nodes`` on a side without interface, their
        copies (same positions) on a side with an interface.
    curved : bool
        The edge lies on an arc, its nodes on it.
    """

    line: int
    nodes: IntArray
    left: IntArray
    right: IntArray
    curved: bool = False

@dataclasses.dataclass(frozen=True)
class Mesh:
    """A mesh of T6 or T15 triangles.

    Node order of an element: the corners counter-clockwise; T6: the mid-side nodes of the edges 01,
    12, 20; T15: three nodes per edge at 1/4, 1/2, 3/4 of the edges 01, 12, 20 (in each edge's
    direction), then the interior nodes of barycentric coordinates (1/2, 1/4, 1/4),
    (1/4, 1/2, 1/4), (1/4, 1/4, 1/2).

    Attributes
    ----------
    nodes : ndarray, shape (n, 2)
        Node coordinates (x, y) [m].
    elements : ndarray of int, shape (m, 6) or (m, 15)
        The node rows of each element.
    element_cluster : ndarray of int, shape (m,)
        The cluster of each element, numbered from 1.
    cluster_count : int
        The number of clusters.
    element_type : ElementType
        ``T6`` (default) or ``T15``.
    line_edges : tuple of LineEdge
        The mesh edges on the lines of the geometry (free mesher), each line's from its start to
        its end.
    point_nodes : ndarray of int
        Per point of the geometry, its node (-1 for a point outside the soil).
    geometry : Geometry or None
        The meshed geometry (None for a structured mesh): its lines and points are those the
        structures, point loads and prescribed displacements name.
    """

    nodes: FloatArray
    elements: IntArray
    element_cluster: IntArray
    cluster_count: int
    element_type: ElementType = ElementType.T6
    line_edges: tuple[LineEdge, ...] = ()
    point_nodes: IntArray = dataclasses.field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    geometry: Geometry | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "element_type", coerce(ElementType, self.element_type, "Mesh.element_type"))
        object.__setattr__(self, "line_edges", tuple(self.line_edges))

    def edges_of(self, line: GeometryLine) -> tuple[LineEdge, ...]:
        """The mesh edges of a line of the geometry, from its start to its end."""
        index = self._line_index(line, "Mesh.edges_of")
        return tuple(e for e in self.line_edges if e.line == index)

    def node_of(self, point: GeometryPoint) -> int:
        """The node of a point of the geometry (NotFoundError outside the soil)."""
        node = int(self.point_nodes[self._point_index(point, "Mesh.node_of")])
        if node < 0:
            raise NotFoundError(f"Mesh.node_of: the point {point.position!r} lies outside the soil")
        return node

    def _line_index(self, line: GeometryLine, where: str) -> int:
        lines = () if self.geometry is None else self.geometry.lines
        for i, candidate in enumerate(lines):
            if candidate is line:
                return i
        raise ModelError(f"{where}: the line {line.start!r} -> {line.end!r} is not a line of the mesh's geometry")

    def _point_index(self, point: GeometryPoint, where: str) -> int:
        points = () if self.geometry is None else self.geometry.points
        for i, candidate in enumerate(points):
            if candidate is point:
                return i
        raise ModelError(f"{where}: the point {point.position!r} is not a point of the mesh's geometry")

    def __repr__(self) -> str:
        return (f"<grain.geo.Mesh: {len(self.nodes)} nodes, {len(self.elements)} {self.element_type.value} elements, "
                f"{self.cluster_count} clusters>")

    def _raw(self) -> dict[str, Any]:
        return {"nodes": [(float(x), float(y)) for x, y in self.nodes],
                "elements": [[int(v) for v in e] for e in self.elements],
                "element_cluster": [int(c) - 1 for c in self.element_cluster],
                "cluster_count": int(self.cluster_count), "element_type": self.element_type.value,
                "line_edges": [{"line": e.line, "nodes": e.nodes.tolist(), "left": e.left.tolist(),
                                "right": e.right.tolist(), "curved": bool(e.curved)} for e in self.line_edges],
                "point_nodes": [int(n) for n in self.point_nodes]}

def _point(p: Sequence[float], where: str) -> tuple[float, float]:
    """A point (x, y) as two finite floats, else a ModelError."""
    if len(p) != 2:
        raise ModelError(f"{where}: a point is (x, y), got {tuple(p)!r}")
    x, y = float(p[0]), float(p[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ModelError(f"{where}: coordinates must be finite, got {(x, y)!r}")
    return x, y

def _refinement(value: float, where: str) -> float:
    if not value > 0:
        raise ModelError(f"{where}: refinement must be > 0, got {value}")
    return float(value)

@_strict
@dataclasses.dataclass(frozen=True)
class SoilPolygon:
    """A soil polygon of a geometry: simple, closed implicitly, either orientation.

    Attributes
    ----------
    vertices : sequence of (x, y)
        At least 3 distinct vertices [m]; the last one is joined to the first (repeating the first
        vertex at the end is accepted).
    refinement : float
        Local element size factor r_o (< 1: finer), applied to the clusters it covers.
    arc_angles : sequence of float
        Empty (straight sides, default), or one angle [degrees] per vertex: the side from vertex k
        to vertex k + 1 (the last to the first) is the arc of that angle, counter-clockwise
        positive, 0 for a straight side (see :class:`GeometryLine`). With curved sides two
        vertices suffice (a disk: two half circles).
    """

    vertices: Sequence[tuple[float, float]]
    refinement: float = 1.0
    arc_angles: Sequence[float] = ()

    def __post_init__(self) -> None:
        pts = tuple(_point(v, "SoilPolygon") for v in self.vertices)
        angles = tuple(_arc_angle(a, "SoilPolygon") for a in self.arc_angles)
        if angles and len(angles) != len(pts):
            raise ModelError(f"SoilPolygon: one arc angle per vertex, got {len(angles)} for {len(pts)} vertices")
        if len(pts) < (2 if any(angles) else 3):
            raise ModelError(f"SoilPolygon: at least 3 vertices (2 with an arc), got {len(pts)}")
        object.__setattr__(self, "vertices", pts)
        object.__setattr__(self, "arc_angles", angles)
        object.__setattr__(self, "refinement", _refinement(self.refinement, "SoilPolygon"))

class LineEnd(Choice):
    """An end of a geometry line."""

    START = "start"
    END = "end"

@_strict
@dataclasses.dataclass(frozen=True)
class GeometryLine:
    """A straight line or an arc kept as a chain of mesh edges (a load, a structure, an interface),
    clipped to the soil.

    An arc runs from ``start`` to ``end`` with the angle ``arc_angle``, counter-clockwise positive:
    its radius is R = c / (2 |sin(angle / 2)|), c the chord, its centre on the left of the chord for
    0 < angle < 180 degrees. The mesher cuts it into chords of at most 10 degrees, keeps the nodes
    it inserts on it on the arc and places the element edge nodes on it.
    Plates, geogrids, interfaces, line springs, loads and prescribed displacements follow the arc.

    Attributes
    ----------
    start, end : (x, y)
        The ends of the line [m].
    refinement : float
        Local element size factor r_o along the line (< 1: finer).
    interface_left, interface_right : bool
        The soil on that side of the line (seen from start towards end) gets its own nodes along
        the line, joined to the line's nodes by an :class:`Interface`. At an end of the
        line inside the soil the node stays shared; at an end on a free boundary of the soil it is
        doubled too.
    arc_angle : float
        0 (default): a straight line; otherwise the arc's angle [degrees], in ]-360, 360[.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    refinement: float = 1.0
    interface_left: bool = False
    interface_right: bool = False
    arc_angle: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _point(self.start, "GeometryLine.start"))
        object.__setattr__(self, "end", _point(self.end, "GeometryLine.end"))
        if self.start == self.end:
            raise ModelError("GeometryLine: start and end coincide")
        object.__setattr__(self, "refinement", _refinement(self.refinement, "GeometryLine"))
        object.__setattr__(self, "arc_angle", _arc_angle(self.arc_angle, "GeometryLine"))

    def prolonged(self, length: float, beyond: LineEnd = LineEnd.END) -> GeometryLine:
        """The straight line that prolongs this one beyond an end, with its interface sides.

        At an end inside the soil, a structure's corner or a wall's toe, the soil node is shared with the
        structure and the contact stress peaks. An :class:`Interface` with R_inter = 1 on the prolonged
        line lets the soil slip there. An arc is prolonged along its tangent.

        Parameters
        ----------
        length : float
            Length of the new line [m], > 0: about the size of a few elements.
        beyond : LineEnd
            The end prolonged, ``END`` by default.

        Returns
        -------
        GeometryLine
            In the direction of this line, so that left and right keep their meaning; same refinement.

        Examples
        --------
        >>> from grain import geo
        >>> wall = geo.GeometryLine((2, 5), (2, 0), interface_left=True)
        >>> toe = wall.prolonged(0.5)
        >>> toe.start, toe.end, toe.interface_left
        ((2.0, 0.0), (2.0, -0.5), True)
        """
        if not (math.isfinite(length) and length > 0):
            raise ModelError(f"GeometryLine.prolonged: length must be > 0, got {length}")
        end = coerce(LineEnd, beyond, "GeometryLine.prolonged: beyond")
        chord = math.atan2(self.end[1] - self.start[1], self.end[0] - self.start[0])
        turn = math.radians(self.arc_angle) / 2
        direction = chord + (turn if end is LineEnd.END else -turn)
        dx, dy = length * math.cos(direction), length * math.sin(direction)
        if self.arc_angle == 0:
            span = math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])
            dx, dy = length * (self.end[0] - self.start[0]) / span, length * (self.end[1] - self.start[1]) / span
        if end is LineEnd.END:
            new = (self.end, (self.end[0] + dx, self.end[1] + dy))
        else:
            new = ((self.start[0] - dx, self.start[1] - dy), self.start)
        return GeometryLine(*new, refinement=self.refinement, interface_left=self.interface_left, interface_right=self.interface_right)

@_strict
@dataclasses.dataclass(frozen=True)
class GeometryPoint:
    """A point kept as a mesh node (a point load, an anchor end); dropped outside the soil.

    Attributes
    ----------
    position : (x, y)
        The point [m].
    refinement : float
        Local element size factor r_o around the point (< 1: finer).
    """

    position: tuple[float, float]
    refinement: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _point(self.position, "GeometryPoint"))
        object.__setattr__(self, "refinement", _refinement(self.refinement, "GeometryPoint"))

@_strict
@dataclasses.dataclass(frozen=True)
class Geometry:
    """A 2D geometry: soil polygons (the last drawn wins where they overlap), lines and points.

    Attributes
    ----------
    polygons : sequence of SoilPolygon
        At least one soil polygon.
    lines : sequence of GeometryLine
        Lines kept as mesh edges.
    points : sequence of GeometryPoint
        Points kept as mesh nodes.
    """

    polygons: Sequence[SoilPolygon]
    lines: Sequence[GeometryLine] = ()
    points: Sequence[GeometryPoint] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "polygons", tuple(self.polygons))
        object.__setattr__(self, "lines", tuple(self.lines))
        object.__setattr__(self, "points", tuple(self.points))
        if not self.polygons:
            raise ModelError("Geometry: at least one soil polygon")

    def __repr__(self) -> str:
        return (f"<grain.geo.Geometry: {len(self.polygons)} polygon(s), {len(self.lines)} line(s), "
                f"{len(self.points)} point(s)>")

    def _raw(self) -> dict[str, Any]:
        return {"polygons": [{"vertices": list(p.vertices), "refinement": p.refinement,
                              "arc_angles": list(p.arc_angles)} for p in self.polygons],
                "lines": [{"start": ln.start, "end": ln.end, "refinement": ln.refinement,
                           "interface_left": bool(ln.interface_left), "interface_right": bool(ln.interface_right),
                           "arc_angle": ln.arc_angle} for ln in self.lines],
                "points": [{"position": pt.position, "refinement": pt.refinement} for pt in self.points]}

class InterfaceSide(Choice):
    """The side of a geometry line, seen from its start towards its end."""

    LEFT = "left"
    RIGHT = "right"

class PlateInteraction(Choice):
    """The interaction surface (N, M) of an elastoplastic plate."""

    DIAMOND = "diamond"
    ELLIPSE = "ellipse"

class EmbeddedBeamConnection(Choice):
    """How the head of an embedded beam row is connected to its geometry point."""

    RIGID = "rigid"
    HINGED = "hinged"

class EmbeddedBeamBehaviour(Choice):
    """What an embedded beam row models."""

    PILE = "pile"
    GROUT_BODY = "grout_body"

class InterfaceStatus(enum.IntEnum):
    """The state of an interface node pair at the end of a phase (``InterfaceStresses.status``).

    Examples
    --------
    >>> from grain import geo
    >>> geo.InterfaceStatus(1).name, int(geo.InterfaceStatus.GAP)
    ('SLIP', 2)
    """

    ELASTIC = 0
    SLIP = 1
    GAP = 2

@_strict
@dataclasses.dataclass(frozen=True)
class PlateStrength:
    """The plastic limits of an elastoplastic plate and its interaction surface.

    Attributes
    ----------
    Mp : float
        Plastic moment [N m/m], > 0.
    Np_compression, Np_tension : float
        Axial limits [N/m], > 0 (default unbounded: the limit |M| <= M_p alone); N_p is the
        one of the sign of N.
    interaction : PlateInteraction
        The surface: the diamond |N| / N_p + |M| / M_p <= 1 (default) or the ellipse
        (N / N_p)^2 + (M / M_p)^2 <= 1.
    """

    Mp: float  # noqa: N815
    Np_compression: float = math.inf  # noqa: N815
    Np_tension: float = math.inf  # noqa: N815
    interaction: PlateInteraction = PlateInteraction.DIAMOND

    def __post_init__(self) -> None:
        if not (self.Mp > 0 and self.Np_compression > 0 and self.Np_tension > 0):
            raise ModelError("PlateStrength: Mp, Np_compression and Np_tension must be > 0")
        object.__setattr__(self, "interaction", coerce(PlateInteraction, self.interaction, "PlateStrength.interaction"))

@_strict
@dataclasses.dataclass(frozen=True)
class PlateMaterial:
    """The section of a plate (a Mindlin beam per metre out of plane).

    Attributes
    ----------
    name : str
        The material's name.
    EA : float
        Axial stiffness [N/m], > 0.
    EI : float
        Bending stiffness [N m^2/m], > 0.
    nu : float
        Poisson's ratio [-], in (-1, 0.5): the shear stiffness kGA = 5 EA / (12 (1 + nu)).
    w : float
        Weight [N/m/m], >= 0, added to the soil's.
    strength : PlateStrength or None
        The plastic limits; None: elastic.
    EA2 : float or None
        Hoop axial stiffness [N/m], > 0, of a shell of revolution in axisymmetry; None: EA (isotropic). Not used in plane strain.
    rayleigh : RayleighDamping
        The damping of the plate in the dynamic phases (default: none).
    expansion : float
        Linear thermal expansion coefficient alpha [1/K], >= 0: the
        plate follows the temperature of the soil it is in, and that given to it
        (:attr:`Phase.heating`). For a plate continuous out of plane in plane strain, alpha (1 + nu).
    thermal_thickness : float or None
        The distance d between its faces [m], > 0: a difference of temperature D between them bends
        the free plate to the curvature alpha D / d; None: sqrt(12 EI / EA).
    """

    name: str
    EA: float  # noqa: N815
    EI: float  # noqa: N815
    nu: float = 0.0
    w: float = 0.0
    strength: PlateStrength | None = None
    EA2: float | None = None  # noqa: N815
    rayleigh: RayleighDamping = RayleighDamping()
    expansion: float = 0.0
    thermal_thickness: float | None = None

    def __post_init__(self) -> None:
        where = f"PlateMaterial {self.name!r}"
        if not (self.EA > 0 and self.EI > 0 and math.isfinite(self.EA) and math.isfinite(self.EI)):
            raise ModelError(f"{where}: EA and EI must be finite and > 0")
        if not -1 < self.nu < 0.5:
            raise ModelError(f"{where}: nu must lie in (-1, 0.5), got {self.nu}")
        if not (self.w >= 0 and math.isfinite(self.w)):
            raise ModelError(f"{where}: w must be finite and >= 0 [N/m/m], got {self.w}")
        if self.EA2 is not None and not (self.EA2 > 0 and math.isfinite(self.EA2)):
            raise ModelError(f"{where}: EA2 must be finite and > 0 [N/m], got {self.EA2}")
        _check_rayleigh(where, self.rayleigh)
        _check_expansion(where, self.expansion)
        if self.thermal_thickness is not None and not (self.thermal_thickness > 0 and math.isfinite(self.thermal_thickness)):
            raise ModelError(f"{where}: thermal_thickness must be finite and > 0 [m], got {self.thermal_thickness}")

    def _raw(self) -> dict[str, Any]:
        s = self.strength
        return {"name": self.name, "EA": float(self.EA), "EI": float(self.EI), "nu": float(self.nu),
                "w": float(self.w), "EA2": None if self.EA2 is None else float(self.EA2),
                "elastoplastic": s is not None,
                "Np_c": math.inf if s is None else float(s.Np_compression),
                "Np_t": math.inf if s is None else float(s.Np_tension), "Mp": math.inf if s is None else float(s.Mp),
                "interaction": "diamond" if s is None else s.interaction.value, "rayleigh": self.rayleigh._raw(),
                "expansion": float(self.expansion),
                "thermal_thickness": None if self.thermal_thickness is None else float(self.thermal_thickness)}

@_strict
@dataclasses.dataclass(frozen=True)
class GeogridMaterial:
    """The section of a geogrid: a bar in tension only.

    Attributes
    ----------
    name : str
        The material's name.
    EA : float
        Axial stiffness [N/m], > 0.
    Np : float
        Tensile limit [N/m], > 0 (default unbounded).
    expansion : float
        Linear thermal expansion coefficient alpha [1/K], >= 0: the geogrid
        follows the temperature of the soil it is in.
    """

    name: str
    EA: float  # noqa: N815
    Np: float = math.inf  # noqa: N815
    expansion: float = 0.0

    def __post_init__(self) -> None:
        if not (self.EA > 0 and math.isfinite(self.EA) and self.Np > 0):
            raise ModelError(f"GeogridMaterial {self.name!r}: EA must be finite and > 0, Np > 0")
        _check_expansion(f"GeogridMaterial {self.name!r}", self.expansion)

    def _raw(self) -> dict[str, Any]:
        return {"name": self.name, "EA": float(self.EA), "Np": float(self.Np), "expansion": float(self.expansion)}

@_strict
@dataclasses.dataclass(frozen=True)
class AnchorMaterial:
    """The section of an anchor: an elastic spring, bounded, with an optional residual strength, or
    a tabulated force-elongation curve.

    Attributes
    ----------
    name : str
        The material's name.
    EA : float
        Axial stiffness of one anchor [N], > 0.
    spacing : float
        Out-of-plane spacing L_s of the anchors [m], > 0: the plane model carries EA / L_s.
    F_max_tension, F_max_compression : float
        Force limits of one anchor [N], > 0 (default unbounded).
    F_residual_tension, F_residual_compression : float or None
        Residual limits of one anchor [N], in (0, F_max]: once a limit has been reached, the anchor
        holds at most its residual force (None: the limit itself).
    force_elongation : sequence of (float, float)
        Tabulated law: points (dL [m], F [N]) of the force of one anchor against its elongation,
        tension positive, dL strictly increasing, through (0, 0); nonlinear elastic, piecewise
        linear, constant beyond the first and last points. Empty (default): the spring of EA. With a
        table, EA serves only as a scale, and the limits, residual forces and prestress are refused.
    expansion : float
        Linear thermal expansion coefficient alpha [1/K], >= 0, for the changes
        of temperature given to the anchors (:attr:`Phase.heating`); that of the soil does not act.
    """

    name: str
    EA: float  # noqa: N815
    spacing: float = 1.0
    F_max_tension: float = math.inf  # noqa: N815
    F_max_compression: float = math.inf  # noqa: N815
    F_residual_tension: float | None = None  # noqa: N815
    F_residual_compression: float | None = None  # noqa: N815
    force_elongation: Sequence[tuple[float, float]] = ()
    expansion: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "force_elongation",
                           tuple((float(dL), float(F)) for dL, F in self.force_elongation))
        where = f"AnchorMaterial {self.name!r}"
        if not (self.EA > 0 and math.isfinite(self.EA)):
            raise ModelError(f"{where}: EA must be finite and > 0 [N]")
        if not (self.spacing > 0 and math.isfinite(self.spacing)):
            raise ModelError(f"{where}: spacing must be finite and > 0 [m]")
        _check_expansion(where, self.expansion)
        if not (self.F_max_tension > 0 and self.F_max_compression > 0):
            raise ModelError(f"{where}: F_max_tension and F_max_compression must be > 0 [N]")
        for res, peak, label in ((self.F_residual_tension, self.F_max_tension, "tension"),
                                 (self.F_residual_compression, self.F_max_compression, "compression")):
            if res is not None and not 0 < res <= peak:
                raise ModelError(f"{where}: F_residual_{label} must lie in (0, F_max_{label}] [N], got {res}")
        table = self.force_elongation
        if table:
            if len(table) < 2 or (0.0, 0.0) not in table or any(b[0] <= a[0] for a, b in zip(table, table[1:])):
                raise ModelError(f"{where}: force_elongation needs two or more points (dL [m], F [N]) with dL "
                                 "strictly increasing, through (0, 0)")
            if not all(math.isfinite(v) for point in table for v in point):
                raise ModelError(f"{where}: force_elongation holds a non-finite value")
            if (math.isfinite(self.F_max_tension) or math.isfinite(self.F_max_compression)
                    or self.F_residual_tension is not None or self.F_residual_compression is not None):
                raise ModelError(f"{where}: force_elongation excludes the limits and residual forces")

    def _raw(self) -> dict[str, Any]:
        return {"name": self.name, "EA": float(self.EA), "spacing": float(self.spacing),
                "F_max_t": float(self.F_max_tension), "F_max_c": float(self.F_max_compression),
                "F_res_t": self.F_residual_tension, "F_res_c": self.F_residual_compression,
                "table": [list(point) for point in self.force_elongation], "expansion": float(self.expansion)}

@_strict
@dataclasses.dataclass(frozen=True)
class Hinge:
    """A hinge at a plate end, with a rotational spring.

    The end turns with its own rotation phi_end; the spring M = k_phi (phi_end - phi_point) joins it
    to the rotation of its point, the one of the plates rigidly connected there, and is perfectly
    plastic at |M| = M_max. k_phi = 0 is a free hinge (M = 0).

    Attributes
    ----------
    k_phi : float
        Rotational stiffness [N m/rad/m], finite and >= 0.
    M_max : float
        Moment limit [N m/m], > 0 (default unbounded).
    """

    k_phi: float = 0.0
    M_max: float = math.inf  # noqa: N815

    def __post_init__(self) -> None:
        if not (self.k_phi >= 0 and math.isfinite(self.k_phi)):
            raise ModelError(f"Hinge: k_phi must be finite and >= 0 [N m/rad/m], got {self.k_phi}")
        if not self.M_max > 0:
            raise ModelError(f"Hinge: M_max must be > 0 [N m/m], got {self.M_max}")

    def _raw(self) -> tuple[float, float]:
        return (float(self.k_phi), float(self.M_max))

@_strict
@dataclasses.dataclass(frozen=True, eq=False)
class Plate:
    """A plate on a geometry line, sharing the soil's nodes.

    Attributes
    ----------
    name : str
        The plate's name (unique among the project's structures).
    line : GeometryLine
        Its line, one of the lines of the mesh's geometry.
    material : PlateMaterial
        Its section.
    hinge_start, hinge_end : Hinge or None
        The hinges at the line's start and end; None: the end is rigidly connected to the plates
        meeting there.
    prevent_punching : bool
        Keep elastic, in the phases where the plate is active, the soil stress points below its
        lower end within d_eq = sqrt(12 EI / EA) of it: no unrealistic
        vertical penetration; not a tip resistance, and refused on a horizontal plate.
    """

    name: str
    line: GeometryLine
    material: PlateMaterial
    hinge_start: Hinge | None = None
    hinge_end: Hinge | None = None
    prevent_punching: bool = False

    def __repr__(self) -> str:
        return f"<grain.geo.Plate {self.name!r}>"

@_strict
@dataclasses.dataclass(frozen=True, eq=False)
class Geogrid:
    """A geogrid on a geometry line: a bar in tension only.

    Attributes
    ----------
    name : str
        The geogrid's name (unique among the project's structures).
    line : GeometryLine
        Its line, one of the lines of the mesh's geometry.
    material : GeogridMaterial
        Its section.
    """

    name: str
    line: GeometryLine
    material: GeogridMaterial

    def __repr__(self) -> str:
        return f"<grain.geo.Geogrid {self.name!r}>"

@_strict
@dataclasses.dataclass(frozen=True, eq=False)
class Interface:
    """A soil-structure interface on one side of a geometry line.

    The line carries ``interface_left`` or ``interface_right`` for that side, so that the mesher
    gives the soil on that side its own nodes. Stiffness and strength come from the soil of the
    cluster on that side (or from ``material``): G_i = R_inter^2 G, nu_i = 0.45,
    k_n = E_oed,i / t_v, k_s = G_i / t_v with t_v = delta_v l_e (l_e the mean element size);
    c_i = R_inter c, tan(phi_i) = R_inter tan(phi), psi_i = 0 when R_inter < 1, tension cut-off
    R_inter sigma_t.

    Attributes
    ----------
    name : str
        The interface's name (unique among the project's structures).
    line : GeometryLine
        Its line, one of the lines of the mesh's geometry.
    side : InterfaceSide
        ``LEFT`` (default) or ``RIGHT`` of the line, seen from its start.
    R_inter : float
        Strength reduction factor, in (0, 1].
    R_inter_res : float or None
        Residual factor, in (0, 1] (None: R_inter): it replaces R_inter for the strength in safety
        phases, and elsewhere at a node pair from the state after its strength was reached (slip or
        gap), the stiffness keeping R_inter.
    delta_v : float
        Virtual thickness factor, > 0.
    material : SoilMaterial or None
        A dedicated soil material (None: the soil of the side's cluster in the phase).
    gap_closure : bool
        Once the tension cut-off has opened a gap, the normal stiffness is restored only when the
        gap has closed again (False, default: restored as soon as the opening decreases).
    """

    name: str
    line: GeometryLine
    side: InterfaceSide = InterfaceSide.LEFT
    R_inter: float = 1.0  # noqa: N815
    R_inter_res: float | None = None  # noqa: N815
    delta_v: float = 0.1
    material: SoilMaterial | None = None
    gap_closure: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "side", coerce(InterfaceSide, self.side, f"Interface {self.name!r}: side"))
        where = f"Interface {self.name!r}"
        if not 0 < self.R_inter <= 1:
            raise ModelError(f"{where}: R_inter must lie in (0, 1], got {self.R_inter}")
        if self.R_inter_res is not None and not 0 < self.R_inter_res <= 1:
            raise ModelError(f"{where}: R_inter_res must lie in (0, 1], got {self.R_inter_res}")
        if not (self.delta_v > 0 and math.isfinite(self.delta_v)):
            raise ModelError(f"{where}: delta_v must be finite and > 0, got {self.delta_v}")
        doubled = self.line.interface_left if self.side is InterfaceSide.LEFT else self.line.interface_right
        if not doubled:
            raise ModelError(f"{where}: its line has no interface on the {self.side.value} side "
                             f"(GeometryLine interface_{self.side.value}=True)")

    def __repr__(self) -> str:
        return f"<grain.geo.Interface {self.name!r}: {self.side.value}, R_inter {self.R_inter:g}>"

@_strict
@dataclasses.dataclass(frozen=True)
class FixedEnd:
    """The fixed end of a fixed-end anchor: a point at the equivalent length along a direction.

    Attributes
    ----------
    direction : (dx, dy)
        From the anchored point towards the fixed point (not null; normalized).
    length : float
        The equivalent length L_eq [m], > 0.
    """

    direction: tuple[float, float]
    length: float

    def __post_init__(self) -> None:
        dx, dy = _point(self.direction, "FixedEnd.direction")
        if math.hypot(dx, dy) == 0:
            raise ModelError("FixedEnd: the direction is null")
        object.__setattr__(self, "direction", (dx, dy))
        if not (self.length > 0 and math.isfinite(self.length)):
            raise ModelError(f"FixedEnd: length must be finite and > 0 [m], got {self.length}")

@_strict
@dataclasses.dataclass(frozen=True, eq=False)
class Anchor:
    """An anchor: a spring from a geometry point to another one, or to a fixed end, or the
    free length of a tie-back, to the head of a grout body.

    Its force per metre is N = (EA / L_s) / L a . (u_end - u_start), bounded by
    [-F_max_compression, F_max_tension] / L_s, with a the unit vector from start to end and L its
    length (L_eq for a fixed end).

    Attributes
    ----------
    name : str
        The anchor's name (unique among the project's structures).
    start : GeometryPoint
        The anchored point, one of the points of the mesh's geometry.
    end : GeometryPoint, FixedEnd or EmbeddedBeam
        The other point (node-to-node anchor), the fixed end, or a grout body whose head node the
        anchor joins (tie-back: the grout body is active wherever the anchor is).
    material : AnchorMaterial
        Its section.
    """

    name: str
    start: GeometryPoint
    end: GeometryPoint | FixedEnd | EmbeddedBeam
    material: AnchorMaterial

    def __post_init__(self) -> None:
        end = self.end
        position = end.position if isinstance(end, GeometryPoint) else end.head if isinstance(end, EmbeddedBeam) else None
        if end is self.start or position == self.start.position:
            raise ModelError(f"Anchor {self.name!r}: its ends coincide")

    def __repr__(self) -> str:
        kind = ("fixed-end" if isinstance(self.end, FixedEnd) else
                "tie-back" if isinstance(self.end, EmbeddedBeam) else "node-to-node")
        return f"<grain.geo.Anchor {self.name!r}: {kind}>"

@_strict
@dataclasses.dataclass(frozen=True)
class PileResistance:
    """The bearing capacity of one pile of an embedded beam row.

    Attributes
    ----------
    T_max_head, T_max_foot : float
        Skin resistance of one pile per metre of its length [N/m] at the head and at the foot,
        > 0, linear in between (default unbounded).
    F_max : float
        Foot resistance of one pile [N], > 0 (default unbounded); the foot bears compression only.
    """

    T_max_head: float = math.inf  # noqa: N815
    T_max_foot: float = math.inf  # noqa: N815
    F_max: float = math.inf  # noqa: N815

    def __post_init__(self) -> None:
        if not (self.T_max_head > 0 and self.T_max_foot > 0 and self.F_max > 0):
            raise ModelError("PileResistance: T_max_head, T_max_foot and F_max must be > 0")

    def _raw(self) -> dict[str, Any]:
        return {"skin": "head_to_foot", "T_max_head": float(self.T_max_head), "T_max_foot": float(self.T_max_foot),
                "F_max": float(self.F_max), "T_max_table": [], "R_inter": 1.0, "c_bond": 0.0, "phi_bond": 0.0}

@_strict
@dataclasses.dataclass(frozen=True)
class TabulatedPileResistance:
    """The bearing capacity of one pile whose skin resistance is a table along it.

    Attributes
    ----------
    T_max : sequence of (float, float)
        (distance from the head [m], skin resistance per metre of the pile's length [N/m]), at least
        two points, the distances increasing; linear in between, constant beyond both ends.
    F_max : float
        Foot resistance of one pile [N], > 0 (default unbounded).

    Examples
    --------
    >>> from grain import geo
    >>> geo.TabulatedPileResistance([(0, 20e3), (4, 20e3), (4.1, 90e3)], F_max=500e3).F_max
    500000.0
    """

    T_max: Sequence[tuple[float, float]]  # noqa: N815
    F_max: float = math.inf  # noqa: N815

    def __post_init__(self) -> None:
        table = tuple((float(s), float(t)) for s, t in self.T_max)
        object.__setattr__(self, "T_max", table)
        if len(table) < 2 or any(not (s >= 0 and t >= 0 and math.isfinite(s) and math.isfinite(t)) for s, t in table):
            raise ModelError("TabulatedPileResistance: T_max holds at least two (distance, resistance), finite and >= 0")
        if any(b[0] <= a[0] for a, b in itertools.pairwise(table)):
            raise ModelError("TabulatedPileResistance: the distances of T_max must increase")
        if not (any(t > 0 for _, t in table) and self.F_max > 0):
            raise ModelError("TabulatedPileResistance: T_max is zero everywhere, or F_max is not > 0")

    def _raw(self) -> dict[str, Any]:
        return PileResistance(F_max=self.F_max)._raw() | {"skin": "table", "T_max_table": list(self.T_max)}

@_strict
@dataclasses.dataclass(frozen=True)
class SoilPileResistance:
    """The skin resistance of a pile taken from the strength of the soil around it: per metre of its length pi D R_inter (c' + p' tan phi'), p' the mean of the effective
    normal stresses on the shaft, zero in tension, that of the calculation at every iteration.

    Attributes
    ----------
    R_inter : float
        The part of the soil's strength on the shaft, in ]0, 1]. A safety phase reduces the strength.
    limit : PileResistance
        Bounds of the skin resistance, and the resistance of the foot (default unbounded).

    Examples
    --------
    >>> from grain import geo
    >>> geo.SoilPileResistance(R_inter=0.7, limit=geo.PileResistance(F_max=400e3)).limit.F_max
    400000.0
    """

    R_inter: float = 1.0  # noqa: N815
    limit: PileResistance = PileResistance()

    def __post_init__(self) -> None:
        if not 0 < self.R_inter <= 1:
            raise ModelError(f"SoilPileResistance: R_inter must lie in ]0, 1], got {self.R_inter}")

    @property
    def F_max(self) -> float:  # noqa: N802
        """Foot resistance of one pile [N], that of ``limit``."""
        return self.limit.F_max

    def _raw(self) -> dict[str, Any]:
        return self.limit._raw() | {"skin": "soil_strength", "R_inter": float(self.R_inter)}

@_strict
@dataclasses.dataclass(frozen=True)
class BondResistance:
    """The bond of a grout to the soil: per metre of its length
    pi D (c + p' tan phi), p' the mean of the effective normal stresses on the grout, zero in tension,
    that of the calculation at every iteration. A safety phase does not reduce it.

    Attributes
    ----------
    c : float
        Adhesion of the bond [Pa], >= 0.
    phi : float
        Its friction angle [rad], in [0, pi/2[; c and phi are not both zero.
    F_max : float
        Foot resistance of one pile [N], > 0 (default unbounded).

    Examples
    --------
    >>> import math
    >>> from grain import geo
    >>> geo.BondResistance(c=150e3, phi=math.radians(20)).c
    150000.0
    """

    c: float
    phi: float = 0.0
    F_max: float = math.inf  # noqa: N815

    def __post_init__(self) -> None:
        if not (self.c >= 0 and math.isfinite(self.c) and 0 <= self.phi < math.pi / 2):
            raise ModelError("BondResistance: c must be finite and >= 0 [Pa], phi in [0, pi/2[ [rad]")
        if self.c == 0 and self.phi == 0:
            raise ModelError("BondResistance: c and phi are both zero")
        if not self.F_max > 0:
            raise ModelError("BondResistance: F_max must be > 0")

    def _raw(self) -> dict[str, Any]:
        return PileResistance(F_max=self.F_max)._raw() | {"skin": "bond", "c_bond": float(self.c), "phi_bond": math.degrees(self.phi)}

SkinResistance: TypeAlias = PileResistance | TabulatedPileResistance | SoilPileResistance | BondResistance

@_strict
@dataclasses.dataclass(frozen=True)
class PileInterfaceStiffness:
    """The stiffnesses of the springs joining an embedded beam row to the soil, per metre out of
    plane; each one None (default) takes the value of the host soil's shear modulus G:
    R_S = R_N = ISF_RS G / L_s and K_F = ISF_KF G R_eq / L_s, with ISF_RS = 2.5 (L_s / D)^-0.75,
    ISF_KF = 25 (L_s / D)^-0.75 and R_eq = D / 2.

    Attributes
    ----------
    R_S : float or None
        Axial skin stiffness [N/m^3], > 0.
    R_N : float or None
        Lateral stiffness [N/m^3], > 0.
    K_F : float or None
        Foot stiffness [N/m^2], > 0.
    """

    R_S: float | None = None  # noqa: N815
    R_N: float | None = None  # noqa: N815
    K_F: float | None = None  # noqa: N815

    def __post_init__(self) -> None:
        for label, k in (("R_S", self.R_S), ("R_N", self.R_N), ("K_F", self.K_F)):
            if k is not None and not (k > 0 and math.isfinite(k)):
                raise ModelError(f"PileInterfaceStiffness: {label} must be finite and > 0, got {k}")

@_strict
@dataclasses.dataclass(frozen=True)
class EmbeddedBeamMaterial:
    """The section of an embedded beam row: piles of diameter D at the out-of-plane spacing L_s, a Mindlin beam per metre out of plane of EA = E A / L_s,
    EI = E I / L_s, kGA = 5 EA / (12 (1 + nu)) and weight gamma A / L_s.

    Attributes
    ----------
    name : str
        The material's name.
    E : float
        Young's modulus of the piles [Pa], > 0.
    A : float
        Cross-section area of one pile [m^2], > 0.
    I : float
        Second moment of area of one pile [m^4], > 0.
    D : float
        Diameter (or equivalent width) of a pile [m], > 0.
    spacing : float
        Out-of-plane spacing L_s of the piles [m], > 0.
    nu : float
        Poisson's ratio of the shear stiffness [-], in (-1, 0.5).
    gamma : float
        Unit weight of the piles [N/m^3], >= 0.
    resistance : PileResistance, TabulatedPileResistance, SoilPileResistance or BondResistance
        Skin and foot resistances (default unbounded).
    stiffness : PileInterfaceStiffness
        Interface stiffnesses (default: from the host soil).
    behaviour : EmbeddedBeamBehaviour
        ``PILE`` (default) or ``GROUT_BODY``: no foot spring, F_max and K_F left unset.
    rayleigh : RayleighDamping
        The damping of the piles in the dynamic phases (default: none).
    expansion : float
        Linear thermal expansion coefficient alpha [1/K], >= 0: the piles
        follow the temperature of the soil they are in, and that given to them (:attr:`Phase.heating`).
    """

    name: str
    E: float  # noqa: N815
    A: float  # noqa: N815
    I: float  # noqa: E741, N815
    D: float  # noqa: N815
    spacing: float = 1.0
    nu: float = 0.0
    gamma: float = 0.0
    resistance: SkinResistance = PileResistance()
    stiffness: PileInterfaceStiffness = PileInterfaceStiffness()
    behaviour: EmbeddedBeamBehaviour = EmbeddedBeamBehaviour.PILE
    rayleigh: RayleighDamping = RayleighDamping()
    expansion: float = 0.0

    def __post_init__(self) -> None:
        where = f"EmbeddedBeamMaterial {self.name!r}"
        object.__setattr__(self, "behaviour", coerce(EmbeddedBeamBehaviour, self.behaviour, f"{where}: behaviour"))
        if self.behaviour is EmbeddedBeamBehaviour.GROUT_BODY and (
                math.isfinite(self.resistance.F_max) or self.stiffness.K_F is not None):
            raise ModelError(f"{where}: a grout body has no foot (leave F_max and K_F unset)")
        for label, v in (("E", self.E), ("A", self.A), ("I", self.I), ("D", self.D), ("spacing", self.spacing)):
            if not (v > 0 and math.isfinite(v)):
                raise ModelError(f"{where}: {label} must be finite and > 0, got {v}")
        if not -1 < self.nu < 0.5:
            raise ModelError(f"{where}: nu must lie in (-1, 0.5), got {self.nu}")
        if not (self.gamma >= 0 and math.isfinite(self.gamma)):
            raise ModelError(f"{where}: gamma must be finite and >= 0 [N/m^3], got {self.gamma}")
        _check_rayleigh(where, self.rayleigh)
        _check_expansion(where, self.expansion)

    def _raw(self) -> dict[str, Any]:
        k = self.stiffness
        return {"name": self.name, "E": float(self.E), "A": float(self.A), "I": float(self.I),
                "nu": float(self.nu), "gamma": float(self.gamma), "D": float(self.D),
                "spacing": float(self.spacing), **self.resistance._raw(), "N_max_t": math.inf, "N_max_c": math.inf,
                "R_S": k.R_S, "R_N": k.R_N, "K_F": k.K_F, "behaviour": self.behaviour.value,
                "rayleigh": self.rayleigh._raw(), "expansion": float(self.expansion)}

@_strict
@dataclasses.dataclass(frozen=True)
class CableMaterial:
    """A cable or a bar grouted along its whole length: the material of
    an :class:`EmbeddedBeam` without bending, of EA = E A / L_s, whose axial force stays within its
    limits and which slips where the bond is exhausted. Its soil is active all along.

    Attributes
    ----------
    name : str
        The material's name.
    E : float
        Young's modulus of the steel [Pa], > 0.
    A : float
        Cross-section area of the steel of one cable [m^2], > 0.
    D : float
        Diameter of the grout [m], > 0.
    bond : BondResistance, PileResistance, TabulatedPileResistance or SoilPileResistance
        The resistance of the grout to slip; no foot resistance.
    spacing : float
        Out-of-plane spacing L_s of the cables [m], > 0.
    F_max_tension, F_max_compression : float
        Greatest forces of one cable [N], > 0 (default unbounded), perfectly plastic beyond.
    stiffness : PileInterfaceStiffness
        Stiffnesses of the grout (default: from the host soil); K_F is left unset.
    gamma : float
        Unit weight [N/m^3], >= 0, on the area A.
    rayleigh : RayleighDamping
        The damping in the dynamic phases (default: none).
    expansion : float
        Linear thermal expansion coefficient alpha [1/K], >= 0.

    Examples
    --------
    >>> from grain import geo
    >>> cable = geo.CableMaterial("Toron", E=195e9, A=5.6e-4, D=0.15, bond=geo.BondResistance(200e3), spacing=2.0,
    ...                           F_max_tension=900e3)
    >>> round(cable.E * cable.A / cable.spacing)
    54600000
    """

    name: str
    E: float  # noqa: N815
    A: float  # noqa: N815
    D: float  # noqa: N815
    bond: SkinResistance
    spacing: float = 1.0
    F_max_tension: float = math.inf  # noqa: N815
    F_max_compression: float = math.inf  # noqa: N815
    stiffness: PileInterfaceStiffness = PileInterfaceStiffness()
    gamma: float = 0.0
    rayleigh: RayleighDamping = RayleighDamping()
    expansion: float = 0.0

    def __post_init__(self) -> None:
        where = f"CableMaterial {self.name!r}"
        if math.isfinite(self.bond.F_max) or self.stiffness.K_F is not None:
            raise ModelError(f"{where}: a cable has no foot (leave F_max and K_F unset)")
        for label, v in (("E", self.E), ("A", self.A), ("D", self.D), ("spacing", self.spacing)):
            if not (v > 0 and math.isfinite(v)):
                raise ModelError(f"{where}: {label} must be finite and > 0, got {v}")
        if not (self.F_max_tension > 0 and self.F_max_compression > 0):
            raise ModelError(f"{where}: F_max_tension and F_max_compression must be > 0")
        if not (self.gamma >= 0 and math.isfinite(self.gamma)):
            raise ModelError(f"{where}: gamma must be finite and >= 0 [N/m^3], got {self.gamma}")
        _check_rayleigh(where, self.rayleigh)
        _check_expansion(where, self.expansion)

    def _raw(self) -> dict[str, Any]:
        k = self.stiffness
        return {"name": self.name, "E": float(self.E), "A": float(self.A), "I": 0.0, "nu": 0.0, "gamma": float(self.gamma),
                "D": float(self.D), "spacing": float(self.spacing), **self.bond._raw(),
                "N_max_t": float(self.F_max_tension), "N_max_c": float(self.F_max_compression),
                "R_S": k.R_S, "R_N": k.R_N, "K_F": None, "behaviour": "cable",
                "rayleigh": self.rayleigh._raw(), "expansion": float(self.expansion)}

@_strict
@dataclasses.dataclass(frozen=True, eq=False)
class EmbeddedBeam:
    """An embedded beam row from its head to its foot, independent of the mesh.

    The beam has its own nodes, along the segment cut by the soil elements; at each point the jump
    between the beam's and the soil's displacements loads an axial skin spring R_S (bounded by
    T_max / L_s), a lateral spring R_N and, at the foot, a spring K_F in compression bounded by
    F_max / L_s. The segment lies inside the soil mesh; a part of it in an inactive cluster bears
    on no soil.

    Attributes
    ----------
    name : str
        The beam's name (unique among the project's structures).
    head, foot : (x, y)
        Its ends [m].
    material : EmbeddedBeamMaterial or CableMaterial
        Its section; a cable has no bending, and no rotation at its head.
    head_point : GeometryPoint or None
        A geometry point at the head, to which the head node is connected (a plate, an anchor or a
        point load there); None: the head bears on the soil through its springs only.
    connection : EmbeddedBeamConnection
        ``RIGID`` (default) or ``HINGED`` connection to the head point.
    """

    name: str
    head: tuple[float, float]
    foot: tuple[float, float]
    material: EmbeddedBeamMaterial | CableMaterial
    head_point: GeometryPoint | None = None
    connection: EmbeddedBeamConnection = EmbeddedBeamConnection.RIGID

    def __post_init__(self) -> None:
        where = f"EmbeddedBeam {self.name!r}"
        object.__setattr__(self, "head", _point(self.head, f"{where}: head"))
        object.__setattr__(self, "foot", _point(self.foot, f"{where}: foot"))
        object.__setattr__(self, "connection", coerce(EmbeddedBeamConnection, self.connection, f"{where}: connection"))
        length = math.dist(self.head, self.foot)
        if length == 0:
            raise ModelError(f"{where}: its head and foot coincide")
        if self.head_point is not None and math.dist(self.head_point.position, self.head) > 1e-9 * length:
            raise ModelError(f"{where}: the head point {self.head_point.position!r} is not at the head {self.head!r}")

    def __repr__(self) -> str:
        return f"<grain.geo.EmbeddedBeam {self.name!r}: {self.head!r} to {self.foot!r}>"

def _spring_stiffness(where: str, **k: float) -> None:
    """Spring stiffnesses finite and >= 0, not all zero, else a ModelError."""
    if not all(v >= 0 and math.isfinite(v) for v in k.values()) or not any(v > 0 for v in k.values()):
        raise ModelError(f"{where}: {', '.join(k)} must be finite and >= 0, not all zero")

@_strict
@dataclasses.dataclass(frozen=True, eq=False)
class PointSpring:
    """An elastic spring from a geometry point to the ground.

    Its force per metre out of plane is F = k (u - u_0), u_0 the displacement at its activation, in
    the global axes; k_phi acts on the rotation of an active plate at the point.

    Attributes
    ----------
    name : str
        The spring's name (unique among the project's structures).
    point : GeometryPoint
        Its point, one of the points of the mesh's geometry (its node in the active soil or in an
        active structure).
    k_x, k_y : float
        Translational stiffnesses [N/m/m], >= 0.
    k_phi : float
        Rotational stiffness [N m/rad/m], >= 0.
    """

    name: str
    point: GeometryPoint
    k_x: float = 0.0
    k_y: float = 0.0
    k_phi: float = 0.0

    def __post_init__(self) -> None:
        _spring_stiffness(f"PointSpring {self.name!r}", k_x=self.k_x, k_y=self.k_y, k_phi=self.k_phi)

    def __repr__(self) -> str:
        return f"<grain.geo.PointSpring {self.name!r}>"

@_strict
@dataclasses.dataclass(frozen=True, eq=False)
class LineSpring:
    """Elastic springs from a geometry line to the ground, a Winkler foundation.

    Their tractions per metre of line and per metre out of plane are t_s = k_s u_s and
    t_n = k_n u_n in the line's frame (s from its start to its end, n = s rotated by +90 degrees),
    measured from their activation.

    Attributes
    ----------
    name : str
        The spring's name (unique among the project's structures).
    line : GeometryLine
        Its line, one of the lines of the mesh's geometry.
    k_s, k_n : float
        Tangential and normal stiffnesses [N/m^3], >= 0.
    """

    name: str
    line: GeometryLine
    k_s: float = 0.0
    k_n: float = 0.0

    def __post_init__(self) -> None:
        _spring_stiffness(f"LineSpring {self.name!r}", k_s=self.k_s, k_n=self.k_n)

    def __repr__(self) -> str:
        return f"<grain.geo.LineSpring {self.name!r}>"

Structure = Plate | Geogrid | Interface | Anchor | EmbeddedBeam | PointSpring | LineSpring
_STRUCTURE_KINDS = (Plate, Geogrid, Interface, Anchor, EmbeddedBeam, PointSpring, LineSpring)

@_strict
@dataclasses.dataclass(frozen=True)
class PointLoad:
    """A force on a geometry point, per metre out of plane.

    Attributes
    ----------
    point : GeometryPoint
        The loaded point, one of the points of the mesh's geometry.
    Fx, Fy : float
        The force [N/m], at its full value in the phase; ``Fy < 0`` pushes downwards.
    category : LoadCategory
        Which partial factor it takes in a design phase (default: permanent, unfavourable).
    """

    point: GeometryPoint
    Fx: float = 0.0  # noqa: N815
    Fy: float = 0.0  # noqa: N815
    category: LoadCategory = LoadCategory.PERMANENT_UNFAVOURABLE

    def __post_init__(self) -> None:
        object.__setattr__(self, "category", coerce(LoadCategory, self.category, "PointLoad.category"))
        if not (math.isfinite(self.Fx) and math.isfinite(self.Fy)):
            raise ModelError("PointLoad: Fx and Fy must be finite")

@_strict
@dataclasses.dataclass(frozen=True)
class PrescribedDisplacement:
    """A displacement prescribed on the nodes of a geometry line.

    Reached at the end of the phase (Sum M_stage = 1), measured from the displacement origin
    (the last reset); a component left None stays free. A prescribed component overrides the
    default boundary conditions.

    Attributes
    ----------
    line : GeometryLine
        The line, one of the lines of the mesh's geometry.
    ux, uy : float or None
        The prescribed components [m].
    rotation : float or None
        The prescribed rotation [rad], counter-clockwise, of the plate nodes of the line, which
        must carry a plate active in the phase. At least one of ``ux``, ``uy``, ``rotation`` given.
    """

    line: GeometryLine
    ux: float | None = None
    uy: float | None = None
    rotation: float | None = None

    def __post_init__(self) -> None:
        if self.ux is None and self.uy is None and self.rotation is None:
            raise ModelError("PrescribedDisplacement: give ux, uy or rotation")
        if not all(v is None or math.isfinite(v) for v in (self.ux, self.uy, self.rotation)):
            raise ModelError("PrescribedDisplacement: ux, uy and rotation must be finite")

def _unique(items: Sequence[Any]) -> list[Any]:
    """The items in order, each once (equal items merged)."""
    out: list[Any] = []
    for item in items:
        if item not in out:
            out.append(item)
    return out

def _inside(loop: FloatArray, x: float, y: float) -> bool:
    """Crossing-number test of the point (x, y) against a closed loop."""
    xi, yi = loop[:, 0], loop[:, 1]
    xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    straddle = (yi > y) != (yj > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
    return bool(np.count_nonzero(straddle & (x < x_cross)) % 2)

@dataclasses.dataclass(frozen=True)
class Cluster:
    """A cluster of a partition: a soil region bounded by the cut polygon edges and lines.

    Attributes
    ----------
    number : int
        The cluster's number, from 1 (the key of ``Phase.soil``).
    polygon : SoilPolygon
        The soil polygon covering it (the last drawn of those that cover it).
    area : float
        Area [m^2].
    interior : (x, y)
        A point strictly inside the cluster [m].
    outer : ndarray, shape (k, 2)
        The outer boundary, counter-clockwise, every vertex of the cut graph listed.
    holes : tuple of ndarray
        The boundaries of its holes, clockwise.
    """

    number: int
    polygon: SoilPolygon
    area: float
    interior: tuple[float, float]
    outer: FloatArray
    holes: tuple[FloatArray, ...]

    def contains(self, point: tuple[float, float]) -> bool:
        """Whether the point lies inside the cluster (inside its outer boundary, outside its holes).

        Points on a boundary are not decided consistently; use an interior point.
        """
        x, y = _point(point, "Cluster.contains")
        return _inside(self.outer, x, y) and not any(_inside(h, x, y) for h in self.holes)

    def __repr__(self) -> str:
        return f"<grain.geo.Cluster {self.number}: area {self.area:.6g} m^2, {len(self.holes)} hole(s)>"

@dataclasses.dataclass(frozen=True)
class Partition:
    """The conforming partition of a geometry.

    Attributes
    ----------
    clusters : tuple of Cluster
        The clusters, in the order of their numbers (by covering polygon, then by their lowest
        vertex).
    segments : ndarray, shape (s, 2, 2)
        The cut segments (polygon edges and lines split at every intersection), each a chain of mesh
        edges: ``segments[i] = ((x0, y0), (x1, y1))``.
    model_size : float
        L_model, the diagonal of the bounding box of the geometry [m].
    """

    clusters: tuple[Cluster, ...]
    segments: FloatArray
    model_size: float

    def cluster_at(self, point: tuple[float, float]) -> Cluster:
        """The cluster containing a point (raises NotFoundError outside the soil)."""
        for c in self.clusters:
            if c.contains(point):
                return c
        raise NotFoundError(f"Partition: no cluster contains the point {tuple(point)!r}")

    def __repr__(self) -> str:
        return f"<grain.geo.Partition: {len(self.clusters)} cluster(s), {len(self.segments)} segment(s)>"

@_strict
@dataclasses.dataclass(frozen=True)
class MeshOptions:
    """The parameters of the free mesher.

    Attributes
    ----------
    element_type : ElementType
        ``T15`` (default) or ``T6``.
    coarseness : Coarseness
        The global element size class (default ``MEDIUM``).
    min_angle : float
        Target minimum angle of the triangles [rad], in [0, 34 degrees] (default 25 degrees); near
        input angles below 60 degrees it is not guaranteed and the elements are reported.
    gradation : float
        Bound g of the gradient of the size function |grad h| (default 0.3), > 0.
    max_elements : int
        The refinement stops with a ModelError beyond this number of elements.
    """

    element_type: ElementType = ElementType.T15
    coarseness: Coarseness = Coarseness.MEDIUM
    min_angle: float = math.radians(25)
    gradation: float = 0.3
    max_elements: int = 200000

    def __post_init__(self) -> None:
        object.__setattr__(self, "element_type", coerce(ElementType, self.element_type, "MeshOptions.element_type"))
        object.__setattr__(self, "coarseness", coerce(Coarseness, self.coarseness, "MeshOptions.coarseness"))
        if not 0 <= self.min_angle <= math.radians(34):
            raise ModelError(f"MeshOptions: min_angle must lie in [0, 34 degrees] [rad], got {self.min_angle} "
                             "(degrees? use math.radians)")
        if not self.gradation > 0:
            raise ModelError(f"MeshOptions: gradation must be > 0, got {self.gradation}")
        if self.max_elements < 1:
            raise ModelError("MeshOptions: max_elements must be >= 1")

    def _raw(self) -> dict[str, Any]:
        return {"element_type": self.element_type.value, "coarseness": self.coarseness.value,
                "min_angle": math.degrees(self.min_angle), "gradation": float(self.gradation),
                "max_elements": int(self.max_elements)}

@dataclasses.dataclass(frozen=True)
class MeshReport:
    """The quality of a mesh.

    Attributes
    ----------
    quality : ndarray, shape (m,)
        Per element, q = 2 r_in / r_circ of its corner triangle: 1 for the equilateral triangle, 0
        for a degenerate one.
    min_angle : float
        The smallest angle of the mesh [rad].
    small_angle_elements : ndarray of int
        The rows of the elements with an angle below ``MeshOptions.min_angle`` (next to input angles
        below 60 degrees).
    quality_histogram : ndarray of int, shape (10,)
        The number of elements per tenth of q: q in [k/10, (k+1)/10), q = 1 in the last.
    """

    quality: FloatArray
    min_angle: float
    small_angle_elements: IntArray
    quality_histogram: IntArray = dataclasses.field(default_factory=lambda: np.zeros(10, dtype=np.int64))

    def __repr__(self) -> str:
        return (f"<grain.geo.MeshReport: min angle {math.degrees(self.min_angle):.2f} deg, "
                f"min q {float(self.quality.min()) if len(self.quality) else 0.0:.3f}, "
                f"{len(self.small_angle_elements)} element(s) below the target>")

@dataclasses.dataclass(frozen=True)
class GeometryMesh:
    """The mesh of a geometry, with its partition and its quality report.

    Attributes
    ----------
    mesh : Mesh
        The mesh; ``element_cluster`` numbers the clusters of ``partition``.
    partition : Partition
        The clusters of the geometry.
    report : MeshReport
        The quality of the mesh.
    """

    mesh: Mesh
    partition: Partition
    report: MeshReport

    def __repr__(self) -> str:
        return f"<grain.geo.GeometryMesh: {self.mesh!r}>"

@_strict
@dataclasses.dataclass(frozen=True)
class TemperatureChange:
    """A change of temperature given to a structure over a phase (:attr:`Phase.heating`), besides that of the soil it is in.

    Attributes
    ----------
    mean : float
        The change of its mean temperature [K].
    difference : float
        Plate: the change of T_left - T_right [K] between its faces, left and right seen from the start
        of its line towards its end (the soil side and the excavation side of a wall, the lower and
        upper faces of a slab); 0 (default): uniform.
    """

    mean: float
    difference: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mean) and math.isfinite(self.difference)):
            raise ModelError(f"TemperatureChange: finite temperatures [K], got {self.mean} and {self.difference}")

class IterationMatrix(Choice):
    """The matrix with which a plastic or safety phase corrects its out-of-balance."""

    NEWTON = "newton"
    MODIFIED_NEWTON = "modified_newton"
    ELASTIC = "elastic"

@_strict
@dataclasses.dataclass(frozen=True)
class PhaseControl:
    """The control parameters of one phase.

    Each value given replaces, for this phase only, the one of the :class:`CalculationOptions`
    the calculation runs with; None keeps it.

    Attributes
    ----------
    max_steps : int or None
        Maximum number of accepted steps of the phase, >= 1.
    max_iterations : int or None
        Maximum number of iterations per step, >= 1.
    tolerance : float or None
        Tolerated global error of the phase, > 0.
    first_step : float or None
        First increment of Sum M_stage, in (0, 1].
    local_error : bool or None
        Local error check at the stress points in the phase.
    matrix : IterationMatrix
        The matrix of the iterations of a plastic or safety phase.
        The two that are not renewed at each iteration converge slowly; they are for the laws whose
        tangent leads the iterations astray, as those that soften.
    subspace : int
        Under load control, the number of corrections kept to accelerate a matrix that is not
        renewed (Scott and Fenves 2010), in [0, 20]; 0: no acceleration.
    over_relaxation : float
        Factor on the corrections of the elastic matrix after the first one, in [1, 2), under load
        control and with ``subspace=0``.
    graded_tolerance : bool
        The tolerated error of a plastic phase 10 times larger at its start, brought back in
        proportion to Sum M_stage to ``tolerance`` at its end.

    Examples
    --------
    >>> from grain import geo
    >>> control = geo.PhaseControl(matrix=geo.IterationMatrix.ELASTIC, max_iterations=100)
    >>> control.subspace
    3
    """

    max_steps: int | None = None
    max_iterations: int | None = None
    tolerance: float | None = None
    first_step: float | None = None
    local_error: bool | None = None
    matrix: IterationMatrix = IterationMatrix.NEWTON
    subspace: int = 3
    over_relaxation: float = 1.0
    graded_tolerance: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "matrix", coerce(IterationMatrix, self.matrix, "PhaseControl.matrix"))
        if not 0 <= self.subspace <= 20:
            raise ModelError("PhaseControl: subspace must lie in [0, 20]")
        if not 1 <= self.over_relaxation < 2:
            raise ModelError("PhaseControl: over_relaxation must lie in [1, 2)")
        if self.over_relaxation != 1 and (self.matrix is not IterationMatrix.ELASTIC or self.subspace != 0):
            raise ModelError("PhaseControl: over_relaxation applies to the elastic matrix with subspace=0")
        if any(n is not None and n < 1 for n in (self.max_steps, self.max_iterations)):
            raise ModelError("PhaseControl: max_steps and max_iterations must be >= 1")
        if self.tolerance is not None and not (math.isfinite(self.tolerance) and self.tolerance > 0):
            raise ModelError("PhaseControl: tolerance must be finite and > 0")
        if self.first_step is not None and not 0 < self.first_step <= 1:
            raise ModelError("PhaseControl: first_step must lie in (0, 1]")

    def _raw(self) -> dict[str, Any]:
        return {**dataclasses.asdict(self), "matrix": self.matrix.value}

class Fixity(Choice):
    """The fixity of the nodes on one side of the model's bounding box."""

    FREE = "free"
    NORMAL = "normal"
    FULL = "full"

@_strict
@dataclasses.dataclass(frozen=True)
class BoundaryConditions:
    """The fixities of the four sides of the model.

    A side is the set of nodes at the extreme x or y of the mesh; the defaults are the standard
    fixities: rollers on the lateral sides, the base fixed, the ground surface free. A node on two
    sides takes both conditions. The rotations of the plate nodes stay free.

    Attributes
    ----------
    x_min, x_max : Fixity
        The fixities of the sides at the lowest and highest x (default ``NORMAL``: u_x = 0).
    y_min : Fixity
        The fixity of the base (default ``FULL``: u_x = u_y = 0).
    y_max : Fixity
        The fixity of the top side (default ``FREE``).
    """

    x_min: Fixity = Fixity.NORMAL
    x_max: Fixity = Fixity.NORMAL
    y_min: Fixity = Fixity.FULL
    y_max: Fixity = Fixity.FREE

    def __post_init__(self) -> None:
        for side in ("x_min", "x_max", "y_min", "y_max"):
            object.__setattr__(self, side, coerce(Fixity, getattr(self, side), f"BoundaryConditions: {side}"))

    def _raw(self) -> dict[str, str]:
        return {"x_min": self.x_min.value, "x_max": self.x_max.value, "y_min": self.y_min.value,
                "y_max": self.y_max.value}

class ModelType(Choice):
    """The idealisation of a 2D model."""

    PLANE_STRAIN = "plane_strain"
    AXISYMMETRY = "axisymmetry"

class ModelSide(Choice):
    """A side of the model's bounding box: the nodes at its lowest or highest x or y."""

    X_MIN = "x_min"
    X_MAX = "x_max"
    Y_MIN = "y_min"
    Y_MAX = "y_max"

@_strict
@dataclasses.dataclass(frozen=True)
class TimeInterval:
    """The stop of a consolidation phase at the end of its time interval.

    The construction changes of the phase (loads, clusters, water) are applied linearly over the
    interval (Sum M_stage = t / duration); a duration of zero applies them at once, undrained.

    Attributes
    ----------
    duration : float
        The time interval [s], >= 0.
    """

    duration: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.duration) and self.duration >= 0):
            raise ModelError(f"TimeInterval: duration must be finite and >= 0 [s], got {self.duration}")

@_strict
@dataclasses.dataclass(frozen=True)
class MinimumExcessPressure:
    """The stop of a consolidation phase once max |p_excess| < ``p_min`` at the stress points; the construction changes of the phase are applied by its first step.

    Attributes
    ----------
    p_min : float
        The excess pore pressure reached [Pa], > 0.
    """

    p_min: float = 1e3

    def __post_init__(self) -> None:
        if not (math.isfinite(self.p_min) and self.p_min > 0):
            raise ModelError(f"MinimumExcessPressure: p_min must be finite and > 0 [Pa], got {self.p_min}")

@_strict
@dataclasses.dataclass(frozen=True)
class DegreeOfConsolidation:
    """The stop of a consolidation phase at the degree of consolidation U = 1 - max |p_excess| /
    max |p_excess,0| (Grain's definition on the largest excess pore pressure
    of the stress points, p_excess,0 the field at the start of the phase, or after its first step
    when it vanishes); the construction changes of the phase are applied by its first step.

    Attributes
    ----------
    degree : float
        The degree reached, in (0, 1).
    """

    degree: float = 0.9

    def __post_init__(self) -> None:
        if not 0 < self.degree < 1:
            raise ModelError(f"DegreeOfConsolidation: degree must lie in (0, 1), got {self.degree}")

ConsolidationStop = TimeInterval | MinimumExcessPressure | DegreeOfConsolidation

@_strict
@dataclasses.dataclass(frozen=True)
class Consolidation:
    """The parameters of a consolidation phase.

    The excess pore pressure p_excess (p_w = p_steady + p_excess, saturated) is coupled to the
    displacements (Biot) and dissipates by Darcy's law with the permeabilities ``k_x``, ``k_y``
    of the soil materials; its storage is n / K_w, the inverse of the water stiffness of the
    material (from ``nu_u`` or ``skempton_B``), whatever the drainage type of a porous material.
    ``UNDRAINED_C`` and ``NON_POROUS`` clusters carry no pore pressure and are closed to the
    flow.

    Attributes
    ----------
    stop : TimeInterval, MinimumExcessPressure or DegreeOfConsolidation
        When the phase ends (default: a time interval of zero, the undrained response).
    theta : float
        The time integration of the flow, in [0.5, 1] (1: implicit, default; 0.5:
        Crank-Nicolson).
    first_time_step : float or None
        The first time step [s], > 0; None: the critical time step Dt_crit = H_e^2 / (eta c_v)
        of A first step below Dt_crit is accepted with a warning in
        the phase's message.
    max_time_step : float or None
        The largest time step [s], > 0; None: none. The steps otherwise double while Newton needs
        fewer than 6 iterations.
    closed_sides : collection of ModelSide
        The sides of the model's bounding box closed to the flow (default: the base). The other
        boundaries of the porous active soil drain (p_excess = 0), except the boundaries with an
        active non-porous cluster and the faces of the active interfaces, closed.
    """

    stop: ConsolidationStop = TimeInterval()
    theta: float = 1.0
    first_time_step: float | None = None
    max_time_step: float | None = None
    closed_sides: Collection[ModelSide] = (ModelSide.Y_MIN,)

    def __post_init__(self) -> None:
        if not isinstance(self.stop, (TimeInterval, MinimumExcessPressure, DegreeOfConsolidation)):
            raise ModelError("Consolidation: stop is a TimeInterval, MinimumExcessPressure or "
                             f"DegreeOfConsolidation, got {self.stop!r}")
        if not 0.5 <= self.theta <= 1:
            raise ModelError(f"Consolidation: theta must lie in [0.5, 1], got {self.theta}")
        for name in ("first_time_step", "max_time_step"):
            dt = getattr(self, name)
            if dt is not None and not (math.isfinite(dt) and dt > 0):
                raise ModelError(f"Consolidation: {name} must be finite and > 0 [s], got {dt}")
        sides = tuple(sorted({coerce(ModelSide, side, "Consolidation: closed_sides") for side in self.closed_sides},
                             key=lambda side: side.value))
        object.__setattr__(self, "closed_sides", sides)

    def _raw(self) -> dict[str, Any]:
        stop = self.stop
        until = ("time_interval" if isinstance(stop, TimeInterval) else
                 "minimum_excess_pressure" if isinstance(stop, MinimumExcessPressure) else "degree_of_consolidation")
        closed = {side.value for side in self.closed_sides}
        return {"until": until, "time_interval": float(stop.duration) if isinstance(stop, TimeInterval) else 0.0,
                "minimum_excess_pressure": float(stop.p_min) if isinstance(stop, MinimumExcessPressure) else 1e3,
                "degree": float(stop.degree) if isinstance(stop, DegreeOfConsolidation) else 0.9,
                "theta": float(self.theta), "first_time_step": self.first_time_step,
                "max_time_step": self.max_time_step,
                **{f"closed_{side.value}": side.value in closed for side in ModelSide}}

@_strict
@dataclasses.dataclass(frozen=True, eq=False)
class Phase:
    """A calculation phase.

    Attributes
    ----------
    name : str
        The phase's name (unique in the project).
    kind : PhaseKind
        ``K0_PROCEDURE`` or ``GRAVITY_LOADING`` for the initial phase, ``PLASTIC`` (default),
        ``SAFETY``, ``CONSOLIDATION``, ``FULLY_COUPLED``, ``DYNAMIC``, ``MODAL`` or ``THERMAL`` for the others.
    parent : Phase or None
        The phase this one starts from; None for the initial phase only. No phase starts from a
        safety or modal phase.
    soil : mapping of int to SoilMaterial
        The active clusters (numbered from 1) and their material; a cluster absent from the mapping
        is inactive (excavated, or not yet placed). Empty for a safety, modal or thermal phase, which
        keeps its parent's soil, phreatic level and loads.
    phreatic_level : PhreaticLevel or None
        The phreatic level of the phase (None: dry; for a safety or modal phase, the parent's).
    line_loads : sequence of LineLoad or LocalLineLoad
        The loads active in the phase, at their full value.
    reset_displacements : bool
        The displacements of the phase are measured from its start (and those of its children).
    reset_small_strain : bool
        HSsmall: the strain history is cleared at the start of the phase, the soil finds G_0 again in
        every direction. PM4Sand, PM4Silt, NorSand, UBC3D-PLM, SANISAND-MS: their memory starts again from the
        stress in place, as at the start of an earthquake; ``HYPOPLASTIC``: the intergranular strain back to
        zero; it and SANISAND-MS keep their void ratio. Not for a safety phase.
    ignore_undrained : bool
        The undrained A and B clusters are calculated drained (their water stiffness dropped; the
        excess pore pressures already present stay).
    arc_length : bool
        Arc-length control of the plastic and safety phases (default True):
        the steps past a limit load are followed at a constant arc length.
    msf_increment : float
        Safety phase: the first increment of Sum Msf (default 0.1), > 0.
    unreduced_clusters : collection of int
        Safety phase: the clusters (numbered from 1) whose strength is not reduced.
    structures : collection of Plate, Geogrid, Interface, Anchor or EmbeddedBeam
        The structures active in the phase (the others are inactive); empty for a safety or
        modal phase, which keeps its parent's. A structure activated in the initial phase starts without force.
    prestress : mapping of Anchor or EmbeddedBeam to float
        Anchors prestressed in this phase, and their force per anchor [N] (tension positive),
        within the anchor's limits: during the phase the force is imposed (the anchor has no
        stiffness), at its end it is the anchor's force and the anchor is a spring again. Of an
        embedded beam of a :class:`CableMaterial`, the tension P0 >= 0 added to its force, given as
        the free shortening P0 / EA: what the grout and the soil give way releases it.
    point_loads : sequence of PointLoad
        The point loads active in the phase, at their full value.
    prescribed_displacements : sequence of PrescribedDisplacement
        The displacements prescribed in the phase, reached at its end.
    volumetric_strain : mapping of int to float
        Imposed volumetric strain of active clusters over the phase: the strain eps_v [-] (positive: expansion) applied as an isotropic free strain
        eps_v / 3 on xx, yy and zz, which the soil's law does not see; plastic and gravity loading
        phases only.
    suction : mapping of int to float
        The suction [Pa] >= 0 of clusters of a :class:`Barcelona` soil at the end of the phase, uniform, in place
        of that of the water conditions. The phase goes there linearly from the suction it starts with: a
        wetting, or a drying. Initial, plastic and consolidation phases only.
    control : PhaseControl
        The phase's own control parameters; by default those of the calculation.
    groundwater_flow : FlowResult or None
        The steady pore pressures of the phase from a groundwater flow calculation on the project's
        mesh, instead of a phreatic level: p_w interpolated
        by the shape functions, suction ignored, the soil saturated (gamma_sat) where p_w > 0.
        Exclusive with ``phreatic_level``; a safety or modal phase keeps its parent's.
    consolidation : Consolidation or None
        The parameters of a ``CONSOLIDATION`` phase (None: ``Consolidation()``, the undrained
        response of a time interval of zero); only for that kind.
    flow_deformation : FlowDeformation or None
        The parameters of a ``FULLY_COUPLED`` phase (None: ``FlowDeformation()``, a time interval
        of zero with every boundary closed to the flow); only for that kind.
    duration : float
        Plastic phase: the time [s] over which its changes are applied, linearly, and the creeping
        soils (:class:`Creep`) creep; 0 (default): at once, without creep. A creep under constant
        loads is a phase without change that lasts ``duration``. The other kinds take their time
        from ``consolidation``, ``flow_deformation`` or ``dynamics``.
    dynamics : Dynamics or None
        The parameters of a ``DYNAMIC`` phase (:class:`grain.geo_dynamics.Dynamics`), required there
        and only there. Its undrained clusters build up excess pore pressures (no flow); its
        prescribed displacements keep the values reached by its parent.
    modal : ModalAnalysis or None
        The parameters of a ``MODAL`` phase (:class:`grain.geo_dynamics.ModalAnalysis`; None:
        ``ModalAnalysis()``, ten modes); only for that kind. The phase changes nothing: its
        displacements, stresses and forces are those of its parent.
    contraction : mapping of Plate to float
        The contraction of tunnel linings over the phase: for each
        plate, the volume loss C = Delta A / A [-] of the section it encloses (positive: the section
        shrinks), applied as the free axial strain -C / 2 of the plate, which only the soil's
        resistance turns into an axial force. Plane strain; no K0, safety, dynamic or modal phase.
    sum_m_stage : float
        Plastic phase: the Sum M_stage at which it ends, in ]0, 1]. Below
        1, the forces left out of balance go to the next phase: an excavation ended at the
        deconfinement ratio lambda_d, then the lining in the next phase, is the
        convergence-confinement method (beta = 1 - lambda_d). No safety, dynamic or modal phase
        starts from such a phase.
    interface_materials : mapping of Interface to SoilMaterial
        The soil material that gives the strength and stiffness of an interface active in the phase,
        in place of its own ``material`` or of the soil beside it: the design values of a design
        phase (:mod:`grain.geo_design`). Empty for a safety or modal phase, which keeps its parent's.
    temperature : GeothermalGradient, SteadyTemperature, TransientTemperature or None
        The temperatures of the phase (:mod:`grain.geo_thermal`); None: those of its
        parent. The initial phase gives the first ones, without strain. A plastic phase applies the
        change (a gradient or a steady state) with Sum M_stage; a ``THERMAL`` phase changes the
        temperatures alone, their deformations being those of the next phase, plastic or fully coupled;
        a ``FULLY_COUPLED`` phase takes a gradient or a transient calculation solved with the flow and
        the deformations. The other kinds keep the temperatures of their parent.
    heating : mapping of Plate, Anchor or EmbeddedBeam to TemperatureChange
        The changes of temperature given to structures over the phase, besides that of the soil: a strut
        in the sun, a heated slab. Applied with Sum M_stage and kept by the next phases; no K0, safety,
        dynamic, modal or thermal phase, nor an anchor prestressed in the same phase. The structure
        needs the ``expansion`` of its material.
    updated_mesh : bool
        Plastic phase in large displacements: the mesh moves with the
        soil at every step (updated Lagrangian formulation), from the drawn mesh or from the one a
        previous phase has moved. A phase without it after such a phase is calculated in small
        displacements on the moved mesh; only plastic and safety phases may follow. Soils:
        linear elastic (isotropic), Mohr-Coulomb, Hardening Soil, Soft Soil, Modified Cam-Clay and
        Hoek-Brown; neither embedded beams nor temperatures.
    updated_water_pressures : bool
        On a moved mesh with a phreatic level: the water pressures and the saturated or unsaturated
        weight follow the position of the soil under the level (a fill that settles under water loses
        weight); False: those of the drawn position.

    Examples
    --------
    >>> from grain import geo  # a pit dug by a half before anything else is built
    >>> soil = geo.SoilMaterial("marne", model="linear_elastic", gamma_unsat=20e3, E=50e6, nu=0.3)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 4), element_size=0.5, layer_boundaries=[3])
    >>> initial = geo.Phase("initiale", kind="k0_procedure", soil={1: soil, 2: soil})
    >>> half = geo.Phase("fouille à moitié", parent=initial, soil={1: soil}, sum_m_stage=0.5)
    >>> rest = geo.Phase("fin de la fouille", parent=half, soil={1: soil})
    >>> r = geo.run(geo.Project("fouille", mesh=mesh, phases=[initial, half, rest]))
    >>> heave = [float(r[p].displacement[:, 1].max()) for p in (half, rest)]
    >>> r[half].sum_m_stage, round(heave[0] / heave[1], 6)
    (0.5, 0.5)
    """

    name: str
    kind: PhaseKind = PhaseKind.PLASTIC
    parent: Phase | None = None
    soil: Mapping[int, SoilMaterial] = dataclasses.field(default_factory=dict)
    phreatic_level: PhreaticLevel | None = None
    line_loads: Sequence[LineLoad | LocalLineLoad] = ()
    reset_displacements: bool = False
    ignore_undrained: bool = False
    arc_length: bool = True
    msf_increment: float = 0.1
    unreduced_clusters: Sequence[int] = ()
    structures: Sequence[Structure] = ()
    prestress: Mapping[Anchor | EmbeddedBeam, float] = dataclasses.field(default_factory=dict)
    point_loads: Sequence[PointLoad] = ()
    prescribed_displacements: Sequence[PrescribedDisplacement] = ()
    volumetric_strain: Mapping[int, float] = dataclasses.field(default_factory=dict)
    control: PhaseControl = PhaseControl()
    groundwater_flow: FlowResult | None = dataclasses.field(default=None, compare=False)
    consolidation: Consolidation | None = None
    flow_deformation: FlowDeformation | None = None
    reset_small_strain: bool = False
    duration: float = 0.0
    dynamics: Dynamics | None = None
    modal: ModalAnalysis | None = None
    contraction: Mapping[Plate, float] = dataclasses.field(default_factory=dict)
    sum_m_stage: float = 1.0
    interface_materials: Mapping[Interface, SoilMaterial] = dataclasses.field(default_factory=dict)
    temperature: PhaseTemperature | None = None
    heating: Mapping[Plate | Anchor | EmbeddedBeam, TemperatureChange] = dataclasses.field(default_factory=dict)
    updated_mesh: bool = False
    updated_water_pressures: bool = False
    suction: Mapping[int, float] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", coerce(PhaseKind, self.kind, f"Phase {self.name!r}: kind"))
        object.__setattr__(self, "soil", dict(self.soil))
        object.__setattr__(self, "line_loads", tuple(self.line_loads))
        for load in self.line_loads:
            if not isinstance(load, (LineLoad, LocalLineLoad)):
                raise ModelError(f"Phase {self.name!r}: line_loads holds LineLoad or LocalLineLoad, got {load!r}")
        object.__setattr__(self, "unreduced_clusters", tuple(sorted({int(c) for c in self.unreduced_clusters})))
        where = f"Phase {self.name!r}"
        safety, keeps = self.kind is PhaseKind.SAFETY, self._keeps_construction
        initial = self.kind in (PhaseKind.K0_PROCEDURE, PhaseKind.GRAVITY_LOADING)
        if initial and self.parent is not None:
            raise ModelError(f"{where}: a {self.kind.value} phase is the initial phase, without parent")
        if not initial and self.parent is None:
            raise ModelError(f"{where}: a {self.kind.value} phase names its parent phase")
        if self.parent is not None and self.parent.kind in (PhaseKind.SAFETY, PhaseKind.MODAL):
            raise ModelError(f"{where}: no phase starts from the {self.parent.kind.value} phase {self.parent.name!r}")
        if keeps and (self.soil or self.phreatic_level is not None or self.line_loads
                       or self.groundwater_flow is not None):
            raise ModelError(f"{where}: a {self.kind.value} phase keeps the soil, water and loads of its parent "
                             "(leave soil, phreatic_level, groundwater_flow and line_loads empty)")
        if self.groundwater_flow is not None:
            if not isinstance(self.groundwater_flow, FlowResult):
                raise ModelError(f"{where}: groundwater_flow is a FlowResult (GroundwaterFlow.steady), "
                                 f"got {self.groundwater_flow!r}")
            if self.phreatic_level is not None:
                raise ModelError(f"{where}: the pore pressures come from a phreatic level or from a "
                                 "groundwater flow, not both")
        if not keeps and not self.soil:
            raise ModelError(f"{where}: no active cluster (soil is empty)")
        if not self.msf_increment > 0:
            raise ModelError(f"{where}: msf_increment must be > 0, got {self.msf_increment}")
        if self.reset_small_strain and keeps:
            raise ModelError(f"{where}: reset_small_strain has no effect in a {self.kind.value} phase")
        if not (math.isfinite(self.duration) and self.duration >= 0):
            raise ModelError(f"{where}: duration must be >= 0, got {self.duration}")
        if self.duration > 0 and self.kind is not PhaseKind.PLASTIC:
            raise ModelError(f"{where}: duration applies to a PLASTIC phase only")
        if self.kind is PhaseKind.GRAVITY_LOADING:
            for m in self.soil.values():
                if m.soft_soil is not None and m.soft_soil.creep is not None:
                    raise ModelError(f"{where}: the creeping soil {m.name!r} starts from a K0 procedure, "
                                     "not from a gravity loading")
        if self.unreduced_clusters and not safety:
            raise ModelError(f"{where}: unreduced_clusters applies to a safety phase only")
        if self.consolidation is not None:
            if self.kind is not PhaseKind.CONSOLIDATION:
                raise ModelError(f"{where}: consolidation applies to a CONSOLIDATION phase only")
            if not isinstance(self.consolidation, Consolidation):
                raise ModelError(f"{where}: consolidation is a Consolidation, got {self.consolidation!r}")
        if self.flow_deformation is not None:
            if self.kind is not PhaseKind.FULLY_COUPLED:
                raise ModelError(f"{where}: flow_deformation applies to a FULLY_COUPLED phase only")
            if not isinstance(self.flow_deformation, FlowDeformation):
                raise ModelError(f"{where}: flow_deformation is a FlowDeformation, got {self.flow_deformation!r}")
        if (self.kind is PhaseKind.DYNAMIC) != (self.dynamics is not None):
            raise ModelError(f"{where}: a DYNAMIC phase needs dynamics=Dynamics(...), and only it takes one")
        if self.dynamics is not None and not isinstance(self.dynamics, Dynamics):
            raise ModelError(f"{where}: dynamics is a grain.geo_dynamics.Dynamics, got {self.dynamics!r}")
        if self.modal is not None:
            if self.kind is not PhaseKind.MODAL:
                raise ModelError(f"{where}: modal applies to a MODAL phase only")
            if not isinstance(self.modal, ModalAnalysis):
                raise ModelError(f"{where}: modal is a grain.geo_dynamics.ModalAnalysis, got {self.modal!r}")
        object.__setattr__(self, "volumetric_strain", {int(c): float(e) for c, e in self.volumetric_strain.items()})
        takes_strains = not (self._keeps_construction or self.kind in (PhaseKind.K0_PROCEDURE, PhaseKind.DYNAMIC))
        if self.volumetric_strain and not takes_strains:
            raise ModelError(f"{where}: an imposed volumetric strain belongs to a plastic or gravity loading phase")
        for c, e in self.volumetric_strain.items():
            if c not in self.soil:
                raise ModelError(f"{where}: the cluster {c} of volumetric_strain is not active in the phase")
            if not (math.isfinite(e) and e > -1):
                raise ModelError(f"{where}: the volumetric strain of cluster {c} must be finite and > -1, got {e}")
        self._check_suction(where)
        self._check_structures(where)
        self._check_tunnel_methods(where, takes_strains)
        self._check_heating(where, takes_strains)
        self._check_temperature(where)
        self._check_updated_mesh(where)

    @property
    def _on_moved_mesh(self) -> bool:
        """The phase or one of its ancestors moves the mesh."""
        return self.updated_mesh or (self.parent is not None and self.parent._on_moved_mesh)

    def _check_updated_mesh(self, where: str) -> None:
        """The large displacements against the kinds of the phase and of its ancestry."""
        if self.updated_mesh and self.kind is not PhaseKind.PLASTIC:
            raise ModelError(f"{where}: updated_mesh applies to a PLASTIC phase only")
        if self._on_moved_mesh and self.kind not in (PhaseKind.PLASTIC, PhaseKind.SAFETY):
            raise ModelError(f"{where}: only plastic and safety phases follow a phase with updated_mesh")
        if self.updated_water_pressures and not (self._on_moved_mesh and self.phreatic_level is not None):
            raise ModelError(f"{where}: updated_water_pressures needs updated_mesh, in the phase or before it, and a phreatic level")

    def _check_temperature(self, where: str) -> None:
        """The temperatures of the phase against its kind and those of its parents."""
        types = _thermal_types()
        steady, transient = types.SteadyTemperature, types.TransientTemperature
        gradient = types.GeothermalGradient
        K = PhaseKind  # noqa: N806
        allowed: dict[PhaseKind, tuple[type, ...]] = {
            K.K0_PROCEDURE: (gradient, steady), K.GRAVITY_LOADING: (gradient, steady), K.PLASTIC: (gradient, steady),
            K.THERMAL: (gradient, steady, transient), K.FULLY_COUPLED: (gradient, transient)}
        t = self.temperature
        if self.kind is K.THERMAL and t is None:
            raise ModelError(f"{where}: a THERMAL phase needs its temperature")
        if t is not None and not isinstance(t, allowed.get(self.kind, ())):
            names = ", ".join(k.__name__ for k in allowed.get(self.kind, ())) or "no temperature (it keeps its parent's)"
            raise ModelError(f"{where}: a {self.kind.value} phase takes {names}, got {t!r}")
        if isinstance(t, transient) and (t.duration is None) != (self.kind is K.FULLY_COUPLED):
            raise ModelError(f"{where}: the duration of a TransientTemperature belongs to a THERMAL phase, which needs it; "
                             "a FULLY_COUPLED phase takes its flow_deformation's")
        if t is not None and self.parent is not None and not self.parent._has_temperatures:
            raise ModelError(f"{where}: no initial temperature; give it in the initial phase")
        after = self.parent is not None and self.parent.kind is K.THERMAL
        if after and self.kind not in (K.PLASTIC, K.FULLY_COUPLED, K.THERMAL):
            raise ModelError(f"{where}: the soil has not taken the deformations of the thermal phase it follows; "
                             "a plastic phase comes between them")
        if self.sum_m_stage < 1 and (after or t is not None):
            raise ModelError(f"{where}: a change of temperature needs sum_m_stage = 1")

    @property
    def _has_temperatures(self) -> bool:
        """The phase or one of its ancestors gives temperatures."""
        return self.temperature is not None or (self.parent is not None and self.parent._has_temperatures)

    def _check_tunnel_methods(self, where: str, takes_strains: bool) -> None:
        """The contraction of the linings and the Sum M_stage the phase ends at."""
        object.__setattr__(self, "contraction", {plate: float(loss) for plate, loss in self.contraction.items()})
        if self.contraction and not takes_strains:
            raise ModelError(f"{where}: a {self.kind.value} phase takes no contraction")
        for plate, loss in self.contraction.items():
            if not any(plate is st for st in self.structures):
                raise ModelError(f"{where}: the contracted plate {plate.name!r} is not active in the phase")
            if not (math.isfinite(loss) and abs(loss) < 1):
                raise ModelError(f"{where}: the contraction of {plate.name!r} must lie in ]-1, 1[, got {loss}")
        if not 0 < self.sum_m_stage <= 1:
            raise ModelError(f"{where}: sum_m_stage must lie in ]0, 1], got {self.sum_m_stage}")
        if self.sum_m_stage < 1 and self.kind is not PhaseKind.PLASTIC:
            raise ModelError(f"{where}: sum_m_stage below 1 applies to a PLASTIC phase only")
        if self.parent is not None and self.parent.sum_m_stage < 1 and (self._keeps_construction
                                                                        or self.kind is PhaseKind.DYNAMIC):
            raise ModelError(f"{where}: its parent {self.parent.name!r} ends at Sum M_stage < 1, out of balance; "
                             f"a plastic phase comes before a {self.kind.value} one")

    def _check_heating(self, where: str, takes_strains: bool) -> None:
        """The changes of temperature given to the structures."""
        object.__setattr__(self, "heating", dict(self.heating))
        if self.heating and not takes_strains:
            raise ModelError(f"{where}: a {self.kind.value} phase takes no heating")
        for st, change in self.heating.items():
            if not isinstance(st, (Plate, Anchor, EmbeddedBeam)) or not isinstance(change, TemperatureChange):
                raise ModelError(f"{where}: heating maps a Plate, Anchor or EmbeddedBeam to a TemperatureChange, "
                                 f"got {st!r}: {change!r}")
            if not any(st is q for q in self.structures):
                raise ModelError(f"{where}: the heated structure {st.name!r} is not active in the phase")
            if change.difference and not isinstance(st, Plate):
                raise ModelError(f"{where}: the difference of temperature of {st.name!r}: only a plate has two faces")
            if not st.material.expansion:
                raise ModelError(f"{where}: the material {st.material.name!r} of the heated {st.name!r} has no expansion")
            if isinstance(st, Anchor) and any(st is a for a in self.prestress):
                raise ModelError(f"{where}: the anchor {st.name!r} is prestressed in the phase, which gives its force; "
                                 "heat it in a later phase")

    def _check_suction(self, where: str) -> None:
        """The imposed suctions against the kind of the phase and its soils."""
        object.__setattr__(self, "suction", {int(c): float(s) for c, s in self.suction.items()})
        if self.suction and (self._keeps_construction or self.kind in (PhaseKind.DYNAMIC, PhaseKind.FULLY_COUPLED)):
            raise ModelError(f"{where}: an imposed suction belongs to an initial, plastic or consolidation phase")
        for c, s in self.suction.items():
            if c not in self.soil or self.soil[c].model is not SoilModel.BARCELONA:
                raise ModelError(f"{where}: the cluster {c} of suction is not an active BARCELONA soil")
            if not (math.isfinite(s) and s >= 0):
                raise ModelError(f"{where}: the suction of cluster {c} must be >= 0 [Pa], got {s}")

    def _check_structures(self, where: str) -> None:
        """The structures, prestress, point loads and prescribed displacements of the phase."""
        object.__setattr__(self, "structures", tuple(self.structures))
        object.__setattr__(self, "prestress", dict(self.prestress))
        object.__setattr__(self, "point_loads", tuple(self.point_loads))
        object.__setattr__(self, "prescribed_displacements", tuple(self.prescribed_displacements))
        for st in self.structures:
            if not isinstance(st, _STRUCTURE_KINDS):
                raise ModelError(f"{where}: structures holds Plate, Geogrid, Interface, Anchor, EmbeddedBeam, "
                                 f"PointSpring or LineSpring, got {st!r}")
        if self._keeps_construction and (self.structures or self.prestress or self.point_loads or self.prescribed_displacements):
            raise ModelError(f"{where}: a {self.kind.value} phase keeps the structures, point loads and prescribed "
                             "displacements of its parent, without prestress")
        for st in self.structures:
            if isinstance(st, Anchor) and isinstance(st.end, EmbeddedBeam) and not any(st.end is q for q in self.structures):
                raise ModelError(f"{where}: the tie-back {st.name!r} is active without its grout body {st.end.name!r}")
        object.__setattr__(self, "interface_materials", dict(self.interface_materials))
        if self._keeps_construction and self.interface_materials:
            raise ModelError(f"{where}: a {self.kind.value} phase keeps the materials of the interfaces of its parent")
        for interface, material in self.interface_materials.items():
            if not any(interface is st for st in self.structures):
                raise ModelError(f"{where}: the interface {interface.name!r} of interface_materials is not active in the phase")
            if not isinstance(material, SoilMaterial):
                raise ModelError(f"{where}: interface_materials holds SoilMaterial, got {material!r}")
        for anchor, force in self.prestress.items():
            if not any(anchor is st for st in self.structures):
                raise ModelError(f"{where}: the prestressed anchor {anchor.name!r} is not active in the phase")
            m = anchor.material
            if isinstance(m, EmbeddedBeamMaterial):
                raise ModelError(f"{where}: {anchor.name!r} is prestressed: of the embedded beams, only a cable can be")
            if isinstance(m, CableMaterial):
                if not 0 <= force <= m.F_max_tension:
                    raise ModelError(f"{where}: the prestress {force} N of the cable {anchor.name!r} lies outside "
                                     f"[0, F_max_tension] = [0, {m.F_max_tension}]")
                continue
            if not -m.F_max_compression <= force <= m.F_max_tension:
                raise ModelError(f"{where}: the prestress {force} N of {anchor.name!r} lies outside "
                                 f"[-F_max_compression, F_max_tension] = [{-m.F_max_compression}, {m.F_max_tension}]")

    def __repr__(self) -> str:
        if self._keeps_construction:
            parent = self.parent.name if self.parent is not None else ""
            return f"<grain.geo.Phase {self.name!r}: {self.kind.value}, from {parent!r}>"
        return f"<grain.geo.Phase {self.name!r}: {self.kind.value}, {len(self.soil)} active cluster(s)>"

    @property
    def _keeps_construction(self) -> bool:
        """The phase takes the soil, water, loads and structures of its parent."""
        return self.kind in (PhaseKind.SAFETY, PhaseKind.MODAL, PhaseKind.THERMAL)

    def _construction(self) -> Phase:
        """The phase whose soil, water, loads and structures this one uses: its nearest ancestor that has its own."""
        return self.parent._construction() if self._keeps_construction and self.parent is not None else self

@_strict
@dataclasses.dataclass(frozen=True)
class TrackedPoints:
    """The points followed during the phases of a project, chosen
    before the calculation: their state is recorded after every step of every phase.

    Attributes
    ----------
    nodes : sequence of (float, float)
        The displacement is recorded at the node of the mesh nearest to each point (x, y) [m].
    stress_points : sequence of (float, float)
        The stresses, strains and pore pressures are recorded at the stress point nearest to each
        point (x, y) [m].

    Examples
    --------
    >>> from grain import geo  # the settlement of an elastic column, step by step
    >>> soil = geo.SoilMaterial("argile", model="linear_elastic", gamma_unsat=20e3, E=10e6, nu=0.0)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 4), element_size=0.5)
    >>> g = geo.Phase("poids propre", kind="gravity_loading", soil={1: soil})
    >>> r = geo.run(geo.Project("colonne", mesh=mesh, phases=[g], tracked=geo.TrackedPoints(nodes=[(0.5, 4)])))[1]
    >>> top = r.tracked_nodes[0]
    >>> len(top.displacement) == len(r.history), round(1000 * float(top.displacement[-1, 1]), 6)  # gamma H^2 / 2E [mm]
    (True, -16.0)
    """

    nodes: Sequence[tuple[float, float]] = ()
    stress_points: Sequence[tuple[float, float]] = ()

    def __post_init__(self) -> None:
        for name in ("nodes", "stress_points"):
            object.__setattr__(self, name, tuple(_pair(f"TrackedPoints: a point of {name}", p)
                                                 for p in getattr(self, name)))

    def _raw(self) -> dict[str, Any]:
        return {"nodes": list(self.nodes), "stress_points": list(self.stress_points)}

@_strict
@dataclasses.dataclass(frozen=True)
class Project:
    """A geotechnical project: a mesh and its phases.

    Attributes
    ----------
    title : str
        The project's title.
    mesh : Mesh
        The mesh (see :func:`mesh_layered_rectangle`).
    phases : sequence of Phase
        The phases; the first is the initial phase, each other one after its parent.
    gamma_w : float
        Unit weight of water [N/m^3] (default 9.81e3).
    structures : sequence of Plate, Geogrid, Interface, Anchor or EmbeddedBeam
        The structures of the project (on the lines and points of the mesh's geometry); each
        phase names those active in it.
    boundary : BoundaryConditions
        The fixities of the four sides (default: lateral rollers, base fixed, surface free).
    tracked : TrackedPoints
        The points followed after every step of every phase (default: none).
    model_type : ModelType
        ``PLANE_STRAIN`` (default) or ``AXISYMMETRY``: x is then the radius (every node at
        x >= 0, the axis at x = 0), the hoop strain u_x / x enters the stresses, and line loads,
        reactions and weights are per radian. In axisymmetry the plates are shells of revolution
        (elastic, without hinge, off the axis) and the springs act per radian; the other
        structures are not offered.
    water : ConstantWater or None
        The thermal properties of the water in the phases with temperatures; None: those of its
        temperature (:func:`grain.geo_thermal.water_properties`).
    ice : Ice or None
        The properties of the ice; None: ``grain.geo_thermal.Ice()``.
    """

    title: str
    mesh: Mesh
    phases: Sequence[Phase]
    gamma_w: float = GAMMA_W
    structures: Sequence[Structure] = ()
    boundary: BoundaryConditions = BoundaryConditions()
    model_type: ModelType = ModelType.PLANE_STRAIN
    tracked: TrackedPoints = TrackedPoints()
    water: ConstantWater | None = None
    ice: Ice | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "phases", tuple(self.phases))
        object.__setattr__(self, "structures", tuple(self.structures))
        if not isinstance(self.tracked, TrackedPoints):
            raise ModelError(f"Project {self.title!r}: tracked must be a TrackedPoints, got {self.tracked!r}")
        object.__setattr__(self, "model_type",
                           coerce(ModelType, self.model_type, f"Project {self.title!r}: model_type"))
        if not isinstance(self.boundary, BoundaryConditions):
            raise ModelError(f"Project {self.title!r}: boundary must be a BoundaryConditions, got {self.boundary!r}")
        for name, kind in (("water", "ConstantWater"), ("ice", "Ice")):
            value = getattr(self, name)
            if value is not None and not isinstance(value, getattr(_thermal_types(), kind)):
                raise ModelError(f"Project {self.title!r}: {name} is a grain.geo_thermal.{kind}, got {value!r}")
        if self.model_type is ModelType.AXISYMMETRY:
            self._check_axisymmetric_structures()
        self._check_structures()
        if not self.phases:
            raise ModelError(f"Project {self.title!r}: no phase")
        names = [p.name for p in self.phases]
        if len(set(names)) != len(names):
            raise ModelError(f"Project {self.title!r}: two phases share a name")
        for i, p in enumerate(self.phases):
            if p.parent is not None and not any(p.parent is q for q in self.phases[:i]):
                raise ModelError(f"Project {self.title!r}: the parent of phase {p.name!r} is not an earlier phase "
                                 "of the project")
            for c in (*p.soil, *p.unreduced_clusters):
                if not 1 <= c <= self.mesh.cluster_count:
                    raise ModelError(f"Phase {p.name!r}: cluster {c} does not exist (1 .. {self.mesh.cluster_count})")
            if p.groundwater_flow is not None:
                self._check_flow(p.name, p.groundwater_flow._flow)
            if p._has_temperatures:
                for m in p.soil.values():
                    if m.thermal is None:
                        raise ModelError(f"Phase {p.name!r}: the soil {m.name!r} has no thermal properties (SoilMaterial.thermal)")

    def _check_flow(self, phase: str, flow: GroundwaterFlow) -> None:
        """The flow of a phase's pore pressures: on the project's mesh, model type and gamma_w."""
        where = f"Phase {phase!r}: groundwater_flow"
        same_mesh = flow.mesh is self.mesh or (
            flow.mesh.nodes.shape == self.mesh.nodes.shape and bool(np.array_equal(flow.mesh.nodes, self.mesh.nodes))
            and flow.mesh.elements.shape == self.mesh.elements.shape
            and bool(np.array_equal(flow.mesh.elements, self.mesh.elements)))
        if not same_mesh:
            raise ModelError(f"{where}: the flow was calculated on another mesh than the project's")
        if flow.axisymmetric != (self.model_type is ModelType.AXISYMMETRY):
            raise ModelError(f"{where}: the flow and the project differ in model type (plane / axisymmetric)")
        if flow.gamma_w != self.gamma_w:
            raise ModelError(f"{where}: the flow's gamma_w {flow.gamma_w} differs from the project's {self.gamma_w}")

    def _check_axisymmetric_structures(self) -> None:
        for st in self.structures:
            where = f"Project {self.title!r}: {st!r} in axisymmetry"
            if not isinstance(st, (Plate, PointSpring, LineSpring)):
                raise ModelError(f"{where}: only plates and springs are offered")
            if isinstance(st, Plate) and (st.material.strength is not None or st.hinge_start or st.hinge_end):
                raise ModelError(f"{where}: an axisymmetric plate is elastic and without hinge")

    def _check_structures(self) -> None:
        """Unique structure names; the phases' structures, lines and points in the project."""
        names = [st.name for st in self.structures]
        if len(set(names)) != len(names):
            raise ModelError(f"Project {self.title!r}: two structures share a name")
        for st in self.structures:
            if not isinstance(st, _STRUCTURE_KINDS):
                raise ModelError(f"Project {self.title!r}: structures holds Plate, Geogrid, Interface, Anchor, "
                                 f"EmbeddedBeam, PointSpring or LineSpring, got {st!r}")
            if isinstance(st, PointSpring):
                self.mesh._point_index(st.point, f"PointSpring {st.name!r}")
            elif isinstance(st, EmbeddedBeam):
                if st.head_point is not None:
                    self.mesh._point_index(st.head_point, f"EmbeddedBeam {st.name!r}")
            elif isinstance(st, Anchor):
                self.mesh._point_index(st.start, f"Anchor {st.name!r}")
                if isinstance(st.end, GeometryPoint):
                    self.mesh._point_index(st.end, f"Anchor {st.name!r}")
                if isinstance(st.end, EmbeddedBeam) and not any(st.end is q for q in self.structures):
                    raise ModelError(f"Anchor {st.name!r}: its grout body {st.end.name!r} is not a structure of the "
                                     "project")
            else:
                self.mesh._line_index(st.line, f"{type(st).__name__} {st.name!r}")
        for p in self.phases:
            for st in p.structures:
                if not any(st is q for q in self.structures):
                    raise ModelError(f"Phase {p.name!r}: the structure {st.name!r} is not a structure of the project")
            for load in p.point_loads:
                self.mesh._point_index(load.point, f"Phase {p.name!r}: point load")
            for d in p.prescribed_displacements:
                self.mesh._line_index(d.line, f"Phase {p.name!r}: prescribed displacement")

    def _structures_raw(self, materials: list[SoilMaterial]) -> dict[str, Any]:
        """The raw structures; the interfaces' dedicated materials appended to ``materials``."""
        plates = [st for st in self.structures if isinstance(st, Plate)]
        geogrids = [st for st in self.structures if isinstance(st, Geogrid)]
        interfaces = [st for st in self.structures if isinstance(st, Interface)]
        anchors = [st for st in self.structures if isinstance(st, Anchor)]
        plate_materials = _unique([st.material for st in plates])
        geogrid_materials = _unique([st.material for st in geogrids])
        anchor_materials = _unique([st.material for st in anchors])
        embedded = [st for st in self.structures if isinstance(st, EmbeddedBeam)]
        embedded_materials = _unique([st.material for st in embedded])
        for it in interfaces:
            if it.material is not None and it.material not in materials:
                materials.append(it.material)
        for m in (m for p in self.phases for m in p.interface_materials.values()):
            if m not in materials:
                materials.append(m)
        mesh = self.mesh

        def anchor(a: Anchor) -> dict[str, Any]:
            fixed = a.end if isinstance(a.end, FixedEnd) else None
            return {"name": a.name, "point_a": mesh._point_index(a.start, a.name),
                    "point_b": mesh._point_index(a.end, a.name) if isinstance(a.end, GeometryPoint) else None,
                    "embedded_b": next((i for i, b in enumerate(embedded) if b is a.end), None),
                    "direction": (1.0, 0.0) if fixed is None else fixed.direction,
                    "L_eq": 1.0 if fixed is None else float(fixed.length),
                    "material": anchor_materials.index(a.material)}

        return {"plate_materials": [m._raw() for m in plate_materials],
                "geogrid_materials": [m._raw() for m in geogrid_materials],
                "anchor_materials": [m._raw() for m in anchor_materials],
                "plates": [{"name": st.name, "line": mesh._line_index(st.line, st.name),
                            "material": plate_materials.index(st.material),
                            "hinge_a": None if st.hinge_start is None else st.hinge_start._raw(),
                            "hinge_b": None if st.hinge_end is None else st.hinge_end._raw(),
                            "prevent_punching": bool(st.prevent_punching)} for st in plates],
                "geogrids": [{"name": st.name, "line": mesh._line_index(st.line, st.name),
                              "material": geogrid_materials.index(st.material)} for st in geogrids],
                "interfaces": [{"name": it.name, "line": mesh._line_index(it.line, it.name), "side": it.side.value,
                                "R_inter": float(it.R_inter), "R_inter_res": it.R_inter_res,
                                "delta_v": float(it.delta_v), "gap_closure": bool(it.gap_closure),
                                "material": None if it.material is None else materials.index(it.material)}
                               for it in interfaces],
                "anchors": [anchor(a) for a in anchors],
                "embedded_materials": [m._raw() for m in embedded_materials],
                "embedded_beams": [{"name": b.name, "head": b.head, "foot": b.foot,
                                    "material": embedded_materials.index(b.material),
                                    "head_point": None if b.head_point is None else mesh._point_index(b.head_point, b.name),
                                    "connection": b.connection.value} for b in embedded],
                "point_springs": [{"name": sp.name, "point": mesh._point_index(sp.point, sp.name), "k_x": float(sp.k_x),
                                   "k_y": float(sp.k_y), "k_phi": float(sp.k_phi)}
                                  for sp in self.structures if isinstance(sp, PointSpring)],
                "line_springs": [{"name": sp.name, "line": mesh._line_index(sp.line, sp.name), "k_s": float(sp.k_s),
                                  "k_n": float(sp.k_n)} for sp in self.structures if isinstance(sp, LineSpring)]}

    def _phase_structures_raw(self, p: Phase, materials: list[SoilMaterial]) -> dict[str, Any]:
        """The raw activity flags, prestress, point loads and prescribed displacements of a phase."""
        built = p._construction()

        def flags(kind: type) -> list[bool]:
            return [any(st is q for q in built.structures) for st in self.structures if isinstance(st, kind)]

        anchors = [st for st in self.structures if isinstance(st, Anchor)]
        prestress = {id(a): float(f) for a, f in p.prestress.items()}
        cables = [prestress.get(id(st), 0.0) for st in self.structures if isinstance(st, EmbeddedBeam)]
        losses = {id(plate): loss for plate, loss in p.contraction.items()}
        heating = {id(st): change for st, change in p.heating.items()}

        def heated(kind: type) -> list[TemperatureChange]:
            changes = [heating.get(id(st)) for st in self.structures if isinstance(st, kind)]
            return [c or TemperatureChange(0.0) for c in changes] if any(changes) else []

        interfaces = [st for st in self.structures if isinstance(st, Interface)]
        own = {id(it): materials.index(m) for it, m in built.interface_materials.items()}
        return {"plate_active": flags(Plate), "geogrid_active": flags(Geogrid),
                "interface_active": flags(Interface),
                "interface_material": [own.get(id(it), -1) for it in interfaces] if own else [],
                "anchor_active": flags(Anchor),
                "embedded_active": flags(EmbeddedBeam), "point_spring_active": flags(PointSpring),
                "line_spring_active": flags(LineSpring),
                "anchor_prestress": [prestress.get(id(a)) for a in anchors],
                "cable_prestress": cables if any(cables) else [],
                "plate_contraction": ([losses.get(id(st), 0.0) for st in self.structures if isinstance(st, Plate)]
                                      if losses else []),
                "plate_heating": [(float(c.mean), float(c.difference)) for c in heated(Plate)],
                "anchor_heating": [float(c.mean) for c in heated(Anchor)],
                "embedded_heating": [float(c.mean) for c in heated(EmbeddedBeam)],
                "point_loads": [(self.mesh._point_index(ld.point, p.name), float(ld.Fx), float(ld.Fy), ld.category.value)
                                for ld in built.point_loads],
                "prescribed_displacements": [(self.mesh._line_index(d.line, p.name), d.ux, d.uy, d.rotation)
                                             for d in built.prescribed_displacements]}

    def _raw(self) -> dict[str, Any]:
        materials: list[SoilMaterial] = []
        for p in self.phases:
            for m in p.soil.values():
                if m not in materials:
                    materials.append(m)
        structures = self._structures_raw(materials)
        n = self.mesh.cluster_count

        def phase(p: Phase) -> dict[str, Any]:
            parent = -1 if p.parent is None else next(i for i, q in enumerate(self.phases) if q is p.parent)
            built = p._construction()
            level = [] if built.phreatic_level is None else list(built.phreatic_level.points)
            flow = built.groundwater_flow
            return {"name": p.name, "parent": parent, "type": p.kind.value,
                    "cluster_active": [c + 1 in built.soil for c in range(n)],
                    "cluster_material": [materials.index(built.soil[c + 1]) if c + 1 in built.soil else -1
                                         for c in range(n)],
                    "phreatic": level,
                    "loads": [ld._raw() for ld in built.line_loads],
                    "reset_displacements": bool(p.reset_displacements),
                    "reset_small_strain": bool(p.reset_small_strain), "time_interval": float(p.duration),
                    "ignore_undrained": bool(p.ignore_undrained), "arc_length": bool(p.arc_length),
                    "updated_mesh": bool(p.updated_mesh), "updated_water": bool(p.updated_water_pressures),
                    "sum_m_stage": float(p.sum_m_stage), "msf_increment": float(p.msf_increment), "control": p.control._raw(),
                    "cluster_unreduced": [c + 1 in p.unreduced_clusters for c in range(n)],
                    "cluster_volumetric_strain": ([p.volumetric_strain.get(c + 1, 0.0) for c in range(n)]
                                                  if p.volumetric_strain else []),
                    "cluster_suction": [p.suction.get(c + 1) for c in range(n)] if p.suction else [],
                    "steady_pore_pressure": [] if flow is None else flow.p_w.tolist(),
                    "consolidation": (p.consolidation or Consolidation())._raw(),
                    "flow_deformation": (p.flow_deformation or FlowDeformation())._raw(self.mesh),
                    "dynamics": None if p.dynamics is None else p.dynamics._raw(self.mesh, p.name),
                    "modal": (p.modal or ModalAnalysis())._raw(),
                    "added_masses": [f._raw() for f in (p.dynamics or p.modal or ModalAnalysis()).immersed_faces],
                    "thermal": None if p.temperature is None else _thermal_types()._control_raw(p.temperature, self.mesh),
                    **self._phase_structures_raw(p, materials)}

        return {"title": self.title, "gamma_w": float(self.gamma_w), "materials": [m._raw() for m in materials],
                "mesh": self.mesh._raw(), "phases": [phase(p) for p in self.phases], "structures": structures,
                "boundary": self.boundary._raw(), "axisymmetric": self.model_type is ModelType.AXISYMMETRY,
                "tracked": self.tracked._raw(), "water": None if self.water is None else self.water._raw(),
                "ice": (self.ice or _thermal_types().Ice())._raw()}

@_strict
@dataclasses.dataclass(frozen=True)
class CalculationOptions:
    """The control parameters of the phase calculations.

    Attributes
    ----------
    max_steps : int
        Maximum number of accepted steps per phase.
    max_iterations : int
        Maximum number of iterations per step.
    tolerance : float
        Tolerated global error (out-of-balance relative to the external forces) [-].
    first_step : float
        First increment of Sum M_stage [-], in (0, 1].
    safety_window, safety_tolerance : int, float
        Stop of a safety phase: Sum Msf stable over the last
        ``safety_window`` steps within ``safety_tolerance`` Sum Msf while the displacements grow.
    local_error : bool
        Local error check at the stress points: a step is accepted only when,
        besides the global error, the mean local error is at most ``tolerance`` and at most
        3 + N_plast / 10 plastic points have a local error above it.
    threads : int
        Threads of the stress points, of the element matrices and of the factorizations (0: every
        core). The results are the same, bit for bit, whatever their number. A parameter study
        shares its own threads (``StudyOptions``) between its calculations.
    kept_steps : int
        The states kept during each phase, at most (``PhaseResults.kept_steps``; 0: none): those
        of every step while they fit, then of every second one, every fourth ... The results are
        the same whatever their number; each holds as much memory as the end of the phase.
    """

    max_steps: int = 250
    max_iterations: int = 60
    tolerance: float = 0.01
    first_step: float = 0.1
    safety_window: int = 5
    safety_tolerance: float = 1e-3
    local_error: bool = True
    threads: int = 0
    kept_steps: int = 0

    def __post_init__(self) -> None:
        if self.max_steps < 1 or self.max_iterations < 1:
            raise ModelError("CalculationOptions: max_steps and max_iterations must be >= 1")
        if not self.tolerance > 0:
            raise ModelError("CalculationOptions: tolerance must be > 0")
        if not 0 < self.first_step <= 1:
            raise ModelError("CalculationOptions: first_step must lie in (0, 1]")
        if self.safety_window < 1 or not self.safety_tolerance > 0:
            raise ModelError("CalculationOptions: safety_window must be >= 1 and safety_tolerance > 0")
        if self.threads < 0:
            raise ModelError(f"CalculationOptions: threads must be >= 0, got {self.threads}")
        if self.kept_steps < 0:
            raise ModelError(f"CalculationOptions: kept_steps must be >= 0, got {self.kept_steps}")

    def _raw(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

class StressMeasures(NamedTuple):
    """Principal stresses and invariants of stress points.

    Attributes
    ----------
    s1, s2, s3 : ndarray
        Principal stresses [Pa], tension positive, ``s1`` the most compressive.
    direction : ndarray
        The direction of the most compressive principal stress of the plane [rad], counter-clockwise
        from x, in ]-pi/2, pi/2]; NaN where the stress is isotropic in the plane.
    p : ndarray
        The mean stress [Pa], compression positive.
    q : ndarray
        The deviatoric stress sqrt(3 J_2) [Pa].
    lode : ndarray
        The Lode angle [rad], +pi/6 in triaxial compression, -pi/6 in extension; NaN where q = 0.
    """

    s1: FloatArray
    s2: FloatArray
    s3: FloatArray
    direction: FloatArray
    p: FloatArray
    q: FloatArray
    lode: FloatArray

    @classmethod
    def _of(cls, xx: FloatArray, yy: FloatArray, zz: FloatArray, xy: FloatArray) -> StressMeasures:
        rows = _grain.geo_stress_measures(np.column_stack([xx, yy, zz, xy]).tolist())
        return cls(*np.asarray(rows, dtype=np.float64).reshape(-1, 7).T)

class StrainMeasures(NamedTuple):
    """Principal strains and invariants of stress points.

    Attributes
    ----------
    e1, e2, e3 : ndarray
        Principal strains [-], tension positive, ``e1`` the most compressive.
    volumetric : ndarray
        The volumetric strain eps_v = e1 + e2 + e3 [-], negative in compression.
    deviatoric : ndarray
        The deviatoric strain eps_q = sqrt(2/3 e:e) [-], e the deviator, the work-conjugate of q.
    shear : ndarray
        The shear strain gamma_s = sqrt(3) eps_q [-], abs(gamma_xy) in simple shear.
    """

    e1: FloatArray
    e2: FloatArray
    e3: FloatArray
    volumetric: FloatArray
    deviatoric: FloatArray
    shear: FloatArray

    @classmethod
    def _of(cls, xx: FloatArray, yy: FloatArray, zz: FloatArray, xy: FloatArray) -> StrainMeasures:
        rows = _grain.geo_strain_measures(np.column_stack([xx, yy, zz, xy]).tolist())
        return cls(*np.asarray(rows, dtype=np.float64).reshape(-1, 6).T)

class ConcretePoints(NamedTuple):
    """The values of the :class:`Concrete` at the stress points, NaN in the other materials.

    Attributes
    ----------
    age : ndarray
        Age [s].
    modulus : ndarray
        Young's modulus at that age [Pa].
    compressive_strength, tensile_strength : ndarray
        The strengths of the moment [Pa], partial factors included: of the yield surface in hardening or
        softening, and against cracking.
    hardening, softening : ndarray
        H_c [-], 1 at the peak of the compression and more in its softening; H_t [-], 0 without crack.
    compressive_utilisation, tensile_utilisation : ndarray
        Stress over the strength at that age [-], in compression and in tension.
    """

    age: FloatArray
    modulus: FloatArray
    compressive_strength: FloatArray
    tensile_strength: FloatArray
    hardening: FloatArray
    softening: FloatArray
    compressive_utilisation: FloatArray
    tensile_utilisation: FloatArray

class StressPoints(NamedTuple):
    """The stress points of the active elements (3 per T6, 12 per T15 element), as named numpy columns.

    Attributes
    ----------
    element : ndarray of int
        The element's row in ``Mesh.elements``.
    x, y : ndarray
        Position [m].
    sxx, syy, szz, sxy : ndarray
        Effective stress [Pa], tension positive (``szz`` out of plane).
    p_w : ndarray
        Pore pressure [Pa], positive in compression: the steady one plus ``p_excess`` (0 in
        ``UNDRAINED_C`` and ``NON_POROUS`` clusters, whose stresses are total).
    status : ndarray of int
        :class:`PlasticStatus` value of each point.
    p_excess : ndarray
        Excess pore pressure [Pa] of the undrained A and B clusters, positive in compression; in a
        fully coupled phase, p_w - p_steady.
    p_water : ndarray
        Fully coupled phases: the pore pressure p_w [Pa], suction negative (``p_w`` is then the
        active pressure chi p_w of Bishop's effective stress, chi = S_e in suction); other phases:
        ``p_w``.
    saturation : ndarray
        Fully coupled phases: the degree of saturation S [-]; other phases: 1.
    stiffness_ratio : ndarray
        HSsmall: G / G_ur of the last step [-], 1 beyond the small strains; other models: 1.
    undrained_strength : ndarray
        :class:`Shansep`: the undrained strength s_u of the phase [Pa], not reduced by a safety phase;
        other materials: 0.
    exx, eyy, ezz, gxy : ndarray
        Strains of ``PhaseResults.displacement`` [-], tension positive, ``gxy`` the engineering shear
        strain; ``ezz`` is the hoop strain of an axisymmetric project, 0 in plane strain.
    relative_shear : ndarray
        The relative shear stress tau_mob / tau_max [-], 1 on the failure criterion, with the strengths
        of the end of the phase (divided by Sum Msf in a safety phase); NaN for a linear elastic soil.
    gamma_p : ndarray
        The shear hardening parameter [-] of Hardening Soil and NGI-ADP, the plastic shear strain of a
        softening Hoek-Brown; NaN for the other models.
    preconsolidation : ndarray
        The isotropic preconsolidation stress p_p [Pa] of the models with a cap (p_c of Modified
        Cam-Clay); NaN for the other models.
    temperature, ice_saturation : ndarray
        The temperature [degrees C] and the ice saturation S_i [-]; NaN in a phase without temperature.
    concrete : ConcretePoints
        The age, the strengths and the utilisation of the concretes.
    permeability_ratio : ndarray
        k / k_0 [-] of the soils with a ``permeability_change_index``; NaN for the others.
    creep_strain : ndarray
        The equivalent creep strain [-] of the materials with a :class:`RockCreep`, cumulated since they
        were placed, or the equivalent delayed strain of those with a :class:`Viscoelasticity`; NaN for the
        others.
    suction, largest_suction : ndarray
        The suction s and the largest one seen s_0 [Pa] of a :class:`Barcelona` soil, s_0 only with its
        ``suction_increase``; NaN for the others.
    void_ratio : ndarray
        The void ratio [-] of a :class:`Barcelona` soil; NaN for the others.
    swelling_strain : ndarray
        The volume strain [-] of the swelling of the materials with a :class:`RockSwelling`, since the end of
        the initial phase or since they were placed; NaN for the others.
    user_state : ndarray, shape (points, variables)
        The state variables of the laws of the user (:mod:`grain.geo_user`), one column per variable in the
        order of the library, NaN beyond those of a point; without column when no soil has any.
    """

    element: IntArray
    x: FloatArray
    y: FloatArray
    sxx: FloatArray
    syy: FloatArray
    szz: FloatArray
    sxy: FloatArray
    p_w: FloatArray
    status: IntArray
    p_excess: FloatArray
    p_water: FloatArray
    saturation: FloatArray
    stiffness_ratio: FloatArray
    undrained_strength: FloatArray
    exx: FloatArray
    eyy: FloatArray
    ezz: FloatArray
    gxy: FloatArray
    relative_shear: FloatArray
    gamma_p: FloatArray
    preconsolidation: FloatArray
    temperature: FloatArray
    ice_saturation: FloatArray
    concrete: ConcretePoints
    permeability_ratio: FloatArray
    creep_strain: FloatArray
    suction: FloatArray
    largest_suction: FloatArray
    void_ratio: FloatArray
    swelling_strain: FloatArray
    user_state: FloatArray

    def effective_stress(self) -> StressMeasures:
        """The principal effective stresses, p', q and the Lode angle at each point.

        Returns
        -------
        StressMeasures
            One value per stress point.
        """
        return StressMeasures._of(self.sxx, self.syy, self.szz, self.sxy)

    def total_stress(self) -> StressMeasures:
        """The principal total stresses sigma = sigma' - p_w, p, q and the Lode angle at each point.

        Returns
        -------
        StressMeasures
            One value per stress point.
        """
        return StressMeasures._of(self.sxx - self.p_w, self.syy - self.p_w, self.szz - self.p_w, self.sxy)

    def strain(self) -> StrainMeasures:
        """The principal strains, the volumetric, deviatoric and shear strains at each point.

        Returns
        -------
        StrainMeasures
            One value per stress point.
        """
        return StrainMeasures._of(self.exx, self.eyy, self.ezz, self.gxy)

class TrackedNode(NamedTuple):
    """A node followed during a phase (:class:`TrackedPoints`).

    Attributes
    ----------
    node : int
        Its row in ``Mesh.nodes``.
    position : (float, float)
        (x, y) [m].
    displacement : ndarray, shape (n, 2)
        (u_x, u_y) [m] after each step of ``PhaseResults.history``, total or since the last reset;
        NaN when the node belongs to no active element.
    temperature : ndarray, shape (n,)
        [degrees C] after each step; empty in a phase without temperature.
    """

    node: int
    position: tuple[float, float]
    displacement: FloatArray
    temperature: FloatArray

class TrackedStressPoint(NamedTuple):
    """A stress point followed during a phase (:class:`TrackedPoints`).

    Attributes
    ----------
    position : (float, float)
        (x, y) [m].
    states : StressPoints
        One row per step of ``PhaseResults.history``; its values are NaN when the element is
        inactive in the phase.
    """

    position: tuple[float, float]
    states: StressPoints

class StepRecord(NamedTuple):
    """One accepted step of a phase: its load-displacement point.

    Attributes
    ----------
    sum_m_stage : float
        The fraction of the phase applied after the step [-].
    sum_msf : float
        The strength reduction factor after the step [-] (1 outside a safety phase).
    max_displacement : float
        The largest displacement norm of the active nodes [m] (since the last reset).
    iterations : int
        The iterations of the step.
    time : float
        The time after the step [s], cumulated over the phases that last (plastic with a
        ``duration``, consolidation, fully coupled) of the phase's ancestry.
    """

    sum_m_stage: float
    sum_msf: float
    max_displacement: float
    iterations: int
    time: float

class CalculationProgress(NamedTuple):
    """The state passed to the progress callable of :func:`run` after every accepted step.

    Attributes
    ----------
    phase : Phase
        The phase being calculated.
    step, iterations : int
        The accepted steps of the phase so far, and the iterations of the last one.
    sum_m_stage, sum_msf : float
        The fraction of the phase applied and the strength reduction factor [-].
    time : float
        The consolidation time reached [s].
    """

    phase: Phase
    step: int
    iterations: int
    sum_m_stage: float
    sum_msf: float
    time: float

class PlateForces(NamedTuple):
    """The forces of a plate at the nodes of its line edges (per metre out of plane).

    One row per mesh edge of the line, from its start to its end; the columns are the edge's 3 (T6)
    or 5 (T15) nodes. Local axes: s from the line's start to its end, n = s rotated by +90 degrees.

    Attributes
    ----------
    nodes : ndarray of int, shape (k, 3) or (k, 5)
        The plate's nodes.
    N : ndarray
        Axial force [N/m], tension positive.
    Q : ndarray
        Shear force Q = dM/ds [N/m].
    M : ndarray
        Bending moment [N m/m], positive when it stretches the right side (the fibre at -n).
    plastic : ndarray of bool
        The plastic state at the node (an elastoplastic plate on its diamond).
    """

    nodes: IntArray
    N: FloatArray
    Q: FloatArray
    M: FloatArray
    plastic: BoolArray

class PlateHoopForces(NamedTuple):
    """The hoop forces of a plate of an axisymmetric project, a shell of revolution, at the nodes of its line edges (rows and columns as PlateForces), per metre of
    circumference.

    Attributes
    ----------
    nodes : ndarray of int
        The plate's nodes.
    N : ndarray
        Hoop force N_theta [N/m], tension positive.
    M : ndarray
        Hoop moment M_theta [N m/m], with the sign convention of PlateForces.M.
    """

    nodes: IntArray
    N: FloatArray
    M: FloatArray

class GeogridForces(NamedTuple):
    """The axial force of a geogrid at the nodes of its line edges (rows and columns as PlateForces).

    Attributes
    ----------
    nodes : ndarray of int, shape (k, 3) or (k, 5)
        The geogrid's nodes.
    N : ndarray
        Axial force [N/m], >= 0 (tension only).
    plastic : ndarray of bool
        The node at the tensile limit N_p.
    """

    nodes: IntArray
    N: FloatArray
    plastic: BoolArray

class InterfaceStresses(NamedTuple):
    """The stresses of an interface at its node pairs (rows and columns as PlateForces).

    Attributes
    ----------
    nodes : ndarray of int, shape (k, 3) or (k, 5)
        The line's nodes of the pairs (their soil-side copies are in ``Mesh.line_edges``).
    sigma_n : ndarray
        Effective normal stress [Pa], tension positive.
    tau : ndarray
        Shear stress along s [Pa].
    slip, opening : ndarray
        Relative displacement of the soil side with respect to the line [m]: along s, and along
        the normal towards the side (> 0: a gap).
    status : ndarray of int
        :class:`InterfaceStatus` value of each pair.
    """

    nodes: IntArray
    sigma_n: FloatArray
    tau: FloatArray
    slip: FloatArray
    opening: FloatArray
    status: IntArray

class HingeState(NamedTuple):
    """The state of a hinged plate end at the end of a phase.

    Attributes
    ----------
    rotation : float
        The rotation phi_z of the plate end [rad], counter-clockwise.
    M : float
        The spring's moment k_phi (phi_end - phi_point) [N m/m] (0 for a free hinge).
    plastic : bool
        The spring at its limit, |M| = M_max.
    """

    rotation: float
    M: float
    plastic: bool

class PlateHinges(NamedTuple):
    """The hinges of a plate at its line's start and end (None: rigid end, or the plate inactive).

    Attributes
    ----------
    start, end : HingeState or None
        The hinge at each end.
    """

    start: HingeState | None
    end: HingeState | None

class EmbeddedBeamForces(NamedTuple):
    """The forces of an embedded beam row at its nodes, per metre out of plane.

    One row per beam element, from the head to the foot; the columns are its 3 (T6) or 5 (T15)
    nodes. Local axes: s from the head to the foot, n = s rotated by +90 degrees. Empty when the
    beam is inactive.

    Attributes
    ----------
    x : ndarray, shape (k, 3 or 5, 2)
        Positions of the beam's nodes [m].
    displacement : ndarray, shape (k, 3 or 5, 2)
        Their displacements (u_x, u_y) [m].
    N, Q, M : ndarray, shape (k, 3 or 5)
        Axial force [N/m] (tension positive), shear force [N/m] and bending moment [N m/m], with the
        conventions of PlateForces.
    skin : ndarray
        Axial skin traction t_s [N/m^2], along s: positive when the soil holds the beam back
        towards its head.
    skin_limit : ndarray
        The greatest magnitude of t_s there [N/m^2]: that of the resistance and, where it depends on them, of
        the stresses of the soil at the end of the phase; infinite when unbounded.
    lateral : ndarray
        Lateral traction t_n [N/m^2], along n.
    foot_force : float
        Force of the foot [N/m], compression positive (force per pile: times the spacing).
    """

    x: FloatArray
    displacement: FloatArray
    N: FloatArray
    Q: FloatArray
    M: FloatArray
    skin: FloatArray
    skin_limit: FloatArray
    lateral: FloatArray
    foot_force: float

class SpringForce(NamedTuple):
    """The force of a point spring, k (u - u_0), per metre out of plane, along the displacement (the
    spring acts on the structure by the opposite).

    Attributes
    ----------
    Fx, Fy : float
        Forces [N/m].
    M : float
        Moment [N m/m].
    """

    Fx: float  # noqa: N815
    Fy: float  # noqa: N815
    M: float  # noqa: N815

class LineSpringTractions(NamedTuple):
    """The tractions of a line spring at the nodes of its line edges (rows and columns as PlateForces),
    k (u - u_0) in the line's frame [N/m^2], along the displacement.

    Attributes
    ----------
    nodes : ndarray of int
        The line's nodes.
    t_s, t_n : ndarray
        Tangential and normal tractions.
    """

    nodes: IntArray
    t_s: FloatArray
    t_n: FloatArray

@dataclasses.dataclass(frozen=True)
class StructureResults:
    """The forces of the structures at the end of a phase (zero rows for an inactive structure).

    Attributes
    ----------
    rotation : ndarray, shape (n,)
        The rotation phi_z of the plate nodes [rad], counter-clockwise (0 at the other nodes).
    """

    rotation: FloatArray
    _structures: tuple[Structure, ...]
    _raw: Mapping[str, Any]
    _mesh: Mesh

    def plate_forces(self, plate: Plate) -> PlateForces:
        """The forces N, Q, M of a plate of the project."""
        f = self._raw["plates"][self._index(plate, Plate)]
        return PlateForces(self._nodes(f["edges"]), _rows(f["N"], self._order), _rows(f["Q"], self._order),
                           _rows(f["M"], self._order), _rows(f["plastic"], self._order, np.bool_))

    def plate_hoop_forces(self, plate: Plate) -> PlateHoopForces:
        """The hoop forces N_theta, M_theta of a plate of an axisymmetric project."""
        f = self._raw["plates"][self._index(plate, Plate)]
        if f["edges"] and not f["N_hoop"]:
            raise ModelError(f"plate_hoop_forces({plate!r}): hoop forces exist in axisymmetry only")
        return PlateHoopForces(self._nodes(f["edges"]), _rows(f["N_hoop"], self._order),
                               _rows(f["M_hoop"], self._order))

    def geogrid_forces(self, geogrid: Geogrid) -> GeogridForces:
        """The axial force of a geogrid of the project."""
        f = self._raw["geogrids"][self._index(geogrid, Geogrid)]
        return GeogridForces(self._nodes(f["edges"]), _rows(f["N"], self._order),
                             _rows(f["plastic"], self._order, np.bool_))

    def interface_stresses(self, interface: Interface) -> InterfaceStresses:
        """The stresses, relative displacements and status of an interface of the project."""
        f = self._raw["interfaces"][self._index(interface, Interface)]
        return InterfaceStresses(self._nodes(f["edges"]), _rows(f["sigma_n"], self._order),
                                 _rows(f["tau"], self._order), _rows(f["slip"], self._order),
                                 _rows(f["opening"], self._order), _rows(f["status"], self._order, np.int64))

    def plate_hinges(self, plate: Plate) -> PlateHinges:
        """The state of the hinges of a plate of the project."""
        index = self._index(plate, Plate)
        ends: list[HingeState | None] = [None, None]
        for h in self._raw["hinges"]:
            if int(h["plate"]) == index:
                ends[int(h["end"])] = HingeState(float(h["rotation"]), float(h["M"]), bool(h["plastic"]))
        return PlateHinges(ends[0], ends[1])

    def anchor_force(self, anchor: Anchor) -> float:
        """The force of an anchor per metre out of plane [N/m], tension positive (force per anchor: times
        its spacing)."""
        return float(self._raw["anchor_forces"][self._index(anchor, Anchor)])

    def point_spring_force(self, spring: PointSpring) -> SpringForce:
        """The force of a point spring of the project."""
        f = self._raw["point_springs"][self._index(spring, PointSpring)]
        return SpringForce(float(f["Fx"]), float(f["Fy"]), float(f["M"]))

    def line_spring_tractions(self, spring: LineSpring) -> LineSpringTractions:
        """The tractions of a line spring of the project."""
        f = self._raw["line_springs"][self._index(spring, LineSpring)]
        return LineSpringTractions(self._nodes(f["edges"]), _rows(f["t_s"], self._order), _rows(f["t_n"], self._order))

    def embedded_beam_forces(self, beam: EmbeddedBeam) -> EmbeddedBeamForces:
        """The forces of an embedded beam row of the project."""
        f = self._raw["embedded_beams"][self._index(beam, EmbeddedBeam)]
        order = self._order

        def points(v: Sequence[Sequence[Sequence[float]]]) -> FloatArray:
            return np.asarray(v, dtype=np.float64).reshape(-1, order, 2)

        return EmbeddedBeamForces(points(f["x"]), points(f["displacement"]), _rows(f["N"], order),
                                  _rows(f["Q"], order), _rows(f["M"], order), _rows(f["skin"], order),
                                  _rows(f["skin_limit"], order), _rows(f["lateral"], order), float(f["foot_force"]))

    @property
    def _order(self) -> int:
        return 3 if self._mesh.element_type is ElementType.T6 else 5

    def _index(self, structure: Structure, kind: type) -> int:
        same = [st for st in self._structures if isinstance(st, kind)]
        for i, st in enumerate(same):
            if st is structure:
                return i
        raise NotFoundError(f"StructureResults: {structure!r} is not a structure of the project")

    def _nodes(self, edges: Sequence[int]) -> IntArray:
        rows = [self._mesh.line_edges[int(e)].nodes for e in edges]
        return np.asarray(rows, dtype=np.int64).reshape(-1, self._order)

    def __repr__(self) -> str:
        return f"<grain.geo.StructureResults: {len(self._structures)} structure(s)>"

def _rows(values: Sequence[Sequence[Any]], order: int, dtype: type = np.float64) -> Any:
    """Per-edge rows of nodal values as an (edges, order) array."""
    return np.asarray(values, dtype=dtype).reshape(-1, order)

@dataclasses.dataclass(frozen=True, eq=False)
class UnrestrainedPart:
    """A part of the model that nothing holds in a phase.

    Its motions deform neither the soil, taken elastic, nor the structures, and no fixity or
    prescribed displacement prevents them.

    Attributes
    ----------
    nodes : ndarray of int
        The nodes of the mesh that move (rows of ``Mesh.nodes``).
    clusters : tuple of int
        The active clusters at these nodes, numbered from 1.
    centre : tuple of float
        Mean position of the nodes (x, y) [m].
    free_x, free_y, free_rotation : bool
        The motions of a rigid body that are free.
    internal : bool
        Another motion is free: blocks that turn around a hinge or a node they share.
    """

    nodes: IntArray
    clusters: tuple[int, ...]
    centre: tuple[float, float]
    free_x: bool
    free_y: bool
    free_rotation: bool
    internal: bool

    @classmethod
    def _of(cls, raw: Mapping[str, Any]) -> UnrestrainedPart:
        return cls(np.asarray(raw["nodes"], dtype=np.int64), tuple(int(c) + 1 for c in raw["clusters"]),
                   (float(raw["centre"][0]), float(raw["centre"][1])), bool(raw["x"]), bool(raw["y"]),
                   bool(raw["rotation"]), bool(raw["internal"]))

@dataclasses.dataclass(frozen=True)
class PhaseResults:
    """The final state of a phase.

    Attributes
    ----------
    phase : Phase
        The phase.
    completed : bool
        Sum M_stage reached 1.
    sum_m_stage : float
        The fraction of the phase applied [-].
    steps, iterations : int
        Accepted steps and their iterations.
    message : str
        Why the phase is not completed, or a warning on a completed one; "" otherwise.
    displacement : ndarray, shape (n, 2)
        Node displacements (u_x, u_y) [m], total or since the last reset.
    reaction : ndarray, shape (n, 2)
        Support reactions (R_x, R_y) [N/m] at the end of the phase: the force the supports and
        the prescribed displacements apply to the model at each node, on the supported or
        prescribed components of the active nodes; zero elsewhere. They balance the external forces of the phase.
    stress_points : StressPoints
        Effective stresses, pore pressures and plastic status of the active elements.
    element_active : ndarray of bool, shape (m,)
        The active elements.
    sum_msf : float
        The strength reduction factor reached (1 outside a safety phase).
    history : tuple of StepRecord
        One record per accepted step (the K0 procedure: one record).
    structures : StructureResults
        The forces of the plates, geogrids, interfaces and anchors, the plate rotations.
    time : float
        The time at the end of the phase [s], cumulated from the initial phase over the phases of
        its ancestry that last (plastic with a ``duration``, consolidation, fully coupled, dynamic).
    pore_pressure : ndarray, shape (n,)
        Fully coupled phases: the pore pressure p_w [Pa] at the nodes of the mesh, carried from
        the pressure nodes, 0 at the nodes of no porous active element; other phases:
        empty.
    dynamics : DynamicResults or None
        Dynamic phases: the histories, peaks and snapshots (:class:`grain.geo_dynamics.DynamicResults`).
    modal : ModalResults or None
        Modal phases: the natural frequencies and modes (:class:`grain.geo_dynamics.ModalResults`).
    tracked_nodes : tuple of TrackedNode
        One per point of ``Project.tracked.nodes``: its displacements step by step.
    tracked_stress_points : tuple of TrackedStressPoint
        One per point of ``Project.tracked.stress_points``: its stresses, strains and pressures
        step by step.
    mesh : Mesh
        The mesh of the project.
    model_type : ModelType
        Plane strain, or axisymmetry.
    temperatures : PhaseTemperatures or None
        Phases with temperatures: at the nodes, the heat of the boundaries, the exchangers and the
        history of a transient calculation (:class:`grain.geo_thermal.PhaseTemperatures`).
    mesh_motion : ndarray, shape (n, 2)
        How far the phases with ``updated_mesh`` have moved the nodes from their drawn position [m];
        0 when none did. ``reset_displacements`` does not change it.
    unrestrained : tuple of UnrestrainedPart
        Plastic, gravity loading, consolidation and fully coupled phases: the parts of the model
        that nothing holds, said by ``message`` too. Such a phase fails when a load acts on them in
        a free motion; completed, their displacement in that motion is arbitrary.
    kept_steps : tuple of PhaseResults
        The states during the phase asked for by ``CalculationOptions.kept_steps``, in order, the
        end of the phase excluded: the results as if the phase stopped at its ``steps``-th step
        (not ``completed``), without ``history``, ``reaction``, points followed nor journal.
    journal : PhaseJournal
        How the phase was calculated: settings, steps tried, warnings, duration
        (:class:`grain.geo_journal.PhaseJournal`).

    Notes
    -----
    A safety phase is completed when a mechanism formed (Sum Msf stable while the displacements
    grow); its ``sum_m_stage`` is 1. A K0 phase whose stresses were bounded to the strength is
    completed with a warning in ``message``.
    """

    phase: Phase
    completed: bool
    sum_m_stage: float
    steps: int
    iterations: int
    message: str
    displacement: FloatArray
    reaction: FloatArray
    stress_points: StressPoints
    element_active: BoolArray
    sum_msf: float
    history: tuple[StepRecord, ...]
    structures: StructureResults
    time: float
    pore_pressure: FloatArray
    dynamics: DynamicResults | None
    modal: ModalResults | None
    tracked_nodes: tuple[TrackedNode, ...]
    tracked_stress_points: tuple[TrackedStressPoint, ...]
    mesh: Mesh
    model_type: ModelType
    temperatures: PhaseTemperatures | None
    mesh_motion: FloatArray
    unrestrained: tuple[UnrestrainedPart, ...]
    kept_steps: tuple[PhaseResults, ...]
    journal: PhaseJournal

    @property
    def factor_of_safety(self) -> float | None:
        """The factor of safety of a completed safety phase (its Sum Msf); None otherwise."""
        return self.sum_msf if self.phase.kind is PhaseKind.SAFETY and self.completed else None

    def __repr__(self) -> str:
        if self.phase.kind is PhaseKind.SAFETY:
            state = (f"factor of safety {self.sum_msf:.4g}" if self.completed
                     else f"not completed at Sum Msf = {self.sum_msf:.4g}")
        else:
            state = "completed" if self.completed else f"not completed at Sum M_stage = {self.sum_m_stage:.4g}"
        return f"<grain.geo.PhaseResults {self.phase.name!r}: {state}, {self.steps} step(s)>"

class ProjectResults(Sequence[PhaseResults]):
    """The results of the phases of a project: ``res[1]`` (numbered from 1), ``res["name"]`` or
    ``res[phase]``; iterable in the project's order.

    Examples
    --------
    >>> from grain import geo
    >>> soil = geo.SoilMaterial("argile", model=geo.SoilModel.LINEAR_ELASTIC, E=10e6, nu=0.3)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 4), element_size=0.5)
    >>> g = geo.Phase("poids propre", kind="gravity_loading", soil={1: soil})
    >>> res = geo.run(geo.Project("colonne", mesh=mesh, phases=[g]))
    >>> len(res), res[1] is res["poids propre"] is res[g]
    (1, True)
    """

    def __init__(self, phases: Sequence[PhaseResults], calculation: _grain.GeoCalculation) -> None:
        self._phases = tuple(phases)
        self._calculation = calculation

    def __len__(self) -> int:
        return len(self._phases)

    def __iter__(self) -> Iterator[PhaseResults]:
        return iter(self._phases)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, slice):
            raise TypeError("ProjectResults: index by number (from 1), name or Phase, not a slice")
        if isinstance(key, Phase):
            for r in self._phases:
                if r.phase is key:
                    return r
            raise NotFoundError(f"ProjectResults: phase {key.name!r} is not in the project")
        if isinstance(key, str):
            for r in self._phases:
                if r.phase.name == key:
                    return r
            raise NotFoundError(f"ProjectResults: no phase named {key!r}")
        if isinstance(key, int) and not isinstance(key, bool):
            if not 1 <= key <= len(self._phases):
                raise NotFoundError(f"ProjectResults: phase {key} out of 1 .. {len(self._phases)}")
            return self._phases[key - 1]
        raise TypeError(f"ProjectResults: index by number (from 1), name or Phase, got {key!r}")

    def __repr__(self) -> str:
        return f"<grain.geo.ProjectResults: {len(self)} phase(s)>"

@keywords
def mesh_layered_rectangle(x_range: tuple[float, float], y_range: tuple[float, float], *,
                           element_size: float, layer_boundaries: Sequence[float] = (),
                           vertical_cuts: Sequence[float] = ()) -> Mesh:
    """A structured, conforming T6 mesh of a rectangle cut into clusters.

    The horizontal layer boundaries and the vertical cuts divide the rectangle into cells; each
    cell is a cluster, numbered from 1 row by row from the bottom-left cell.

    Parameters
    ----------
    x_range : (float, float)
        The abscissae (x0, x1) of the sides [m], x0 < x1.
    y_range : (float, float)
        The ordinates (y_bottom, y_top) of the base and the top [m].
    element_size : float
        Target element size [m]: each cell side is divided into ceil(length / element_size).
    layer_boundaries : sequence of float
        Ordinates of the horizontal boundaries [m], strictly inside y_range.
    vertical_cuts : sequence of float
        Abscissae of the vertical cuts [m], strictly inside x_range.

    Returns
    -------
    Mesh
        Nodes, elements and their clusters.

    Raises
    ------
    grain.ModelError
        A boundary outside the rectangle or given twice, an empty rectangle, element_size <= 0.
    
    Examples
    --------
    >>> from grain import geo
    >>> m = geo.mesh_layered_rectangle((0, 4), (0, 3), element_size=1.0, layer_boundaries=[1.0])
    >>> m.cluster_count, len(m.elements), m.nodes.shape  # 4 x 3 cells, 2 triangles each
    (2, 24, (63, 2))
    >>> sorted(set(m.element_cluster.tolist()))
    [1, 2]
    """
    try:
        raw = _grain.geo_mesh_layered_rectangle(float(x_range[0]), float(x_range[1]), float(y_range[0]),
                                                float(y_range[1]), [float(v) for v in layer_boundaries],
                                                [float(v) for v in vertical_cuts], float(element_size))
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    return _mesh(raw)

def _mesh(raw: Mapping[str, Any], geometry: Geometry | None = None) -> Mesh:
    kind = ElementType(str(raw["element_type"]))
    edges = tuple(LineEdge(int(e["line"]), np.asarray(e["nodes"], dtype=np.int64),
                           np.asarray(e["left"], dtype=np.int64), np.asarray(e["right"], dtype=np.int64),
                           bool(e["curved"]))
                  for e in raw["line_edges"])
    return Mesh(nodes=np.asarray(raw["nodes"], dtype=np.float64).reshape(-1, 2),
                elements=np.asarray(raw["elements"], dtype=np.int64).reshape(-1, 6 if kind is ElementType.T6 else 15),
                element_cluster=np.asarray(raw["element_cluster"], dtype=np.int64) + 1,
                cluster_count=int(raw["cluster_count"]), element_type=kind, line_edges=edges,
                point_nodes=np.asarray(raw["point_nodes"], dtype=np.int64), geometry=geometry)

def _partition(geometry: Geometry, raw: Mapping[str, Any]) -> Partition:
    clusters = []
    for number, c in enumerate(raw["clusters"], start=1):
        loops = [np.asarray(loop, dtype=np.float64).reshape(-1, 2) for loop in c["boundary"]]
        clusters.append(Cluster(number=number, polygon=geometry.polygons[int(c["polygon"])], area=float(c["area"]),
                                interior=(float(c["interior"][0]), float(c["interior"][1])), outer=loops[0],
                                holes=tuple(loops[1:])))
    return Partition(clusters=tuple(clusters),
                     segments=np.asarray(raw["segments"], dtype=np.float64).reshape(-1, 2, 2),
                     model_size=float(raw["model_size"]))

def partition(geometry: Geometry) -> Partition:
    """Cut a geometry into clusters: its conforming partition.

    Every polygon edge and line is cut at every intersection and at the points lying on it (two
    points closer than 1e-9 L_model are one point); the plane is split into the faces of this
    planar graph; the faces covered by a soil polygon are the clusters, each taking the last drawn
    polygon covering it. The parts of lines outside every soil polygon are dropped, as are the
    points outside them.

    Parameters
    ----------
    geometry : Geometry
        The soil polygons, lines and points.

    Returns
    -------
    Partition
        The clusters (numbered from 1), the cut segments and L_model.

    Raises
    ------
    grain.ModelError
        A polygon with fewer than 3 distinct vertices, a zero area or crossing sides, a line of zero
        length (the message names the polygon or line, numbered from 1).

    Examples
    --------
    >>> from grain import geo  # two overlapping squares: three clusters
    >>> g = geo.Geometry([geo.SoilPolygon([(0, 0), (4, 0), (4, 4), (0, 4)]),
    ...                   geo.SoilPolygon([(2, 2), (6, 2), (6, 6), (2, 6)])])
    >>> p = geo.partition(g)
    >>> sorted(round(c.area, 9) for c in p.clusters)
    [4.0, 12.0, 12.0]
    >>> p.cluster_at((3, 3)).polygon is g.polygons[1]  # the last drawn wins
    True
    """
    try:
        raw = _grain.geo_partition(geometry._raw())
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    return _partition(geometry, raw)

@_strict
@dataclasses.dataclass(frozen=True)
class Borehole:
    """A borehole of a cross-section.

    Attributes
    ----------
    x : float
        Its abscissa [m].
    layer_tops : sequence of float
        y_1 >= y_2 >= ... >= y_n: the top of each soil layer from the ground surface down [m]; layer
        i lies between y_i and y_(i+1), the last one down to the base of the section. Equal tops
        give a layer of zero thickness at the borehole (a pinch-out).
    phreatic_level : float or None
        The local phreatic level [m]; None: not measured.
    """

    x: float
    layer_tops: Sequence[float]
    phreatic_level: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", float(self.x))
        object.__setattr__(self, "layer_tops", tuple(float(y) for y in self.layer_tops))
        if self.phreatic_level is not None:
            object.__setattr__(self, "phreatic_level", float(self.phreatic_level))
        _finite("Borehole", {"x": self.x, "phreatic_level": self.phreatic_level})

class _StrataRaw(NamedTuple):
    layers: tuple[tuple[SoilPolygon, ...], ...]
    phreatic: PhreaticLevel | None

@_strict
@dataclasses.dataclass(frozen=True)
class Stratigraphy:
    """The soil layers of a cross-section drawn from boreholes.

    The top of every layer is linear in x between two neighbouring boreholes and constant beyond the
    outer ones, over ``x_range``. A layer of zero thickness somewhere is the union of the polygons
    where its thickness is positive. Every borehole must give the same number of layers, their tops
    decreasing down to ``base``; a violation raises a ModelError naming the borehole and the layer.

    Attributes
    ----------
    boreholes : sequence of Borehole
        At least one, at distinct abscissae inside ``x_range``, in any order.
    x_range : (x_min, x_max)
        The extent of the section [m].
    base : float
        The base of the model, below every layer top [m].

    Examples
    --------
    >>> from grain import geo  # a clay lens pinching out between two boreholes
    >>> s = geo.Stratigraphy([geo.Borehole(0, [0, -2, -4], phreatic_level=-1),
    ...                       geo.Borehole(10, [0, -4, -4], phreatic_level=-2)], (0, 10), -10)
    >>> layers = s.layers()
    >>> [len(layer) for layer in layers]
    [1, 1, 1]
    >>> p = geo.partition(geo.Geometry([q for layer in layers for q in layer]))
    >>> [round(p.cluster_at(pt).area, 9) for pt in ((5, -1), (1, -3), (5, -7))]
    [30.0, 10.0, 60.0]
    >>> sand, clay = (geo.SoilMaterial(n, E=20e6, nu=0.3) for n in ("sable", "argile"))
    >>> sorted((n, m.name) for n, m in s.soil(p, [sand, clay, sand]).items())
    [(1, 'sable'), (2, 'argile'), (3, 'sable')]
    >>> s.phreatic_level().points
    ((0.0, -1.0), (10.0, -2.0))
    """

    boreholes: Sequence[Borehole]
    x_range: tuple[float, float]
    base: float

    def __post_init__(self) -> None:
        holes = tuple(self.boreholes)
        if any(not isinstance(b, Borehole) for b in holes):
            raise ModelError("Stratigraphy: boreholes are geo.Borehole")
        x_min, x_max = _point(self.x_range, "Stratigraphy.x_range")
        object.__setattr__(self, "boreholes", holes)
        object.__setattr__(self, "x_range", (x_min, x_max))
        object.__setattr__(self, "base", float(self.base))
        _finite("Stratigraphy", {"base": self.base})

    def _computed(self) -> _StrataRaw:
        try:
            raw = _grain.geo_stratigraphy([{"x": b.x, "tops": list(b.layer_tops), "phreatic": b.phreatic_level}
                                           for b in self.boreholes], *self.x_range, self.base)
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        layers = tuple(tuple(SoilPolygon(v) for v in layer) for layer in raw["layers"])
        level = None if raw["phreatic"] is None else PhreaticLevel(raw["phreatic"])
        return _StrataRaw(layers, level)

    def layers(self) -> tuple[tuple[SoilPolygon, ...], ...]:
        """Per layer, from the top one down, its soil polygons, counter-clockwise (none for a layer of
        zero thickness everywhere)."""
        return self._computed().layers

    def soil(self, partition: Partition, materials: Sequence[SoilMaterial]) -> dict[int, SoilMaterial]:
        """The material of every cluster a layer polygon covers, ``materials[k]`` for layer k from the
        top, keyed by cluster number (``Phase.soil``); the clusters of other polygons are left out."""
        layers = self.layers()
        if len(materials) != len(layers):
            raise ModelError(f"Stratigraphy.soil: one material per layer, got {len(materials)} for {len(layers)} layers")
        if any(not isinstance(m, SoilMaterial) for m in materials):
            raise ModelError("Stratigraphy.soil: materials are geo.SoilMaterial")
        return {c.number: materials[k] for c in partition.clusters
                for k, layer in enumerate(layers) if c.polygon in layer}

    def phreatic_level(self) -> PhreaticLevel | None:
        """The phreatic level through the boreholes' local levels, constant beyond the outer ones; None
        when no borehole gives one (a ModelError when only some do)."""
        return self._computed().phreatic

@dataclasses.dataclass(frozen=True)
class DxfDrawing:
    """A geometry imported from an ASCII DXF drawing (:func:`import_dxf`).

    Attributes
    ----------
    geometry : Geometry
        Its soil polygons (closed polylines and circles), lines (open polylines, LINE and ARC
        entities) and points (POINT entities), arcs kept as arcs.
    polygon_layers, line_layers, point_layers : tuple of str
        The DXF layer of each polygon, line and point of ``geometry``, in order.
    skipped : tuple of str
        The entities skipped (TEXT, DIMENSION, HATCH, ...), once each.
    """

    geometry: Geometry
    polygon_layers: tuple[str, ...]
    line_layers: tuple[str, ...]
    point_layers: tuple[str, ...]
    skipped: tuple[str, ...]

    def soil(self, partition: Partition, materials: Mapping[str, SoilMaterial]) -> dict[int, SoilMaterial]:
        """The material of every cluster whose polygon lies on a layer of ``materials``, keyed by cluster
        number (``Phase.soil``); a layer naming no polygon raises a ModelError."""
        unknown = sorted(set(materials) - set(self.polygon_layers))
        if unknown:
            raise ModelError(f"DxfDrawing.soil: no polygon on the layer(s) {unknown}; "
                             f"polygon layers: {sorted(set(self.polygon_layers))}")
        if any(not isinstance(m, SoilMaterial) for m in materials.values()):
            raise ModelError("DxfDrawing.soil: materials are geo.SoilMaterial")
        layer = {id(p): name for p, name in zip(self.geometry.polygons, self.polygon_layers)}
        return {c.number: materials[layer[id(c.polygon)]] for c in partition.clusters
                if layer.get(id(c.polygon)) in materials}

@keywords
def import_dxf(path: str | os.PathLike[str], *, scale: float = 1.0) -> DxfDrawing:
    """Import a 2D geometry from an ASCII DXF drawing (2D DXF only).

    Closed polylines (LWPOLYLINE, POLYLINE) become soil polygons, their bulges arcs; a CIRCLE a
    polygon of two half circles; open polylines, LINE and ARC entities lines; POINT entities
    points. Loose LINE and ARC entities stay lines even when they close a loop. SPLINE, ELLIPSE and
    INSERT (a block) are refused (ModelError); TEXT, DIMENSION, HATCH and the other entities are
    skipped and listed in ``DxfDrawing.skipped``.

    Parameters
    ----------
    path : str or path-like
        The DXF file (ASCII, R12 or later; binary DXF is refused).
    scale : float
        The drawing unit in metres (1e-3 for a drawing in millimetres).

    Returns
    -------
    DxfDrawing
        The geometry and the layer of each of its polygons, lines and points, with the skipped
        entities.

    Raises
    ------
    grain.ModelError
        An unreadable file, a binary DXF, or a refused entity (SPLINE, ELLIPSE, INSERT).

    References
    ----------
    Autodesk, DXF Reference (group codes of
    the ENTITIES section; the bulge b of a vertex: arc angle 4 arctan b).

    Examples
    --------
    >>> import os, tempfile
    >>> from grain import geo
    >>> codes = ["0", "SECTION", "2", "ENTITIES", "0", "LWPOLYLINE", "8", "sable", "90", "4", "70", "1",
    ...          "10", "0", "20", "0", "10", "4", "20", "0", "10", "4", "20", "2", "10", "0", "20", "2",
    ...          "0", "ENDSEC", "0", "EOF"]
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = os.path.join(folder, "coupe.dxf")
    ...     with open(path, "w", encoding="ascii") as f:
    ...         _ = f.write("\\n".join(codes) + "\\n")
    ...     drawing = geo.import_dxf(path)
    >>> drawing.polygon_layers, drawing.geometry.polygons[0].vertices[2]
    (('sable',), (4.0, 2.0))
    """
    try:
        raw = _grain.geo_import_dxf(os.fspath(path), float(scale))
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    g = raw["geometry"]
    geometry = Geometry([SoilPolygon(p["vertices"], arc_angles=p["arc_angles"]) for p in g["polygons"]],
                        [GeometryLine(ln["start"], ln["end"], arc_angle=ln["arc_angle"]) for ln in g["lines"]],
                        [GeometryPoint(p["position"]) for p in g["points"]])
    return DxfDrawing(geometry, tuple(raw["polygon_layers"]), tuple(raw["line_layers"]),
                      tuple(raw["point_layers"]), tuple(raw["skipped"]))

@_strict
@dataclasses.dataclass(frozen=True)
class Saturated:
    """Saturated hydraulic model: S = S_sat and k_rel = 1 at any suction.

    Attributes
    ----------
    S_sat : float
        The degree of saturation [-], in (0, 1].
    """

    S_sat: float = 1.0

    def _raw(self) -> dict[str, Any]:
        return {"kind": "saturated", "S_sat": float(self.S_sat), "S_res": 0.0}

@_strict
@dataclasses.dataclass(frozen=True)
class VanGenuchten:
    """Van Genuchten - Mualem retention and relative permeability.

    With the suction head psi = -p_w / gamma_w > 0: S_e = [1 + (g_a psi)^g_n]^(-g_m), g_m = 1 - 1/g_n,
    S = S_res + (S_sat - S_res) S_e, k_rel = max(S_e^g_l [1 - (1 - S_e^(1/g_m))^g_m]^2, 1e-4).

    Attributes
    ----------
    g_a : float
        [1/m], > 0.
    g_n : float
        > 1.
    g_l : float
        Mualem's exponent (0.5 by default).
    S_res, S_sat : float
        Residual and saturated degrees of saturation, 0 <= S_res < S_sat <= 1.
    """

    g_a: float
    g_n: float
    g_l: float = 0.5
    S_res: float = 0.0
    S_sat: float = 1.0

    def _raw(self) -> dict[str, Any]:
        return {"kind": "van_genuchten", "g_a": float(self.g_a), "g_n": float(self.g_n), "g_l": float(self.g_l),
                "S_res": float(self.S_res), "S_sat": float(self.S_sat)}

    def linearised(self) -> LinearisedVanGenuchten:
        """The linearised model: h_ps = 1 / (S_sat - S(1 m)); h_pk the suction
        where this k_rel is 1e-2, at least 0.5 m."""
        try:
            raw = _grain.geo_linearised_van_genuchten(self._raw())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        return LinearisedVanGenuchten(raw["h_ps"], raw["h_pk"], S_res=self.S_res, S_sat=self.S_sat)

@_strict
@dataclasses.dataclass(frozen=True)
class LinearisedVanGenuchten:
    """Linearised Van Genuchten model: S = max(S_sat - psi / h_ps, S_res);
    k_rel = 10^(-4 psi / h_pk) for psi < h_pk, 1e-4 beyond.

    Attributes
    ----------
    h_ps, h_pk : float
        [m], > 0.
    S_res, S_sat : float
        0 <= S_res < S_sat <= 1.
    """

    h_ps: float
    h_pk: float
    S_res: float = 0.0
    S_sat: float = 1.0

    def _raw(self) -> dict[str, Any]:
        return {"kind": "linearised_van_genuchten", "h_ps": float(self.h_ps), "h_pk": float(self.h_pk),
                "S_res": float(self.S_res), "S_sat": float(self.S_sat)}

@_strict
@dataclasses.dataclass(frozen=True)
class Gardner:
    """Gardner's exponential model: k_rel = S_e = exp(-alpha psi),
    S = S_res + (S_sat - S_res) S_e.

    Attributes
    ----------
    alpha : float
        [1/m], > 0.
    S_res, S_sat : float
        0 <= S_res < S_sat <= 1.
    """

    alpha: float
    S_res: float = 0.0
    S_sat: float = 1.0

    def _raw(self) -> dict[str, Any]:
        return {"kind": "gardner", "alpha_G": float(self.alpha), "S_res": float(self.S_res),
                "S_sat": float(self.S_sat)}

@_strict
@dataclasses.dataclass(frozen=True)
class RetentionTable:
    """User tables S(psi) and k_rel(psi), interpolated by monotone cubic Hermite
    polynomials (Fritsch and Carlson 1980), constant beyond the last suction.

    Attributes
    ----------
    suction : sequence of float
        psi [m], strictly increasing from 0.
    saturation : sequence of float
        S, non-increasing, within [S_res, S_sat].
    relative_permeability : sequence of float
        k_rel, non-increasing, within (0, 1].
    S_res, S_sat : float
        The bounds of S (S_sat below the phreatic level).
    """

    suction: Sequence[float]
    saturation: Sequence[float]
    relative_permeability: Sequence[float]
    S_res: float = 0.0
    S_sat: float = 1.0

    def __post_init__(self) -> None:
        for name in ("suction", "saturation", "relative_permeability"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))

    def _raw(self) -> dict[str, Any]:
        return {"kind": "table", "table_psi": list(self.suction), "table_S": list(self.saturation),
                "table_k_rel": list(self.relative_permeability), "S_res": float(self.S_res),
                "S_sat": float(self.S_sat)}

HydraulicModel = Saturated | VanGenuchten | LinearisedVanGenuchten | Gardner | RetentionTable

@_strict
@dataclasses.dataclass(frozen=True)
class HydraulicSet:
    """The hydraulic parameters published for a class of soil, from :func:`hydraulic_sets`.

    Attributes
    ----------
    key : str
        The class in its series ("sandy_loam", "coarse_topsoil", "B01").
    name : str
        Its French name; "fines" are the particles under 50 micrometres, "argile" those under 2.
    horizon : str
        "topsoil" or "subsoil"; "" when the series does not distinguish them.
    permeability : float
        Saturated permeability [m/s].
    porosity : float
        The saturated water content theta_s.
    retention : VanGenuchten
        S_res = theta_r / theta_s, S_sat = 1, g_a = alpha, g_n = n, g_l = l.
    """

    key: str
    name: str
    horizon: str
    permeability: float
    porosity: float
    retention: VanGenuchten

def hydraulic_sets(series: str) -> dict[str, HydraulicSet]:
    """The Van Genuchten parameters of the classes of a soil classification, by key.

    They are averages of agronomic samples, taken in the upper metre or two: a first estimate, to
    be replaced by the tests of the site.

    Parameters
    ----------
    series : {"usda", "hypres", "staring"}
        "usda": the 12 textures of the USDA, Carsel and Parrish (1988); "hypres": the 11 European
        classes, Wosten et al. (1999); "staring": the 36 building blocks of the Staring series of
        the Netherlands, topsoils B01-B18 and subsoils O01-O18, update 2018.

    Returns
    -------
    dict of str to HydraulicSet
        In the order of the publication.

    Raises
    ------
    ModelError
        On another series.

    References
    ----------
    Carsel R.F., Parrish R.S. (1988), Developing joint probability distributions of soil water
    retention characteristics, Water Resources Research 24(5), 755-769.
    Wosten J.H.M., Lilly A., Nemes A., Le Bas C. (1999), Development and use of a database of
    hydraulic properties of European soils, Geoderma 90, 169-185.
    Heinen M., Bakker G., Wosten J.H.M. (2020), Waterretentie- en doorlatendheidskarakteristieken
    van boven- en ondergronden in Nederland: de Staringreeks, Update 2018, Wageningen
    Environmental Research report 2978.

    Examples
    --------
    >>> from grain import geo
    >>> loam = geo.hydraulic_sets("usda")["sandy_loam"]
    >>> loam.retention.g_a, loam.retention.g_n, loam.porosity
    (7.5, 1.89, 0.41)
    >>> soil = geo.FlowMaterial(k_x=loam.permeability, hydraulic=loam.retention, porosity=loam.porosity)
    """
    if series not in ("usda", "hypres", "staring"):
        raise ModelError(f"hydraulic_sets: the series is 'usda', 'hypres' or 'staring', got {series!r}")
    return {r["key"]: HydraulicSet(r["key"], r["name"], r["horizon"], r["permeability"], r["porosity"],
                                   VanGenuchten(r["g_a"], r["g_n"], r["g_l"], S_res=r["S_res"], S_sat=r["S_sat"]))
            for r in _grain.geo_hydraulic_sets(series)}

@_strict
@dataclasses.dataclass(frozen=True)
class FlowMaterial:
    """The hydraulic properties of a soil for the groundwater flow.

    Attributes
    ----------
    k_x : float
        Horizontal saturated permeability [m/s], > 0.
    k_y : float or None
        Vertical saturated permeability [m/s]; None: k_x.
    hydraulic : Saturated, VanGenuchten, LinearisedVanGenuchten, Gardner or RetentionTable
        S(p_w) and k_rel(p_w) above the phreatic level.
    porosity : float
        n, in (0, 1).
    specific_storage : float or None
        Saturated specific storage S_s [1/m] (confined storage S = S_s b); None: gamma_w n / K_w,
        the water's compressibility (K_w = 2.2 GPa).
    """

    k_x: float
    k_y: float | None = None
    hydraulic: HydraulicModel = Saturated()
    porosity: float = 0.3
    specific_storage: float | None = None

    def _raw(self) -> dict[str, Any]:
        return {"k_x": float(self.k_x), "k_y": float(self.k_x if self.k_y is None else self.k_y),
                "hydraulic": self.hydraulic._raw(), "porosity": float(self.porosity),
                "specific_storage": None if self.specific_storage is None else float(self.specific_storage)}

@_strict
@dataclasses.dataclass(frozen=True)
class LinearVariation:
    """A variation of a prescribed value growing linearly with the time t of a transient flow: delta(t) = rate t, added to the reference value.

    Attributes
    ----------
    rate : float
        The rate, in the value's unit per second (head [m/s], flux [m/s2], discharge [m3/s2]).

    Examples
    --------
    >>> from grain import geo
    >>> geo.LinearVariation(0.1).at(5.0)  # 0.1 m/s over 5 s
    0.5
    """

    rate: float

    def at(self, time: float) -> float:
        """delta(t) at the time t [s]."""
        return float(self.rate) * float(time)

    def _raw(self) -> dict[str, Any]:
        return _time_function("linear", rate=float(self.rate))

@_strict
@dataclasses.dataclass(frozen=True)
class HarmonicVariation:
    """A harmonic variation of a prescribed value with the time t of a transient flow:
    delta(t) = amplitude sin(2 pi t / period + phase), added to the reference value (a tide).

    Attributes
    ----------
    amplitude : float
        In the value's unit.
    period : float
        [s], > 0.
    phase : float
        The phase at t = 0 [rad].

    Examples
    --------
    >>> from grain import geo
    >>> round(geo.HarmonicVariation(amplitude=1.5, period=43200.0).at(10800.0), 12)  # a quarter period
    1.5
    """

    amplitude: float
    period: float
    phase: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.period) and self.period > 0):
            raise ModelError(f"HarmonicVariation: the period must be > 0 [s], got {self.period}")

    def at(self, time: float) -> float:
        """delta(t) at the time t [s]."""
        return float(self.amplitude) * math.sin(2 * math.pi * float(time) / float(self.period) + float(self.phase))

    def _raw(self) -> dict[str, Any]:
        return _time_function("harmonic", amplitude=float(self.amplitude), period=float(self.period),
                              phase=float(self.phase))

@_strict
@dataclasses.dataclass(frozen=True)
class TableVariation:
    """A tabulated variation of a prescribed value with the time t of a transient flow:
    delta(t) interpolated linearly between the points (times, values), held at the first and last
    values outside them, added to the reference value.

    Attributes
    ----------
    times : sequence of float
        [s], strictly increasing.
    values : sequence of float
        delta at these times, in the value's unit.

    Examples
    --------
    >>> from grain import geo
    >>> t = geo.TableVariation(times=(0.0, 100.0, 200.0), values=(0.0, 2.0, 1.0))
    >>> t.at(50.0), t.at(150.0), t.at(500.0)
    (1.0, 1.5, 1.0)
    """

    times: Sequence[float]
    values: Sequence[float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "times", tuple(float(v) for v in self.times))
        object.__setattr__(self, "values", tuple(float(v) for v in self.values))
        if not self.times or len(self.times) != len(self.values):
            raise ModelError("TableVariation: times and values must be non-empty and of the same length")
        if any(not math.isfinite(v) for v in (*self.times, *self.values)):
            raise ModelError("TableVariation: the times and values must be finite")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ModelError("TableVariation: the times must increase strictly")

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> TableVariation:
        """Read a table from a text file of two columns, the time [s] and the value, separated by
        spaces, tabs, commas or semicolons; empty lines and the text after ``#`` are ignored.

        Parameters
        ----------
        path : str or path-like
            The file.

        Returns
        -------
        TableVariation
            The table of the file's rows, in their order.

        Raises
        ------
        grain.ModelError
            A row without exactly two numbers, or a table as refused by the constructor.
        
        Examples
        --------
        >>> import os, tempfile
        >>> from grain import geo
        >>> with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        ...     _ = f.write("# t [s]; delta h [m]\\n0; 0\\n3600; 0.5\\n")
        >>> geo.TableVariation.from_file(f.name).values
        (0.0, 0.5)
        >>> os.remove(f.name)
        """
        times: list[float] = []
        values: list[float] = []
        with open(path, encoding="utf-8") as f:
            for number, line in enumerate(f, start=1):
                fields = line.split("#", 1)[0].replace(",", " ").replace(";", " ").split()
                if not fields:
                    continue
                try:
                    t, v = (float(x) for x in fields)
                except ValueError:
                    raise ModelError(f"TableVariation: {os.fspath(path)}, line {number}: "
                                     "expected two numbers, the time and the value") from None
                times.append(t)
                values.append(v)
        return cls(times, values)

    def at(self, time: float) -> float:
        """delta(t) at the time t [s]."""
        return float(np.interp(float(time), self.times, self.values))

    def _raw(self) -> dict[str, Any]:
        return _time_function("table", times=list(self.times), values=list(self.values))

TimeVariation = LinearVariation | HarmonicVariation | TableVariation

def _time_function(kind: str, *, rate: float = 0.0, amplitude: float = 0.0, period: float = 0.0, phase: float = 0.0,
                   times: Sequence[float] = (), values: Sequence[float] = ()) -> dict[str, Any]:
    return {"kind": kind, "rate": rate, "amplitude": amplitude, "period": period, "phase": phase,
            "times": list(times), "values": list(values)}

_CONSTANT = _time_function("constant")

def _variation(variation: TimeVariation | None, where: str) -> dict[str, Any]:
    if variation is None:
        return _CONSTANT
    if not isinstance(variation, (LinearVariation, HarmonicVariation, TableVariation)):
        raise ModelError(f"{where}: variation must be a LinearVariation, HarmonicVariation or TableVariation")
    return variation._raw()

@_strict
@dataclasses.dataclass(frozen=True)
class HeadBoundary:
    """A prescribed head h on the boundary edges lying on a segment or an arc:
    p_w = gamma_w (h - y).

    Attributes
    ----------
    start, end : (float, float)
        The ends of the segment or the arc [m].
    arc_angle : float
        The arc's angle [degrees] (0: a straight segment; positive: counter-clockwise from start).
    head : float
        The head h [m] (with a variation: its value at t = 0 before the variation is added).
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        h(t) = head + delta(t) in a transient flow; a steady flow takes t = 0.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    head: float
    arc_angle: float = 0.0
    variation: TimeVariation | None = None

    def _raw(self) -> dict[str, Any]:
        return _flow_boundary("head", self.start, self.end, self.arc_angle, head=float(self.head),
                              variation=_variation(self.variation, "HeadBoundary"))

@_strict
@dataclasses.dataclass(frozen=True)
class FluxBoundary:
    """A prescribed flux q . n [m/s] on the boundary edges lying on a segment or an arc,
    outward positive: an infiltration is negative.

    Attributes
    ----------
    start, end : (float, float)
        The ends of the segment or the arc [m].
    arc_angle : float
        The arc's angle [degrees] (0: a straight segment; positive: counter-clockwise from start).
    flux : float
        The normal flux q . n [m/s], outward positive.
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        q(t) = flux + delta(t) in a transient flow; a steady flow takes t = 0.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    flux: float
    arc_angle: float = 0.0
    variation: TimeVariation | None = None

    def _raw(self) -> dict[str, Any]:
        return _flow_boundary("flux", self.start, self.end, self.arc_angle, flux=float(self.flux),
                              variation=_variation(self.variation, "FluxBoundary"))

@_strict
@dataclasses.dataclass(frozen=True)
class InfiltrationBoundary:
    """A rainfall or an evaporation on the boundary edges lying on a segment or an arc:
    the flux q . n [m/s] (outward positive: a rainfall is negative, an evaporation positive) while
    p_w stays within [-gamma_w s_max, gamma_w h_max]. Beyond, the node is held at the bound it
    crossed: at the ponding depth h_max the excess of the rain runs off, at the largest suction
    s_max the soil gives less than the evaporation; it takes the flux again as soon as the bound
    would let through more water than the flux.

    Attributes
    ----------
    start, end : (float, float)
        The ends of the segment or the arc [m].
    flux : float
        The rainfall (negative) or evaporation (positive) q . n [m/s].
    h_max : float
        The ponding depth [m], >= 0 (0: the excess runs off at once).
    s_max : float or None
        The largest suction head [m], >= 0; None: no bound.
    arc_angle : float
        The arc's angle [degrees] (0: a straight segment; positive: counter-clockwise from start).
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        q(t) = flux + delta(t) in a transient flow, a rainfall record for instance.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    flux: float
    h_max: float = 0.0
    s_max: float | None = None
    arc_angle: float = 0.0
    variation: TimeVariation | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.h_max) and self.h_max >= 0):
            raise ModelError(f"InfiltrationBoundary: h_max must be >= 0 [m], got {self.h_max}")
        if self.s_max is not None and not self.s_max >= 0:
            raise ModelError(f"InfiltrationBoundary: s_max must be >= 0 [m] or None, got {self.s_max}")

    def _raw(self) -> dict[str, Any]:
        return _flow_boundary("infiltration", self.start, self.end, self.arc_angle, flux=float(self.flux),
                              variation=_variation(self.variation, "InfiltrationBoundary"),
                              h_max=float(self.h_max), s_max=math.inf if self.s_max is None else float(self.s_max))

@_strict
@dataclasses.dataclass(frozen=True)
class SeepageBoundary:
    """A seepage face on the boundary edges lying on a segment or an arc: p_w = 0 where
    water leaves the soil, closed elsewhere.

    Attributes
    ----------
    start, end : (float, float)
        The ends of the segment or the arc [m].
    arc_angle : float
        The arc's angle [degrees] (0: a straight segment; positive: counter-clockwise from start).
    """

    start: tuple[float, float]
    end: tuple[float, float]
    arc_angle: float = 0.0

    def _raw(self) -> dict[str, Any]:
        return _flow_boundary("seepage", self.start, self.end, self.arc_angle)

@_strict
@dataclasses.dataclass(frozen=True)
class Drain:
    """A drain on the mesh edges lying on a segment or an arc, inside the soil or on its boundary: p_w = 0 (with a head h_d: p_w = gamma_w (h_d - y)) where water flows into the
    drain, no effect elsewhere.

    Attributes
    ----------
    start, end : (float, float)
        The ends of the segment or the arc [m].
    arc_angle : float
        The arc's angle [degrees] (0: a straight segment; positive: counter-clockwise from start).
    head : float or None
        The head h_d the drain holds [m]; None: p_w = 0 along it.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    arc_angle: float = 0.0
    head: float | None = None

    def _raw(self) -> dict[str, Any]:
        return _flow_boundary("drain", self.start, self.end, self.arc_angle,
                              drain_head=None if self.head is None else float(self.head))

@_strict
@dataclasses.dataclass(frozen=True)
class Well:
    """A well: its screen, the mesh edges on a segment, extracting ``discharge``
    uniformly along it [m3/s per metre out of plane; in axisymmetry m3/s in all]; positive:
    pumping, negative: injection.

    Attributes
    ----------
    start, end : (float, float)
        The ends of the screen [m].
    discharge : float
        The discharge [m3/s per metre; in axisymmetry m3/s], positive when pumping.
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        Q(t) = discharge + delta(t) in a transient flow; a steady flow takes t = 0.
    h_min : float or None
        The minimum head [m]: where the head on the screen would fall below it, the screen is held
        at h_min and pumps only what the soil gives; None: no bound.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    discharge: float
    variation: TimeVariation | None = None
    h_min: float | None = None

    def _raw(self) -> dict[str, Any]:
        a, b = _segment("Well", self.start, self.end)
        return {"a": a, "b": b, "discharge": float(self.discharge), "variation": _variation(self.variation, "Well"),
                "h_min": None if self.h_min is None else float(self.h_min)}

@_strict
@dataclasses.dataclass(frozen=True)
class Atmosphere:
    """The air above a climate boundary.

    Attributes
    ----------
    relative_humidity : float
        The relative humidity h_a of the air, in [0, 1).
    temperature : float
        The temperature of the air and of the soil surface [deg C], above -273.15.
    """

    relative_humidity: float = 0.5
    temperature: float = 20.0

    def __post_init__(self) -> None:
        if not 0 <= self.relative_humidity < 1:
            raise ModelError(f"Atmosphere: relative_humidity must lie in [0, 1), got {self.relative_humidity}")
        if not (math.isfinite(self.temperature) and self.temperature > -273.15):
            raise ModelError("Atmosphere: temperature must be finite and above -273.15 [deg C], "
                             f"got {self.temperature}")

@_strict
@dataclasses.dataclass(frozen=True)
class ClimateBoundary:
    """A climate on the boundary edges lying on a segment or an arc: the rain P(t)
    enters, the actual evaporation AE = PE(t) f(p_w) leaves, the flux q . n = AE - P (outward
    positive). f is the limiting function of Wilson, Fredlund and Barbour (1997),
    f = (h_s - h_a) / (1 - h_a) bounded to [0, 1], the relative humidity of the soil surface
    h_s = exp(p_w M_w / (rho_w R T)) by Kelvin's law in suction (1 in pressure, matric suction
    only). The rain the soil cannot take ponds as on an :class:`InfiltrationBoundary`: the node
    is held at p_w = gamma_w h_max and the excess runs off.

    Attributes
    ----------
    start, end : (float, float)
        The ends of the segment or the arc [m].
    precipitation : float
        The rain P [m/s], >= 0 (with a variation: its value before the variation is added).
    potential_evaporation : float
        The potential evaporation PE [m/s], >= 0.
    precipitation_variation, evaporation_variation : LinearVariation, HarmonicVariation, TableVariation or None
        P(t) = precipitation + delta(t) and PE(t) = potential_evaporation + delta(t) in a transient
        flow, the series of a climate record for instance; negative values are taken as 0.
    atmosphere : Atmosphere
        The relative humidity and the temperature of the air.
    h_max : float
        The ponding depth [m], >= 0 (0: the excess runs off at once).
    s_max : float or None
        The largest suction head [m], >= 0; None: no bound (f vanishes once h_s <= h_a).
    arc_angle : float
        The arc's angle [degrees] (0: a straight segment; positive: counter-clockwise from start).
    """

    start: tuple[float, float]
    end: tuple[float, float]
    precipitation: float = 0.0
    potential_evaporation: float = 0.0
    precipitation_variation: TimeVariation | None = None
    evaporation_variation: TimeVariation | None = None
    atmosphere: Atmosphere = Atmosphere()
    h_max: float = 0.0
    s_max: float | None = None
    arc_angle: float = 0.0

    def __post_init__(self) -> None:
        for name in ("precipitation", "potential_evaporation"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise ModelError(f"ClimateBoundary: {name} must be finite and >= 0 [m/s], got {v}")
        if not isinstance(self.atmosphere, Atmosphere):
            raise ModelError(f"ClimateBoundary: atmosphere is an Atmosphere, got {self.atmosphere!r}")
        if not (math.isfinite(self.h_max) and self.h_max >= 0):
            raise ModelError(f"ClimateBoundary: h_max must be >= 0 [m], got {self.h_max}")
        if self.s_max is not None and not self.s_max >= 0:
            raise ModelError(f"ClimateBoundary: s_max must be >= 0 [m] or None, got {self.s_max}")

    def _raw(self) -> dict[str, Any]:
        air = {"precipitation": float(self.precipitation), "potential_evaporation": float(self.potential_evaporation),
               "precipitation_variation": _variation(self.precipitation_variation, "ClimateBoundary"),
               "evaporation_variation": _variation(self.evaporation_variation, "ClimateBoundary"),
               "air_humidity": float(self.atmosphere.relative_humidity),
               "temperature": float(self.atmosphere.temperature)}
        return _flow_boundary("climate", self.start, self.end, self.arc_angle, h_max=float(self.h_max),
                              s_max=math.inf if self.s_max is None else float(self.s_max), climate=air)

FlowCondition = HeadBoundary | FluxBoundary | InfiltrationBoundary | SeepageBoundary | Drain | ClimateBoundary

@_strict
@dataclasses.dataclass(frozen=True)
class FlowInterface:
    """The hydraulic behaviour of the interfaces along a geometry line. A line with interfaces left out of the flow's ``interfaces`` is impermeable.

    Attributes
    ----------
    line : GeometryLine
        A line of the mesh's geometry carrying interfaces.
    leakance : float
        The transverse leakance c = k_n / t [1/s]: the water crossing per unit length is
        c (h_left - h_right); ``math.inf`` (default): permeable, the two faces share their pressures.
    """

    line: GeometryLine
    leakance: float = math.inf

    def __post_init__(self) -> None:
        if not self.leakance >= 0:
            raise ModelError(f"FlowInterface: the leakance must be >= 0 [1/s], got {self.leakance}")

def _flow_boundary(kind: str, start: Sequence[float], end: Sequence[float], arc_angle: float, *,
                   head: float = 0.0, flux: float = 0.0, variation: dict[str, Any] = _CONSTANT, h_max: float = 0.0,
                   s_max: float = math.inf, drain_head: float | None = None,
                   climate: dict[str, Any] | None = None) -> dict[str, Any]:
    a, b = _segment(kind, start, end)
    air = climate or {"precipitation": 0.0, "potential_evaporation": 0.0, "precipitation_variation": _CONSTANT,
                      "evaporation_variation": _CONSTANT, "air_humidity": 0.5, "temperature": 20.0}
    return {"kind": kind, "a": a, "b": b, "arc_angle": _arc_angle(arc_angle, kind), "head": head, "flux": flux,
            "variation": variation, "h_max": h_max, "s_max": s_max, "drain_head": drain_head, **air}

@_strict
@dataclasses.dataclass(frozen=True)
class FlowDeformation:
    """The parameters of a fully coupled flow-deformation phase.

    The displacements and the total pore pressure p_w are solved together over the time
    interval, saturated or not: Bishop's effective stress sigma' = sigma + chi p_w m with
    chi = 1 for p_w >= 0 and chi = S_e in suction, the storage n dS/dp_w + S n / K_w, Darcy's law
    with k_rel(p_w), the retention curve and the porosity of the soil materials (``hydraulic``,
    ``porosity``, ``k_x``, ``k_y``), the water stiffness K_w/n from ``nu_u`` or ``skempton_B``.
    The construction changes of the phase are applied linearly over the interval (all at once
    for a duration of zero). The hydraulic conditions are those of a groundwater flow, their
    time variations of the time since the start of the phase; a boundary without condition is
    closed to the flow.

    Attributes
    ----------
    duration : float
        The time interval [s], >= 0.
    conditions : sequence of HeadBoundary, FluxBoundary, InfiltrationBoundary, SeepageBoundary, Drain or ClimateBoundary
        The hydraulic boundary conditions.
    wells : sequence of Well
    interfaces : sequence of FlowInterface
        The permeable or semi-permeable interfaces; the others are impermeable.
    theta : float
        The time integration, in [0.5, 1] (1: implicit, default; 0.5: Crank-Nicolson).
    first_time_step : float or None
        The first time step [s], > 0; None: the critical time step, that of the
        heat when it is longer and the temperatures are calculated in time.
    max_time_step : float or None
        The largest time step [s], > 0; None: none.
    reference_flow : bool
        The steady flow of the conditions at the start of the phase is calculated and gives the
        steady pore pressure p_steady, so that ``p_excess`` = p_w - p_steady; otherwise p_steady
        is the phase's (phreatic level or groundwater flow).
    """

    duration: float = 0.0
    conditions: Sequence[FlowCondition] = ()
    wells: Sequence[Well] = ()
    interfaces: Sequence[FlowInterface] = ()
    theta: float = 1.0
    first_time_step: float | None = None
    max_time_step: float | None = None
    reference_flow: bool = False

    def __post_init__(self) -> None:
        for name in ("conditions", "wells", "interfaces"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not (math.isfinite(self.duration) and self.duration >= 0):
            raise ModelError(f"FlowDeformation: duration must be finite and >= 0 [s], got {self.duration}")
        if not 0.5 <= self.theta <= 1:
            raise ModelError(f"FlowDeformation: theta must lie in [0.5, 1], got {self.theta}")
        for name in ("first_time_step", "max_time_step"):
            dt = getattr(self, name)
            if dt is not None and not (math.isfinite(dt) and dt > 0):
                raise ModelError(f"FlowDeformation: {name} must be finite and > 0 [s], got {dt}")
        kinds = (HeadBoundary, FluxBoundary, InfiltrationBoundary, SeepageBoundary, Drain, ClimateBoundary)
        if not all(isinstance(c, kinds) for c in self.conditions):
            raise ModelError("FlowDeformation: conditions holds HeadBoundary, FluxBoundary, InfiltrationBoundary, "
                             "SeepageBoundary, Drain or ClimateBoundary objects")
        if not all(isinstance(w, Well) for w in self.wells):
            raise ModelError("FlowDeformation: wells holds Well objects")
        if not all(isinstance(fi, FlowInterface) for fi in self.interfaces):
            raise ModelError("FlowDeformation: interfaces holds FlowInterface objects")

    def _raw(self, mesh: Mesh) -> dict[str, Any]:
        return {"time_interval": float(self.duration), "theta": float(self.theta),
                "first_time_step": self.first_time_step, "max_time_step": self.max_time_step,
                "reference_flow": bool(self.reference_flow), "boundaries": [c._raw() for c in self.conditions],
                "wells": [w._raw() for w in self.wells],
                "interfaces": [{"line": mesh._line_index(fi.line, "FlowDeformation"), "leakance": float(fi.leakance)}
                               for fi in self.interfaces]}

@_strict
@dataclasses.dataclass(frozen=True)
class FlowOptions:
    """The iterations of a flow calculation (modified Picard).

    Attributes
    ----------
    tolerance : float
        Converged when the change of p_w is below ``tolerance`` times max |p_w| (at least gamma_w x 1 m).
    mass_balance_tolerance : float
        And the global mass balance error below it.
    max_iterations : int
        Per steady state or time step.
    relaxation : float
        omega in (0, 1].
    theta : float
        Time scheme, in [1/2, 1] (1: implicit).
    startup_steps : int
        Rannacher's start: with theta < 1, the first step of a transient flow taken as this many
        implicit sub-steps, which damp the initial discontinuity Crank-Nicolson leaves oscillating
        (0: none; 2 is the usual choice).
    """

    tolerance: float = 1e-8
    mass_balance_tolerance: float = 1e-3
    max_iterations: int = 200
    relaxation: float = 1.0
    theta: float = 1.0
    startup_steps: int = 0

    def _raw(self) -> dict[str, Any]:
        return {"tolerance": float(self.tolerance), "mass_balance_tolerance": float(self.mass_balance_tolerance),
                "max_iterations": int(self.max_iterations), "relaxation": float(self.relaxation),
                "theta": float(self.theta), "startup_steps": int(self.startup_steps)}

class FlowPoints(NamedTuple):
    """The flow state at the stress points of the active elements.

    Attributes
    ----------
    element : ndarray of int
        The element of each point.
    x, y : ndarray
        The point's position [m].
    p_w : ndarray
        The pore pressure [Pa], positive in compression.
    head : ndarray
        h = y + p_w / gamma_w [m].
    saturation, relative_permeability : ndarray
        S and k_rel of the material's hydraulic model [-].
    qx, qy : ndarray
        The Darcy flux [m/s].
    """

    element: IntArray
    x: FloatArray
    y: FloatArray
    p_w: FloatArray
    head: FloatArray
    saturation: FloatArray
    relative_permeability: FloatArray
    qx: FloatArray
    qy: FloatArray

@dataclasses.dataclass(frozen=True)
class FlowResult:
    """A steady state or a time of a groundwater flow calculation.

    Attributes
    ----------
    time : float
        [s]; 0 for a steady state.
    p_w : ndarray
        Pore pressure per node [Pa], positive in compression.
    head : ndarray
        h = y + p_w / gamma_w per node [m].
    outflow : ndarray
        The water leaving the soil at each node [m3/s per metre, per radian in axisymmetry]: the
        prescribed flux and the wells' extraction, plus the reaction at a node of prescribed head or
        held by a seepage face, a drain, an infiltration bound or a well's minimum head.
    iterations : int
    mass_balance_error : float
        |inflow - outflow - storage| over the larger of the inflow and the outflow.
    """

    time: float
    p_w: FloatArray
    head: FloatArray
    outflow: FloatArray
    iterations: int
    mass_balance_error: float
    _flow: GroundwaterFlow = dataclasses.field(repr=False, compare=False)

    def boundary_outflow(self, start: tuple[float, float], end: tuple[float, float], arc_angle: float = 0.0) -> float:
        """The water leaving the soil through the nodes on a segment or an arc [m3/s per metre or radian]."""
        a, b = _segment("FlowResult.boundary_outflow", start, end)
        try:
            return float(_grain.geo_flow_boundary_outflow(self._flow._raw(), self.outflow.tolist(), a, b,
                                                          _arc_angle(arc_angle, "boundary_outflow")))
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None

    def free_surface(self) -> FloatArray:
        """The free surface p_w = 0: an array (n, 2, 2) of segments,
        their end points (x, y) [m], where p_w interpolated linearly on the sub-triangles of the
        elements' node lattices vanishes (exact for a linear field); empty without one."""
        try:
            raw = _grain.geo_flow_free_surface(self._flow._raw(), self.p_w.tolist())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        return np.asarray(raw, dtype=np.float64).reshape(-1, 2, 2)

    def points(self) -> FlowPoints:
        """The state at the stress points: p_w, head, S, k_rel and the Darcy flux."""
        try:
            raw = _grain.geo_flow_points(self._flow._raw(), self.p_w.tolist())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        a = {k: np.asarray(v, dtype=np.int64 if k == "element" else np.float64) for k, v in raw.items()}
        return FlowPoints(a["element"], a["x"], a["y"], a["p_w"], a["head"], a["S"], a["k_rel"], a["qx"], a["qy"])

@dataclasses.dataclass(frozen=True)
class GroundwaterFlow:
    """A groundwater flow calculation on a mesh: steady or transient, saturated or
    unsaturated, plane or axisymmetric.

    Attributes
    ----------
    mesh : Mesh
    materials : mapping of cluster number to FlowMaterial
        The active clusters; the others are left out of the flow.
    conditions : sequence of HeadBoundary, FluxBoundary, InfiltrationBoundary, SeepageBoundary, Drain or ClimateBoundary
        The other boundary edges are closed (no flow).
    wells : sequence of Well
    axisymmetric : bool
        x is the radius; the flows are per radian.
    gamma_w : float
        Unit weight of water [N/m^3].
    interfaces : sequence of FlowInterface
        The permeable or semi-permeable interfaces; the others are impermeable.

    Examples
    --------
    >>> from grain import geo  # confined flow under a head difference of 2 m over 10 m
    >>> g = geo.Geometry([geo.SoilPolygon([(0, 0), (10, 0), (10, 2), (0, 2)])])
    >>> mesh = geo.mesh_geometry(g).mesh
    >>> flow = geo.GroundwaterFlow(mesh, {1: geo.FlowMaterial(k_x=1e-5)},
    ...                            [geo.HeadBoundary((0, 0), (0, 2), 12.0), geo.HeadBoundary((10, 0), (10, 2), 10.0)])
    >>> r = flow.steady()
    >>> round(r.boundary_outflow((10, 0), (10, 2)) * 1e6, 9)  # k i b = 1e-5 x 0.2 x 2 [m2/s]
    4.0
    """

    mesh: Mesh
    materials: Mapping[int, FlowMaterial]
    conditions: Sequence[FlowCondition] = ()
    wells: Sequence[Well] = ()
    axisymmetric: bool = False
    gamma_w: float = GAMMA_W
    interfaces: Sequence[FlowInterface] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "materials", dict(self.materials))
        object.__setattr__(self, "conditions", tuple(self.conditions))
        object.__setattr__(self, "wells", tuple(self.wells))
        object.__setattr__(self, "interfaces", tuple(self.interfaces))
        for fi in self.interfaces:
            if not isinstance(fi, FlowInterface):
                raise ModelError("GroundwaterFlow: interfaces must be FlowInterface objects")
        for c in self.materials:
            if not 1 <= int(c) <= self.mesh.cluster_count:
                raise ModelError(f"GroundwaterFlow: cluster {c} not in 1..{self.mesh.cluster_count}")

    def _raw(self) -> dict[str, Any]:
        mats = list(dict.fromkeys(self.materials.values()))
        return {"mesh": self.mesh._raw(), "axisymmetric": bool(self.axisymmetric), "gamma_w": float(self.gamma_w),
                "cluster_material": [mats.index(self.materials[c + 1]) if c + 1 in self.materials else -1
                                     for c in range(self.mesh.cluster_count)],
                "materials": [m._raw() for m in mats], "boundaries": [c._raw() for c in self.conditions],
                "wells": [w._raw() for w in self.wells],
                "interfaces": [{"line": self.mesh._line_index(fi.line, "FlowInterface"), "leakance": float(fi.leakance)}
                               for fi in self.interfaces]}

    def _result(self, raw: Mapping[str, Any]) -> FlowResult:
        p = np.asarray(raw["p_w"], dtype=np.float64)
        return FlowResult(float(raw["time"]), p, self.mesh.nodes[:, 1] + p / self.gamma_w,
                          np.asarray(raw["outflow"], dtype=np.float64), int(raw["iterations"]),
                          float(raw["mass_balance_error"]), self)

    def steady(self, *, options: FlowOptions | None = None, start: FlowResult | None = None) -> FlowResult:
        """The steady state; ``start`` an iterate to start from (default p_w = 0)."""
        try:
            raw = _grain.geo_flow_steady(self._raw(), (options or FlowOptions())._raw(),
                                         [] if start is None else start.p_w.tolist())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        return self._result(raw)

    def transient(self, initial: FlowResult | PhreaticLevel, times: Sequence[float], *,
                  options: FlowOptions | None = None) -> tuple[FlowResult, ...]:
        """The transient flow from ``initial`` (a result, or the hydrostatic pressures under a phreatic
        level) at times[0] through the increasing times: one result per time after the first."""
        if isinstance(initial, PhreaticLevel):
            level = np.interp(self.mesh.nodes[:, 0], [x for x, _ in initial.points], [y for _, y in initial.points])
            p0 = self.gamma_w * (level - self.mesh.nodes[:, 1])
        else:
            p0 = initial.p_w
        try:
            raw = _grain.geo_flow_transient(self._raw(), p0.tolist(), [float(t) for t in times],
                                            (options or FlowOptions())._raw())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        return tuple(self._result(r) for r in raw)

@_strict
@dataclasses.dataclass(frozen=True)
class TransportMaterial:
    """The transport properties of a soil for a dissolved substance.

    The dispersion is theta D_h = alpha_T |q| I + (alpha_L - alpha_T) q q / |q| + theta D_m I, theta =
    n S the water content and q the Darcy flux of the flow.

    Attributes
    ----------
    longitudinal_dispersivity, transverse_dispersivity : float
        alpha_L and alpha_T [m], >= 0.
    diffusion : float
        The molecular diffusion D_m corrected for the tortuosity [m2/s], >= 0.
    retardation : float
        The retardation factor R by sorption, >= 1.
    decay : float
        The decay constant lambda [1/s], >= 0 (the half-life is ln 2 / lambda).
    """

    longitudinal_dispersivity: float = 0.0
    transverse_dispersivity: float = 0.0
    diffusion: float = 0.0
    retardation: float = 1.0
    decay: float = 0.0

    def __post_init__(self) -> None:
        _finite("TransportMaterial", {"longitudinal_dispersivity": self.longitudinal_dispersivity,
                                      "transverse_dispersivity": self.transverse_dispersivity,
                                      "diffusion": self.diffusion, "retardation": self.retardation,
                                      "decay": self.decay})
        for name in ("longitudinal_dispersivity", "transverse_dispersivity", "diffusion", "decay"):
            if getattr(self, name) < 0:
                raise ModelError(f"TransportMaterial: {name} must be >= 0, got {getattr(self, name)}")
        if self.retardation < 1:
            raise ModelError(f"TransportMaterial: retardation must be >= 1, got {self.retardation}")

    def _raw(self) -> dict[str, Any]:
        return {"longitudinal_dispersivity": float(self.longitudinal_dispersivity),
                "transverse_dispersivity": float(self.transverse_dispersivity), "diffusion": float(self.diffusion),
                "retardation": float(self.retardation), "decay": float(self.decay)}

def _transport_boundary(kind: str, start: Sequence[float], end: Sequence[float], arc_angle: float, value: float,
                        variation: TimeVariation | None, where: str) -> dict[str, Any]:
    a, b = _segment(where, start, end)
    _finite(where, {"value": value})
    return {"kind": kind, "a": a, "b": b, "arc_angle": _arc_angle(arc_angle, where), "value": float(value),
            "variation": _variation(variation, where)}

@_strict
@dataclasses.dataclass(frozen=True)
class ConcentrationBoundary:
    """A prescribed concentration c on the boundary edges lying on a segment or an arc.

    Attributes
    ----------
    start, end : (float, float)
        The ends of the segment or the arc [m].
    concentration : float
        c [kg/m3, or any unit of mass per volume of water].
    arc_angle : float
        The arc's angle [degrees] (0: a straight segment).
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        c(t) = concentration + delta(t).
    """

    start: tuple[float, float]
    end: tuple[float, float]
    concentration: float
    arc_angle: float = 0.0
    variation: TimeVariation | None = None

    def _raw(self) -> dict[str, Any]:
        return _transport_boundary("concentration", self.start, self.end, self.arc_angle, self.concentration,
                                   self.variation, "ConcentrationBoundary")

@_strict
@dataclasses.dataclass(frozen=True)
class MassFluxBoundary:
    """A prescribed total mass flux j = q_n c - theta D_h grad c . n on the boundary edges lying on a
    segment or an arc (third-type condition), outward positive: an injection is negative.
    The water entering there carries the concentration -j / q_n.

    Attributes
    ----------
    start, end : (float, float)
        The ends of the segment or the arc [m].
    mass_flux : float
        j [kg/m2/s], outward positive.
    arc_angle : float
        The arc's angle [degrees] (0: a straight segment).
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        j(t) = mass_flux + delta(t).
    """

    start: tuple[float, float]
    end: tuple[float, float]
    mass_flux: float
    arc_angle: float = 0.0
    variation: TimeVariation | None = None

    def _raw(self) -> dict[str, Any]:
        return _transport_boundary("mass_flux", self.start, self.end, self.arc_angle, self.mass_flux,
                                   self.variation, "MassFluxBoundary")

TransportCondition = ConcentrationBoundary | MassFluxBoundary

@_strict
@dataclasses.dataclass(frozen=True)
class TransportOptions:
    """The time integration of a solute transport.

    Attributes
    ----------
    theta : float
        In [0.5, 1] (1: implicit, default; 0.5: Crank-Nicolson).
    stabilized : bool
        The streamline-upwind Petrov-Galerkin stabilisation (SUPG, default); False: Galerkin, which
        oscillates once the element Peclet number exceeds about 1.
    startup_steps : int
        Rannacher's start: with theta < 1, the first step taken as this many implicit sub-steps, which
        damp the jump of a prescribed concentration at the start (0: none).
    """

    theta: float = 1.0
    stabilized: bool = True
    startup_steps: int = 0

    def __post_init__(self) -> None:
        if not 0.5 <= self.theta <= 1:
            raise ModelError(f"TransportOptions: theta must lie in [0.5, 1], got {self.theta}")
        if self.startup_steps < 0:
            raise ModelError(f"TransportOptions: startup_steps must be >= 0, got {self.startup_steps}")

    def _raw(self) -> dict[str, Any]:
        return {"theta": float(self.theta), "stabilized": bool(self.stabilized),
                "startup_steps": int(self.startup_steps)}

@dataclasses.dataclass(frozen=True)
class TransportResult:
    """A time of a solute transport calculation.

    Attributes
    ----------
    time : float
        [s].
    concentration : ndarray
        c per node.
    outflow : ndarray
        The solute leaving the soil at each node over the step [kg/s per metre, per radian in
        axisymmetry]: the prescribed mass flux, plus the reaction at a node of prescribed
        concentration. The solute carried out by the water through a boundary without condition is
        not counted here.
    mass : float
        The solute in the soil, dissolved and sorbed: int R theta c dV [kg per metre or radian].
    """

    time: float
    concentration: FloatArray
    outflow: FloatArray
    mass: float
    _transport: SoluteTransport = dataclasses.field(repr=False, compare=False)

    def boundary_outflow(self, start: tuple[float, float], end: tuple[float, float], arc_angle: float = 0.0) -> float:
        """The solute leaving the soil through the nodes on a segment or an arc [kg/s per metre or radian]."""
        a, b = _segment("TransportResult.boundary_outflow", start, end)
        try:
            return float(_grain.geo_flow_boundary_outflow(self._transport.flow._raw(), self.outflow.tolist(), a, b,
                                                          _arc_angle(arc_angle, "boundary_outflow")))
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None

@dataclasses.dataclass(frozen=True)
class SoluteTransport:
    """The transport of a dissolved substance by a steady groundwater flow: R d(theta c)/dt + div(q c) - div(theta D_h grad c) + lambda theta c = 0, the flow
    taken as divergence-free.

    Attributes
    ----------
    flow : GroundwaterFlow
        The flow calculation: its mesh, materials and interfaces.
    flow_state : FlowResult
        Its state (a steady state): theta = n S and the Darcy flux q from p_w, held in time.
    materials : mapping of cluster number to TransportMaterial
        One per active cluster of the flow.
    conditions : sequence of ConcentrationBoundary or MassFluxBoundary
        A boundary edge without condition has no dispersive flux (the solute leaves with the water).
    """

    flow: GroundwaterFlow
    flow_state: FlowResult
    materials: Mapping[int, TransportMaterial]
    conditions: Sequence[TransportCondition] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "materials", dict(self.materials))
        object.__setattr__(self, "conditions", tuple(self.conditions))
        if set(self.materials) != set(self.flow.materials):
            raise ModelError("SoluteTransport: one TransportMaterial per active cluster of the flow, "
                             f"clusters {sorted(self.flow.materials)}")
        if not all(isinstance(m, TransportMaterial) for m in self.materials.values()):
            raise ModelError("SoluteTransport: materials holds TransportMaterial objects")
        if not all(isinstance(c, (ConcentrationBoundary, MassFluxBoundary)) for c in self.conditions):
            raise ModelError("SoluteTransport: conditions holds ConcentrationBoundary or MassFluxBoundary objects")

    def _raw(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """The flow dict, its materials one per (flow, transport) pair, and those transport materials."""
        raw = self.flow._raw()
        pairs = list(dict.fromkeys((self.flow.materials[c], self.materials[c]) for c in sorted(self.flow.materials)))
        raw["materials"] = [f._raw() for f, _ in pairs]
        raw["cluster_material"] = [pairs.index((self.flow.materials[c + 1], self.materials[c + 1]))
                                   if c + 1 in self.flow.materials else -1
                                   for c in range(self.flow.mesh.cluster_count)]
        return raw, [t._raw() for _, t in pairs]

    def transient(self, initial: float | npt.ArrayLike, times: Sequence[float], *,
                  options: TransportOptions | None = None) -> tuple[TransportResult, ...]:
        """The transport from ``initial`` (a concentration, uniform or per node) at times[0] through the
        increasing times: one result per time after the first."""
        n = len(self.flow.mesh.nodes)
        c0 = np.broadcast_to(np.asarray(initial, dtype=np.float64), (n,)) if np.ndim(initial) == 0 \
            else np.asarray(initial, dtype=np.float64)
        if c0.shape != (n,):
            raise ModelError(f"SoluteTransport.transient: one initial concentration per node ({n}), got {c0.shape}")
        flow, materials = self._raw()
        try:
            raw = _grain.geo_transport(flow, self.flow_state.p_w.tolist(), materials,
                                       [c._raw() for c in self.conditions], c0.tolist(), [float(t) for t in times],
                                       (options or TransportOptions())._raw())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        return tuple(TransportResult(float(r["time"]), np.asarray(r["c"], dtype=np.float64),
                                     np.asarray(r["outflow"], dtype=np.float64), float(r["mass"]), self) for r in raw)

@keywords
def mesh_geometry(geometry: Geometry, *, options: MeshOptions | None = None,
                  progress: Callable[[float], bool | None] | None = None) -> GeometryMesh:
    """Mesh a geometry: constrained Delaunay triangulation refined by Ruppert's algorithm.

    The cut segments of the partition are chains of mesh edges and its points are nodes. The
    triangles are refined until every angle is at least ``options.min_angle`` (except next to input
    angles below 60 degrees, where the elements are reported) and every longest edge is at most the
    size function h(x) = min over the objects o of (l_e r_o + g d_o(x)), with l_e = 0.06 r_e L_model
    the global size of the coarseness class, r_o the refinement factor of each polygon (over the
    clusters it covers), line and point, d_o(x) the distance to it and g the gradation. The T6 or
    T15 nodes are placed on the straight edges and shared between neighbouring elements.

    Parameters
    ----------
    geometry : Geometry
        The soil polygons, lines and points.
    options : MeshOptions or None
        Element type, coarseness, minimum angle, gradation, element limit (None: the defaults, T15).
    progress : callable or None
        Called with the fraction done, in [0, 1] and non-decreasing (1 at the end); returning
        False stops the mesher (None or True continues).

    Returns
    -------
    GeometryMesh
        The mesh (its ``element_cluster`` numbers the partition's clusters), the partition and the
        quality report.

    Raises
    ------
    grain.ModelError
        An invalid geometry (as :func:`partition`), more elements than ``options.max_elements``,
        or the mesher stopped by ``progress`` ("maillage interrompu"). An exception raised by
        ``progress`` stops the mesher and is raised again.

    References
    ----------
    J. Ruppert, J. Algorithms 18 (1995) 548-585; J. R. Shewchuk, Comput. Geom. 22 (2002) 21-74.

    Examples
    --------
    >>> import math
    >>> from grain import geo
    >>> g = geo.Geometry([geo.SoilPolygon([(0, 0), (20, 0), (20, 10), (0, 10)])],
    ...                  lines=[geo.GeometryLine((8, 10), (12, 10), refinement=0.25)])
    >>> m = geo.mesh_geometry(g, options=geo.MeshOptions(coarseness="coarse"))
    >>> m.mesh.element_type.value, m.mesh.elements.shape[1]
    ('T15', 15)
    >>> bool(m.report.min_angle >= math.radians(25)), bool(abs(m.partition.clusters[0].area - 200) < 1e-9)
    (True, True)
    """
    opts = options if options is not None else MeshOptions()
    try:
        raw = _grain.geo_mesh_geometry(geometry._raw(), opts._raw(), progress)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    report = raw["report"]
    return GeometryMesh(mesh=_mesh(raw["mesh"], geometry), partition=_partition(geometry, raw["partition"]),
                        report=MeshReport(quality=np.asarray(report["quality"], dtype=np.float64),
                                          min_angle=math.radians(float(report["min_angle"])),
                                          small_angle_elements=np.asarray(report["small_angle_elements"],
                                                                          dtype=np.int64),
                                          quality_histogram=np.asarray(report["quality_histogram"], dtype=np.int64)))

_STRESS_POINT_COLUMNS = 29

def _stress_points(rows: Sequence[Sequence[float]], user: Sequence[Sequence[float]]) -> StressPoints:
    """The columns of the raw rows of stress points, and their state variables of the laws of the user."""
    user_state = np.full((len(user), max(map(len, user), default=0)), np.nan)
    for row, values in zip(user_state, user, strict=True):
        row[:len(values)] = values
    table = np.asarray(rows, dtype=np.float64).reshape(-1, _STRESS_POINT_COLUMNS + len(ConcretePoints._fields))
    return StressPoints(element=table[:, 0].astype(np.int64), x=table[:, 1], y=table[:, 2], sxx=table[:, 3],
                        syy=table[:, 4], szz=table[:, 5], sxy=table[:, 6], p_w=table[:, 7],
                        status=table[:, 8].astype(np.int64), p_excess=table[:, 9], p_water=table[:, 10],
                        saturation=table[:, 11], stiffness_ratio=table[:, 12], undrained_strength=table[:, 13],
                        exx=table[:, 14], eyy=table[:, 15], ezz=table[:, 16], gxy=table[:, 17],
                        relative_shear=table[:, 18], gamma_p=table[:, 19], preconsolidation=table[:, 20],
                        temperature=table[:, 21], ice_saturation=table[:, 22],
                        concrete=ConcretePoints(*table[:, _STRESS_POINT_COLUMNS:].T), permeability_ratio=table[:, 23],
                        creep_strain=table[:, 24], suction=table[:, 25], largest_suction=table[:, 26], void_ratio=table[:, 27],
                        swelling_strain=table[:, 28], user_state=user_state)

def _phase_results(project: Project, phase: Phase, raw: Mapping[str, Any]) -> PhaseResults:
    active = np.asarray(raw["element_active"], dtype=np.bool_)
    points = _stress_points([r for r in raw["stress_points"] if active[r[0]]],
                            [u for r, u in zip(raw["stress_points"], raw["user_state"], strict=True) if active[r[0]]])
    tracked = raw["tracked"]
    history = tuple(StepRecord(float(m), float(f), float(u), int(i), float(t)) for m, f, u, i, t in raw["history"])
    return PhaseResults(phase=phase, completed=bool(raw["completed"]), sum_m_stage=float(raw["sum_m_stage"]),
                        steps=int(raw["steps"]), iterations=int(raw["iterations"]), message=str(raw["message"]),
                        displacement=np.asarray(raw["displacement"], dtype=np.float64).reshape(-1, 2),
                        reaction=np.asarray(raw["reaction"], dtype=np.float64).reshape(-1, 2),
                        stress_points=points, element_active=active, sum_msf=float(raw["sum_msf"]),
                        history=history,
                        structures=StructureResults(
                            rotation=np.asarray(raw["structures"]["rotation"], dtype=np.float64),
                            _structures=tuple(project.structures), _raw=raw["structures"], _mesh=project.mesh),
                        time=float(raw["time"]),
                        pore_pressure=np.asarray(raw["pore_pressure"], dtype=np.float64),
                        dynamics=None if raw["dynamics"] is None else DynamicResults._of(raw["dynamics"]),
                        modal=None if raw["modal"] is None else ModalResults._of(raw["modal"]),
                        tracked_nodes=tuple(
                            TrackedNode(int(t["node"]), t["position"],
                                        np.asarray(t["displacement"], dtype=np.float64).reshape(-1, 2),
                                        np.asarray(t["temperature"], dtype=np.float64))
                            for t in tracked["nodes"]),
                        tracked_stress_points=tuple(TrackedStressPoint(t["position"], _stress_points(t["states"], t["user_state"]))
                                                    for t in tracked["stress_points"]),
                        mesh=project.mesh, model_type=project.model_type,
                        temperatures=None if raw["thermal"] is None else _thermal_types().PhaseTemperatures._of(raw["thermal"]),
                        mesh_motion=(np.asarray(raw["mesh_motion"], dtype=np.float64).reshape(-1, 2) if raw["mesh_motion"]
                                     else np.zeros((len(project.mesh.nodes), 2))),
                        unrestrained=tuple(UnrestrainedPart._of(u) for u in raw["unrestrained"]),
                        kept_steps=tuple(_phase_results(project, phase, k) for k in raw["kept_steps"]),
                        journal=PhaseJournal._of(raw["journal"]))

def _relay(project: Project, progress: Callable[[CalculationProgress], bool | None] | None
           ) -> Callable[[int, int, int, float, float, float], bool | None] | None:
    """The raw progress callable of :func:`run`: the phase index mapped to its Phase."""
    if progress is None:
        return None
    user = progress

    def relay(phase: int, step: int, iterations: int, sum_m_stage: float, sum_msf: float,
              time: float) -> bool | None:
        return user(CalculationProgress(project.phases[phase], step, iterations, sum_m_stage, sum_msf, time))

    return relay

@keywords
def run(project: Project, *, options: CalculationOptions | None = None,
        progress: Callable[[CalculationProgress], bool | None] | None = None) -> ProjectResults:
    """Calculate the phases of a project in order, each from the final state of its parent.

    The K0 procedure sets sigma'_v from the overburden of the active clusters minus p_w and
    sigma'_h = K0nc sigma'_p - nu / (1 - nu)(sigma'_p - sigma'_v) (OCR, POP), bounded to the
    strength with a warning in the phase's message; the gravity loading and the plastic phases
    apply the out-of-balance f_ext^target - f_int^0 by steps of Sum M_stage with Newton
    iterations, under arc-length control past the limit load; deactivated clusters release their
    stresses; undrained A and B clusters build up excess pore pressures. A safety phase reduces
    tan(phi), c, s_u and the tensile strength by Sum Msf until a mechanism forms. A phase that
    cannot reach Sum M_stage = 1 (soil failure) is returned not completed, with its message; its
    children are not calculated.

    Parameters
    ----------
    project : Project
        The project.
    options : CalculationOptions or None
        Control parameters (None: the defaults).
    progress : callable or None
        Called with a :class:`CalculationProgress` after every accepted step and at the end of
        each phase; returning False stops the calculation: the current phase is returned not
        completed with the message "calcul interrompu" and the following ones are not calculated
        (None or True continues). An exception raised by ``progress`` stops the calculation and
        is raised again.

    Returns
    -------
    ProjectResults
        One :class:`PhaseResults` per phase, in the project's order.

    Raises
    ------
    grain.ModelError
        Invalid project data (a typed message names the phase, material or element).
    
    Examples
    --------
    >>> from grain import geo  # an elastic column settles by gamma H^2 / (2 E_oed)
    >>> E, nu, gamma, H = 10e6, 0.3, 20e3, 4.0
    >>> soil = geo.SoilMaterial("argile", model="linear_elastic", gamma_unsat=gamma, E=E, nu=nu)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, H), element_size=0.5)
    >>> g = geo.Phase("poids propre", kind="gravity_loading", soil={1: soil})
    >>> r = geo.run(geo.Project("colonne", mesh=mesh, phases=[g]))[1]
    >>> E_oed = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    >>> top = mesh.nodes[:, 1] == H
    >>> bool(abs(r.displacement[top, 1].max() + gamma * H**2 / (2 * E_oed)) < 1e-12)
    True
    """
    opts = options if options is not None else CalculationOptions()
    try:
        raw = _grain.geo_run(project._raw(), opts._raw(), _relay(project, progress))
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    return _project_results(project, raw)

def _project_results(project: Project, raw: _grain.GeoCalculation) -> ProjectResults:
    return ProjectResults([_phase_results(project, p, r) for p, r in zip(project.phases, raw.phases)], raw)
