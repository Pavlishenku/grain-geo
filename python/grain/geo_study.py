"""Sensitivity, variation of parameters and reliability of a geotechnical project.

A project is calculated again with other values of a few parameters: :class:`MaterialParameter` (a value of
a soil, of a plate, geogrid, anchor or pile material, of an interface), :class:`LoadFactor` and
:class:`WaterLevelShift`. The results are read by criteria (:class:`Criterion`): a displacement, a safety
factor, the force of a structure in a phase.

- :func:`sensitivity`: one parameter at a time at its bounds; which ones matter;
- :func:`variation`: every combination of the bounds; the envelopes of the criteria, displacements and forces;
- :func:`sample_reliability`: random parameters, the probability that a criterion passes its limit;
- :func:`first_order_reliability`: the same for a small probability and few parameters (FORM);
- :func:`importance_sampling`: draws around the design point of FORM.

The calculations run in parallel; the result does not depend on the number of threads. The mesh stays that of
the project. SI units: m, N, Pa; angles in radians.

The settlement of a layer of modulus E under a load q, both uncertain, is q H / M, M = E (1 - nu) / ((1 + nu)
(1 - 2 nu)):

>>> from grain import geo, geo_study
>>> clay = geo.SoilMaterial("argile", model="linear_elastic", E=10e6, nu=0.25)
>>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 2), element_size=1.0)
>>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: clay})
>>> load = geo.LineLoad((0, 2), (1, 2), qy=-60e3, category="variable_unfavourable")
>>> loaded = geo.Phase("remblai", parent=k0, soil={1: clay}, line_loads=[load])
>>> project = geo.Project("couche", mesh=mesh, phases=[k0, loaded])
>>> settlement = geo_study.Criterion("vertical_displacement", loaded, point=(0, 2))
>>> ranges = [geo_study.ParameterRange(geo_study.MaterialParameter(clay, "E"), 8e6, 12.5e6),
...           geo_study.ParameterRange(geo_study.LoadFactor("variable_unfavourable"), 0.9, 1.1)]
>>> r = geo_study.sensitivity(project, ranges, [settlement])
>>> (1e3 * r.change[0]).round(2).tolist(), r.score[0].round(2).tolist()
([4.5, -2.0], [0.69, 0.31])
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple, TypeAlias

import numpy as np
import numpy.typing as npt

from grain import _grain
from grain._enums import Choice, coerce
from grain._guard import keywords
from grain.calibration import _PARAMETERS, _listed
from grain.errors import ModelError, _from_extension
from grain.geo import (Anchor, AnchorMaterial, CableMaterial, CalculationOptions, EmbeddedBeam, EmbeddedBeamMaterial, Geogrid,
                       GeogridMaterial, Interface, LoadCategory, Phase, Plate, PlateMaterial, Project, SoilMaterial,
                       StepRecord, StructureResults)
from grain.lem import Distribution, Sampling
from grain.params import _strict

__all__ = ["MaterialParameter", "LoadFactor", "WaterLevelShift", "ParameterRange", "CriterionQuantity", "Criterion",
           "StudyOptions", "Evaluation", "SensitivityResult", "Envelope", "PhaseEnvelope", "VariationResult",
           "RandomVariable", "RandomModel", "FailureSide", "FailureLimit", "SamplingPlan", "FailureEstimate",
           "ReliabilityEstimate", "ReliabilityStudy", "DesignPointSearch", "FirstOrderResult", "ImportanceResult",
           "sensitivity", "variation", "sample_reliability", "first_order_reliability", "importance_sampling"]

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
Progress: TypeAlias = Callable[[int, int], "bool | None"]

_SOIL: Mapping[str, tuple[str, float]] = {
    **_PARAMETERS,
    **{name: (name, 1.0) for name in ("gamma", "gamma_unsat", "gamma_sat", "c_inc", "E_inc", "K0", "OCR", "POP", "k_x",
                                      "k_y", "ngi_adp.shear_modulus_ratio", "ngi_adp.passive_ratio",
                                      "ngi_adp.simple_shear_ratio")},
    "permeability_change_index": ("c_k", 1.0)}
_LIMITS = {"F_max_tension": "F_max_t", "F_max_compression": "F_max_c"}
_STRUCTURES: Mapping[type, tuple[str, str, Mapping[str, tuple[str, float]]]] = {
    PlateMaterial: ("plate", "plate_materials", {n: (n, 1.0) for n in ("EA", "EI", "w", "Np", "Mp")}),
    GeogridMaterial: ("geogrid", "geogrid_materials", {n: (n, 1.0) for n in ("EA", "Np")}),
    AnchorMaterial: ("anchor", "anchor_materials",
                     {n: (_LIMITS.get(n, n), 1.0) for n in ("EA", "F_max_tension", "F_max_compression")}),
    EmbeddedBeamMaterial: ("embedded_beam", "embedded_materials", {n: (n, 1.0) for n in ("E", "gamma", "T_max", "F_max")}),
    CableMaterial: ("embedded_beam", "embedded_materials", {n: (n, 1.0) for n in ("E", "gamma")})}
_FORCES_OF = {Plate: "plate", Geogrid: "geogrid", Anchor: "anchor", EmbeddedBeam: "embedded_beam"}

ParameterOwner: TypeAlias = SoilMaterial | PlateMaterial | GeogridMaterial | AnchorMaterial | EmbeddedBeamMaterial | CableMaterial | Interface
ForceStructure: TypeAlias = Plate | Geogrid | Anchor | EmbeddedBeam

def _raw_parameter(target: str, name: str, *, index: int = -1, quantity: str = "",
                   category: LoadCategory = LoadCategory.PERMANENT_UNFAVOURABLE,
                   tied: Sequence[tuple[str, float]] = ()) -> dict[str, Any]:
    return {"name": name, "target": target, "index": index, "quantity": quantity, "category": str(category),
            "tied": [(n, float(v)) for n, v in tied]}

def _position(items: Sequence[dict[str, Any]], raw: dict[str, Any], label: str) -> int:
    for i, item in enumerate(items):
        if item == raw:
            return i
    raise ModelError(f"{label}: the material is not in the project")

@_strict
@dataclasses.dataclass(frozen=True)
class MaterialParameter:
    """A value of a material, or of an interface.

    Attributes
    ----------
    owner : SoilMaterial, PlateMaterial, GeogridMaterial, AnchorMaterial, EmbeddedBeamMaterial, CableMaterial or Interface
        The material as it is in the project, or one of its interfaces.
    quantity : str
        The value. Of a soil: an attribute, ``"phi"``, ``"hardening.E50_ref"``, or ``"gamma"``, which
        shifts ``gamma_unsat`` and ``gamma_sat`` alike and is counted on ``gamma_unsat``. Of a plate:
        ``"EA"``, ``"EI"``, ``"w"``, ``"Mp"``, ``"Np"`` (both ways). Of a geogrid: ``"EA"``, ``"Np"``.
        Of an anchor: ``"EA"``, ``"F_max_tension"``, ``"F_max_compression"``. Of a pile: ``"E"``,
        ``"gamma"``, ``"T_max"`` (head and foot of a :class:`~grain.geo.PileResistance`), ``"F_max"``. Of a cable: ``"E"``,
        ``"gamma"``. Of an interface: ``"R_inter"``.
    tied : mapping of str to float
        Other values of the same soil kept at a ratio to this one: ``{"hardening.Eur_ref": 3}``.
    name : str
        In the messages (empty: made of the owner and the quantity).

    Examples
    --------
    >>> from grain import geo, geo_study
    >>> clay = geo.SoilMaterial("argile", E=10e6, nu=0.3, c=5e3, phi=0.4)
    >>> geo_study.MaterialParameter(clay, "phi").label
    'argile, phi'
    """

    owner: ParameterOwner
    quantity: str
    tied: Mapping[str, float] = dataclasses.field(default_factory=dict)
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "tied", dict(self.tied))
        known = self._quantities()
        for quantity in (self.quantity, *self.tied):
            if quantity not in known:
                raise ModelError(f"MaterialParameter: {type(self.owner).__name__} has no parameter {quantity!r}; "
                                 f"its parameters: {_listed(known)}")
        if self.tied and not isinstance(self.owner, SoilMaterial):
            raise ModelError("MaterialParameter: only the values of a soil can be tied")

    @property
    def label(self) -> str:
        """The name in the messages."""
        return self.name or f"{self.owner.name}, {self.quantity}"

    def _quantities(self) -> Mapping[str, tuple[str, float]]:
        if isinstance(self.owner, SoilMaterial):
            return _SOIL
        if isinstance(self.owner, Interface):
            return {"R_inter": ("R_inter", 1.0)}
        return _STRUCTURES[type(self.owner)][2]

    @property
    def _scale(self) -> float:
        return self._quantities()[self.quantity][1]

    def _raw(self, project: Project, raw: dict[str, Any]) -> dict[str, Any]:
        kernel, scale = self._quantities()[self.quantity]
        if isinstance(self.owner, SoilMaterial):
            tied = [(_SOIL[n][0], ratio * _SOIL[n][1] / scale) for n, ratio in self.tied.items()]
            index = _position(raw["materials"], self.owner._raw(), self.label)
            return _raw_parameter("soil", self.label, index=index, quantity=kernel, tied=tied)
        if isinstance(self.owner, Interface):
            interfaces = [st for st in project.structures if isinstance(st, Interface)]
            index = next((i for i, st in enumerate(interfaces) if st is self.owner), -1)
            if index < 0:
                raise ModelError(f"{self.label}: the interface is not in the project")
            return _raw_parameter("interface", self.label, index=index, quantity=kernel)
        target, items, _ = _STRUCTURES[type(self.owner)]
        index = _position(raw["structures"][items], self.owner._raw(), self.label)
        return _raw_parameter(target, self.label, index=index, quantity=kernel)

@_strict
@dataclasses.dataclass(frozen=True)
class LoadFactor:
    """A factor on the line and point loads of a category, in every phase [-]; 1 in the project.

    Attributes
    ----------
    category : LoadCategory
        The category of the loads.
    name : str
        In the messages.

    Examples
    --------
    >>> from grain import geo_study
    >>> geo_study.LoadFactor("variable_unfavourable").label
    'variable_unfavourable loads'
    """

    category: LoadCategory
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "category", coerce(LoadCategory, self.category, "LoadFactor.category"))

    @property
    def label(self) -> str:
        """The name in the messages."""
        return self.name or f"{self.category} loads"

    @property
    def _scale(self) -> float:
        return 1.0

    def _raw(self, project: Project, raw: dict[str, Any]) -> dict[str, Any]:
        return _raw_parameter("loads", self.label, category=self.category)

@_strict
@dataclasses.dataclass(frozen=True)
class WaterLevelShift:
    """A shift of the phreatic levels of every phase, upwards [m]; 0 in the project.

    Attributes
    ----------
    name : str
        In the messages.
    """

    name: str = ""

    @property
    def label(self) -> str:
        """The name in the messages."""
        return self.name or "phreatic level"

    @property
    def _scale(self) -> float:
        return 1.0

    def _raw(self, project: Project, raw: dict[str, Any]) -> dict[str, Any]:
        return _raw_parameter("water_level", self.label)

Parameter: TypeAlias = MaterialParameter | LoadFactor | WaterLevelShift

@_strict
@dataclasses.dataclass(frozen=True)
class ParameterRange:
    """A parameter and its bounds.

    Attributes
    ----------
    parameter : MaterialParameter, LoadFactor or WaterLevelShift
        The parameter.
    lower, upper : float
        The bounds, in the unit of the parameter, lower < upper.
    """

    parameter: Parameter
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lower) and math.isfinite(self.upper) and self.lower < self.upper):
            raise ModelError(f"ParameterRange {self.parameter.label!r}: lower < upper is needed, got {self.lower} and {self.upper}")

    def _raw(self, project: Project, raw: dict[str, Any]) -> dict[str, Any]:
        scale = self.parameter._scale
        return {"parameter": self.parameter._raw(project, raw), "lower": self.lower * scale, "upper": self.upper * scale}

class CriterionQuantity(Choice):
    """What a criterion reads in a phase."""

    HORIZONTAL_DISPLACEMENT = "horizontal_displacement"
    VERTICAL_DISPLACEMENT = "vertical_displacement"
    DISPLACEMENT = "displacement"
    LARGEST_DISPLACEMENT = "largest_displacement"
    SAFETY_FACTOR = "safety_factor"
    STAGE_MULTIPLIER = "stage_multiplier"
    AXIAL_FORCE = "axial_force"
    SHEAR_FORCE = "shear_force"
    BENDING_MOMENT = "bending_moment"

_AT_A_POINT = (CriterionQuantity.HORIZONTAL_DISPLACEMENT, CriterionQuantity.VERTICAL_DISPLACEMENT, CriterionQuantity.DISPLACEMENT)
_FORCES = (CriterionQuantity.AXIAL_FORCE, CriterionQuantity.SHEAR_FORCE, CriterionQuantity.BENDING_MOMENT)

@_strict
@dataclasses.dataclass(frozen=True)
class Criterion:
    """A result of a phase.

    It has no value when a phase it needs does not reach its end (the soil collapses before), when its
    safety phase finds no mechanism, or when the values of the parameters are refused (phi below psi).

    Attributes
    ----------
    quantity : CriterionQuantity
        What is read.
    phase : Phase
        The phase, of the project.
    point : (float, float) or None
        Where, for the first three quantities.
    structure : Plate, Geogrid, Anchor, EmbeddedBeam or None
        Of which structure, for the forces.
    name : str
        In the messages (empty: the quantity and the phase).
    """

    quantity: CriterionQuantity
    phase: Phase
    point: tuple[float, float] | None = None
    structure: ForceStructure | None = None
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "quantity", coerce(CriterionQuantity, self.quantity, "Criterion.quantity"))
        for given, needed, what in ((self.point, self.quantity in _AT_A_POINT, "point"),
                                    (self.structure, self.quantity in _FORCES, "structure")):
            if (given is not None) != needed:
                raise ModelError(f"Criterion: {self.quantity} {'needs' if needed else 'does not take'} a {what}")
        if self.point is not None:
            object.__setattr__(self, "point", (float(self.point[0]), float(self.point[1])))

    @property
    def label(self) -> str:
        """The name in the messages."""
        return self.name or f"{self.quantity}, {self.phase.name}"

    def _raw(self, project: Project) -> dict[str, Any]:
        phase = next((i for i, p in enumerate(project.phases) if p is self.phase), -1)
        if phase < 0:
            raise ModelError(f"Criterion {self.label!r}: the phase is not in the project")
        kind, index = "plate", -1
        if self.structure is not None:
            kind = _FORCES_OF[type(self.structure)]
            same = [st for st in project.structures if type(st) is type(self.structure)]
            index = next((i for i, st in enumerate(same) if st is self.structure), -1)
            if index < 0:
                raise ModelError(f"Criterion {self.label!r}: the structure is not in the project")
        return {"name": self.label, "quantity": str(self.quantity), "phase": phase, "point": self.point or (0.0, 0.0),
                "structure": kind, "index": index}

@_strict
@dataclasses.dataclass(frozen=True)
class StudyOptions:
    """How the calculations of a study run.

    Attributes
    ----------
    calculation : CalculationOptions
        The control parameters of each calculation. A tolerance finer than the default one makes small
        changes of a criterion, and the differences of :func:`first_order_reliability`, more exact.
    threads : int
        Calculations at the same time (0: the processors of the machine).
    """

    calculation: CalculationOptions = CalculationOptions()
    threads: int = 0

    def __post_init__(self) -> None:
        if self.threads < 0:
            raise ModelError(f"StudyOptions: threads must be >= 0, got {self.threads}")

    def _raw(self) -> dict[str, Any]:
        return {"run": self.calculation._raw(), "threads": int(self.threads)}

@dataclasses.dataclass(frozen=True, repr=False)
class Evaluation:
    """One calculation of a study.

    Attributes
    ----------
    parameters : ndarray
        The values of the parameters, in their order and unit.
    values : ndarray
        The criteria, in their order; NaN: no value.
    collapsed : ndarray of bool
        Per criterion: a phase it needs did not reach its end.
    message : str
        Why a value is missing (empty: none is).
    """

    parameters: FloatArray
    values: FloatArray
    collapsed: BoolArray
    message: str

    def __repr__(self) -> str:
        return f"<grain.geo_study.Evaluation: {self.parameters.tolist()} -> {self.values.tolist()}>"

@dataclasses.dataclass(frozen=True, repr=False)
class SensitivityResult:
    """The effect of each parameter on each criterion.

    Attributes
    ----------
    ranges : tuple of ParameterRange
        The parameters, in the order of the columns.
    criteria : tuple of Criterion
        The criteria, in the order of the rows.
    reference : Evaluation
        With the values of the project.
    lower, upper : tuple of Evaluation
        Per parameter, at its bounds, the others at the values of the project.
    change : ndarray, shape (criteria, parameters)
        y(upper) - y(lower); NaN: a bound has no value.
    score : ndarray, shape (criteria, parameters)
        |change| over the sum of the row [-]; NaN: unknown.
    retained : tuple of tuples of ParameterRange
        Per criterion, by decreasing score, the fewest whose scores add up to the threshold, and those of
        unknown score.
    interrupted : bool
        The study was stopped: neither change, score nor parameter retained.
    """

    ranges: tuple[ParameterRange, ...]
    criteria: tuple[Criterion, ...]
    reference: Evaluation
    lower: tuple[Evaluation, ...]
    upper: tuple[Evaluation, ...]
    change: FloatArray
    score: FloatArray
    retained: tuple[tuple[ParameterRange, ...], ...]
    interrupted: bool

    @property
    def retained_for_any(self) -> tuple[ParameterRange, ...]:
        """The parameters retained for a criterion at least, in their order."""
        return tuple(r for r in self.ranges if any(r is q for row in self.retained for q in row))

    def __repr__(self) -> str:
        return (f"<grain.geo_study.SensitivityResult: {len(self.ranges)} parameters, {len(self.criteria)} criteria, "
                f"{len(self.retained_for_any)} retained>")

class Envelope(NamedTuple):
    """The extreme values of a criterion over the combinations; NaN and None when none has a value.

    Attributes
    ----------
    lowest, highest : float
        The values.
    at_lowest, at_highest : Evaluation or None
        The combinations that give them.
    """

    lowest: float
    highest: float
    at_lowest: Evaluation | None
    at_highest: Evaluation | None

@dataclasses.dataclass(frozen=True, repr=False)
class PhaseEnvelope:
    """The extreme results of a phase over the combinations in which it reaches its end.

    Attributes
    ----------
    phase : Phase
        The phase.
    count : int
        These combinations.
    lowest_displacement, highest_displacement : ndarray, shape (n, 2)
        Per node and component [m]: values of different combinations in general.
    lowest_structures, highest_structures : StructureResults or None
        The forces of the plates, geogrids, embedded beams and anchors, value by value; None when
        ``count`` is 0. Their other results are not envelopes.
    curves : tuple of tuples of StepRecord
        Per combination, the steps of the phase, those of a collapse included.
    """

    phase: Phase
    count: int
    lowest_displacement: FloatArray
    highest_displacement: FloatArray
    lowest_structures: StructureResults | None
    highest_structures: StructureResults | None
    curves: tuple[tuple[StepRecord, ...], ...]

    def __repr__(self) -> str:
        return f"<grain.geo_study.PhaseEnvelope: {self.phase.name!r}, {self.count} combinations>"

@dataclasses.dataclass(frozen=True, repr=False)
class VariationResult:
    """The combinations of the bounds of the parameters.

    Attributes
    ----------
    runs : tuple of Evaluation
        The combinations: run i has parameter j at its upper bound where bit j of i is set.
    envelopes : tuple of Envelope
        Per criterion.
    phases : tuple of PhaseEnvelope
        Those of the criteria.
    interrupted : bool
        The study was stopped: the envelopes are those of the first combinations.
    """

    runs: tuple[Evaluation, ...]
    envelopes: tuple[Envelope, ...]
    phases: tuple[PhaseEnvelope, ...]
    interrupted: bool

    def __repr__(self) -> str:
        return f"<grain.geo_study.VariationResult: {len(self.runs)} combinations, {len(self.envelopes)} criteria>"

@_strict
@dataclasses.dataclass(frozen=True)
class RandomVariable:
    """A random parameter.

    Attributes
    ----------
    parameter : MaterialParameter, LoadFactor or WaterLevelShift
        The parameter.
    distribution : grain.lem.Distribution
        Its law, in the unit of the parameter. A value the project refuses (a negative cohesion of a
        normal law) gives no result: prefer a lognormal or a beta law.
    """

    parameter: Parameter
    distribution: Distribution

@_strict
@dataclasses.dataclass(frozen=True)
class RandomModel:
    """The random parameters of a project and their correlations.

    Attributes
    ----------
    variables : sequence of RandomVariable
        The random parameters; the others keep the values of the project.
    correlation : sequence of sequences of float
        The matrix of the correlations of the parameters, in their order (Nataf's transformation); empty:
        independent.
    """

    variables: Sequence[RandomVariable]
    correlation: Sequence[Sequence[float]] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "variables", tuple(self.variables))
        object.__setattr__(self, "correlation", tuple(tuple(float(r) for r in row) for row in self.correlation))

    @property
    def _scales(self) -> FloatArray:
        return np.array([v.parameter._scale for v in self.variables])

    def _raw(self, project: Project, raw: dict[str, Any]) -> dict[str, Any]:
        return {"variables": [{"parameter": v.parameter._raw(project, raw), **v.distribution._raw(v.parameter._scale)}
                              for v in self.variables],
                "correlation": [list(row) for row in self.correlation]}

class FailureSide(Choice):
    """The side of the limit where the project fails."""

    BELOW = "below"
    ABOVE = "above"

@_strict
@dataclasses.dataclass(frozen=True)
class FailureLimit:
    """A criterion and the limit beyond which the project fails.

    A calculation that collapses before the phase of the criterion is a failure too.

    Attributes
    ----------
    criterion : Criterion
        The criterion.
    limit : float
        The limit, in its unit.
    side : FailureSide
        Where the failure is.
    """

    criterion: Criterion
    limit: float
    side: FailureSide = FailureSide.BELOW

    def __post_init__(self) -> None:
        object.__setattr__(self, "side", coerce(FailureSide, self.side, "FailureLimit.side"))
        if not math.isfinite(self.limit):
            raise ModelError(f"FailureLimit {self.criterion.label!r}: a finite limit is needed")

    def _raw(self, project: Project) -> dict[str, Any]:
        return {"criterion": self.criterion._raw(project), "side": str(self.side), "limit": float(self.limit)}

@_strict
@dataclasses.dataclass(frozen=True)
class SamplingPlan:
    """The draws of :func:`sample_reliability`.

    Attributes
    ----------
    samples : int
        Their number, >= 2: a probability P_f needs about 100 / P_f of them for a coefficient of
        variation of 10 %.
    sampling : grain.lem.Sampling
        Latin hypercube or Monte Carlo.
    seed : int
        The same seed gives the same draws.
    """

    samples: int = 200
    sampling: Sampling = Sampling.LATIN_HYPERCUBE
    seed: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "sampling", coerce(Sampling, self.sampling, "SamplingPlan.sampling"))
        if self.samples < 2 or self.seed < 0:
            raise ModelError("SamplingPlan: samples must be >= 2 and seed >= 0")

@dataclasses.dataclass(frozen=True)
class FailureEstimate:
    """A probability of failure.

    Attributes
    ----------
    failure_probability : float
        P_f.
    coefficient_of_variation : float
        Of the estimator of P_f; infinite when P_f is 0. For a Latin hypercube, that of as many
        independent draws.
    beta : float
        The reliability index -Phi^-1(P_f); infinite when P_f is 0.
    collapsed : int
        The draws counted as failures because their calculation collapses.
    excluded : int
        The draws without result, left out.
    """

    failure_probability: float
    coefficient_of_variation: float
    beta: float
    collapsed: int
    excluded: int

@dataclasses.dataclass(frozen=True)
class ReliabilityEstimate(FailureEstimate):
    """The probability of failure of a limit, and the distribution of its criterion.

    Attributes
    ----------
    limit : FailureLimit
        The limit.
    mean, standard_deviation : float
        Of the values of the criterion, the draws that collapse left out.
    """

    limit: FailureLimit
    mean: float
    standard_deviation: float

@dataclasses.dataclass(frozen=True, repr=False)
class ReliabilityStudy:
    """The draws and the probability of failure of each limit.

    Attributes
    ----------
    runs : tuple of Evaluation
        The draws.
    estimates : tuple of ReliabilityEstimate
        Per limit.
    interrupted : bool
        The study was stopped: the first draws alone.
    """

    runs: tuple[Evaluation, ...]
    estimates: tuple[ReliabilityEstimate, ...]
    interrupted: bool

    def __repr__(self) -> str:
        each = ", ".join(f"{e.failure_probability:.4g}" for e in self.estimates)
        return f"<grain.geo_study.ReliabilityStudy: P_f = {each} over {len(self.runs)} draws>"

@_strict
@dataclasses.dataclass(frozen=True)
class DesignPointSearch:
    """The search of the design point.

    Attributes
    ----------
    max_iterations : int
        At most, >= 1.
    tolerance : float
        On beta, and on the distance of the point to the limit [standard deviations].
    difference : float
        The step of the central differences [standard deviations].
    """

    max_iterations: int = 20
    tolerance: float = 0.01
    difference: float = 0.25

    def __post_init__(self) -> None:
        if self.max_iterations < 1 or not self.tolerance > 0 or not self.difference > 0:
            raise ModelError("DesignPointSearch: max_iterations must be >= 1, tolerance and difference > 0")

    def _raw(self) -> dict[str, Any]:
        return {"iterations": int(self.max_iterations), "tolerance": float(self.tolerance), "difference": float(self.difference)}

@dataclasses.dataclass(frozen=True, repr=False)
class FirstOrderResult:
    """The design point: the most likely values of the parameters at failure.

    Attributes
    ----------
    beta : float
        The reliability index, the distance of the design point to the median of the parameters.
    failure_probability : float
        Phi(-beta), exact when the limit state is a plane in the standard normal space.
    parameters : ndarray
        The design point, in the units of the parameters.
    direction : ndarray
        The unit vector towards it in the standard normal space. For independent parameters, the
        square of each component is the share of that parameter in the variance.
    converged : bool
        The search reached its tolerances; if not, ``message`` tells why and the values are the last ones.
    message : str
        Empty when it converged.
    iterations, evaluations : int
        Of the search.
    interrupted : bool
        The study was stopped.
    """

    beta: float
    failure_probability: float
    parameters: FloatArray
    direction: FloatArray
    converged: bool
    message: str
    iterations: int
    evaluations: int
    interrupted: bool

    def __repr__(self) -> str:
        state = "" if self.converged else ", not converged"
        return f"<grain.geo_study.FirstOrderResult: beta = {self.beta:.4g}, P_f = {self.failure_probability:.4g}{state}>"

@dataclasses.dataclass(frozen=True, repr=False)
class ImportanceResult:
    """The probability of failure by draws around the design point.

    Attributes
    ----------
    design_point : FirstOrderResult
        The centre of the draws.
    estimate : FailureEstimate or None
        None without draws: the design point was not found, or the study was stopped before them.
    runs : tuple of Evaluation
        The draws.
    interrupted : bool
        The study was stopped.
    """

    design_point: FirstOrderResult
    estimate: FailureEstimate | None
    runs: tuple[Evaluation, ...]
    interrupted: bool

    def __repr__(self) -> str:
        p = "no estimate" if self.estimate is None else f"P_f = {self.estimate.failure_probability:.4g}"
        return f"<grain.geo_study.ImportanceResult: {p} over {len(self.runs)} draws>"

def _evaluation(raw: dict[str, Any], scales: FloatArray) -> Evaluation:
    parameters = np.asarray(raw["parameters"], dtype=np.float64)
    return Evaluation(parameters / scales if parameters.size else parameters, np.asarray(raw["values"], dtype=np.float64),
                      np.asarray(raw["collapsed"], dtype=np.bool_), str(raw["message"]))

def _evaluations(raw: Sequence[dict[str, Any]], scales: FloatArray) -> tuple[Evaluation, ...]:
    return tuple(_evaluation(r, scales) for r in raw)

def _options(options: StudyOptions | None) -> dict[str, Any]:
    return (options if options is not None else StudyOptions())._raw()

@keywords
def sensitivity(project: Project, ranges: Sequence[ParameterRange], criteria: Sequence[Criterion], *, threshold: float = 0.9,
                options: StudyOptions | None = None, progress: Progress | None = None) -> SensitivityResult:
    """Which parameters matter: each one at its bounds, the others at the values of the project.

    Parameters
    ----------
    project : Project
        The project.
    ranges : sequence of ParameterRange
        The parameters and their bounds.
    criteria : sequence of Criterion
        The results looked at.
    threshold : float
        In ]0, 1]: the sum of the scores of the parameters retained.
    options : StudyOptions or None
        How the calculations run (None: the defaults).
    progress : callable or None
        Called with the calculations done and their total; a False result stops the study (None or True
        continues). An exception raised by it stops the study and is raised again.

    Returns
    -------
    SensitivityResult
        The changes of the criteria, the scores and the parameters retained.

    Examples
    --------
    >>> from grain import geo, geo_study  # u = q H / M
    >>> clay = geo.SoilMaterial("argile", model="linear_elastic", E=10e6, nu=0.25)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 2), element_size=1.0)
    >>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: clay})
    >>> loaded = geo.Phase("remblai", parent=k0, soil={1: clay}, line_loads=[geo.LineLoad((0, 2), (1, 2), qy=-60e3)])
    >>> project = geo.Project("couche", mesh=mesh, phases=[k0, loaded])
    >>> ranges = [geo_study.ParameterRange(geo_study.MaterialParameter(clay, "E"), 8e6, 12.5e6),
    ...           geo_study.ParameterRange(geo_study.LoadFactor("permanent_unfavourable"), 0.99, 1.01)]
    >>> r = geo_study.sensitivity(project, ranges, [geo_study.Criterion("largest_displacement", loaded)])
    >>> [q.parameter.label for q in r.retained[0]]
    ['argile, E']
    """
    given = tuple(ranges)
    try:
        raw_project = project._raw()
        raw = _grain.geo_sensitivity(raw_project, [r._raw(project, raw_project) for r in given],
                                     [c._raw(project) for c in criteria], float(threshold), _options(options), progress)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    scales = np.array([r.parameter._scale for r in given])
    shape = (-1, len(given))
    return SensitivityResult(
        given, tuple(criteria), _evaluation(raw["reference"], scales), _evaluations(raw["lower"], scales),
        _evaluations(raw["upper"], scales), np.asarray(raw["change"], dtype=np.float64).reshape(shape),
        np.asarray(raw["score"], dtype=np.float64).reshape(shape),
        tuple(tuple(given[i] for i in row) for row in raw["retained"]), bool(raw["interrupted"]))

@keywords
def variation(project: Project, ranges: Sequence[ParameterRange], criteria: Sequence[Criterion], *,
              options: StudyOptions | None = None, progress: Progress | None = None) -> VariationResult:
    """The envelopes over the 2^k combinations of the bounds of k parameters.

    Parameters
    ----------
    project : Project
        The project.
    ranges : sequence of ParameterRange
        The parameters and their bounds, 12 at most: :attr:`SensitivityResult.retained_for_any` for instance.
    criteria : sequence of Criterion
        The results looked at.
    options : StudyOptions or None
        How the calculations run (None: the defaults).
    progress : callable or None
        As for :func:`sensitivity`.

    Returns
    -------
    VariationResult
        The combinations, the envelopes of the criteria and those of their phases.

    Examples
    --------
    >>> from grain import geo, geo_study  # u = q H / M is the largest for the soft soil under the heavy load
    >>> clay = geo.SoilMaterial("argile", model="linear_elastic", E=10e6, nu=0.25)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 2), element_size=1.0)
    >>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: clay})
    >>> loaded = geo.Phase("remblai", parent=k0, soil={1: clay}, line_loads=[geo.LineLoad((0, 2), (1, 2), qy=-60e3)])
    >>> project = geo.Project("couche", mesh=mesh, phases=[k0, loaded])
    >>> ranges = [geo_study.ParameterRange(geo_study.MaterialParameter(clay, "E"), 8e6, 12.5e6),
    ...           geo_study.ParameterRange(geo_study.LoadFactor("permanent_unfavourable"), 0.9, 1.1)]
    >>> r = geo_study.variation(project, ranges, [geo_study.Criterion("largest_displacement", loaded)])
    >>> envelope = r.envelopes[0]
    >>> round(1e3 * envelope.lowest, 2), round(1e3 * envelope.highest, 2), envelope.at_highest.parameters.tolist()
    (7.2, 13.75, [8000000.0, 1.1])
    """
    given = tuple(ranges)
    try:
        raw_project = project._raw()
        raw = _grain.geo_variation(raw_project, [r._raw(project, raw_project) for r in given],
                                   [c._raw(project) for c in criteria], _options(options), progress)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    runs = _evaluations(raw["runs"], np.array([r.parameter._scale for r in given]))

    def at(run: int) -> Evaluation | None:
        return None if run < 0 else runs[run]

    def phase(e: dict[str, Any]) -> PhaseEnvelope:
        def structures(side: str) -> StructureResults | None:
            if not e["runs"]:
                return None
            rotation = np.asarray(e[side]["rotation"], dtype=np.float64)
            return StructureResults(rotation, tuple(project.structures), e[side], project.mesh)

        low, high = (np.asarray(e[f"{side}_displacement"], dtype=np.float64).reshape(-1, 2) for side in ("lowest", "highest"))
        curves = tuple(tuple(StepRecord(*step) for step in curve) for curve in e["curves"])
        return PhaseEnvelope(project.phases[e["phase"]], int(e["runs"]), low, high, structures("lowest"), structures("highest"), curves)

    return VariationResult(runs, tuple(Envelope(low, high, at(i), at(j)) for low, high, i, j in raw["criteria"]),
                           tuple(phase(e) for e in raw["phases"]), bool(raw["interrupted"]))

@keywords
def sample_reliability(project: Project, random: RandomModel, limits: Sequence[FailureLimit], *,
                       plan: SamplingPlan | None = None, options: StudyOptions | None = None,
                       progress: Progress | None = None) -> ReliabilityStudy:
    """The probability that a criterion passes its limit, by random draws of the parameters.

    Parameters
    ----------
    project : Project
        The project.
    random : RandomModel
        The random parameters.
    limits : sequence of FailureLimit
        The limits, read on the same draws.
    plan : SamplingPlan or None
        The draws (None: a Latin hypercube of 200).
    options : StudyOptions or None
        How the calculations run (None: the defaults).
    progress : callable or None
        As for :func:`sensitivity`.

    Returns
    -------
    ReliabilityStudy
        The draws and, per limit, P_f and beta.

    References
    ----------
    Liu and Der Kiureghian (1986), Probabilistic
    Engineering Mechanics 1(2), 105-112.

    Examples
    --------
    >>> from grain import geo, geo_study, lem  # u = q H / M(E): it passes its median once out of two
    >>> clay = geo.SoilMaterial("argile", model="linear_elastic", E=10e6, nu=0.25)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 2), element_size=1.0)
    >>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: clay})
    >>> loaded = geo.Phase("remblai", parent=k0, soil={1: clay}, line_loads=[geo.LineLoad((0, 2), (1, 2), qy=-60e3)])
    >>> project = geo.Project("couche", mesh=mesh, phases=[k0, loaded])
    >>> modulus = geo_study.RandomVariable(geo_study.MaterialParameter(clay, "E"), lem.Distribution("uniform", minimum=8e6,
    ...                                                                                             maximum=12e6))
    >>> limit = geo_study.FailureLimit(geo_study.Criterion("largest_displacement", loaded), 60e3 * 2 / 12e6, "above")
    >>> r = geo_study.sample_reliability(project, geo_study.RandomModel([modulus]), [limit])
    >>> round(r.estimates[0].failure_probability, 2)
    0.5
    """
    p = plan if plan is not None else SamplingPlan()
    given = tuple(limits)
    try:
        raw_project = project._raw()
        raw = _grain.geo_sample_reliability(raw_project, random._raw(project, raw_project), [q._raw(project) for q in given],
                                            str(p.sampling), int(p.samples), int(p.seed), _options(options), progress)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    return ReliabilityStudy(_evaluations(raw["runs"], random._scales),
                            tuple(ReliabilityEstimate(limit=q, **e) for q, e in zip(given, raw["estimates"])), bool(raw["interrupted"]))

def _first_order(raw: dict[str, Any], scales: FloatArray) -> FirstOrderResult:
    parameters = np.asarray(raw["parameters"], dtype=np.float64)
    return FirstOrderResult(
        float(raw["beta"]), float(raw["failure_probability"]), parameters / scales if parameters.size else parameters,
        np.asarray(raw["alpha"], dtype=np.float64), bool(raw["converged"]), str(raw["message"]), int(raw["iterations"]),
        int(raw["evaluations"]), bool(raw["interrupted"]))

@keywords
def first_order_reliability(project: Project, random: RandomModel, limit: FailureLimit, *,
                            search: DesignPointSearch | None = None, options: StudyOptions | None = None,
                            progress: Progress | None = None) -> FirstOrderResult:
    """The reliability index by the design point (FORM): few parameters, small probabilities.

    2 k + 1 calculations per iteration or more, k the number of random parameters, whatever the probability.

    Parameters
    ----------
    project : Project
        The project.
    random : RandomModel
        The random parameters. The project is safe with their median values.
    limit : FailureLimit
        The limit.
    search : DesignPointSearch or None
        The search (None: the defaults).
    options : StudyOptions or None
        How the calculations run (None: the defaults).
    progress : callable or None
        Called with the calculations done and the total of the current batch; otherwise as for :func:`sensitivity`.

    Returns
    -------
    FirstOrderResult
        beta, P_f and the design point.

    References
    ----------
    Hasofer and Lind (1974), Journal of the Engineering
    Mechanics Division 100(1), 111-121; Rackwitz and Fiessler (1978), Computers & Structures 9(5), 489-494.

    Examples
    --------
    >>> from grain import geo, geo_study, lem  # u = q H / M(E): ln u is normal
    >>> clay = geo.SoilMaterial("argile", model="linear_elastic", E=10e6, nu=0.25)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 2), element_size=1.0)
    >>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: clay})
    >>> loaded = geo.Phase("remblai", parent=k0, soil={1: clay}, line_loads=[geo.LineLoad((0, 2), (1, 2), qy=-60e3)])
    >>> project = geo.Project("couche", mesh=mesh, phases=[k0, loaded])
    >>> modulus = geo_study.RandomVariable(geo_study.MaterialParameter(clay, "E"), lem.Distribution("lognormal", 10e6, 2.5e6))
    >>> limit = geo_study.FailureLimit(geo_study.Criterion("largest_displacement", loaded), 0.02, "above")
    >>> r = geo_study.first_order_reliability(project, geo_study.RandomModel([modulus]), limit)
    >>> r.converged, round(r.beta, 1), round(float(r.parameters[0]) / 1e6, 2)
    (True, 2.7, 5.0)
    """
    s = search if search is not None else DesignPointSearch()
    try:
        raw_project = project._raw()
        raw = _grain.geo_first_order_reliability(raw_project, random._raw(project, raw_project), limit._raw(project), s._raw(),
                                                 _options(options), progress)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    return _first_order(raw, random._scales)

@keywords
def importance_sampling(project: Project, random: RandomModel, limit: FailureLimit, *, samples: int = 100, seed: int = 1,
                        search: DesignPointSearch | None = None, options: StudyOptions | None = None,
                        progress: Progress | None = None) -> ImportanceResult:
    """The probability of failure by draws around the design point, each with its weight.

    It corrects :func:`first_order_reliability` when the limit state is curved, with far fewer draws than
    :func:`sample_reliability` for a small probability.

    Parameters
    ----------
    project : Project
        The project.
    random : RandomModel
        The random parameters.
    limit : FailureLimit
        The limit.
    samples, seed : int
        The draws, >= 2, and the seed of the random numbers.
    search : DesignPointSearch or None
        The search of the design point (None: the defaults).
    options : StudyOptions or None
        How the calculations run (None: the defaults).
    progress : callable or None
        As for :func:`first_order_reliability`.

    Returns
    -------
    ImportanceResult
        The design point, P_f and its coefficient of variation.

    References
    ----------
    Melchers (1989), Structural Safety 6(1), 3-10.

    Examples
    --------
    >>> from grain import geo, geo_study, lem  # u = q H / M(E): beta = 2.69 exactly
    >>> clay = geo.SoilMaterial("argile", model="linear_elastic", E=10e6, nu=0.25)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 2), element_size=1.0)
    >>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: clay})
    >>> loaded = geo.Phase("remblai", parent=k0, soil={1: clay}, line_loads=[geo.LineLoad((0, 2), (1, 2), qy=-60e3)])
    >>> project = geo.Project("couche", mesh=mesh, phases=[k0, loaded])
    >>> modulus = geo_study.RandomVariable(geo_study.MaterialParameter(clay, "E"), lem.Distribution("lognormal", 10e6, 2.5e6))
    >>> limit = geo_study.FailureLimit(geo_study.Criterion("largest_displacement", loaded), 0.02, "above")
    >>> r = geo_study.importance_sampling(project, geo_study.RandomModel([modulus]), limit, samples=200)
    >>> r.estimate is not None and abs(r.estimate.beta - 2.69) < 0.1
    True
    """
    s = search if search is not None else DesignPointSearch()
    try:
        raw_project = project._raw()
        raw = _grain.geo_importance_sampling(raw_project, random._raw(project, raw_project), limit._raw(project), int(samples),
                                             int(seed), s._raw(), _options(options), progress)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    runs = _evaluations(raw["runs"], random._scales)
    estimate = FailureEstimate(float(raw["failure_probability"]), float(raw["coefficient_of_variation"]), float(raw["beta"]),
                               int(raw["collapsed"]), int(raw["excluded"])) if runs else None
    return ImportanceResult(_first_order(raw["form"], random._scales), estimate, runs, bool(raw["interrupted"]))
