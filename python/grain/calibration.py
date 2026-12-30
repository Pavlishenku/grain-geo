"""Calibration of the parameters of a soil on laboratory curves.

:func:`calibrate` looks for the parameters of a :class:`grain.geo.SoilMaterial` whose laboratory tests
(:mod:`grain.lab`) come closest to measured curves, in the sense of weighted least squares,

    Phi(x) = sum_k w_k sum_j ((y_kj(model) - y_kj(measured)) / s_k)^2,

between bounds, by Levenberg-Marquardt, after a global search if asked. The result is the calibrated
material, and the precision of each parameter: standard deviations and correlations from
s^2 (J^T J)^-1. A parameter that ends on one of its bounds is flagged and left out of them.

Readings carry the signs of the laboratory: pressures and strains positive in compression, the
volumetric strain positive in contraction. SI units, angles in radians.

>>> import math
>>> from grain import calibration, geo, lab
>>> soil = geo.SoilMaterial("sol", model=geo.SoilModel.LINEAR_ELASTIC, E=10e6, nu=0.25)
>>> curve = calibration.Curve([(0.002, 41e3), (0.004, 79e3), (0.008, 163e3)])
>>> test = calibration.Experiment(lab.Triaxial(100e3, axial_strain=0.01), [curve])
>>> fit = calibration.calibrate(soil, [test], [calibration.Parameter("E", 10e6, 1e6, 100e6)])
>>> round(fit.material.E / 1e6, 3), round(fit["E"].deviation / 1e6, 3)
(20.262, 0.177)
"""
from __future__ import annotations

import dataclasses
import enum
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt

from grain import _grain
from grain._enums import Choice, coerce
from grain.errors import ModelError, _from_extension
from grain.geo import SoilMaterial
from grain.lab import LabTest, Oedometer, SimpleShear, StressPath, Triaxial
from grain.params import _strict

__all__ = ["Reading", "Curve", "Experiment", "Parameter", "GlobalSearch", "Bound", "Estimate", "Calibration",
           "calibrate"]

FloatArray = npt.NDArray[np.float64]

_DEGREES = 180 / math.pi
_USER_PARAMETERS = 50
_PARAMETERS: Mapping[str, tuple[str, float]] = MappingProxyType(
    {name: (name, 1.0) for name in (
        "E", "nu", "E_u", "nu_u", "c", "tensile_strength",
        "hardening.E50_ref", "hardening.Eoed_ref", "hardening.Eur_ref", "hardening.m", "hardening.nu_ur",
        "hardening.K0_nc", "hardening.R_f", "hardening.small_strain.G0_ref", "hardening.small_strain.gamma_07",
        "soft_soil.lambda_star", "soft_soil.kappa_star", "soft_soil.nu_ur", "soft_soil.K0_nc",
        "soft_soil.creep.mu_star", "soft_soil.creep.tau",
        "modified_cam_clay.kappa", "modified_cam_clay.M", "modified_cam_clay.e0",
        "sekiguchi_ohta.lambda_star", "sekiguchi_ohta.kappa_star", "sekiguchi_ohta.M", "sekiguchi_ohta.nu_ur",
        "sekiguchi_ohta.K0_nc", "sekiguchi_ohta.viscosity.alpha_star", "sekiguchi_ohta.viscosity.reference_rate",
        "shansep.S", "shansep.m",
        "hoek_brown.sigma_ci", "hoek_brown.m_i", "hoek_brown.GSI", "hoek_brown.D", "hoek_brown.sigma_psi")}
    | {"pm4sand.relative_density": ("pm4sand.D_R", 1.0), "pm4sand.shear_coefficient": ("pm4sand.G_0", 1.0),
       "pm4sand.contraction_rate": ("pm4sand.h_p0", 1.0)}
    | {f"pm4sand.{name}": (f"pm4sand.{name}", 1.0) for name in ("n_b", "n_d", "nu", "Q", "R")}
    | {"pm4silt.strength": ("pm4silt.s_u", 1.0), "pm4silt.strength_ratio": ("pm4silt.s_u_ratio", 1.0),
       "pm4silt.shear_coefficient": ("pm4silt.G_0", 1.0), "pm4silt.contraction_rate": ("pm4silt.h_p0", 1.0),
       "pm4silt.void_ratio": ("pm4silt.e_0", 1.0), "pm4silt.lambda_": ("pm4silt.lambda", 1.0)}
    | {f"pm4silt.{name}": (f"pm4silt.{name}", 1.0) for name in ("n_G", "h_0", "n_b_wet", "n_b_dry", "n_d", "A_d0", "c_z", "nu")}
    | {f"norsand.{name}": (f"norsand.{name}", 1.0) for name in ("Gamma", "M_tc", "N", "chi_tc", "H_0", "H_psi", "G_ref", "n_G", "nu", "R")}
    | {f"rock_creep.{part}.{name}": (f"rock_creep.{prefix}{kernel}", 1.0) for part, prefix in (("first", ""), ("second", "second."))
       for name, kernel in (("rate", "A"), ("exponent", "n"), ("reference_stress", "sigma_ref"), ("activation_energy", "Q"),
                            ("threshold", "threshold"))}
    | {f"rock_swelling.{name}": (f"swelling.{kernel}", 1.0) for name, kernel in (
        ("potential", "k_q"), ("largest_pressure", "sigma_q0"), ("rate", "A_0"), ("elastic_volume_rate", "A_el"),
        ("plastic_volume_rate", "A_pl"), ("lowest_stress", "sigma_min"))}
    | {f"viscoelasticity.units.{unit}.{name}": (f"viscoelasticity.{unit}.{kernel}", 1.0) for unit in range(1, 5)
       for name, kernel in (("G", "G"), ("viscosity", "eta"), ("K", "K"))}
    | {f"hoek_brown.softening.{name}": (f"hoek_brown.softening.{kernel}", 1.0) for name, kernel in (
        ("plastic_strain", "eta_r"), ("residual_GSI", "GSI"), ("residual_strength.m_b", "m_b"),
        ("residual_strength.s", "s"), ("residual_strength.a", "a"), ("band_length", "length"))}
    | {"hoek_brown.softening.residual_dilatancy": ("hoek_brown.softening.psi_max", _DEGREES)}
    | {"norsand.lambda_": ("norsand.lambda", 1.0), "norsand.state_parameter": ("norsand.psi_0", 1.0)}
    | {f"ubc3d.{name}": (f"ubc3d.{name}", 1.0) for name in ("K_G", "K_B", "K_Gp", "m_e", "n_e", "n_p", "c", "R_f")}
    | {"ubc3d.densification_factor": ("ubc3d.f_dens", 1.0), "ubc3d.post_liquefaction_factor": ("ubc3d.f_Epost", 1.0)}
    | {f"hypoplastic.{name}": (f"hypoplastic.{name}", 1.0) for name in ("h_s", "n", "e_d0", "e_c0", "e_i0", "alpha", "beta")}
    | {f"hypoplastic.intergranular.{name}": (f"hypoplastic.intergranular.{name}", 1.0) for name in ("R", "m_R", "m_T", "beta_R", "chi")}
    | {"hypoplastic.void_ratio": ("hypoplastic.e_0", 1.0), "hypoplastic.void_ratio_in_place": ("hypoplastic.e_0", 1.0),
       "hypoplastic.apparent_cohesion": ("hypoplastic.p_t", 1.0)}
    | {f"hypoplastic.{name}": (f"hypoplastic.clay.{kernel}", 1.0) for name, kernel in (
        ("lambda_star", "lambda"), ("kappa_star", "kappa"), ("N", "N"), ("r", "r"), ("OCR", "ocr"))}
    | {f"barcelona.{name}": (f"barcelona.{name}", 1.0) for name in (
        "lambda_0", "kappa", "G", "nu", "M", "r", "beta", "p_c", "k", "kappa_s", "suction_increase.lambda_s", "suction_increase.s_0")}
    | {"barcelona.void_ratio": ("barcelona.e_0", 1.0)}
    | {f"casm.{name}": (f"casm.{name}", 1.0) for name in ("kappa", "nu", "M", "n", "r")}
    | {f"sanisand_ms.{name}": (f"sanisand_ms.{name}", 1.0) for name in (
        "G_0", "nu", "M", "c", "lambda_c", "e_0", "xi", "m", "h_0", "c_h", "n_b", "A_0", "n_d", "mu_0", "zeta", "beta")}
    | {"sanisand_ms.void_ratio": ("sanisand_ms.e_in", 1.0)}
    | {"casm.lambda_": ("casm.lambda", 1.0), "casm.void_ratio": ("casm.e_0", 1.0)}
    | {f"concrete.{name}": (f"concrete.{kernel}", 1.0) for name, kernel in (
        ("E", "E_28"), ("nu", "nu"), ("compressive_strength", "f_c28"), ("tensile_strength", "f_t28"), ("compressive_energy", "G_c28"),
        ("tensile_energy", "G_t28"), ("first_yield_ratio", "f_c0n"), ("failure_ratio", "f_cfn"), ("residual_ratio", "f_cun"),
        ("residual_tension_ratio", "f_tun"), ("confinement_factor", "a"), ("aging.modulus_ratio", "E_ratio"),
        ("aging.strength_ratio", "f_c_ratio"), ("creep.factor", "phi_cr"), ("creep.half_time", "t50_cr"),
        ("shrinkage.strain", "eps_shr"), ("shrinkage.half_time", "t50_shr"))}
    | {"modified_cam_clay.lambda_": ("modified_cam_clay.lambda", 1.0)}
    | {f"user_model.parameters.{i}": (f"user.parameters.{i}", 1.0) for i in range(1, _USER_PARAMETERS + 1)}
    | {name: (name, _DEGREES) for name in ("phi", "psi", "hoek_brown.psi_max")})

def _listed(names: Iterable[str]) -> str:
    """The names of parameters for a message, those of the laws of the user once."""
    return ", ".join(sorted({"user_model.parameters.<number>" if n.startswith("user_model.") else n for n in names}))

class Reading(Choice):
    """A quantity read on a test, with the signs of the laboratory.

    Examples
    --------
    >>> from grain import calibration
    >>> calibration.Reading("deviator").name
    'DEVIATOR'
    """

    AXIAL_STRAIN = "axial_strain"
    VOLUMETRIC_STRAIN = "volumetric_strain"
    DEVIATORIC_STRAIN = "deviatoric_strain"
    SHEAR_STRAIN = "shear_strain"
    DEVIATOR = "deviator"
    MEAN_STRESS = "mean_stress"
    SHEAR_STRESS = "shear_stress"
    VERTICAL_STRESS = "vertical_stress"
    HORIZONTAL_STRESS = "horizontal_stress"
    EXCESS_PRESSURE = "excess_pressure"
    TIME = "time"
    LOAD = "load"

class Bound(enum.IntEnum):
    """The bound a calibrated parameter ended on.

    Examples
    --------
    >>> from grain import calibration
    >>> calibration.Bound(-1).name
    'LOWER'
    """

    LOWER = -1
    NONE = 0
    UPPER = 1

@_strict
@dataclasses.dataclass(frozen=True)
class Curve:
    """A measured curve.

    Attributes
    ----------
    points : sequence of (float, float)
        The measurements (abscissa, ordinate), in any order.
    x, y : Reading
        What they are.
    weight : float
        w_k of the curve.
    scale : float or None
        s_k, in the unit of ``y``; None: the largest ordinate measured. The standard deviation of the
        measurements makes Phi / (N - p) close to 1.
    load : int or None
        Read one load of the test only, from 1; None: the whole test, whose abscissa then has to vary
        in one direction.
    name : str
        For the messages.

    Examples
    --------
    >>> from grain import calibration
    >>> calibration.Curve([(1, 0.02), (2, 0.05)], x="load", y="axial_strain").x.name
    'LOAD'
    """

    points: Sequence[tuple[float, float]]
    x: Reading = Reading.AXIAL_STRAIN
    y: Reading = Reading.DEVIATOR
    weight: float = 1.0
    scale: float | None = None
    load: int | None = None
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", coerce(Reading, self.x, "Curve: x"))
        object.__setattr__(self, "y", coerce(Reading, self.y, "Curve: y"))
        if self.y is Reading.LOAD:
            raise ModelError("Curve: LOAD is an abscissa")
        if len(self.points) == 0:
            raise ModelError("Curve: at least one measurement")
        for p in self.points:
            if len(p) != 2 or not all(math.isfinite(v) for v in p):
                raise ModelError(f"Curve: a measurement is a pair of finite numbers, got {p!r}")
        if self.load is not None and self.load < 1:
            raise ModelError("Curve: the loads are counted from 1")

    def _raw(self, stages_per_load: int) -> dict[str, Any]:
        """The curve of the kernel, whose abscissa counts the stages of the test."""
        by_load = self.x is Reading.LOAD
        if stages_per_load != 1 and self.load is not None:
            raise ModelError("Curve: one load alone is read on a stress path, or on an oedometer without hold")
        return {"name": self.name, "x": "stage" if by_load else str(self.x.value), "y": str(self.y.value),
                "points": [(float(x) * (stages_per_load if by_load else 1), float(y)) for x, y in self.points],
                "weight": float(self.weight), "scale": None if self.scale is None else float(self.scale),
                "stage": None if self.load is None else self.load - 1}

@_strict
@dataclasses.dataclass(frozen=True)
class Experiment:
    """A laboratory test and the curves measured on it.

    Attributes
    ----------
    test : grain.lab.Triaxial, Oedometer, SimpleShear or StressPath
        The conditions of the test.
    curves : sequence of Curve
        What was measured.
    name : str
        For the messages.

    Examples
    --------
    >>> from grain import calibration, lab
    >>> drained = lab.Triaxial(100e3)
    >>> len(calibration.Experiment(drained, [calibration.Curve([(0.01, 80e3)])], name="CD 100").curves)
    1
    """

    test: LabTest
    curves: Sequence[Curve]
    name: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.test, (Triaxial, Oedometer, SimpleShear, StressPath)):
            raise ModelError(f"Experiment: test is a test of grain.lab, got {self.test!r}")
        if not self.curves or not all(isinstance(c, Curve) for c in self.curves):
            raise ModelError("Experiment: curves is a sequence of at least one Curve")

    def _raw(self) -> dict[str, Any]:
        test = self.test._raw()
        held = isinstance(self.test, Oedometer) and test.get("load_duration", 0.0) > 0
        return {"name": self.name, "test": test, "curves": [c._raw(2 if held else 1) for c in self.curves]}

@_strict
@dataclasses.dataclass(frozen=True)
class Parameter:
    """A parameter to calibrate.

    Attributes
    ----------
    name : str
        The attribute of the material: ``"phi"``, ``"hardening.E50_ref"``, ``"soft_soil.lambda_star"``.
    start, lower, upper : float
        The start of the search and the bounds, in the unit of the attribute.
    tied : mapping of str to float
        Attributes that keep a ratio to this one.

    Examples
    --------
    >>> from grain import calibration
    >>> p = calibration.Parameter("hardening.E50_ref", 30e6, 5e6, 90e6, tied={"hardening.Eur_ref": 3.0})
    >>> p.tied["hardening.Eur_ref"]
    3.0
    """

    name: str
    start: float
    lower: float
    upper: float
    tied: Mapping[str, float] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (self.name, *self.tied):
            if name not in _PARAMETERS:
                raise ModelError(f"Parameter: {name!r} cannot be calibrated; one of {_listed(_PARAMETERS)}")
        if not self.lower <= self.start <= self.upper or not self.lower < self.upper:
            raise ModelError(f"Parameter {self.name}: lower <= start <= upper and lower < upper")

    def _raw(self) -> dict[str, Any]:
        name, factor = _PARAMETERS[self.name]
        tied = [(_PARAMETERS[k][0], float(v) * _PARAMETERS[k][1] / factor) for k, v in self.tied.items()]
        return {"name": name, "start": self.start * factor, "lower": self.lower * factor, "upper": self.upper * factor,
                "tied": tied}

@_strict
@dataclasses.dataclass(frozen=True)
class GlobalSearch:
    """A search over the whole of the bounds before the descent, by differential evolution.

    Attributes
    ----------
    generations : int
        Generations of the population.
    population : int or None
        Sets of parameters followed; None: ten per parameter.
    seed : int
        Of the random numbers: the same seed gives the same search.

    Examples
    --------
    >>> from grain import calibration
    >>> calibration.GlobalSearch(generations=40).seed
    1
    """

    generations: int = 100
    population: int | None = None
    seed: int = 1

    def _raw(self) -> dict[str, Any]:
        return {"generations": self.generations, "population": self.population or 0, "seed": self.seed}

@dataclasses.dataclass(frozen=True)
class Estimate:
    """A calibrated parameter.

    Attributes
    ----------
    name : str
        The attribute of the material.
    value : float
        In the unit of the attribute.
    deviation : float or None
        Its standard deviation; None on a bound, or when the measurements do not give it.
    bound : Bound
        The bound it ended on: the measurements ask for a value beyond it.
    """

    name: str
    value: float
    deviation: float | None
    bound: Bound

@dataclasses.dataclass(frozen=True, eq=False)
class Calibration:
    """The result of :func:`calibrate`; ``fit["phi"]`` is the estimate of a parameter.

    Attributes
    ----------
    material : grain.geo.SoilMaterial
        The material with the calibrated parameters.
    estimates : tuple of Estimate
        One per parameter, in the order given.
    correlation : ndarray
        Between the parameters, (n, n); zero for one on a bound; close to 1 or -1, the measurements
        only fix a combination of two parameters.
    cost : float
        Phi at the minimum.
    variance : float
        s^2 = Phi / (N - p), N measurements, p parameters between their bounds.
    model : tuple of tuple of ndarray
        The calibrated model at the abscissas measured, ``model[experiment][curve]``.
    converged : bool
        False: the iterations ran out, or ``progress`` stopped the search.
    evaluations : int
        Sets of parameters tried.
    message : str
        Why it did not converge, or why the precision is unknown.
    """

    material: SoilMaterial
    estimates: tuple[Estimate, ...]
    correlation: FloatArray
    cost: float
    variance: float
    model: tuple[tuple[FloatArray, ...], ...]
    converged: bool
    evaluations: int
    message: str

    def __getitem__(self, name: str) -> Estimate:
        for e in self.estimates:
            if e.name == name:
                return e
        raise ModelError(f"Calibration: {name!r} was not calibrated")

def _with(owner: Any, changes: Mapping[tuple[str, ...], float]) -> Any:
    """A copy of a frozen dataclass, the attributes at the given paths changed at once: the checks of the
    class see the new values together."""
    groups: dict[str, dict[tuple[str, ...], float]] = {}
    for (head, *rest), value in changes.items():
        groups.setdefault(head, {})[tuple(rest)] = value
    new: dict[str, Any] = {}
    for head, inner in groups.items():
        part = getattr(owner, head)
        if () in inner:
            new[head] = inner[()]
        elif part is None:
            raise ModelError(f"calibrate: the material has no {head!r}: give it a start")
        elif isinstance(part, tuple):
            new[head] = _items_with(head, part, inner)
        else:
            new[head] = _with(part, inner)
    return dataclasses.replace(owner, **new)

def _items_with(name: str, items: tuple[Any, ...], changes: Mapping[tuple[str, ...], float]) -> tuple[Any, ...]:
    """The items of an attribute, those of the given numbers (from 1) changed, or their attributes."""
    values = list(items)
    groups: dict[int, dict[tuple[str, ...], float]] = {}
    for (number, *rest), value in changes.items():
        groups.setdefault(int(number), {})[tuple(rest)] = value
    for k, inner in groups.items():
        if k > len(values):
            raise ModelError(f"calibrate: the material has {len(values)} {name}, not {k}")
        values[k - 1] = inner[()] if () in inner else _with(values[k - 1], inner)
    return tuple(values)

def _material_with(material: SoilMaterial, parameters: Sequence[Parameter], values: Sequence[float]) -> SoilMaterial:
    changes: dict[tuple[str, ...], float] = {}
    for p, value in zip(parameters, values, strict=True):
        changes[tuple(p.name.split("."))] = value
        changes |= {tuple(name.split(".")): ratio * value for name, ratio in p.tied.items()}
    out: SoilMaterial = _with(material, changes)
    return out

def calibrate(material: SoilMaterial, experiments: Sequence[Experiment], parameters: Sequence[Parameter], *,
              search: GlobalSearch | None = None,
              progress: Callable[[float], bool | None] | None = None) -> Calibration:
    """Calibrate parameters of a material on laboratory curves.

    Parameters
    ----------
    material : SoilMaterial
        The soil; its model, its drainage and the parameters that are not calibrated.
    experiments : sequence of Experiment
        The tests and their measurements.
    parameters : sequence of Parameter
        What is looked for, with bounds.
    search : GlobalSearch or None
        A global search first, when the start may lead to a local minimum.
    progress : callable or None
        Called after every iteration with its share of the iterations allowed; returning False stops
        the search, which returns the best set so far.

    Returns
    -------
    Calibration
        The calibrated material, the precision of the parameters and the model at the measurements.

    Raises
    ------
    grain.ModelError
        Refused data, a start refused by the law, or a sample that fails at the start before its
        last measurement.

    References
    ----------
    Levenberg (1944); Marquardt (1963); Storn
    & Price (1997) for the global search.

    Examples
    --------
    >>> import math
    >>> from grain import calibration, geo, lab

    The friction angle of a soil without cohesion, from three strengths:

    >>> soil = geo.SoilMaterial("sable", E=50e6, nu=0.3, c=0.0, phi=math.radians(30))
    >>> tests = [calibration.Experiment(lab.Triaxial(s, axial_strain=0.05), [calibration.Curve([(0.05, q)])])
    ...          for s, q in ((50e3, 135e3), (100e3, 271e3), (200e3, 542e3))]
    >>> phi = calibration.Parameter("phi", math.radians(30), math.radians(20), math.radians(45))
    >>> fit = calibration.calibrate(soil, tests, [phi])
    >>> round(math.degrees(fit.material.phi), 1), fit["phi"].bound.name
    (35.1, 'NONE')
    """
    if not isinstance(material, SoilMaterial):
        raise ModelError(f"calibrate: material is a SoilMaterial, got {material!r}")
    if not experiments or not all(isinstance(e, Experiment) for e in experiments):
        raise ModelError("calibrate: experiments is a sequence of at least one Experiment")
    if not parameters or not all(isinstance(p, Parameter) for p in parameters):
        raise ModelError("calibrate: parameters is a sequence of at least one Parameter")
    names = [n for p in parameters for n in (p.name, *p.tied)]
    if len(set(names)) != len(names):
        raise ModelError("calibrate: a parameter is given twice")
    start = _material_with(material, parameters, [p.start for p in parameters])
    try:
        raw = _grain.lab_calibrate(start._raw(), [e._raw() for e in experiments], [p._raw() for p in parameters],
                                   None if search is None else search._raw(), progress)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    factors = [_PARAMETERS[p.name][1] for p in parameters]
    values = [v / f for v, f in zip(raw["x"], factors, strict=True)]
    estimates = []
    for p, value, deviation, factor, side in zip(parameters, values, raw["deviation"], factors, raw["at_bound"],
                                                 strict=True):
        known = raw["identifiable"] and side == 0
        estimates.append(Estimate(p.name, value, deviation / factor if known else None, Bound(side)))
    return Calibration(material=_material_with(material, parameters, values), estimates=tuple(estimates),
                       correlation=np.asarray(raw["correlation"], dtype=np.float64), cost=float(raw["cost"]),
                       variance=float(raw["variance"]),
                       model=tuple(tuple(np.asarray(c, dtype=np.float64) for c in e) for e in raw["model"]),
                       converged=bool(raw["converged"]), evaluations=int(raw["evaluations"]),
                       message=str(raw["message"]))
