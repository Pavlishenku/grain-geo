"""Laboratory tests of a soil material: its response at one point (SoilTest).

:func:`run` takes a :class:`grain.geo.SoilMaterial` and a test, and returns the state of the sample
after every increment (:class:`LabResult`): strains, effective stresses, excess pore pressure,
plastic status. The tests are :class:`Triaxial` (drained or undrained, compression, extension,
cycles), :class:`Oedometer` (load steps, or a constant rate of strain), :class:`SimpleShear`
(monotonic or in cycles) and :class:`StressPath`, whose stages drive each component by its strain or
by its total stress. The law, its integration and its tangent are those of the project calculation
(:func:`grain.geo.run`): a test shows what the parameters of a material mean before it is used.

Conventions: SI units (m, N, Pa, s); the components are xx, yy, zz, xy, y the vertical axis, that of
the sample; strains and stresses positive in tension, as in :mod:`grain.geo`; the pressures and the
strains given to a test (``cell_pressure``, ``axial_strain``) and the columns ``axial_strain``,
``deviator``, ``p`` positive in compression. The pore pressure at rest is zero.

Examples
--------
A drained triaxial compression of a dense sand, at a cell pressure of 100 kPa, reaches the strength
sigma_3 (1 + sin phi) / (1 - sin phi) - sigma_3:

>>> import math
>>> from grain import geo, lab
>>> sand = geo.SoilMaterial("sable", E=40e6, nu=0.3, c=0.0, phi=math.radians(30))
>>> r = lab.run(sand, lab.Triaxial(cell_pressure=100e3, axial_strain=0.05))
>>> round(float(r.deviator[-1])), geo.PlasticStatus(r.status[-1]).name
(200000, 'MOHR_COULOMB')
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from grain import _grain
from grain._enums import Choice, coerce
from grain.errors import ModelError, _from_extension
from grain.geo import SoilMaterial
from grain.params import _strict

__all__ = ["Drive", "Cycles", "Triaxial", "LoadSteps", "ConstantRate", "Oedometer", "SimpleShear", "Strain", "Stress",
           "Stage", "InitialState", "StressPath", "LabTest", "LabResult", "run"]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

_DAY = 86400.0

def _positive(where: str, **values: float) -> None:
    for name, v in values.items():
        if not (math.isfinite(v) and v > 0):
            raise ModelError(f"{where}: {name} must be finite and > 0, got {v}")

def _not_negative(where: str, **values: float) -> None:
    for name, v in values.items():
        if not (math.isfinite(v) and v >= 0):
            raise ModelError(f"{where}: {name} must be finite and >= 0, got {v}")

def _whole(where: str, **values: int) -> None:
    for name, v in values.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ModelError(f"{where}: {name} must be an integer >= 1, got {v!r}")

class Drive(Choice):
    """What the cycles of a test impose.

    Examples
    --------
    >>> from grain import lab
    >>> lab.Drive("stress").name
    'STRESS'
    """

    STRAIN = "strain"
    STRESS = "stress"

@_strict
@dataclasses.dataclass(frozen=True)
class Cycles:
    """Symmetric cycles from the initial state: 0, +A, -A, ..., +A, -A, 0.

    Attributes
    ----------
    amplitude : float
        A, > 0: a strain [-] or a stress [Pa]; the first quarter is a compression.
    count : int
        The number of cycles.
    drive : Drive
        ``STRAIN`` (default) or ``STRESS``.

    Examples
    --------
    >>> from grain import lab
    >>> lab.Cycles(20e3, count=10, drive="stress").drive.name
    'STRESS'
    """

    amplitude: float
    count: int = 1
    drive: Drive = Drive.STRAIN

    def __post_init__(self) -> None:
        _positive("Cycles", amplitude=self.amplitude)
        _whole("Cycles", count=self.count)
        object.__setattr__(self, "drive", coerce(Drive, self.drive, "Cycles: drive"))

    def _raw(self) -> dict[str, Any]:
        return {"control": self.drive.value, "amplitude": float(self.amplitude), "count": self.count}

@_strict
@dataclasses.dataclass(frozen=True)
class Triaxial:
    """A triaxial test: the cell pressure is constant, the axial strain is imposed.

    Attributes
    ----------
    cell_pressure : float
        sigma'_r at the start [Pa], > 0.
    axial_strain : float
        The axial strain reached [-], compression positive; negative: an extension. Not used with
        ``cycles``.
    undrained : bool
        The sample is closed: at constant volume for a ``DRAINED`` material, with the water
        stiffness of the material for ``UNDRAINED_A`` and ``UNDRAINED_B``.
    axial_pressure : float or None
        sigma'_a at the start [Pa] of a sample consolidated under K0; None: isotropic.
    preconsolidation : float
        The largest pressure sigma'_p [Pa] the sample has seen, >= 0, for the laws with a memory:
        isotropic, or on the K0nc path when ``axial_pressure`` is given; 0: the initial stress.
    cycles : Cycles or None
        Cycles of the axial strain or of the deviator instead of a monotonic shearing.
    duration : float
        The time of the shearing, or of each cycle [s], over which the creeping soils creep.
    steps : int
        The increments recorded over the shearing, or over a quarter of a cycle.

    Examples
    --------
    >>> from grain import lab
    >>> lab.Triaxial(200e3, axial_strain=0.15, undrained=True).cell_pressure
    200000.0
    """

    cell_pressure: float
    axial_strain: float = 0.1
    undrained: bool = False
    axial_pressure: float | None = None
    preconsolidation: float = 0.0
    cycles: Cycles | None = None
    duration: float = 0.0
    steps: int = 100

    def __post_init__(self) -> None:
        _positive("Triaxial", cell_pressure=self.cell_pressure)
        if self.axial_pressure is not None:
            _positive("Triaxial", axial_pressure=self.axial_pressure)
        if not (math.isfinite(self.axial_strain) and 0 < abs(self.axial_strain) < 1):
            raise ModelError(f"Triaxial: axial_strain must lie in ]-1, 1[ and not be 0, got {self.axial_strain}")
        _not_negative("Triaxial", preconsolidation=self.preconsolidation, duration=self.duration)
        _whole("Triaxial", steps=self.steps)

    def _raw(self) -> dict[str, Any]:
        return {"kind": "triaxial", "cell_pressure": float(self.cell_pressure),
                "axial_pressure": None if self.axial_pressure is None else float(self.axial_pressure),
                "preconsolidation": float(self.preconsolidation), "undrained": bool(self.undrained),
                "axial_strain": float(self.axial_strain),
                "cycles": None if self.cycles is None else self.cycles._raw(), "duration": float(self.duration),
                "steps": self.steps}

@_strict
@dataclasses.dataclass(frozen=True)
class LoadSteps:
    """The load steps of an oedometer test: each pressure is applied, then held.

    Attributes
    ----------
    pressures : sequence of float
        sigma'_a of the successive steps [Pa], > 0, loading or unloading.
    hold : float
        The time each pressure is held [s], over which the creeping soils creep; one day by default.
    loading_time : float
        The time taken to apply each pressure [s]. A creeping soil loaded at once (0) answers
        elastically.
    steps : int
        The increments recorded over each application, and over each hold.

    Examples
    --------
    >>> from grain import lab
    >>> len(lab.LoadSteps([25e3, 50e3, 100e3, 200e3]).pressures)
    4
    """

    pressures: Sequence[float]
    hold: float = _DAY
    loading_time: float = 60.0
    steps: int = 50

    def __post_init__(self) -> None:
        if not self.pressures:
            raise ModelError("LoadSteps: at least one pressure")
        for p in self.pressures:
            _positive("LoadSteps", pressure=p)
        _not_negative("LoadSteps", hold=self.hold, loading_time=self.loading_time)
        _whole("LoadSteps", steps=self.steps)

@_strict
@dataclasses.dataclass(frozen=True)
class ConstantRate:
    """A constant rate of strain of an oedometer test (CRS).

    Attributes
    ----------
    rate : float
        The rate of the axial strain [1/s], > 0.
    axial_strain : float
        The axial strain reached [-], in (0, 1), compression positive.
    steps : int
        The increments recorded.

    Examples
    --------
    >>> from grain import lab
    >>> lab.ConstantRate(1e-6, axial_strain=0.2).rate
    1e-06
    """

    rate: float
    axial_strain: float = 0.1
    steps: int = 100

    def __post_init__(self) -> None:
        _positive("ConstantRate", rate=self.rate)
        if not 0 < self.axial_strain < 1:
            raise ModelError(f"ConstantRate: axial_strain must lie in ]0, 1[, got {self.axial_strain}")
        _whole("ConstantRate", steps=self.steps)

@_strict
@dataclasses.dataclass(frozen=True)
class Oedometer:
    """An oedometer test: no lateral strain, drained.

    Attributes
    ----------
    loading : LoadSteps or ConstantRate
        The loading of the sample.
    initial_pressure : float
        sigma'_a at the start [Pa], > 0; 1 kPa by default.
    preconsolidation : float
        The largest vertical pressure sigma'_p [Pa] the sample has seen, on the K0nc path, >= 0; 0:
        the initial stress.
    K0 : float or None
        sigma'_r / sigma'_a at the start, > 0; None: that of the material.

    Examples
    --------
    >>> from grain import lab
    >>> lab.Oedometer(lab.ConstantRate(1e-6)).initial_pressure
    1000.0
    """

    loading: LoadSteps | ConstantRate
    initial_pressure: float = 1e3
    preconsolidation: float = 0.0
    K0: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.loading, (LoadSteps, ConstantRate)):
            raise ModelError(f"Oedometer: loading is a LoadSteps or a ConstantRate, got {self.loading!r}")
        _positive("Oedometer", initial_pressure=self.initial_pressure)
        _not_negative("Oedometer", preconsolidation=self.preconsolidation)
        if self.K0 is not None:
            _positive("Oedometer", K0=self.K0)

    def _raw(self) -> dict[str, Any]:
        loads = self.loading if isinstance(self.loading, LoadSteps) else None
        crs = self.loading if isinstance(self.loading, ConstantRate) else None
        return {"kind": "oedometer", "initial_pressure": float(self.initial_pressure),
                "K0": None if self.K0 is None else float(self.K0), "preconsolidation": float(self.preconsolidation),
                "pressures": [float(p) for p in loads.pressures] if loads is not None else [],
                "loading_time": float(loads.loading_time) if loads is not None else 0.0,
                "load_duration": float(loads.hold) if loads is not None else 0.0,
                "rate": float(crs.rate) if crs is not None else None,
                "axial_strain": float(crs.axial_strain) if crs is not None else 0.0, "steps": self.loading.steps}

@_strict
@dataclasses.dataclass(frozen=True)
class SimpleShear:
    """A direct simple shear test (DSS): no lateral strain, the shear strain gamma_xy is imposed under a
    constant vertical stress.

    Undrained, the sample of a ``DRAINED`` material keeps its height, and the excess pore pressure is
    what the effective vertical stress loses.

    Attributes
    ----------
    vertical_pressure : float
        sigma'_yy at the start [Pa], > 0.
    shear_strain : float
        gamma_xy reached [-]. Not used with ``cycles``.
    undrained : bool
        The sample is closed, as for :class:`Triaxial`.
    preconsolidation : float
        The largest vertical pressure sigma'_p [Pa] the sample has seen, on the K0nc path, >= 0.
    K0 : float or None
        sigma'_xx / sigma'_yy at the start, > 0; None: that of the material.
    cycles : Cycles or None
        Cycles of gamma_xy or of tau_xy instead of a monotonic shearing.
    duration : float
        The time of the shearing, or of each cycle [s].
    steps : int
        The increments recorded over the shearing, or over a quarter of a cycle.

    Examples
    --------
    >>> from grain import lab
    >>> lab.SimpleShear(100e3, shear_strain=0.15).undrained
    False
    """

    vertical_pressure: float
    shear_strain: float = 0.2
    undrained: bool = False
    preconsolidation: float = 0.0
    K0: float | None = None
    cycles: Cycles | None = None
    duration: float = 0.0
    steps: int = 100

    def __post_init__(self) -> None:
        _positive("SimpleShear", vertical_pressure=self.vertical_pressure)
        if not (math.isfinite(self.shear_strain) and self.shear_strain != 0):
            raise ModelError(f"SimpleShear: shear_strain must be finite and not 0, got {self.shear_strain}")
        _not_negative("SimpleShear", preconsolidation=self.preconsolidation, duration=self.duration)
        if self.K0 is not None:
            _positive("SimpleShear", K0=self.K0)
        _whole("SimpleShear", steps=self.steps)

    def _raw(self) -> dict[str, Any]:
        return {"kind": "simple_shear", "vertical_pressure": float(self.vertical_pressure),
                "K0": None if self.K0 is None else float(self.K0), "preconsolidation": float(self.preconsolidation),
                "undrained": bool(self.undrained), "shear_strain": float(self.shear_strain),
                "cycles": None if self.cycles is None else self.cycles._raw(), "duration": float(self.duration),
                "steps": self.steps}

@_strict
@dataclasses.dataclass(frozen=True)
class Strain:
    """A component driven by its strain over a stage.

    Attributes
    ----------
    increment : float
        The change of the strain over the stage [-], tension positive (gamma_xy for xy).

    Examples
    --------
    >>> from grain import lab
    >>> lab.Strain(-0.01).increment
    -0.01
    """

    increment: float = 0.0

@_strict
@dataclasses.dataclass(frozen=True)
class Stress:
    """A component driven by its total stress over a stage.

    Attributes
    ----------
    increment : float
        The change of the total stress over the stage [Pa], tension positive.

    Examples
    --------
    >>> from grain import lab
    >>> lab.Stress(-50e3).increment
    -50000.0
    """

    increment: float = 0.0

@_strict
@dataclasses.dataclass(frozen=True)
class Stage:
    """A stage of a :class:`StressPath`: the four components vary linearly together.

    Attributes
    ----------
    xx, yy, zz, xy : Strain or Stress
        What drives each component (default: ``Strain(0)``, no strain).
    undrained : bool
        The sample is closed. After an undrained stage, a drained one dissipates its excess pore
        pressure linearly.
    duration : float
        The time of the stage [s], over which the creeping soils creep.
    steps : int
        The increments recorded.
    growth : float
        The ratio of an increment to the one before, > 0: above 1 for a creep, whose start needs
        short increments.
    suction : float or None
        The suction of a :class:`grain.geo.Barcelona` soil at the end of the stage [Pa], >= 0, reached
        linearly: a drying or a wetting; None: unchanged. Such a soil takes no undrained stage.

    Examples
    --------
    >>> from grain import lab
    >>> lab.Stage(xx=lab.Stress(), zz=lab.Stress(), yy=lab.Strain(-0.02)).xy
    Strain(increment=0.0)
    """

    xx: Strain | Stress = Strain()
    yy: Strain | Stress = Strain()
    zz: Strain | Stress = Strain()
    xy: Strain | Stress = Strain()
    undrained: bool = False
    duration: float = 0.0
    steps: int = 50
    growth: float = 1.0
    suction: float | None = None

    def __post_init__(self) -> None:
        for name in ("xx", "yy", "zz", "xy"):
            drive = getattr(self, name)
            if not isinstance(drive, (Strain, Stress)):
                raise ModelError(f"Stage: {name} is a Strain or a Stress, got {drive!r}")
            if not math.isfinite(drive.increment):
                raise ModelError(f"Stage: the increment of {name} must be finite, got {drive.increment}")
        _not_negative("Stage", duration=self.duration)
        _positive("Stage", growth=self.growth)
        if self.suction is not None:
            _not_negative("Stage", suction=self.suction)
        _whole("Stage", steps=self.steps)

    def _raw(self, name: str) -> dict[str, Any]:
        drives = (self.xx, self.yy, self.zz, self.xy)
        return {"name": name, "control": ["stress" if isinstance(d, Stress) else "strain" for d in drives],
                "increment": [float(d.increment) for d in drives], "undrained": bool(self.undrained),
                "duration": float(self.duration), "steps": self.steps, "growth": float(self.growth),
                "suction": None if self.suction is None else float(self.suction)}

@_strict
@dataclasses.dataclass(frozen=True)
class InitialState:
    """The effective stress of a sample before a :class:`StressPath`, and what it has seen.

    Attributes
    ----------
    sxx, syy, szz, sxy : float
        The effective stresses [Pa], tension positive.
    preconsolidation : float
        The largest pressure sigma'_p [Pa] the sample has seen, >= 0; 0: the initial stress.
    isotropic_history : bool
        sigma'_p acted in the three directions (True, default), or vertically on the K0nc path.
    suction : float
        The suction of a :class:`grain.geo.Barcelona` soil [Pa], >= 0.

    Examples
    --------
    >>> from grain import lab
    >>> lab.InitialState(-50e3, -100e3, -50e3).syy
    -100000.0
    """

    sxx: float
    syy: float
    szz: float
    sxy: float = 0.0
    preconsolidation: float = 0.0
    isotropic_history: bool = True
    suction: float = 0.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.sxx, self.syy, self.szz, self.sxy)):
            raise ModelError("InitialState: the stresses must be finite")
        _not_negative("InitialState", preconsolidation=self.preconsolidation, suction=self.suction)

@_strict
@dataclasses.dataclass(frozen=True)
class StressPath:
    """A general path: stages one after the other from an initial state.

    Attributes
    ----------
    initial : InitialState
        The sample at the start.
    stages : sequence of Stage
        The stages, in order.

    Examples
    --------
    >>> from grain import lab
    >>> path = lab.StressPath(lab.InitialState(-1e5, -1e5, -1e5), [lab.Stage(yy=lab.Strain(-0.01))])
    >>> len(path.stages)
    1
    """

    initial: InitialState
    stages: Sequence[Stage]

    def __post_init__(self) -> None:
        if not self.stages:
            raise ModelError("StressPath: at least one stage")
        for s in self.stages:
            if not isinstance(s, Stage):
                raise ModelError(f"StressPath: stages are Stage, got {s!r}")

    def _raw(self) -> dict[str, Any]:
        i = self.initial
        return {"kind": "path", "initial_stress": [float(i.sxx), float(i.syy), float(i.szz), float(i.sxy)],
                "isotropic_history": bool(i.isotropic_history), "preconsolidation": float(i.preconsolidation),
                "initial_suction": float(i.suction), "stages": [s._raw("") for s in self.stages]}

LabTest = Triaxial | Oedometer | SimpleShear | StressPath

@dataclasses.dataclass(frozen=True, eq=False)
class LabResult:
    """The state of the sample after every increment, the first row the initial state.

    Attributes
    ----------
    stage : ndarray of int
        The stage of each row, from 0.
    time : ndarray
        The time since the start [s].
    exx, eyy, ezz, gxy : ndarray
        Strains since the start [-], tension positive (``gxy`` the engineering shear strain).
    sxx, syy, szz, sxy : ndarray
        Effective stresses [Pa], tension positive.
    p_excess : ndarray
        Excess pore pressure [Pa].
    status : ndarray of int
        :class:`grain.geo.PlasticStatus` value of each row.
    preconsolidation : ndarray
        p_p, or p_c, of the laws that have one [Pa], else 0.
    p, q : ndarray
        Mean effective stress, positive in compression, and sqrt(3 J_2) [Pa].
    volumetric_strain, deviatoric_strain : ndarray
        tr(eps), tension positive, and sqrt(2/3 e : e) [-].
    suction, largest_suction, void_ratio : ndarray
        The suction and the largest one seen [Pa], the latter only with a ``suction_increase``, and the void
        ratio [-], of a :class:`grain.geo.Barcelona` soil; NaN for the others.
    completed : bool
        False: the sample failed before the end of the test.
    message : str
        The reason of the stop, else empty.
    """

    stage: IntArray
    time: FloatArray
    exx: FloatArray
    eyy: FloatArray
    ezz: FloatArray
    gxy: FloatArray
    sxx: FloatArray
    syy: FloatArray
    szz: FloatArray
    sxy: FloatArray
    p_excess: FloatArray
    status: IntArray
    preconsolidation: FloatArray
    p: FloatArray
    q: FloatArray
    volumetric_strain: FloatArray
    deviatoric_strain: FloatArray
    suction: FloatArray
    largest_suction: FloatArray
    void_ratio: FloatArray
    completed: bool
    message: str

    @property
    def axial_strain(self) -> FloatArray:
        """The vertical strain -eps_yy [-], compression positive."""
        return -self.eyy

    @property
    def deviator(self) -> FloatArray:
        """sigma_a - sigma_r = sigma'_xx - sigma'_yy [Pa], positive in triaxial compression."""
        return self.sxx - self.syy

def run(material: SoilMaterial, test: LabTest, *, progress: Callable[[float], bool | None] | None = None) -> LabResult:
    """Run a laboratory test on a sample of a material.

    Parameters
    ----------
    material : SoilMaterial
        The soil; its ``OCR``, ``POP``, ``E_inc`` and ``c_inc`` are not used.
    test : Triaxial, Oedometer, SimpleShear or StressPath
        The test.
    progress : callable or None
        Called after every increment with the share of the test done; returning False stops it (the
        result is not completed, its message "essai interrompu"). An exception it raises stops the
        test and is raised again.

    Returns
    -------
    LabResult
        The state after every increment. A sample that cannot carry the stress imposed on it is
        returned not completed, with its last state in equilibrium.

    Raises
    ------
    grain.ModelError
        A refused material, an initial stress beyond the strength, or a test that does not suit the
        drainage type (undrained and ``NON_POROUS``, drained and ``UNDRAINED_C``).
    
    Examples
    --------
    >>> import math
    >>> from grain import geo, lab

    An undrained simple shear of a soil of friction angle 30 degrees, at constant volume: the shear
    strength is sin(phi) (sigma'_xx + sigma'_yy) / 2.

    >>> clay = geo.SoilMaterial("argile", E=10e6, nu=0.3, c=0.0, phi=math.radians(30), K0=0.6)
    >>> r = lab.run(clay, lab.SimpleShear(100e3, shear_strain=0.2, undrained=True))
    >>> round(float(r.sxy[-1])), round(float(r.p_excess[-1]))
    (40000, 20000)
    """
    if not isinstance(material, SoilMaterial):
        raise ModelError(f"lab.run: material is a SoilMaterial, got {material!r}")
    if not isinstance(test, (Triaxial, Oedometer, SimpleShear, StressPath)):
        raise ModelError(f"lab.run: test is a Triaxial, Oedometer, SimpleShear or StressPath, got {test!r}")
    try:
        raw = _grain.lab_run(material._raw(), test._raw(), progress)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    columns: dict[str, Any] = {k: np.asarray(v, dtype=np.int64 if k in ("stage", "status") else np.float64)
                               for k, v in raw.items() if k not in ("completed", "message")}
    return LabResult(completed=bool(raw["completed"]), message=str(raw["message"]), **columns)
