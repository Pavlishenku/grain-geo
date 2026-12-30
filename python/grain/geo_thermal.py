"""Heat transfer in the ground: conduction, advection by the groundwater, freezing, energy geostructures.

A :class:`HeatTransfer` calculates the temperatures of the mesh of a
:class:`grain.geo.GroundwaterFlow`, steady or in time:

    (rho c)_eff dT/dt + rho_w c_w q . grad T - div(lambda_eff grad T) - L_f rho_i n dS_i/dt = Q

with (rho c)_eff and lambda_eff the averages of the grains, the water and the ice weighted by their
volumes, q the Darcy flux of the groundwater and S_i the saturation of ice.

SI units: m, s, W, J, kg; temperatures in degrees Celsius.

A wall held at 20 degrees C against a ground at 10, after 30 days:

>>> import math
>>> from grain import geo, geo_thermal as gt
>>> mesh = geo.mesh_layered_rectangle((0, 8), (0, 0.5), element_size=0.25)
>>> ground = geo.GroundwaterFlow(mesh, {1: geo.FlowMaterial(k_x=1e-6, porosity=0.4)})
>>> sand = gt.ThermalMaterial(conductivity=3.0, specific_heat=800.0, density=2650.0)
>>> heat = gt.HeatTransfer(ground, {1: sand}, [gt.TemperatureBoundary((0, 0), (0, 0.5), 20.0)],
...                        water=gt.ConstantWater())
>>> day = 86400.0
>>> state = heat.transient(10.0, [30 * day * (k / 40) ** 2 for k in range(41)])[-1]
>>> diffusivity = 2.04 / (0.6 * 2650 * 800 + 0.4 * 1000 * 4180)  # lambda_eff / (rho c)_eff
>>> at_1_m = float(state.temperature[(mesh.nodes[:, 0] == 1.0)].mean())
>>> abs(at_1_m - (10 + 10 * math.erfc(1 / 2 / math.sqrt(diffusivity * 30 * day)))) < 0.05
True
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from grain import _grain
from grain.errors import ModelError, _from_extension
from grain.geo import (
    FloatArray,
    FlowResult,
    GeometryLine,
    GroundwaterFlow,
    IntArray,
    Mesh,
    TimeVariation,
    _arc_angle,
    _finite,
    _segment,
    _variation,
)
from grain.params import _strict

__all__ = ["WaterProperties", "water_properties", "ConstantWater", "Ice", "ExponentialFreezing", "TableFreezing",
           "FreezingCurve", "ThermalMaterial", "EffectiveProperties", "TemperatureBoundary", "HeatFluxBoundary",
           "AirBoundary", "HeatCondition", "VolumeHeatSource", "LineHeatSource", "PointHeatSource", "HeatSource",
           "ContactConductance", "HeatExchanger", "GeothermalGradient", "HeatOptions", "HeatPoints",
           "HeatExchangerResult", "HeatResult", "HeatTransfer", "SteadyTemperature", "TransientTemperature",
           "PhaseTemperature", "HeatStep", "PhaseTemperatures"]

def _positive(where: str, **values: float) -> None:
    for name, v in values.items():
        if not (math.isfinite(v) and v > 0):
            raise ModelError(f"{where}: {name} must be > 0, got {v}")

def _not_negative(where: str, **values: float) -> None:
    for name, v in values.items():
        if not (math.isfinite(v) and v >= 0):
            raise ModelError(f"{where}: {name} must be >= 0, got {v}")

class WaterProperties(NamedTuple):
    """Properties of liquid water at 0.1 MPa (:func:`water_properties`).

    Attributes
    ----------
    density : float
        rho_w [kg/m3].
    expansion : float
        The volumetric expansion beta_w = -(1 / rho_w) d rho_w / dT [1/K], negative below 4 degrees C.
    specific_heat : float
        c_w [J/kg/K].
    viscosity : float
        mu_w [Pa s].
    conductivity : float
        lambda_w [W/m/K].
    """

    density: float
    expansion: float
    specific_heat: float
    viscosity: float
    conductivity: float

def water_properties(temperature: float) -> WaterProperties:
    """The properties of liquid water at a temperature, at 0.1 MPa: the IAPWS correlations of Patek
    et al. (2009), from -20 to 110 degrees C, constant beyond.

    Parameters
    ----------
    temperature : float
        [degrees C].

    Returns
    -------
    WaterProperties

    References
    ----------
    Patek J., Hruby J., Klomfar J., Souckova M., Harvey A. H. (2009), Reference correlations for
    thermophysical properties of liquid water at 0.1 MPa, J. Phys. Chem. Ref. Data 38, 21-29.

    Examples
    --------
    >>> from grain import geo_thermal as gt
    >>> w = gt.water_properties(20.0)
    >>> round(w.density, 1), round(w.viscosity * 1e3, 3), round(w.conductivity, 3)
    (998.2, 1.002, 0.598)
    """
    _finite("water_properties", {"temperature": temperature})
    return WaterProperties(*_grain.geo_water_properties(float(temperature)))

@_strict
@dataclasses.dataclass(frozen=True)
class ConstantWater:
    """A pore water whose properties do not depend on the temperature.

    Attributes
    ----------
    density : float
        rho_w [kg/m3], > 0.
    specific_heat : float
        c_w [J/kg/K], > 0.
    conductivity : float
        lambda_w [W/m/K], > 0.
    expansion : float
        beta_w [1/K].
    """

    density: float = 1000.0
    specific_heat: float = 4180.0
    conductivity: float = 0.6
    expansion: float = 2.1e-4

    def __post_init__(self) -> None:
        _positive("ConstantWater", density=self.density, specific_heat=self.specific_heat,
                  conductivity=self.conductivity)
        _finite("ConstantWater", {"expansion": self.expansion})

    def _raw(self) -> dict[str, float]:
        return {k: float(v) for k, v in dataclasses.asdict(self).items()}

@_strict
@dataclasses.dataclass(frozen=True)
class Ice:
    """The ice of the pores.

    Attributes
    ----------
    density : float
        rho_i [kg/m3], > 0.
    specific_heat : float
        c_i [J/kg/K], > 0.
    conductivity : float
        lambda_i [W/m/K], > 0.
    latent_heat : float
        L_f [J/kg], > 0.
    """

    density: float = 917.0
    specific_heat: float = 2100.0
    conductivity: float = 2.2
    latent_heat: float = 334e3

    def __post_init__(self) -> None:
        _positive("Ice", density=self.density, specific_heat=self.specific_heat, conductivity=self.conductivity,
                  latent_heat=self.latent_heat)

    def _raw(self) -> dict[str, float]:
        return {k: float(v) for k, v in dataclasses.asdict(self).items()}

@_strict
@dataclasses.dataclass(frozen=True)
class ExponentialFreezing:
    """The fraction of the pore water that stays liquid under the freezing temperature: S_u = S_res + (1 - S_res) exp(-((T_f - T) / w)^2) for T < T_f, 1 above.

    Attributes
    ----------
    width : float
        w [K], > 0: at T_f - w, 63 % of the water that can freeze is frozen.
    freezing_temperature : float
        T_f [degrees C].
    residual : float
        S_res, the fraction that never freezes, in [0, 1[.
    impedance : float
        Omega [-], >= 0: the ice divides the permeability by 10^(Omega n S_i) in a coupled calculation.
    """

    width: float
    freezing_temperature: float = 0.0
    residual: float = 0.0
    impedance: float = 0.0

    def __post_init__(self) -> None:
        _positive("ExponentialFreezing", width=self.width)
        _not_negative("ExponentialFreezing", impedance=self.impedance)
        _finite("ExponentialFreezing", {"freezing_temperature": self.freezing_temperature})
        if not 0 <= self.residual < 1:
            raise ModelError(f"ExponentialFreezing: residual must lie in [0, 1[, got {self.residual}")

    def _raw(self) -> dict[str, Any]:
        return {"kind": "exponential", "width": float(self.width), "residual": float(self.residual),
                "freezing_temperature": float(self.freezing_temperature), "impedance": float(self.impedance)}

@_strict
@dataclasses.dataclass(frozen=True)
class TableFreezing:
    """The unfrozen fraction of the pore water by points, linear between them and constant below the first.

    Attributes
    ----------
    points : sequence of (float, float)
        (temperature [degrees C], unfrozen fraction S_u), the temperatures increasing, the fractions
        in [0, 1], not decreasing, the last one 1.
    impedance : float
        Omega [-], >= 0 (:class:`ExponentialFreezing`).
    """

    points: Sequence[tuple[float, float]]
    impedance: float = 0.0

    def __post_init__(self) -> None:
        points = tuple((float(t), float(s)) for t, s in self.points)
        object.__setattr__(self, "points", points)
        _not_negative("TableFreezing", impedance=self.impedance)
        if len(points) < 2 or not all(math.isfinite(t) and 0 <= s <= 1 for t, s in points):
            raise ModelError("TableFreezing: at least two points (temperature, fraction in [0, 1])")
        if any(b[0] <= a[0] or b[1] < a[1] for a, b in zip(points, points[1:], strict=False)) or points[-1][1] != 1:
            raise ModelError("TableFreezing: the temperatures increase, the fractions do not decrease and end at 1")

    def _raw(self) -> dict[str, Any]:
        return {"kind": "table", "temperatures": [t for t, _ in self.points], "fractions": [s for _, s in self.points],
                "impedance": float(self.impedance)}

FreezingCurve = ExponentialFreezing | TableFreezing

class EffectiveProperties(NamedTuple):
    """The thermal properties of a soil with its pore water and ice at a temperature.

    Attributes
    ----------
    heat_capacity : float
        (rho c)_eff [J/m3/K].
    conductivity_x, conductivity_y : float
        lambda_eff [W/m/K].
    ice_saturation : float
        S_i, the share of the pores that is ice.
    """

    heat_capacity: float
    conductivity_x: float
    conductivity_y: float
    ice_saturation: float

@_strict
@dataclasses.dataclass(frozen=True)
class ThermalMaterial:
    """The thermal properties of the grains of a soil; the water and the ice are
    added by the calculation, by their volumes.

    Attributes
    ----------
    conductivity : float
        lambda_s of the grains along x [W/m/K], > 0 (and along y without ``conductivity_y``).
    specific_heat : float
        c_s [J/kg/K], > 0.
    density : float
        rho_s of the grains [kg/m3], > 0.
    conductivity_y : float or None
        lambda_s along y [W/m/K], > 0; None: ``conductivity``.
    expansion : float
        The linear expansion alpha_s of the skeleton along x [1/K] (and along y and z without theirs).
    expansion_y, expansion_z : float or None
        Along y, and out of plane (hoop in axisymmetry) [1/K]; None: ``expansion``.
    freezing : ExponentialFreezing, TableFreezing or None
        The unfrozen water under the freezing temperature; None: the water stays liquid.

    Examples
    --------
    >>> from grain import geo_thermal as gt
    >>> silt = gt.ThermalMaterial(conductivity=2.5, specific_heat=850.0, freezing=gt.ExponentialFreezing(width=1.5))
    >>> silt.at(-1.5, porosity=0.4, water=gt.ConstantWater()).ice_saturation  # 1 - 1 / e
    0.6321205588285577
    """

    conductivity: float
    specific_heat: float
    density: float = 2650.0
    conductivity_y: float | None = None
    expansion: float = 0.0
    freezing: FreezingCurve | None = None
    expansion_y: float | None = None
    expansion_z: float | None = None

    def __post_init__(self) -> None:
        _positive("ThermalMaterial", conductivity=self.conductivity, specific_heat=self.specific_heat,
                  density=self.density)
        if self.conductivity_y is not None:
            _positive("ThermalMaterial", conductivity_y=self.conductivity_y)
        _finite("ThermalMaterial", {"expansion": self.expansion, "expansion_y": self.expansion_y,
                                    "expansion_z": self.expansion_z})
        if self.freezing is not None and not isinstance(self.freezing, (ExponentialFreezing, TableFreezing)):
            raise ModelError("ThermalMaterial: freezing must be an ExponentialFreezing or a TableFreezing")

    def _raw(self) -> dict[str, Any]:
        across = self.conductivity if self.conductivity_y is None else self.conductivity_y
        alpha = float(self.expansion)
        alpha_y = alpha if self.expansion_y is None else float(self.expansion_y)
        alpha_z = alpha if self.expansion_z is None else float(self.expansion_z)
        return {"density": float(self.density), "specific_heat": float(self.specific_heat),
                "conductivity_x": float(self.conductivity), "conductivity_y": float(across),
                "expansion_x": alpha, "expansion_y": alpha_y, "expansion_z": alpha_z,
                "freezing": None if self.freezing is None else self.freezing._raw()}

    def at(self, temperature: float, *, porosity: float, saturation: float = 1.0,
           water: ConstantWater | None = None, ice: Ice | None = None) -> EffectiveProperties:
        """The properties of the soil with its water and its ice.

        Parameters
        ----------
        temperature : float
            [degrees C].
        porosity : float
            n, in ]0, 1[.
        saturation : float
            S of the pores, water and ice, in [0, 1].
        water : ConstantWater or None
            None: the properties of the water at that temperature (:func:`water_properties`).
        ice : Ice or None
            None: the default values of :class:`Ice`.
        """
        if not 0 < porosity < 1 or not 0 <= saturation <= 1:
            raise ModelError("ThermalMaterial.at: porosity must lie in ]0, 1[ and saturation in [0, 1], got "
                             f"{porosity}, {saturation}")
        _finite("ThermalMaterial.at", {"temperature": temperature})
        return EffectiveProperties(*_grain.geo_thermal_state(
            self._raw(), None if water is None else water._raw(), (ice or Ice())._raw(), float(porosity),
            float(saturation), float(temperature)))

def _heat_boundary(where: str, kind: str, start: Sequence[float], end: Sequence[float], arc_angle: float, value: float,
                   variation: TimeVariation | None, *, exchange: float = 0.0, emissivity: float = 0.0) -> dict[str, Any]:
    a, b = _segment(where, start, end)
    _finite(where, {"value": value})
    return {"kind": kind, "a": a, "b": b, "arc_angle": _arc_angle(arc_angle, where), "value": float(value),
            "exchange": float(exchange), "emissivity": float(emissivity), "variation": _variation(variation, where)}

@_strict
@dataclasses.dataclass(frozen=True)
class TemperatureBoundary:
    """A prescribed temperature on the boundary edges lying on a segment or an arc.

    Attributes
    ----------
    start, end : (float, float)
        The ends of the segment or the arc [m].
    temperature : float
        T [degrees C].
    arc_angle : float
        The arc's angle [degrees] (0: a straight segment).
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        T(t) = temperature + delta(t); a steady calculation takes t = 0.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    temperature: float
    arc_angle: float = 0.0
    variation: TimeVariation | None = None

    def _raw(self) -> dict[str, Any]:
        return _heat_boundary("TemperatureBoundary", "temperature", self.start, self.end, self.arc_angle,
                              self.temperature, self.variation)

@_strict
@dataclasses.dataclass(frozen=True)
class HeatFluxBoundary:
    """A prescribed conductive heat flux on the boundary edges lying on a segment or an arc, outward
    positive: a flux that heats the soil is negative.

    Attributes
    ----------
    start, end : (float, float)
        The ends of the segment or the arc [m].
    heat_flux : float
        -lambda_eff grad T . n [W/m2], outward positive.
    arc_angle : float
        The arc's angle [degrees] (0: a straight segment).
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        q(t) = heat_flux + delta(t).
    """

    start: tuple[float, float]
    end: tuple[float, float]
    heat_flux: float
    arc_angle: float = 0.0
    variation: TimeVariation | None = None

    def _raw(self) -> dict[str, Any]:
        return _heat_boundary("HeatFluxBoundary", "flux", self.start, self.end, self.arc_angle, self.heat_flux,
                              self.variation)

@_strict
@dataclasses.dataclass(frozen=True)
class AirBoundary:
    """An exchange with the air, or with any fluid, on the boundary edges lying on a segment or an arc:
    the flux (h_c + h_r) (T - T_air) leaves the soil, h_r = 4 emissivity sigma T_air^3 the radiation
    linearised about the air's temperature (in kelvin).

    Attributes
    ----------
    start, end : (float, float)
        The ends of the segment or the arc [m].
    air_temperature : float
        T_air [degrees C].
    exchange : float
        h_c [W/m2/K], >= 0.
    emissivity : float
        Of the surface, in [0, 1] (0: no radiation).
    arc_angle : float
        The arc's angle [degrees] (0: a straight segment).
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        T_air(t) = air_temperature + delta(t); h_r keeps the value of ``air_temperature``.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    air_temperature: float
    exchange: float
    emissivity: float = 0.0
    arc_angle: float = 0.0
    variation: TimeVariation | None = None

    def __post_init__(self) -> None:
        _not_negative("AirBoundary", exchange=self.exchange)
        if not 0 <= self.emissivity <= 1:
            raise ModelError(f"AirBoundary: emissivity must lie in [0, 1], got {self.emissivity}")

    def _raw(self) -> dict[str, Any]:
        return _heat_boundary("AirBoundary", "convection", self.start, self.end, self.arc_angle, self.air_temperature,
                              self.variation, exchange=self.exchange, emissivity=self.emissivity)

HeatCondition = TemperatureBoundary | HeatFluxBoundary | AirBoundary

@_strict
@dataclasses.dataclass(frozen=True)
class VolumeHeatSource:
    """Heat given to a cluster.

    Attributes
    ----------
    cluster : int
        Its number.
    power : float
        [W/m3], negative: heat taken.
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        Of the power.
    """

    cluster: int
    power: float
    variation: TimeVariation | None = None

    def _raw(self) -> dict[str, Any]:
        return {"kind": "volume", "cluster": int(self.cluster) - 1, "power": float(self.power),
                "variation": _variation(self.variation, "VolumeHeatSource")}

@_strict
@dataclasses.dataclass(frozen=True)
class LineHeatSource:
    """Heat given along a segment on edges of the mesh: a wall of cables or of probes in plane strain, a
    probe on the axis in axisymmetry.

    Attributes
    ----------
    start, end : (float, float)
        Its ends [m].
    power : float
        Per metre of the segment [W/m] (plane strain: per metre out of plane too), negative: heat taken.
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        Of the power.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    power: float
    variation: TimeVariation | None = None

    def _raw(self) -> dict[str, Any]:
        a, b = _segment("LineHeatSource", self.start, self.end)
        return {"kind": "line", "a": a, "b": b, "power": float(self.power),
                "variation": _variation(self.variation, "LineHeatSource")}

@_strict
@dataclasses.dataclass(frozen=True)
class PointHeatSource:
    """Heat given at a point of the soil: a cable or a probe across the plane, a point on the axis in
    axisymmetry.

    Attributes
    ----------
    point : (float, float)
        [m].
    power : float
        [W per metre out of plane], [W] in axisymmetry; negative: heat taken.
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        Of the power.
    """

    point: tuple[float, float]
    power: float
    variation: TimeVariation | None = None

    def _raw(self) -> dict[str, Any]:
        x, y = self.point
        return {"kind": "point", "a": (float(x), float(y)), "power": float(self.power),
                "variation": _variation(self.variation, "PointHeatSource")}

HeatSource = VolumeHeatSource | LineHeatSource | PointHeatSource

@_strict
@dataclasses.dataclass(frozen=True)
class ContactConductance:
    """A thermal resistance between the two faces of the interfaces along a geometry line. A line with interfaces left out of the calculation's ``contacts`` has none: its two
    faces share their temperature.

    Attributes
    ----------
    line : GeometryLine
        A line of the mesh's geometry carrying interfaces.
    conductance : float
        h [W/m2/K], >= 0 (0: insulating): the flux from the left face to the right one is
        h (T_left - T_right).
    """

    line: GeometryLine
    conductance: float

    def __post_init__(self) -> None:
        _not_negative("ContactConductance", conductance=self.conductance)

@_strict
@dataclasses.dataclass(frozen=True)
class HeatExchanger:
    """A pipe in the ground, its fluid exchanging heat with the soil (energy piles, walls and slabs):
    C dT_f/dt + G dT_f/ds = H (T - T_f) along the pipe, from the inlet where T_f is given.

    Attributes
    ----------
    path : sequence of (float, float)
        The pipe from its inlet to its outlet, on edges of the mesh [m].
    inlet_temperature : float
        [degrees C].
    heat_flow : float
        G [W/K], > 0: the mass flow of the fluid [kg/s] by its specific heat [J/kg/K].
    conductance : float
        H from the fluid to the soil per metre of pipe [W/m/K], > 0.
    heat_content : float
        C per metre of pipe [J/m/K], >= 0 (0: the fluid follows at once).
    spacing : float
        Between two pipes out of plane [m], > 0; without effect in axisymmetry, where the pipe is single.
    variation : LinearVariation, HarmonicVariation, TableVariation or None
        Of the inlet temperature.
    """

    path: Sequence[tuple[float, float]]
    inlet_temperature: float
    heat_flow: float
    conductance: float
    heat_content: float = 0.0
    spacing: float = 1.0
    variation: TimeVariation | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", tuple((float(x), float(y)) for x, y in self.path))
        if len(self.path) < 2:
            raise ModelError("HeatExchanger: path needs at least two points")
        _positive("HeatExchanger", heat_flow=self.heat_flow, conductance=self.conductance, spacing=self.spacing)
        _not_negative("HeatExchanger", heat_content=self.heat_content)

    def _raw(self) -> dict[str, Any]:
        return {"path": list(self.path), "inlet": float(self.inlet_temperature), "heat_flow": float(self.heat_flow),
                "conductance": float(self.conductance), "heat_content": float(self.heat_content),
                "spacing": float(self.spacing), "variation": _variation(self.variation, "HeatExchanger")}

@_strict
@dataclasses.dataclass(frozen=True)
class GeothermalGradient:
    """Initial temperatures that grow with the depth:
    T = surface_temperature + gradient (surface - y).

    Attributes
    ----------
    surface_temperature : float
        [degrees C].
    surface : float
        The level y of the surface [m].
    gradient : float
        [K/m], positive downwards; commonly 0.02 to 0.03.
    """

    surface_temperature: float
    surface: float
    gradient: float = 0.03

    def __post_init__(self) -> None:
        _finite("GeothermalGradient", {"surface_temperature": self.surface_temperature, "surface": self.surface,
                                       "gradient": self.gradient})

    def at(self, y: npt.ArrayLike) -> FloatArray:
        """The temperature at the levels y [degrees C]."""
        levels = np.asarray(y, dtype=np.float64)
        return np.asarray(self.surface_temperature + self.gradient * (self.surface - levels), dtype=np.float64)

@_strict
@dataclasses.dataclass(frozen=True)
class HeatOptions:
    """The time integration and the iterations of a heat calculation.

    Attributes
    ----------
    theta : float
        In [0.5, 1] (1: implicit, default; 0.5: Crank-Nicolson).
    stabilized : bool
        The streamline-upwind stabilisation (SUPG) where the element Peclet number exceeds 1 (default);
        False: Galerkin.
    tolerance : float
        The largest correction of a temperature at the end of the iterations [K], > 0.
    max_iterations : int
        > 0.
    startup_steps : int
        With theta < 1, the first step taken as this many implicit sub-steps, which damp the jump of a
        prescribed temperature or flux at the start (0: none).
    """

    theta: float = 1.0
    stabilized: bool = True
    tolerance: float = 1e-6
    max_iterations: int = 50
    startup_steps: int = 0

    def __post_init__(self) -> None:
        if not 0.5 <= self.theta <= 1:
            raise ModelError(f"HeatOptions: theta must lie in [0.5, 1], got {self.theta}")
        _positive("HeatOptions", tolerance=self.tolerance, max_iterations=self.max_iterations)
        _not_negative("HeatOptions", startup_steps=self.startup_steps)

    def _raw(self) -> dict[str, Any]:
        return {"theta": float(self.theta), "stabilized": bool(self.stabilized), "tolerance": float(self.tolerance),
                "max_iterations": int(self.max_iterations), "startup_steps": int(self.startup_steps)}

class HeatPoints(NamedTuple):
    """The state at the stress points of the active elements.

    Attributes
    ----------
    element : ndarray of int
        The element of each point.
    x, y : ndarray
        [m].
    temperature : ndarray
        [degrees C].
    ice_saturation : ndarray
        S_i [-].
    qx, qy : ndarray
        The conductive heat flux -lambda_eff grad T [W/m2].
    peclet : ndarray
        The Peclet number of the element at the point: rho_w c_w |q| h / (2 lambda_eff).
    """

    element: IntArray
    x: FloatArray
    y: FloatArray
    temperature: FloatArray
    ice_saturation: FloatArray
    qx: FloatArray
    qy: FloatArray
    peclet: FloatArray

class HeatExchangerResult(NamedTuple):
    """The fluid of a :class:`HeatExchanger`.

    Attributes
    ----------
    x, y : ndarray
        Along the pipe, from the inlet to the outlet [m].
    temperature : ndarray
        Of the fluid [degrees C].
    extracted : float
        The heat the fluid takes from the ground [W per pipe]; negative: it heats the ground.
    """

    x: FloatArray
    y: FloatArray
    temperature: FloatArray
    extracted: float

    @property
    def outlet_temperature(self) -> float:
        """The temperature of the fluid at the end of the pipe [degrees C]."""
        return float(self.temperature[-1])

@dataclasses.dataclass(frozen=True)
class HeatResult:
    """A steady state or a time of a heat calculation.

    Attributes
    ----------
    time : float
        [s]; 0 for a steady state.
    temperature : ndarray
        Per node [degrees C].
    outflow : ndarray
        The conductive heat leaving the soil by its boundary at each node, over the step [W per metre,
        per radian in axisymmetry].
    stored : float
        The heat stored by the soil, its water and its ice over the step [J per metre or radian].
    exchangers : tuple of HeatExchangerResult
        One per heat exchanger of the calculation.
    iterations : int
    """

    time: float
    temperature: FloatArray
    outflow: FloatArray
    stored: float
    exchangers: tuple[HeatExchangerResult, ...]
    iterations: int
    _transfer: HeatTransfer = dataclasses.field(repr=False, compare=False)

    def boundary_outflow(self, start: tuple[float, float], end: tuple[float, float], arc_angle: float = 0.0) -> float:
        """The conductive heat leaving the soil through the nodes on a segment or an arc [W per metre or radian]."""
        a, b = _segment("HeatResult.boundary_outflow", start, end)
        try:
            return float(_grain.geo_flow_boundary_outflow(self._transfer.ground._raw(), self.outflow.tolist(), a, b,
                                                          _arc_angle(arc_angle, "boundary_outflow")))
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None

    def points(self) -> HeatPoints:
        """The temperature, the ice, the conductive flux and the Peclet number at the stress points."""
        try:
            raw = _grain.geo_heat_points(self._transfer._raw(), self.temperature.tolist())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        a = {k: np.asarray(v, dtype=np.int64 if k == "element" else np.float64) for k, v in raw.items()}
        return HeatPoints(a["element"], a["x"], a["y"], a["T"], a["ice"], a["qx"], a["qy"], a["peclet"])

def _check_conditions(owner: HeatTransfer | SteadyTemperature | TransientTemperature) -> None:
    """The conditions, sources, contacts and exchangers of a calculation as tuples of their types."""
    for name, kinds in (("conditions", (TemperatureBoundary, HeatFluxBoundary, AirBoundary)),
                        ("sources", (VolumeHeatSource, LineHeatSource, PointHeatSource)),
                        ("contacts", (ContactConductance,)), ("exchangers", (HeatExchanger,))):
        items = tuple(getattr(owner, name))
        object.__setattr__(owner, name, items)
        if not all(isinstance(c, kinds) for c in items):
            raise ModelError(f"{type(owner).__name__}: {name} holds {', '.join(k.__name__ for k in kinds)} objects")

def _conditions_raw(owner: HeatTransfer | SteadyTemperature | TransientTemperature, mesh: Mesh) -> dict[str, Any]:
    return {"boundaries": [c._raw() for c in owner.conditions], "sources": [s._raw() for s in owner.sources],
            "interfaces": [(mesh._line_index(c.line, "ContactConductance"), float(c.conductance)) for c in owner.contacts],
            "exchangers": [e._raw() for e in owner.exchangers]}

def _exchangers(raw: Sequence[Mapping[str, Any]]) -> tuple[HeatExchangerResult, ...]:
    out = []
    for e in raw:
        x = np.asarray(e["x"], dtype=np.float64)
        out.append(HeatExchangerResult(x[:, 0], x[:, 1], np.asarray(e["T"], dtype=np.float64), float(e["extracted"])))
    return tuple(out)

@_strict
@dataclasses.dataclass(frozen=True)
class HeatTransfer:
    """Heat transfer in the ground: steady or transient, by conduction
    and by the flow of the groundwater, with freezing.

    Attributes
    ----------
    ground : GroundwaterFlow
        Its mesh, its active clusters, their porosities and their saturation curves.
    materials : mapping of cluster number to ThermalMaterial
        One per active cluster of the ground.
    conditions : sequence of TemperatureBoundary, HeatFluxBoundary or AirBoundary
        A boundary edge without condition is insulating (the water that leaves takes its heat with it).
    flow_state : FlowResult or None
        A state of the ground's flow, held in time: its Darcy flux carries heat and its pressures give
        the saturation. None: no flow, a saturated soil.
    sources : sequence of VolumeHeatSource, LineHeatSource or PointHeatSource
    contacts : sequence of ContactConductance
    exchangers : sequence of HeatExchanger
    water : ConstantWater or None
        None: the properties of the water at each temperature (:func:`water_properties`).
    ice : Ice

    Examples
    --------
    A wall of 2 m, 20 degrees C inside and an air at 0 degrees C outside (h = 10 W/m2/K):

    >>> from grain import geo, geo_thermal as gt
    >>> mesh = geo.mesh_layered_rectangle((0, 2), (0, 1), element_size=0.5)
    >>> ground = geo.GroundwaterFlow(mesh, {1: geo.FlowMaterial(k_x=1e-6, porosity=0.4)})
    >>> heat = gt.HeatTransfer(ground, {1: gt.ThermalMaterial(conductivity=3.0, specific_heat=800.0)},
    ...                        [gt.TemperatureBoundary((0, 0), (0, 1), 20.0),
    ...                         gt.AirBoundary((2, 0), (2, 1), 0.0, exchange=10.0)], water=gt.ConstantWater())
    >>> q = heat.steady().boundary_outflow((2, 0), (2, 1))
    >>> round(q, 6), round(20 / (2 / 2.04 + 1 / 10), 6)  # the resistances in series
    (18.511797, 18.511797)
    """

    ground: GroundwaterFlow
    materials: Mapping[int, ThermalMaterial]
    conditions: Sequence[HeatCondition] = ()
    flow_state: FlowResult | None = None
    sources: Sequence[HeatSource] = ()
    contacts: Sequence[ContactConductance] = ()
    exchangers: Sequence[HeatExchanger] = ()
    water: ConstantWater | None = None
    ice: Ice = Ice()

    def __post_init__(self) -> None:
        object.__setattr__(self, "materials", dict(self.materials))
        _check_conditions(self)
        if set(self.materials) != set(self.ground.materials):
            raise ModelError("HeatTransfer: one ThermalMaterial per active cluster of the ground, "
                             f"clusters {sorted(self.ground.materials)}")
        if not all(isinstance(m, ThermalMaterial) for m in self.materials.values()):
            raise ModelError("HeatTransfer: materials holds ThermalMaterial objects")

    def _raw(self) -> dict[str, Any]:
        """The problem of the extension, its materials one per (flow, thermal) pair."""
        flow = self.ground._raw()
        pairs = list(dict.fromkeys((self.ground.materials[c], self.materials[c]) for c in sorted(self.materials)))
        flow["materials"] = [f._raw() for f, _ in pairs]
        flow["cluster_material"] = [pairs.index((self.ground.materials[c + 1], self.materials[c + 1]))
                                    if c + 1 in self.materials else -1 for c in range(self.ground.mesh.cluster_count)]
        return {"flow": flow, "p_w": [] if self.flow_state is None else self.flow_state.p_w.tolist(),
                "materials": [t._raw() for _, t in pairs], "water": None if self.water is None else self.water._raw(),
                "ice": self.ice._raw(), **_conditions_raw(self, self.ground.mesh)}

    def _result(self, raw: Mapping[str, Any]) -> HeatResult:
        return HeatResult(float(raw["time"]), np.asarray(raw["T"], dtype=np.float64),
                          np.asarray(raw["outflow"], dtype=np.float64), float(raw["stored"]), _exchangers(raw["exchangers"]),
                          int(raw["iterations"]), self)

    def _nodal(self, initial: float | npt.ArrayLike | GeothermalGradient | HeatResult) -> list[float]:
        nodes = self.ground.mesh.nodes
        if isinstance(initial, GeothermalGradient):
            values = initial.at(nodes[:, 1])
        elif isinstance(initial, HeatResult):
            values = initial.temperature
        else:
            values = np.asarray(initial, dtype=np.float64)
            if values.ndim == 0:
                values = np.full(len(nodes), float(values))
        if values.shape != (len(nodes),):
            raise ModelError(f"HeatTransfer: one initial temperature per node ({len(nodes)}), got {values.shape}")
        return [float(v) for v in values]

    def steady(self, *, options: HeatOptions | None = None,
               start: float | npt.ArrayLike | GeothermalGradient | HeatResult = 0.0) -> HeatResult:
        """The steady state; ``start`` the temperatures the iterations start from (they matter with
        freezing or a water that follows its temperature).

        Raises
        ------
        grain.ModelError
            An invalid value or place, or no temperature to hold the problem (prescribed, air or fluid).
        """
        try:
            raw = _grain.geo_heat_steady(self._raw(), (options or HeatOptions())._raw(), self._nodal(start))
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        return self._result(raw)

    def transient(self, initial: float | npt.ArrayLike | GeothermalGradient | HeatResult, times: Sequence[float], *,
                  options: HeatOptions | None = None) -> tuple[HeatResult, ...]:
        """The temperatures from ``initial`` at times[0] through the increasing times [s].

        Parameters
        ----------
        initial : float, array_like, GeothermalGradient or HeatResult
            A uniform temperature, one per node, a gradient with the depth, or a former state.
        times : sequence of float
            [s].
        options : HeatOptions, optional

        Returns
        -------
        tuple of HeatResult
            One per time after the first.
        """
        try:
            raw = _grain.geo_heat_transient(self._raw(), self._nodal(initial), [float(t) for t in times],
                                            (options or HeatOptions())._raw())
        except (ValueError, RuntimeError) as e:
            raise _from_extension(e) from None
        return tuple(self._result(r) for r in raw)

@_strict
@dataclasses.dataclass(frozen=True)
class SteadyTemperature:
    """The temperatures of a phase: the steady state of its conditions.

    For an initial, plastic or thermal phase (``grain.geo.Phase.temperature``). The heat goes with the
    water of the phase: its groundwater flow, the slope of its phreatic level, or the pressures that a
    fully coupled phase left; no water without either.

    Attributes
    ----------
    conditions : sequence of TemperatureBoundary, HeatFluxBoundary or AirBoundary
        A boundary edge without condition is insulating.
    sources : sequence of VolumeHeatSource, LineHeatSource or PointHeatSource
    contacts : sequence of ContactConductance
    exchangers : sequence of HeatExchanger
    options : HeatOptions
    unplaced_soil : GeothermalGradient
        Initial phase: the temperatures at the clusters not placed yet, which they have when they are
        (default: 10 degrees C everywhere).

    Examples
    --------
    A column held laterally, 10 degrees C at its base and 30 at its top: it rises by
    alpha (1 + nu) / (1 - nu) times the integral of the change of temperature.

    >>> from grain import geo, geo_thermal as gt
    >>> grains = gt.ThermalMaterial(conductivity=3.0, specific_heat=800.0, expansion=1e-5)
    >>> sand = geo.SoilMaterial("sable", model="linear_elastic", E=20e6, nu=0.25, thermal=grains)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 2), element_size=0.5)
    >>> start = geo.Phase("initiale", kind="gravity_loading", soil={1: sand}, temperature=gt.GeothermalGradient(10, 2, 0))
    >>> hot = geo.Phase("chauffage", parent=start, soil={1: sand}, reset_displacements=True,
    ...                 temperature=gt.SteadyTemperature([gt.TemperatureBoundary((0, 0), (1, 0), 10.0),
    ...                                                   gt.TemperatureBoundary((0, 2), (1, 2), 30.0)]))
    >>> r = geo.run(geo.Project("colonne", mesh=mesh, phases=[start, hot]))[hot]
    >>> rise = 1e-5 * 1.25 / 0.75 * 20  # the mean change, 10 K, over 2 m
    >>> round(float(r.displacement[:, 1].max()) / rise, 3)
    1.0
    """

    conditions: Sequence[HeatCondition] = ()
    sources: Sequence[HeatSource] = ()
    contacts: Sequence[ContactConductance] = ()
    exchangers: Sequence[HeatExchanger] = ()
    options: HeatOptions = HeatOptions()
    unplaced_soil: GeothermalGradient = GeothermalGradient(10.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        _check_conditions(self)
        if not isinstance(self.unplaced_soil, GeothermalGradient):
            raise ModelError(f"SteadyTemperature: unplaced_soil is a GeothermalGradient, got {self.unplaced_soil!r}")

@_strict
@dataclasses.dataclass(frozen=True)
class TransientTemperature:
    """The temperatures of a phase calculated in time from those of its parent.

    In a thermal phase, alone, over ``duration``; in a fully coupled phase, with the flow and
    the deformations, over the time of its ``flow_deformation``: at each time step the
    temperatures, then the displacements and the pressures, until the temperatures no longer change.

    Attributes
    ----------
    conditions : sequence of TemperatureBoundary, HeatFluxBoundary or AirBoundary
        Their variations count the time from the start of the phase.
    sources : sequence of VolumeHeatSource, LineHeatSource or PointHeatSource
    contacts : sequence of ContactConductance
    exchangers : sequence of HeatExchanger
        Their fluid starts at the temperature of the soil.
    options : HeatOptions
    duration : float or None
        Of a thermal phase [s], > 0; None in a fully coupled one.
    steps : int
        The equal time steps of a thermal phase, > 0.
    coupling_tolerance : float
        Fully coupled phase: the largest change of a temperature at the end of the iterations of a step [K].

    Examples
    --------
    >>> import math
    >>> from grain import geo, geo_thermal as gt
    >>> grains = gt.ThermalMaterial(conductivity=3.0, specific_heat=800.0, density=2650.0)
    >>> dry = geo.SoilMaterial("sable", model="linear_elastic", E=20e6, porosity=0.4, thermal=grains)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 6), element_size=0.25)
    >>> start = geo.Phase("initiale", kind="k0_procedure", soil={1: dry}, temperature=gt.GeothermalGradient(10, 6, 0))
    >>> day = 86400.0
    >>> warm = geo.Phase("cinq jours", kind="thermal", parent=start, temperature=gt.TransientTemperature(
    ...     [gt.TemperatureBoundary((0, 6), (1, 6), 25.0)], duration=5 * day,
    ...     options=gt.HeatOptions(theta=0.5, startup_steps=4)))
    >>> r = geo.run(geo.Project("sol", mesh=mesh, phases=[start, warm]))[warm]
    >>> a = 0.6 * 3 / (0.6 * 2650 * 800)  # lambda / (rho c)
    >>> at_half_metre = float(r.temperatures.temperature[mesh.nodes[:, 1] == 5.5].mean())
    >>> abs(at_half_metre - (10 + 15 * math.erfc(0.5 / 2 / math.sqrt(a * 5 * day)))) < 0.05
    True
    """

    conditions: Sequence[HeatCondition] = ()
    sources: Sequence[HeatSource] = ()
    contacts: Sequence[ContactConductance] = ()
    exchangers: Sequence[HeatExchanger] = ()
    options: HeatOptions = HeatOptions()
    duration: float | None = None
    steps: int = 50
    coupling_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        _check_conditions(self)
        _positive("TransientTemperature", steps=self.steps, coupling_tolerance=self.coupling_tolerance)
        if self.duration is not None:
            _positive("TransientTemperature", duration=self.duration)

PhaseTemperature = GeothermalGradient | SteadyTemperature | TransientTemperature

def _gradient_raw(g: GeothermalGradient) -> dict[str, Any]:
    return {"surface_temperature": float(g.surface_temperature), "surface": float(g.surface), "gradient": float(g.gradient)}

def _control_raw(t: PhaseTemperature, mesh: Mesh) -> dict[str, Any]:
    """The thermal control of a phase of the extension."""
    if isinstance(t, GeothermalGradient):
        return {"kind": "gradient", **_gradient_raw(t)}
    common = {**_conditions_raw(t, mesh), "options": t.options._raw()}
    if isinstance(t, SteadyTemperature):
        return {"kind": "steady", **_gradient_raw(t.unplaced_soil), **common}
    return {"kind": "transient", **common, "time_interval": float(t.duration or 0.0), "time_steps": int(t.steps),
            "coupling_tolerance": float(t.coupling_tolerance)}

class HeatStep(NamedTuple):
    """A step of a transient calculation in a phase.

    Attributes
    ----------
    time : float
        Since the start of the phase [s].
    stored : float
        The heat stored over the step [J per metre, per radian in axisymmetry].
    outlet_temperature : ndarray
        Of the fluid of each heat exchanger [degrees C].
    extracted : ndarray
        The heat each exchanger takes from the ground [W per pipe].
    """

    time: float
    stored: float
    outlet_temperature: FloatArray
    extracted: FloatArray

@dataclasses.dataclass(frozen=True)
class PhaseTemperatures:
    """The temperatures at the end of a phase (``grain.geo.PhaseResults.temperatures``).

    Attributes
    ----------
    temperature : ndarray
        Per node of the mesh [degrees C]; a node without active soil keeps its last temperature.
    outflow : ndarray
        Steady and transient calculations: the conductive heat leaving the soil by its boundary at each
        node [W per metre or radian]; other phases: empty.
    exchangers : tuple of HeatExchangerResult
        One per heat exchanger of the phase.
    history : tuple of HeatStep
        Transient calculations: one per step.
    """

    temperature: FloatArray
    outflow: FloatArray
    exchangers: tuple[HeatExchangerResult, ...]
    history: tuple[HeatStep, ...]

    @classmethod
    def _of(cls, raw: Mapping[str, Any]) -> PhaseTemperatures:
        def array(v: Any) -> FloatArray:
            return np.asarray(v, dtype=np.float64)

        return cls(array(raw["T"]), array(raw["outflow"]), _exchangers(raw["exchangers"]),
                   tuple(HeatStep(float(t), float(stored), array(out), array(q)) for t, stored, out, q in raw["history"]))
