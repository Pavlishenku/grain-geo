"""Monopiles under a lateral load, the one-dimensional model.

A :class:`Monopile` is a Timoshenko beam, its :class:`Pile`, held by the reactions of the soil
:class:`Layer`: a distributed load p against the lateral displacement v, a distributed moment m against
the rotation psi of the section, a horizontal force H_B and a moment M_B at the base. The reactions of a
layer are

- the published PISA curves: :func:`cowden_till` (stiff till), :func:`bothkennar_clay` (soft clay),
  :func:`dunkirk_sand`, or :class:`PisaCurves` built from one's own :class:`DepthFunction`;
- the p-y curves of :class:`ApiSand` (API RP 2GEO) and :class:`MatlockClay`, along the shaft only.

z is counted downwards from the ground surface; the head, where H and M act, is at z = -h. SI units.

Examples
--------
The pile C1 of Byrne et al. (2020) in a homogeneous till, pushed until the ground level has moved by a
tenth of the diameter:

>>> from grain import monopile
>>> till = monopile.Layer("till", submerged_weight=11.4e3, curves=monopile.cowden_till(),
...                       s_u=[(0, 60e3), (60, 280e3)], G_0=[(0, 0.0), (60, 590e6)])
>>> pile = monopile.Pile(D=10.0, L=20.0, h=50.0, wall=0.091, E=200e9)
>>> model = monopile.Monopile(pile, [till])
>>> state = model.pushover([1.0])[0]
>>> round(state.H / 1e6, 1)
9.4
>>> state.largest_moment.z > 0
True
"""

from __future__ import annotations

import dataclasses
import enum
import pathlib
from collections.abc import Callable, Sequence
from typing import Any

from grain import _grain
from grain.errors import ModelError, _from_extension
from grain.params import _strict

__all__ = ["Over", "Normalisation", "DepthFunction", "ConicFunctions", "PisaCurves", "cowden_till", "bothkennar_clay",
           "dunkirk_sand", "ApiSand", "MatlockClay", "Layer", "Pile", "Monopile", "Section", "State", "Component",
           "SoilPoint", "TowerSegment", "WindTurbine", "Support", "Mode"]

Profile = float | Sequence[tuple[float, float]]

def _engine(function: Callable[..., Any], *arguments: Any) -> Any:
    try:
        return function(*arguments)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None

def _points(value: Profile) -> list[tuple[float, float]]:
    if isinstance(value, (int, float)):
        return [(0.0, float(value))]
    return [(float(z), float(v)) for z, v in value]

class Over(enum.Enum):
    """The length that divides the depth in a :class:`DepthFunction`.

    Attributes
    ----------
    DIAMETER
        z / D; L / D for the base.
    LENGTH
        z / L.
    """

    DIAMETER = "diameter"
    LENGTH = "length"

class Normalisation(enum.Enum):
    """What the PISA curves are normalised by: s_u in a clay, sigma'_v0 in a sand.

    Attributes
    ----------
    UNDRAINED_STRENGTH
        s_u, for a clay.
    VERTICAL_STRESS
        sigma'_v0, for a sand.
    """

    UNDRAINED_STRENGTH = "undrained_strength"
    VERTICAL_STRESS = "vertical_stress"

@_strict
@dataclasses.dataclass(frozen=True)
class DepthFunction:
    """A parameter of a PISA curve against the depth: c + s r + a exp(b r), r = z / D or z / L.

    Attributes
    ----------
    constant, slope : float
        c and s [-].
    amplitude, rate : float
        a and b [-]; none by default.
    over : Over
        r = z / D (default) or z / L. The curves of the base take z = L.

    Examples
    --------
    >>> from grain import monopile
    >>> monopile.DepthFunction(10.6, -1.65).slope
    -1.65
    """

    constant: float
    slope: float = 0.0
    amplitude: float = 0.0
    rate: float = 0.0
    over: Over = Over.DIAMETER

    def _raw(self) -> dict[str, Any]:
        return {"constant": self.constant, "slope": self.slope, "amplitude": self.amplitude, "rate": self.rate,
                "over_length": self.over is Over.LENGTH}

    @classmethod
    def _of(cls, raw: dict[str, Any]) -> DepthFunction:
        over = Over.LENGTH if raw["over_length"] else Over.DIAMETER
        return cls(raw["constant"], raw["slope"], raw["amplitude"], raw["rate"], over)

@_strict
@dataclasses.dataclass(frozen=True)
class ConicFunctions:
    """The four parameters of a conic curve against the depth.

    Attributes
    ----------
    k : DepthFunction
        Initial slope of the normalised curve.
    n : DepthFunction
        Curvature, between 0 (bilinear) and 1 (straight).
    y_u : DepthFunction
        Ultimate normalised reaction.
    x_u : DepthFunction or None
        Normalised displacement or rotation where it is reached; None: y_u / k.

    Examples
    --------
    >>> from grain.monopile import ConicFunctions, DepthFunction
    >>> bilinear = ConicFunctions(k=DepthFunction(1.42), n=DepthFunction(0.0), y_u=DepthFunction(0.29))
    >>> bilinear.x_u is None
    True
    """

    k: DepthFunction
    n: DepthFunction
    y_u: DepthFunction
    x_u: DepthFunction | None = None

    def _raw(self) -> dict[str, Any]:
        return {"k": self.k._raw(), "n": self.n._raw(), "y_u": self.y_u._raw(), "x_u": self.x_u._raw() if self.x_u else None}

    @classmethod
    def _of(cls, raw: dict[str, Any]) -> ConicFunctions:
        of = DepthFunction._of
        return cls(of(raw["k"]), of(raw["n"]), of(raw["y_u"]), of(raw["x_u"]) if raw["x_u"] else None)

@_strict
@dataclasses.dataclass(frozen=True)
class PisaCurves:
    """The four reactions of a soil by conic functions.

    With r = s_u or sigma'_v0: p / (r D) against v G_0 / (r D), m / (r D^2) (clay) or m / (\\|p\\| D) (sand)
    against psi G_0 / r, H_B / (r D^2) and M_B / (r D^3) against the same variables.

    Attributes
    ----------
    p, m, H_B, M_B : ConicFunctions
        The normalised curves.
    normalisation : Normalisation
        ``UNDRAINED_STRENGTH`` for a clay (default), ``VERTICAL_STRESS`` for a sand.

    Examples
    --------
    The till of Cowden, its distributed moment left out of account by a tiny stiffness:

    >>> import dataclasses
    >>> from grain.monopile import ConicFunctions, DepthFunction, cowden_till
    >>> none = ConicFunctions(k=DepthFunction(1e-9), n=DepthFunction(0.0), y_u=DepthFunction(1.0))
    >>> dataclasses.replace(cowden_till(), m=none).p.k.constant
    10.6
    """

    p: ConicFunctions
    m: ConicFunctions
    H_B: ConicFunctions  # noqa: N815
    M_B: ConicFunctions  # noqa: N815
    normalisation: Normalisation = Normalisation.UNDRAINED_STRENGTH

    def _raw(self) -> dict[str, Any]:
        return {"kind": "pisa", "by_vertical_stress": self.normalisation is Normalisation.VERTICAL_STRESS,
                "p": self.p._raw(), "m": self.m._raw(), "H_B": self.H_B._raw(), "M_B": self.M_B._raw()}

    @classmethod
    def _of(cls, raw: dict[str, Any]) -> PisaCurves:
        of = ConicFunctions._of
        by = Normalisation.VERTICAL_STRESS if raw["by_vertical_stress"] else Normalisation.UNDRAINED_STRENGTH
        return cls(of(raw["p"]), of(raw["m"]), of(raw["H_B"]), of(raw["M_B"]), by)

def cowden_till() -> PisaCurves:
    """The curves calibrated in the glacial till of Cowden, a stiff clay.

    Returns
    -------
    PisaCurves
        To be used with s_u in triaxial compression and G_0, for 2 <= L / D <= 6.

    References
    ----------
    Byrne et al. (2020), Geotechnique 70(11), 1030-1047; Burd et al. (2020), Geotechnique 70(11), 1067-1082,
    table 12. Examples
    --------
    >>> from grain import monopile
    >>> monopile.cowden_till().p.x_u.constant
    241.4
    """
    return PisaCurves._of(_grain.monopile_cowden_till_curves())

def bothkennar_clay() -> PisaCurves:
    """The curves calibrated in the soft clay of Bothkennar.

    Returns
    -------
    PisaCurves
        To be used with s_u in triaxial compression and G_0, for 2 <= L / D <= 6.

    References
    ----------
    Burd et al. (2020), Geotechnique 70(11), 1067-1082, table 12. Examples
    --------
    >>> from grain import monopile
    >>> monopile.bothkennar_clay().p.x_u.constant
    173.8
    """
    return PisaCurves._of(_grain.monopile_bothkennar_clay_curves())

def dunkirk_sand(relative_density: float) -> PisaCurves:
    """The curves of the general model of the sand of Dunkirk.

    Parameters
    ----------
    relative_density : float
        D_R [-], from 0.45 to 0.9, the range of the calibration.

    Returns
    -------
    PisaCurves
        To be used with G_0, for 2 <= L / D <= 6.

    References
    ----------
    Burd et al. (2020), Geotechnique 70(11), 1067-1082, table 12. Examples
    --------
    >>> from grain import monopile
    >>> round(monopile.dunkirk_sand(0.75).p.x_u.constant, 2)
    77.02
    """
    curves: PisaCurves = PisaCurves._of(_engine(_grain.monopile_dunkirk_sand_curves, relative_density))
    return curves

@_strict
@dataclasses.dataclass(frozen=True)
class ApiSand:
    """The p-y curves of a sand after API RP 2GEO.

    p = A p_u tanh(k z y / (A p_u)), A = max(3 - 0.8 z / D, 0.9) or 0.9 under cyclic loading.

    Attributes
    ----------
    phi : float
        Friction angle [degree], from 20 to 45.
    k : float or None
        Gradient of the initial modulus [Pa/m]; None: that of the standard for a submerged sand.
    cyclic : bool
        The reduced curves of a cyclic loading.

    Examples
    --------
    >>> from grain import monopile
    >>> monopile.ApiSand(35.0).cyclic
    False
    """

    phi: float
    k: float | None = None
    cyclic: bool = False

    def _raw(self) -> dict[str, Any]:
        return {"kind": "api_sand", "phi": self.phi, "k": self.k, "cyclic": self.cyclic}

@_strict
@dataclasses.dataclass(frozen=True)
class MatlockClay:
    """The static p-y curves of a soft clay after Matlock (1970).

    p / p_u = (y / y_50)^(1/3) / 2 up to 8 y_50, y_50 = 2.5 eps_50 D.

    Attributes
    ----------
    eps_50 : float
        Strain at half the strength in an undrained triaxial test [-].
    J : float
        0.5 in a soft clay, 0.25 in a stiffer one.

    Examples
    --------
    >>> from grain import monopile
    >>> monopile.MatlockClay(eps_50=0.02).J
    0.5
    """

    eps_50: float = 0.01
    J: float = 0.5

    def _raw(self) -> dict[str, Any]:
        return {"kind": "matlock", "eps_50": self.eps_50, "J": self.J}

@dataclasses.dataclass(frozen=True)
class Layer:
    """A soil layer, down to the top of the next one.

    Attributes
    ----------
    name : str
    submerged_weight : float
        gamma' [N/m3].
    curves : PisaCurves, ApiSand or MatlockClay
        The reactions of the soil.
    top : float
        Depth of its top [m]; 0 for the first layer.
    s_u, G_0 : float, sequence of (z, value) or None
        Undrained strength (clays) and small strain shear modulus (PISA curves) [Pa]: a value, or a profile
        whose depths are counted from the ground surface.

    Examples
    --------
    >>> from grain import monopile
    >>> monopile.Layer("sand", 10e3, monopile.ApiSand(34.0), top=4.0).top
    4.0
    """

    name: str
    submerged_weight: float
    curves: PisaCurves | ApiSand | MatlockClay
    top: float = 0.0
    s_u: Profile | None = None
    G_0: Profile | None = None

    def _raw(self) -> dict[str, Any]:
        return {"name": self.name, "top": float(self.top), "submerged_weight": float(self.submerged_weight),
                "curves": self.curves._raw(), "s_u": [] if self.s_u is None else _points(self.s_u),
                "G_0": [] if self.G_0 is None else _points(self.G_0)}

@dataclasses.dataclass(frozen=True)
class Pile:
    """The tube, from the head to the base.

    Attributes
    ----------
    D : float
        Diameter of the mid-surface of the wall [m].
    L : float
        Embedded length [m].
    h : float
        Height of the head above the ground surface [m], where the load acts.
    wall : float or sequence of (top, thickness)
        Thickness [m], or the depths from which each one holds, from the head (z = -h) downwards.
    E, nu : float
        Of the steel [Pa], [-].
    shear_factor : float
        kappa, 0.5 for a thin tube.

    Examples
    --------
    >>> from grain import monopile
    >>> monopile.Pile(D=8.0, L=30.0, h=40.0, wall=[(-40.0, 0.08), (5.0, 0.1)]).E
    210000000000.0
    """

    D: float
    L: float
    h: float
    wall: float | Sequence[tuple[float, float]]
    E: float = 210e9
    nu: float = 0.3
    shear_factor: float = 0.5

    def _raw(self) -> dict[str, Any]:
        wall = [(-float(self.h), float(self.wall))] if isinstance(self.wall, (int, float)) else _points(self.wall)
        return {"D": float(self.D), "L": float(self.L), "h": float(self.h), "wall": wall, "E": float(self.E),
                "nu": float(self.nu), "shear_factor": float(self.shear_factor)}

class Component(enum.Enum):
    """A reaction of the soil: p and m along the shaft, H_B and M_B at the base.

    Attributes
    ----------
    P
        The pressure along the shaft [N/m].
    M
        The distributed moment along the shaft [N·m/m].
    BASE_SHEAR
        The shear force at the base [N].
    BASE_MOMENT
        The moment at the base [N·m].
    """

    P = "p"
    M = "m"
    BASE_SHEAR = "H_B"
    BASE_MOMENT = "M_B"

@dataclasses.dataclass(frozen=True)
class Section:
    """What the pile does at a depth.

    Attributes
    ----------
    z : float
        Depth [m].
    v, psi : float
        Displacement [m] and rotation [rad], positive when the head moves along +v.
    T, M : float
        Shear force [N] and bending moment [N m].
    p, m : float
        Reactions of the soil just below z [N/m], [N].
    """

    z: float
    v: float
    psi: float
    T: float
    M: float
    p: float
    m: float

@dataclasses.dataclass(frozen=True)
class State:
    """The pile in equilibrium.

    Attributes
    ----------
    H, M : float
        The load at the head [N], [N m].
    v_head, psi_head, v_ground, psi_ground : float
        Displacement [m] and rotation [rad] of the head and of the ground level.
    H_B, M_B : float
        Reactions at the base [N], [N m].
    sections : tuple of Section
        From the head to the base.
    """

    H: float
    M: float
    v_head: float
    psi_head: float
    v_ground: float
    psi_ground: float
    H_B: float
    M_B: float
    sections: tuple[Section, ...] = dataclasses.field(repr=False)

    @property
    def largest_moment(self) -> Section:
        """The section of the largest bending moment, in absolute value."""
        return max(self.sections, key=lambda s: abs(s.M))

def _states(raw: list[dict[str, Any]]) -> list[State]:
    names = [f.name for f in dataclasses.fields(State) if f.name != "sections"]
    return [State(**{n: r[n] for n in names}, sections=tuple(Section(*s) for s in r["sections"])) for r in raw]

@dataclasses.dataclass(frozen=True)
class SoilPoint:
    """The soil at a depth.

    Attributes
    ----------
    sigma_v : float
        Initial vertical effective stress, compression positive [Pa].
    s_u, G_0 : float
        Undrained strength and small strain shear modulus [Pa], 0 where not given.
    """

    sigma_v: float
    s_u: float
    G_0: float

@dataclasses.dataclass(frozen=True)
class TowerSegment:
    """A truncated cone of the tower.

    Attributes
    ----------
    height : float
        [m].
    D_bottom, D_top : float
        Diameters of the mid-surface [m].
    t : float
        Thickness [m].
    """

    height: float
    D_bottom: float
    D_top: float
    t: float

@dataclasses.dataclass(frozen=True)
class WindTurbine:
    """What stands on the head of the pile, for the modes.

    Attributes
    ----------
    nacelle_mass : float
        Rotor and nacelle [kg].
    tower : sequence of TowerSegment
        From the head of the pile upwards.
    nacelle_inertia : float
        About the horizontal axis through the centre of mass, normal to the motion [kg m2].
    nacelle_height : float
        Height of that centre above the top of the tower [m].
    density : float
        Of the tower and of the pile [kg/m3]: raise it to count the equipment.
    E, nu : float
        Of the tower [Pa], [-].

    Examples
    --------
    >>> from grain.monopile import TowerSegment, WindTurbine
    >>> WindTurbine(350e3, [TowerSegment(80.0, 6.0, 4.0, 0.03)]).density
    7850.0
    """

    nacelle_mass: float = 0.0
    tower: Sequence[TowerSegment] = ()
    nacelle_inertia: float = 0.0
    nacelle_height: float = 0.0
    density: float = 7850.0
    E: float = 210e9
    nu: float = 0.3

    def _raw(self) -> dict[str, Any]:
        values = {f.name: float(getattr(self, f.name)) for f in dataclasses.fields(self) if f.name != "tower"}
        return {**values, "tower": [(s.height, s.D_bottom, s.D_top, s.t) for s in self.tower]}

class Support(enum.Enum):
    """What holds the pile when it vibrates.

    Attributes
    ----------
    SOIL_STIFFNESS
        The initial slope of the reaction curves.
    CLAMPED_AT_GROUND
        A clamping at z = 0.
    """

    SOIL_STIFFNESS = "soil_stiffness"
    CLAMPED_AT_GROUND = "clamped_at_ground"

@dataclasses.dataclass(frozen=True)
class Mode:
    """A mode of vibration.

    Attributes
    ----------
    frequency : float
        [Hz].
    modal_mass : float
        [kg], the largest displacement of the mode being 1.
    shape : tuple of (z, v, psi)
        From the top of the tower downwards.
    """

    frequency: float
    modal_mass: float
    shape: tuple[tuple[float, float, float], ...] = dataclasses.field(repr=False)

@dataclasses.dataclass(frozen=True)
class Monopile:
    """A pile in its soil.

    The model is checked when it is built: :class:`grain.errors.ModelError` says what does not hold together.

    Attributes
    ----------
    pile : Pile
    layers : sequence of Layer
        From the ground surface downwards; the base takes the curves of the layer it stands in.
    elements : int
        About how many elements over the embedded length.

    References
    ----------
    Byrne et al. (2020), Geotechnique 70(11), 1030-1047; Burd et al. (2020), Geotechnique 70(11), 1067-1082.

    Examples
    --------
    >>> from grain import monopile
    >>> sand = monopile.Layer("sand", 10e3, monopile.dunkirk_sand(0.75), G_0=[(0, 30e6), (30, 200e6)])
    >>> model = monopile.Monopile(monopile.Pile(D=8.0, L=28.0, h=60.0, wall=0.08), [sand])
    >>> model.warnings
    []
    """

    pile: Pile
    layers: Sequence[Layer]
    elements: int = 20

    def __post_init__(self) -> None:
        _engine(_grain.monopile_validate, self._raw())

    def _raw(self) -> dict[str, Any]:
        return {**self.pile._raw(), "elements": self.elements, "layers": [layer._raw() for layer in self.layers]}

    @property
    def warnings(self) -> list[str]:
        """What to know without a refusal: a geometry outside the calibration of the PISA curves."""
        messages: list[str] = _engine(_grain.monopile_validate, self._raw())
        return messages

    def soil(self, z: float) -> SoilPoint:
        """The soil at a depth.

        Parameters
        ----------
        z : float
            [m], >= 0.

        Returns
        -------
        SoilPoint

        Examples
        --------
        >>> from grain import monopile
        >>> sand = monopile.Layer("sand", 10e3, monopile.ApiSand(35.0))
        >>> monopile.Monopile(monopile.Pile(2.0, 20.0, 5.0, 0.03), [sand]).soil(4.0).sigma_v
        40000.0
        """
        return SoilPoint(*_engine(_grain.monopile_soil, self._raw(), z))

    def under_load(self, H: float, M: float = 0.0, *, shares: Sequence[float] = (1.0,)) -> list[State]:
        """The equilibrium under shares of a load at the head.

        Parameters
        ----------
        H, M : float
            Horizontal force [N] and moment [N m] at the head, that of H about the ground coming on top.
        shares : sequence of float
            Increasing shares of the load, > 0.

        Returns
        -------
        list of State
            One for each share.

        Raises
        ------
        grain.errors.ConvergenceError
            The soil cannot carry the load; its ``load_factor`` is the share reached.

        Examples
        --------
        >>> from grain import monopile
        >>> clay = monopile.Layer("clay", 7e3, monopile.MatlockClay(), s_u=[(0, 10e3), (30, 60e3)])
        >>> model = monopile.Monopile(monopile.Pile(2.0, 30.0, 5.0, 0.03), [clay])
        >>> half, full = model.under_load(1e6, shares=[0.5, 1.0])
        >>> full.v_ground > 2 * half.v_ground
        True
        """
        return _states(_engine(_grain.monopile_under_load, self._raw(), H, M, list(shares)))

    def pushover(self, v_ground: Sequence[float], *, moment_ratio: float = 0.0) -> list[State]:
        """The states where the ground level has moved by given displacements.

        Parameters
        ----------
        v_ground : sequence of float
            Increasing displacements [m], > 0.
        moment_ratio : float
            M / H at the head [m]: the load acts that much higher than the head.

        Returns
        -------
        list of State
            One for each displacement.

        References
        ----------
        The references take the ultimate load at v_ground = D / 10.

        Examples
        --------
        >>> from grain import monopile
        >>> sand = monopile.Layer("sand", 10e3, monopile.ApiSand(35.0))
        >>> model = monopile.Monopile(monopile.Pile(2.0, 20.0, 5.0, 0.03), [sand])
        >>> [round(s.v_ground, 3) for s in model.pushover([0.02, 0.2])]
        [0.02, 0.2]
        """
        return _states(_engine(_grain.monopile_pushover, self._raw(), 1.0, moment_ratio, list(v_ground)))

    def reaction_curve(self, component: Component, reach: float, *, z: float | None = None, points: int = 50) -> list[tuple[float, float]]:
        """The curve of a reaction, from rest.

        Parameters
        ----------
        component : Component
        reach : float
            Largest displacement [m] (P, BASE_SHEAR) or rotation [rad] (M, BASE_MOMENT).
        z : float or None
            Depth [m] of the curves of the shaft; those of the base have none.
        points : int
            >= 2.

        Returns
        -------
        list of (float, float)
            Displacement or rotation, reaction [N/m], [N] or [N m].

        Examples
        --------
        >>> from grain import monopile
        >>> sand = monopile.Layer("sand", 10e3, monopile.ApiSand(35.0))
        >>> model = monopile.Monopile(monopile.Pile(2.0, 20.0, 5.0, 0.03), [sand])
        >>> len(model.reaction_curve(monopile.Component.P, 0.1, z=5.0, points=11))
        11
        """
        of_shaft = component in (Component.P, Component.M)
        if of_shaft != (z is not None):
            raise ModelError(f"reaction_curve: z is the depth of the curves of the shaft (P, M), {component.name} "
                             + ("needs one" if of_shaft else "is at the base"))
        depth = float(self.pile.L) if z is None else z
        curve: list[tuple[float, float]] = _engine(_grain.monopile_reaction_curve, self._raw(), component.value, depth, reach, points)
        return curve

    def export_curves(self, path: str | pathlib.Path, depths: Sequence[float], *, displacement: float | None = None,
                      rotation: float = 0.1, points: int = 50) -> None:
        """Writes the reaction curves as a CSV table (separator ";", SI units).

        The columns are the component, the depth, the displacement or rotation, the reaction. In a sand of
        PISA, whose moment follows the pressure, the component is ``m/|p|`` [m].

        Parameters
        ----------
        path : str or pathlib.Path
        depths : sequence of float
            Depths of the curves of the shaft [m]; those of the base are added.
        displacement : float or None
            Largest displacement [m]; None: D / 10.
        rotation : float
            Largest rotation [rad].
        points : int
            Of each curve, >= 2.

        Returns
        -------
        None

        Examples
        --------
        >>> import pathlib, tempfile
        >>> from grain import monopile
        >>> sand = monopile.Layer("sand", 10e3, monopile.ApiSand(35.0))
        >>> model = monopile.Monopile(monopile.Pile(2.0, 20.0, 5.0, 0.03), [sand])
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     path = pathlib.Path(folder) / "curves.csv"
        ...     model.export_curves(path, [2.0, 10.0], points=11)
        ...     len(path.read_text(encoding="utf-8").splitlines())
        23
        """
        reach = self.pile.D / 10 if displacement is None else displacement
        table = _engine(_grain.monopile_curves_csv, self._raw(), list(depths), reach, rotation, points)
        pathlib.Path(path).write_text(table, encoding="utf-8")

    def modes(self, turbine: WindTurbine, count: int = 3, *, support: Support = Support.SOIL_STIFFNESS) -> list[Mode]:
        """The free vibrations of the pile, the tower and the nacelle.

        Parameters
        ----------
        turbine : WindTurbine
        count : int
            Number of modes, by increasing frequency.
        support : Support

        Returns
        -------
        list of Mode

        Examples
        --------
        >>> from grain import monopile
        >>> sand = monopile.Layer("sand", 10e3, monopile.dunkirk_sand(0.75), G_0=[(0, 30e6), (30, 200e6)])
        >>> model = monopile.Monopile(monopile.Pile(D=8.0, L=28.0, h=40.0, wall=0.08), [sand])
        >>> tower = [monopile.TowerSegment(80.0, 8.0, 5.0, 0.04)]
        >>> on_soil = model.modes(monopile.WindTurbine(500e3, tower), 1)[0]
        >>> clamped = model.modes(monopile.WindTurbine(500e3, tower), 1, support=monopile.Support.CLAMPED_AT_GROUND)[0]
        >>> on_soil.frequency < clamped.frequency
        True
        """
        raw = _engine(_grain.monopile_modes, self._raw(), turbine._raw(), support is Support.CLAMPED_AT_GROUND, count)
        return [Mode(r["frequency"], r["modal_mass"], tuple(tuple(p) for p in r["shape"])) for r in raw]
