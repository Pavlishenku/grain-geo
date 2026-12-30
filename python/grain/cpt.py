"""Cone penetration tests, CPT and CPTu.

A test is read from its file (:func:`read`: the formats GEF and AGS 4) or given by its readings
(:class:`ConePenetrationTest`). :meth:`ConePenetrationTest.interpret` classifies the soil with
Robertson's chart, proposes the layers and gives them parameters by published correlations; a
:class:`Layer` then gives its :class:`grain.geo.SoilMaterial`, and the whole test the
:class:`grain.geo.Borehole` of a cross-section.

The parameters are a first estimate, by correlations that carry the scatter of the soils they come
from: they are to be checked with the tests of the site.

Depths are counted from the ground, downwards. SI units; F_r in percent, as in the chart.

Examples
--------
Four metres of a uniform sand, the water table at 2 m:

>>> from grain import cpt
>>> depth = [0.1 * i for i in range(1, 41)]
>>> test = cpt.ConePenetrationTest(depth, q_c=[8e6] * 40, f_s=[40e3] * 40)
>>> result = test.interpret(cpt.Settings(water_depth=2.0))
>>> [(round(la.top, 2), round(la.base, 2), la.zone, la.drained) for la in result.layers][-1]
(0.0, 4.0, 6, True)
>>> sand = result.layers[0].material("sable")
>>> sand.model.value, sand.c, 40 < sand.phi * 57.3 < 45
('mohr_coulomb', 0.0, True)
"""

from __future__ import annotations

import dataclasses
import math
import os
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from grain._norms import call
from grain.errors import ModelError
from grain.geo import Borehole, Drainage, SoilMaterial
from grain.geo_dynamics import FloatArray
from grain.params import _strict

__all__ = ["ConePenetrationTest", "read", "Settings", "Estimate", "Layer", "Profile", "Interpretation", "zone_name"]

Values = Sequence[float] | FloatArray

def _column(values: Values) -> FloatArray:
    column = np.asarray(values, dtype=np.float64)
    column.setflags(write=False)
    return column

@_strict
@dataclasses.dataclass(frozen=True, eq=False, init=False)
class ConePenetrationTest:
    """The readings of a cone penetration test.

    Attributes
    ----------
    depth : array of float
        Depths of the readings below the ground [m], strictly increasing.
    q_c : array of float
        Measured cone resistance [Pa].
    f_s : array of float, optional
        Sleeve friction [Pa]; NaN: no value at this depth. The classification needs it.
    u_2 : array of float, optional
        Pore pressure measured behind the cone [Pa]; NaN: no value at this depth.
    area_ratio : float, optional
        Net area ratio a of the cone, in ]0, 1].
    q_t : array of float, optional
        Corrected cone resistance [Pa]. None: q_c + (1 - a) u_2 where u_2 and a are known, else
        q_c (exact in a drained soil).
    name : str
        The name of the test.
    ground_level : float, optional
        Level of the ground [m], in the datum of the file.
    water_level : float, optional
        Level of the water table [m], in the same datum.
    x, y : float, optional
        Coordinates of the file [m].
    notes : tuple of str
        What the reading of the file assumed (in French).

    Examples
    --------
    The correction of the cone resistance in a soft clay:

    >>> from grain import cpt
    >>> t = cpt.ConePenetrationTest([5.0], q_c=[400e3], f_s=[10e3], u_2=[200e3], area_ratio=0.8)
    >>> t.q_t.round().tolist()
    [440000.0]
    """

    depth: FloatArray
    q_c: FloatArray
    f_s: FloatArray
    u_2: FloatArray
    area_ratio: float | None
    q_t: FloatArray
    name: str
    ground_level: float | None
    water_level: float | None
    x: float | None
    y: float | None
    notes: tuple[str, ...]

    def __init__(self, depth: Values, q_c: Values, f_s: Values | None = None, u_2: Values | None = None,
                 area_ratio: float | None = None, q_t: Values | None = None, name: str = "",
                 ground_level: float | None = None, water_level: float | None = None, x: float | None = None,
                 y: float | None = None, notes: Sequence[str] = ()) -> None:
        depths = _column(depth)

        def column(field: str, given: Values | None) -> FloatArray:
            values = _column([math.nan] * depths.size if given is None else given)
            if values.shape != (depths.size,):
                raise ModelError(f"ConePenetrationTest: {field} has {values.size} values for {depths.size} depths")
            return values

        cone, pressure = column("q_c", q_c), column("u_2", u_2)
        corrected = call("cpt_corrected_resistance", cone, pressure, area_ratio) if q_t is None else q_t
        for field, value in {
            "depth": depths, "q_c": cone, "f_s": column("f_s", f_s), "u_2": pressure, "area_ratio": area_ratio,
            "q_t": column("q_t", corrected), "name": name, "ground_level": ground_level, "water_level": water_level,
            "x": x, "y": y, "notes": tuple(notes),
        }.items():
            object.__setattr__(self, field, value)

    def __repr__(self) -> str:
        reach = f"{len(self.depth)} readings to {self.depth[-1]:.4g} m" if len(self.depth) else "no reading"
        return f"<grain.cpt.ConePenetrationTest {self.name!r}: {reach}>"

    @property
    def water_depth(self) -> float | None:
        """Depth of the water table [m], when the file gives its level and that of the ground."""
        if self.ground_level is None or self.water_level is None:
            return None
        return self.ground_level - self.water_level

    def interpret(self, settings: Settings | None = None) -> Interpretation:
        """Classify the readings, propose the layers and estimate their parameters.

        Parameters
        ----------
        settings : Settings, optional
            The water table, the factors of the correlations and the thinnest layer.

        Returns
        -------
        Interpretation

        Raises
        ------
        grain.ModelError
            Without sleeve friction, with a depth that does not increase, or when neither the
            settings nor the file give the water table.

        References
        ----------
        P. K. Robertson and K. Cabal, Guide to Cone Penetration Testing, 7th edition, 2022. The equations are in the chapter « Essais au pénétromètre statique » of
        the theory manual.

        Examples
        --------
        >>> from grain import cpt
        >>> depth = [0.1 * i for i in range(1, 101)]
        >>> soft = cpt.ConePenetrationTest(depth, q_c=[300e3 + 30e3 * z for z in depth], f_s=[12e3] * 100)
        >>> clay = soft.interpret(cpt.Settings(water_depth=0.0, N_kt=15.0)).layers[-1]
        >>> clay.drained, 20e3 < clay.s_u.mean < 40e3
        (False, True)
        """
        o = Settings() if settings is None else settings
        if not isinstance(o, Settings):
            raise ModelError(f"ConePenetrationTest.interpret: settings is a Settings, got {o!r}")
        water_depth = self.water_depth if o.water_depth is None else o.water_depth
        if water_depth is None:
            raise ModelError("ConePenetrationTest.interpret: the file does not give the water table: "
                             "give Settings(water_depth=...)")
        o = dataclasses.replace(o, water_depth=float(water_depth))
        test = {"area_ratio": self.area_ratio, "depth": self.depth, "q_c": self.q_c, "q_t": self.q_t,
                "f_s": self.f_s, "u_2": self.u_2}
        raw = call("cpt_interpret", test, dataclasses.asdict(o))
        columns = {k: np.asarray(v, dtype=np.int64 if k == "zone" else np.float64) for k, v in raw["profile"].items()}
        return Interpretation(test=self, settings=o, profile=Profile(**columns),
                              layers=tuple(Layer._of(la) for la in raw["layers"]))

def read(path: str | os.PathLike[str]) -> tuple[ConePenetrationTest, ...]:
    """Read the cone penetration tests of a file, GEF or AGS 4, its format recognised.

    Parameters
    ----------
    path : path-like
        The file. GEF holds one test; AGS 4 as many as it has pushes.

    Returns
    -------
    tuple of ConePenetrationTest
        In the order of the file; ``notes`` tells what was assumed.

    Raises
    ------
    grain.ModelError
        A content of neither format, a missing column, an unknown unit; the message names the line.

    References
    ----------
    GEF-CPT-Report (CUR committee E15); AGS 4, groups SCPG and SCPT.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> from grain import cpt
    >>> text = '''#GEFID= 1, 1, 0
    ... #TESTID= S1
    ... #ZID= 31000, 2.5
    ... #COLUMN= 3
    ... #COLUMNINFO= 1, m, length, 1
    ... #COLUMNINFO= 2, MPa, cone resistance, 2
    ... #COLUMNINFO= 3, MPa, friction, 3
    ... #EOH=
    ... 0.50 4.0 0.020
    ... 0.52 4.2 0.021
    ... '''
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     file = pathlib.Path(folder, "s1.gef")
    ...     n = file.write_text(text)
    ...     (test,) = cpt.read(file)
    >>> test.name, test.ground_level, test.q_c.tolist()
    ('S1', 2.5, [4000000.0, 4200000.0])
    """
    content = pathlib.Path(path).read_bytes()
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    return tuple(ConePenetrationTest(**raw) for raw in call("cpt_read", text))

@_strict
@dataclasses.dataclass(frozen=True)
class Settings:
    """What the interpretation of a test takes besides its readings.

    Attributes
    ----------
    water_depth : float or None
        Depth of the water table [m], negative for water above the ground. None (default): that of
        the file.
    unit_weight : float or None
        Unit weight of every soil [N/m^3]. None (default): the correlation of Robertson and Cabal
        with R_f and q_t.
    specific_gravity : float
        G_s of the grains in that correlation.
    gamma_w : float
        Unit weight of water [N/m^3].
    N_kt : float
        Cone factor of s_u = q_n / N_kt; usually 10 to 18, to be calibrated on the site.
    k_OCR : float
        Factor of OCR = k_OCR Q_t; usually 0.2 to 0.5.
    min_thickness : float
        The thinnest layer proposed [m]; a thinner one joins a neighbour.

    Examples
    --------
    >>> from grain import cpt
    >>> cpt.Settings(water_depth=1.5, N_kt=16.0).min_thickness
    0.5
    """

    water_depth: float | None = None
    unit_weight: float | None = None
    specific_gravity: float = 2.65
    gamma_w: float = 9.81e3
    N_kt: float = 14.0  # noqa: N815
    k_OCR: float = 0.33  # noqa: N815
    min_thickness: float = 0.5

@dataclasses.dataclass(frozen=True)
class Estimate:
    """A parameter of a layer over its readings.

    Attributes
    ----------
    mean : float
        Its mean, weighted by the thickness of the readings; geometric for a permeability.
    deviation : float
        Its standard deviation; of log10 k for a permeability.
    """

    mean: float
    deviation: float

@dataclasses.dataclass(frozen=True)
class Layer:
    """A layer proposed, and the parameters that the correlations give it.

    A parameter is None when no reading of the layer lies in the range of its correlation.

    Attributes
    ----------
    top, base : float
        Depths [m].
    zone : int
        Zone of Robertson's chart, 1 to 9 (:attr:`zone_name`).
    zone_share : float
        Share of the thickness that is classified in this zone, in ]0, 1].
    drained : bool
        Zones 5 to 8: sands; the others: fine soils, undrained under the cone.
    I_c : float
        Mean soil behaviour index.
    q_t : Estimate
        Corrected cone resistance [Pa].
    gamma : Estimate or None
        Unit weight [N/m^3].
    M : Estimate or None
        Constrained modulus [Pa].
    G_0 : Estimate or None
        Small-strain shear modulus [Pa].
    k : Estimate or None
        Permeability [m/s].
    phi : Estimate or None
        Friction angle [rad], of a drained layer.
    D_r : Estimate or None
        Relative density, of a clean sand (I_c < 1.6).
    s_u : Estimate or None
        Undrained shear strength [Pa], of an undrained layer.
    OCR : Estimate or None
        Overconsolidation ratio, of an undrained layer (Q_t < 20).
    K_0 : Estimate or None
        Earth pressure at rest, of an undrained layer.
    """

    top: float
    base: float
    zone: int
    zone_share: float
    drained: bool
    I_c: float  # noqa: N815
    q_t: Estimate
    gamma: Estimate | None
    M: Estimate | None  # noqa: N815
    G_0: Estimate | None  # noqa: N815
    k: Estimate | None
    phi: Estimate | None
    D_r: Estimate | None  # noqa: N815
    s_u: Estimate | None
    OCR: Estimate | None  # noqa: N815
    K_0: Estimate | None  # noqa: N815

    @classmethod
    def _of(cls, raw: dict[str, Any]) -> Layer:
        values: dict[str, Any] = {k: Estimate(*v) if isinstance(v, tuple) else v for k, v in raw.items()}
        if values["phi"] is not None:
            values["phi"] = Estimate(math.radians(values["phi"].mean), math.radians(values["phi"].deviation))
        return cls(**values)

    @property
    def thickness(self) -> float:
        """base - top [m]."""
        return self.base - self.top

    @property
    def zone_name(self) -> str:
        """The soil behaviour type of the zone, in French."""
        return zone_name(self.zone)

    def material(self, name: str) -> SoilMaterial:
        """The Mohr-Coulomb material proposed for the layer.

        A drained layer has phi, c = 0 and psi = 0; an undrained one the drainage ``UNDRAINED_B``,
        the strength s_u and K_0. E' = M (1 + nu)(1 - 2 nu) / (1 - nu) with nu = 0.3, an assumption;
        one unit weight above and below the water table; k_x = k_y = k.

        Parameters
        ----------
        name : str
            The name of the material.

        Returns
        -------
        SoilMaterial

        Raises
        ------
        grain.ModelError
            When the layer lacks the unit weight, the modulus or the strength.
        """
        def pair(e: Estimate | None) -> tuple[float, float] | None:
            return None if e is None else (e.mean, e.deviation)

        phi = None if self.phi is None else (math.degrees(self.phi.mean), math.degrees(self.phi.deviation))
        v = call("cpt_material", {"drained": self.drained, "gamma": pair(self.gamma), "M": pair(self.M), "k": pair(self.k),
                                  "phi": phi, "s_u": pair(self.s_u), "K_0": pair(self.K_0)})
        return SoilMaterial(name, gamma_unsat=v["gamma"], gamma_sat=v["gamma"], E=v["E"], nu=v["nu"], c=v["c"],
                            phi=math.radians(v["phi"]), K0=v["K0"], k_x=v["k"],
                            drainage=Drainage.DRAINED if self.drained else Drainage.UNDRAINED_B)

@dataclasses.dataclass(frozen=True, eq=False)
class Profile:
    """The values along the depth, one per reading of the test; NaN where one is not defined.

    Attributes
    ----------
    depth : ndarray
        [m]
    gamma : ndarray
        Unit weight [N/m^3].
    sigma_v, u_0, sigma_v_eff : ndarray
        Total vertical stress, hydrostatic pore pressure, effective vertical stress [Pa].
    q_n : ndarray
        Net cone resistance q_t - sigma_v [Pa].
    Q_t, Q_tn : ndarray
        q_n / sigma'_v, and its value normalised with the exponent ``n``.
    F_r : ndarray
        Normalised friction ratio [%].
    B_q : ndarray
        Pore pressure ratio (u_2 - u_0) / q_n.
    n : ndarray
        Stress exponent.
    I_c : ndarray
        Soil behaviour index.
    zone : ndarray of int
        Zone of the chart, 1 to 9; 0: not classified.
    """

    depth: FloatArray
    gamma: FloatArray
    sigma_v: FloatArray
    u_0: FloatArray
    sigma_v_eff: FloatArray
    q_n: FloatArray
    Q_t: FloatArray  # noqa: N815
    Q_tn: FloatArray  # noqa: N815
    F_r: FloatArray  # noqa: N815
    B_q: FloatArray  # noqa: N815
    n: FloatArray
    I_c: FloatArray  # noqa: N815
    zone: npt.NDArray[np.int64]

@dataclasses.dataclass(frozen=True, eq=False)
class Interpretation:
    """The interpretation of a test (:meth:`ConePenetrationTest.interpret`).

    Attributes
    ----------
    test : ConePenetrationTest
        The test interpreted.
    settings : Settings
        Those used, with the water depth retained.
    profile : Profile
        The values at every reading.
    layers : tuple of Layer
        From the ground down to the last reading.
    """

    test: ConePenetrationTest
    settings: Settings
    profile: Profile
    layers: tuple[Layer, ...]

    def borehole(self, x: float, ground_level: float | None = None) -> Borehole:
        """The borehole of a cross-section with the layers proposed.

        Parameters
        ----------
        x : float
            Its abscissa in the section [m].
        ground_level : float, optional
            Ordinate of the ground in the section [m]; None: the level of the file.

        Returns
        -------
        grain.geo.Borehole
            Its layer tops, and the water table.

        Raises
        ------
        grain.ModelError
            When neither the call nor the file give the level of the ground.

        Examples
        --------
        >>> from grain import cpt
        >>> depth = [0.1 * i for i in range(1, 41)]
        >>> r = cpt.ConePenetrationTest(depth, [8e6] * 40, [40e3] * 40).interpret(cpt.Settings(water_depth=2.0))
        >>> r.borehole(x=12.0, ground_level=3.0)
        Borehole(x=12.0, layer_tops=(3.0,), phreatic_level=1.0)
        """
        ground = self.test.ground_level if ground_level is None else ground_level
        if ground is None:
            raise ModelError("Interpretation.borehole: the file does not give the level of the ground: give ground_level")
        assert self.settings.water_depth is not None
        return Borehole(x, [ground - la.top for la in self.layers], ground - self.settings.water_depth)

def zone_name(zone: int) -> str:
    """The soil behaviour type of a zone of Robertson's chart, in French.

    Parameters
    ----------
    zone : int
        1 to 9, or 0 for a reading that is not classified.

    Returns
    -------
    str

    References
    ----------
    P. K. Robertson and K. Cabal, Guide to Cone Penetration Testing, 7th edition, 2022.

    Examples
    --------
    >>> from grain import cpt
    >>> cpt.zone_name(6)
    'Sables : sable propre à sable silteux'
    """
    return str(call("cpt_zone_name", int(zone)))
