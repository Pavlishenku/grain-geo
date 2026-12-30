"""Resistance of a sand to liquefaction.

A sample is sheared undrained between two values of the shear stress, tau = (alpha +- CSR) sigma'_vc,
CSR the cyclic stress ratio, in simple shear (:class:`CyclicShear`). :func:`strength_curve` gives the
number of cycles that brings it to a pore pressure ratio of 95 % and to a shear strain of 3 %, against
CSR; :func:`cyclic_resistance` the ratio of a number of cycles. They run the law of a
:class:`grain.geo.SoilMaterial`, that of the project calculation.

:func:`resistance_of_blow_count` is the resistance expected of a clean sand from its penetration test
(Idriss & Boulanger, 2008), and :func:`pm4sand_of_blow_count` the parameters of a
:class:`grain.geo.Pm4Sand` that has it. :func:`ubc3d_of_blow_count` gives those of a
:class:`grain.geo.Ubc3dPlm` by the correlations published for it, and :func:`densification_factor` sets
it on a strength.

Examples
--------
A sand of (N1)60cs = 14, and the cycles it stands under 1 atm:

>>> from grain import geo, liquefaction
>>> round(liquefaction.resistance_of_blow_count(14), 3)
0.148
>>> sand = geo.SoilMaterial("sable", model=geo.SoilModel.PM4SAND, pm4sand=liquefaction.pm4sand_of_blow_count(14))
>>> weak, strong = liquefaction.strength_curve(sand, [0.12, 0.20])
>>> weak.cycles_to_strain > 15 > strong.cycles_to_strain
True
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

from grain import _grain
from grain.errors import ModelError, _from_extension
from grain.geo import Pm4Sand, Pm4Silt, SoilMaterial, Ubc3dPlm
from grain.params import _strict

__all__ = ["CyclicShear", "CyclicStrength", "strength_curve", "cyclic_resistance", "resistance_of_blow_count",
           "relative_density_of_blow_count", "pm4sand_of_blow_count", "contraction_rate", "ubc3d_of_blow_count",
           "densification_factor"]

_REFERENCE_CYCLES = 15.0

@_strict
@dataclasses.dataclass(frozen=True)
class CyclicShear:
    """An undrained cyclic simple shear test, and the two criteria of failure.

    Attributes
    ----------
    vertical_pressure : float
        Vertical effective stress of the consolidation sigma'_vc [Pa], > 0 (1 atm by default).
    K0 : float or None
        Horizontal over vertical effective stress; None: that of the material.
    static_shear : float
        Shear stress before the cycles over sigma'_vc, alpha [-].
    pressure_ratio : float
        Pore pressure ratio r_u = 1 - sigma'_v / sigma'_vc of the first criterion, in (0, 1).
    shear_strain : float
        Shear strain of the second one, in either direction, in (0, 0.2).
    most_cycles : int
        The test stops at this number of cycles, >= 1.

    Examples
    --------
    >>> from grain import liquefaction
    >>> liquefaction.CyclicShear(vertical_pressure=400e3, K0=0.5).shear_strain
    0.03
    """

    vertical_pressure: float = 101.3e3
    K0: float | None = None  # noqa: N815
    static_shear: float = 0.0
    pressure_ratio: float = 0.95
    shear_strain: float = 0.03
    most_cycles: int = 200

    def __post_init__(self) -> None:
        where = "CyclicShear"
        if not (math.isfinite(self.vertical_pressure) and self.vertical_pressure > 0):
            raise ModelError(f"{where}: vertical_pressure must be > 0 [Pa], got {self.vertical_pressure}")
        if self.K0 is not None and not (math.isfinite(self.K0) and self.K0 > 0):
            raise ModelError(f"{where}: K0 must be > 0, got {self.K0}")
        if not math.isfinite(self.static_shear):
            raise ModelError(f"{where}: static_shear must be finite, got {self.static_shear}")
        if not 0 < self.pressure_ratio < 1:
            raise ModelError(f"{where}: pressure_ratio must lie in (0, 1), got {self.pressure_ratio}")
        if not 0 < self.shear_strain < 0.2:
            raise ModelError(f"{where}: shear_strain must lie in (0, 0.2) (0.03 is 3 %), got {self.shear_strain}")
        if isinstance(self.most_cycles, bool) or not isinstance(self.most_cycles, int) or self.most_cycles < 1:
            raise ModelError(f"{where}: most_cycles must be an integer >= 1, got {self.most_cycles!r}")

    def _raw(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

@dataclasses.dataclass(frozen=True)
class CyclicStrength:
    """A point of a cyclic strength curve.

    The cycles are counted from the first loading: a quarter at the first reversal, a half more at each
    of the next ones.

    Attributes
    ----------
    stress_ratio : float
        CSR, the amplitude of the shear stress over sigma'_vc [-].
    cycles_to_pressure, cycles_to_strain : float or None
        Number of cycles at which each criterion of the test is first met; None: not met.
    """

    stress_ratio: float
    cycles_to_pressure: float | None
    cycles_to_strain: float | None

def _engine(function: Callable[..., Any], *arguments: Any) -> Any:
    try:
        return function(*arguments)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None

def strength_curve(material: SoilMaterial, stress_ratios: Sequence[float], test: CyclicShear | None = None, *,
                   progress: Callable[[float], bool | None] | None = None) -> list[CyclicStrength]:
    """The numbers of cycles to failure of a soil at given cyclic stress ratios.

    Parameters
    ----------
    material : SoilMaterial
        The soil, of an effective stress law (``DRAINED`` or ``UNDRAINED_A``: the test keeps the volume),
        neither linear elastic nor creeping.
    stress_ratios : sequence of float
        The ratios CSR [-], > 0.
    test : CyclicShear or None
        The consolidation and the criteria; None: 1 atm, r_u = 95 % and 3 %.
    progress : callable or None
        Called after each ratio with the share done; returning False interrupts the calculation.

    Returns
    -------
    list of CyclicStrength
        One per ratio, in the order given.

    Raises
    ------
    grain.ModelError
        A refused material or ratio, or an interruption.

    References
    ----------
    Idriss, I. M., & Boulanger, R. W. (2008), Soil
    liquefaction during earthquakes, EERI MNO-12.

    Examples
    --------
    >>> from grain import geo, liquefaction
    >>> loose = geo.Pm4Sand(relative_density=0.35, shear_coefficient=477, contraction_rate=0.52)
    >>> sand = geo.SoilMaterial("sable", model=geo.SoilModel.PM4SAND, pm4sand=loose)
    >>> point, = liquefaction.strength_curve(sand, [0.09], liquefaction.CyclicShear(K0=0.5))
    >>> round(point.cycles_to_strain, 1)
    13.2
    """
    raw = _engine(_grain.liquefaction_curve, material._raw(), (test or CyclicShear())._raw(),
                          [float(r) for r in stress_ratios], progress)
    return [CyclicStrength(**row) for row in raw]

def cyclic_resistance(material: SoilMaterial, cycles: float = _REFERENCE_CYCLES, test: CyclicShear | None = None) -> float:
    """The cyclic resistance ratio CRR of a soil: the ratio that brings it to the shear strain of the test
    in a number of cycles.

    Parameters
    ----------
    material : SoilMaterial
        The soil (see :func:`strength_curve`).
    cycles : float
        The number of uniform cycles, 15 for an earthquake of magnitude 7.5.
    test : CyclicShear or None
        The consolidation and the shear strain; None: 1 atm and 3 %.

    Returns
    -------
    float
        CRR [-], within 0.1 %.

    Raises
    ------
    grain.ModelError
        A refused material, or a soil that does not reach the strain.

    Examples
    --------
    >>> from grain import geo, liquefaction
    >>> dense = geo.Pm4Sand(relative_density=0.75, shear_coefficient=906, contraction_rate=0.62)
    >>> sand = geo.SoilMaterial("sable", model=geo.SoilModel.PM4SAND, pm4sand=dense)
    >>> round(liquefaction.cyclic_resistance(sand, test=liquefaction.CyclicShear(K0=0.5)), 2)
    0.29
    """
    return float(_engine(_grain.cyclic_resistance, material._raw(), (test or CyclicShear())._raw(), float(cycles)))

def resistance_of_blow_count(blow_count: float) -> float:
    """The cyclic resistance ratio of a clean sand from its penetration test, for a magnitude of 7.5 and
    sigma'_v = 1 atm.

    CRR = exp(N / 14.1 + (N / 126)^2 - (N / 23.6)^3 + (N / 25.4)^4 - 2.8).

    Parameters
    ----------
    blow_count : float
        N = (N1)60cs, corrected for the overburden, the energy and the fines, in (0, 37.5).

    Returns
    -------
    float
        CRR [-].

    References
    ----------
    Idriss, I. M., & Boulanger, R. W. (2008), Soil liquefaction during earthquakes, EERI MNO-12.

    Examples
    --------
    >>> from grain import liquefaction
    >>> round(liquefaction.resistance_of_blow_count(26), 3)
    0.316
    """
    return float(_engine(_grain.cyclic_resistance_of_blow_count, float(blow_count)))

def relative_density_of_blow_count(blow_count: float) -> float:
    """The apparent relative density of a clean sand from its penetration test, sqrt((N1)60cs / 46).

    Parameters
    ----------
    blow_count : float
        (N1)60cs, in (0, 37.5).

    Returns
    -------
    float
        D_R [-].

    References
    ----------
    Idriss, I. M., & Boulanger, R. W. (2008), Soil liquefaction during earthquakes, EERI MNO-12.

    Examples
    --------
    >>> from grain import liquefaction
    >>> round(liquefaction.relative_density_of_blow_count(14), 2)
    0.55
    """
    return float(_engine(_grain.relative_density_of_blow_count, float(blow_count)))

def pm4sand_of_blow_count(blow_count: float, test: CyclicShear | None = None, others: Pm4Sand | None = None) -> Pm4Sand:
    """The parameters of PM4Sand of a clean sand from its penetration test.

    D_R = sqrt(N / 46), G_0 = 167 sqrt(N + 2.5), and the contraction rate h_p0 for which the sample of
    ``test`` reaches its shear strain in 15 cycles at the ratio of :func:`resistance_of_blow_count`.

    Parameters
    ----------
    blow_count : float
        N = (N1)60cs, in (0, 37.5).
    test : CyclicShear or None
        The consolidation of the sample; None: 1 atm, that of the correlation.
    others : Pm4Sand or None
        The law the other parameters come from; None: their default values.

    Returns
    -------
    Pm4Sand
        The parameters.

    Raises
    ------
    grain.ModelError
        A blow count out of range, or no contraction rate that gives the resistance.

    References
    ----------
    Boulanger, R. W., & Ziotopoulou, K. (2023), PM4Sand (Version 3.3), report UCD/CGM-23/01, 4.1 and 4.2.

    Examples
    --------
    >>> from grain import liquefaction
    >>> p = liquefaction.pm4sand_of_blow_count(14)
    >>> round(p.relative_density, 3), round(p.shear_coefficient)
    (0.552, 678)
    """
    law = others or Pm4Sand(relative_density=1, shear_coefficient=1, contraction_rate=1)
    return Pm4Sand._of_raw(_engine(_grain.pm4sand_of_blow_count, float(blow_count), (test or CyclicShear())._raw(), law._raw()))

def contraction_rate(parameters: Pm4Sand | Pm4Silt, stress_ratio: float, cycles: float = _REFERENCE_CYCLES,
                     test: CyclicShear | None = None) -> float:
    """The contraction rate h_p0 of PM4Sand or PM4Silt that gives a soil a cyclic strength.

    Parameters
    ----------
    parameters : Pm4Sand or Pm4Silt
        The other parameters; its ``contraction_rate`` is not used.
    stress_ratio : float
        The cyclic resistance ratio wanted [-], measured in the laboratory or of a correlation; for
        PM4Silt, below the strength ratio.
    cycles : float
        The number of uniform cycles at that ratio.
    test : CyclicShear or None
        The consolidation and the shear strain; None: 1 atm and 3 %.

    Returns
    -------
    float
        h_p0 [-], in [0.001, 100].

    Raises
    ------
    grain.ModelError
        No rate of that range gives the strength.

    References
    ----------
    Boulanger, R. W., & Ziotopoulou, K. (2023), PM4Sand (Version 3.3), report UCD/CGM-23/01, 4.1; (2018),
    PM4Silt (Version 1), report UCD/CGM-18/01, 4.

    Examples
    --------
    >>> import dataclasses
    >>> from grain import geo, liquefaction
    >>> p = geo.Pm4Sand(relative_density=0.55, shear_coefficient=677, contraction_rate=1.0)
    >>> rate = liquefaction.contraction_rate(p, 0.15, cycles=10)
    >>> sand = geo.SoilMaterial("sable", model=geo.SoilModel.PM4SAND,
    ...                         pm4sand=dataclasses.replace(p, contraction_rate=rate))
    >>> round(liquefaction.cyclic_resistance(sand, cycles=10), 3)
    0.15
    """
    kernel = _grain.pm4silt_contraction_rate if isinstance(parameters, Pm4Silt) else _grain.pm4sand_contraction_rate
    return float(_engine(kernel, parameters._raw(), (test or CyclicShear())._raw(),
                                 float(stress_ratio), float(cycles)))

def ubc3d_of_blow_count(blow_count: float, phi_cv: float = math.radians(33)) -> Ubc3dPlm:
    """The parameters of UBC3D-PLM of a clean sand from its penetration test.

    K_G = 21.7 x 20 N^(1/3), K_B = 0.7 K_G, K_Gp = 0.003 K_G N^2 + 100, phi_p = phi_cv + N / 10 + max(0,
    (N - 15) / 5) in degrees, R_f = 1.1 N^-0.15 at most 0.99. The factors ``densification_factor`` and
    ``post_liquefaction_factor`` are left at 1: they are to be set on cyclic tests, or on the resistance
    wanted by :func:`densification_factor`.

    Parameters
    ----------
    blow_count : float
        N = (N1)60, > 0.
    phi_cv : float
        Friction angle at constant volume [rad].

    Returns
    -------
    Ubc3dPlm
        The parameters.

    Raises
    ------
    grain.ModelError
        A blow count or an angle out of range.

    References
    ----------
    Beaty, M. H., & Byrne, P. M. (2011), UBCSAND constitutive model,
    version 904aR; Makra, A. (2013), master's thesis, TU Delft, 2.10.

    Examples
    --------
    >>> import dataclasses
    >>> from grain import geo, liquefaction
    >>> p = liquefaction.ubc3d_of_blow_count(10)
    >>> round(p.K_G), round(p.K_Gp)
    (935, 381)
    >>> law = dataclasses.replace(p, densification_factor=0.45, post_liquefaction_factor=0.02)
    >>> sand = geo.SoilMaterial("sable", model=geo.SoilModel.UBC3D_PLM, ubc3d=law)
    >>> test = liquefaction.CyclicShear(vertical_pressure=100e3, K0=0.5, pressure_ratio=0.85)
    >>> weak, strong = liquefaction.strength_curve(sand, [0.09, 0.12], test)
    >>> weak.cycles_to_pressure > 15 > strong.cycles_to_pressure
    True
    """
    return Ubc3dPlm._of_raw(_engine(_grain.ubc3d_of_blow_count, float(blow_count), float(phi_cv)))

def densification_factor(parameters: Ubc3dPlm, stress_ratio: float, cycles: float = _REFERENCE_CYCLES,
                         test: CyclicShear | None = None) -> float:
    """The densification factor f_dens of UBC3D-PLM that gives a sand a cyclic strength.

    The sample meets the first of the two criteria of the test, pore pressure or shear strain, in ``cycles``
    cycles at ``stress_ratio``: the law may hold a dense sand below 3 % of strain although it is liquefied.

    Parameters
    ----------
    parameters : Ubc3dPlm
        The other parameters; its ``densification_factor`` is not used. With a ``post_liquefaction_factor``
        near 1, a medium or dense sand does not liquefy progressively: set that factor first.
    stress_ratio : float
        The cyclic resistance ratio wanted [-], measured in the laboratory or of a correlation.
    cycles : float
        The number of uniform cycles at that ratio.
    test : CyclicShear or None
        The consolidation and the criteria; None: 1 atm, r_u = 0.95 and 3 %.

    Returns
    -------
    float
        f_dens [-], in [0.01, 100].

    Raises
    ------
    grain.ModelError
        No factor of that range gives the strength.

    References
    ----------
    Makra, A. (2013), master's thesis, TU Delft, 3.5.1: the factor set on
    the resistance expected in 15 cycles.

    Examples
    --------
    >>> import dataclasses
    >>> from grain import geo, liquefaction
    >>> p = dataclasses.replace(liquefaction.ubc3d_of_blow_count(14), post_liquefaction_factor=0.02)
    >>> test = liquefaction.CyclicShear(K0=0.5)
    >>> factor = liquefaction.densification_factor(p, liquefaction.resistance_of_blow_count(14), test=test)
    >>> sand = geo.SoilMaterial("sable", model=geo.SoilModel.UBC3D_PLM,
    ...                         ubc3d=dataclasses.replace(p, densification_factor=factor))
    >>> round(liquefaction.strength_curve(sand, [0.148], test)[0].cycles_to_pressure)
    15
    """
    return float(_engine(_grain.ubc3d_densification_factor, parameters._raw(), (test or CyclicShear())._raw(),
                                 float(stress_ratio), float(cycles)))
