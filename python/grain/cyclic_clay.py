"""Undrained clays under cyclic loading, the procedure of UDCAM-S.

The cycles of a storm weaken a clay. Three steps give the parameters of a :class:`grain.geo.NgiAdp`
material that holds this degradation:

1. :func:`storm_at_failure` accumulates the strain of the parcels of a storm in the contours of cyclic
   tests (:class:`CyclicContours`) and gives N_eq, the number of cycles of the largest load that does the
   same (Andersen, 2015);
2. :func:`stress_strain_curve` reads the diagrams of average and cyclic stresses
   (:class:`ContourDiagram`) at N_eq along the stress path of a test;
3. :func:`fit` sets the model on the curves of triaxial compression, simple shear and triaxial extension.

The contours come from cyclic tests on the clay of the site: none is supplied. Both kinds are read from
the text files of the PLAXIS tool. Stresses are ratios to one static undrained strength s_u, that of
triaxial compression unless the contours say otherwise; strains are shear strains [-] (0.15 is 15 %).

Examples
--------
A clay whose cyclic strength falls by 0.15 s_u at each decade of cycles, under a storm of three parcels:

>>> from grain import cyclic_clay
>>> contours = cyclic_clay.CyclicContours([cyclic_clay.StrainContour(0.0, [1, 1e4], [0.0, 0.0]),
...                                        cyclic_clay.StrainContour(0.15, [1, 1e4], [0.9, 0.3])])
>>> storm = [cyclic_clay.LoadParcel(0.5, 300), cyclic_clay.LoadParcel(0.8, 40), cyclic_clay.LoadParcel(1.0, 5)]
>>> failure = cyclic_clay.storm_at_failure(contours, storm)
>>> round(failure.scale, 3), round(failure.equivalent_cycles, 1)
(0.633, 60.5)
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
from collections.abc import Sequence
from typing import Any

from grain._enums import Choice, coerce
from grain._norms import call
from grain.errors import ModelError
from grain.geo import NgiAdp
from grain.params import _strict

__all__ = ["StrainContour", "CyclicContours", "LoadParcel", "ParcelAccumulation", "StrainAccumulation", "accumulate_strain",
           "storm_at_failure", "ContourDiagram", "ContourDiagrams", "diagram_at", "CurveKind", "StressStrainCurve", "stress_strain_curve",
           "ReferenceTest", "CyclicFit", "fit"]

def _floats(values: Sequence[float]) -> tuple[float, ...]:
    return tuple(float(v) for v in values)

def _text(path: str | os.PathLike[str]) -> str:
    return pathlib.Path(path).read_bytes().decode("utf-8-sig", errors="replace")

@_strict
@dataclasses.dataclass(frozen=True)
class StrainContour:
    """The cyclic stresses that give one cyclic strain, against the number of cycles.

    Attributes
    ----------
    strain : float
        Cyclic shear strain gamma_cy [-].
    cycles : sequence of float
        Numbers of cycles, from 1, strictly increasing.
    stress_ratio : sequence of float
        tau_cy / s_u at these numbers. Linear in log N in between, constant beyond the last one.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> cyclic_clay.StrainContour(0.01, [1, 10, 100], [0.50, 0.47, 0.37]).stress_ratio
    (0.5, 0.47, 0.37)
    """

    strain: float
    cycles: Sequence[float]
    stress_ratio: Sequence[float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "cycles", _floats(self.cycles))
        object.__setattr__(self, "stress_ratio", _floats(self.stress_ratio))
        if len(self.cycles) != len(self.stress_ratio):
            raise ModelError(f"StrainContour: cycles and stress_ratio must have the same length, got {len(self.cycles)} "
                             f"and {len(self.stress_ratio)}")

@_strict
@dataclasses.dataclass(frozen=True)
class CyclicContours:
    """The contours of the cyclic strain of tests without average stress (step 1).

    Attributes
    ----------
    contours : sequence of StrainContour
        By increasing strain: the first one of zero strain and stress, the last one the failure. They may
        not cross.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> contours = cyclic_clay.CyclicContours([cyclic_clay.StrainContour(0.0, [1, 100], [0.0, 0.0]),
    ...                                        cyclic_clay.StrainContour(0.15, [1, 100], [0.8, 0.4])])
    >>> round(contours.strain(0.3, 10), 4), round(contours.cycles_to_strain(0.3, 0.075), 6)
    (0.075, 10.0)
    """

    contours: Sequence[StrainContour]

    def __post_init__(self) -> None:
        object.__setattr__(self, "contours", tuple(self.contours))
        call("cyclic_contours_check", self._raw())

    def _raw(self) -> list[tuple[float, list[float], list[float]]]:
        return [(float(c.strain), list(c.cycles), list(c.stress_ratio)) for c in self.contours]

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> CyclicContours:
        """Read the contours of a text file of the PLAXIS cyclic accumulation tool.

        Parameters
        ----------
        path : path-like
            A title line, then for each contour a line « strain in % and number of points », and one line
            « tau_cy / s_u and number of cycles » per point.

        Returns
        -------
        CyclicContours

        Raises
        ------
        grain.ModelError
            Another content; the message names the line.

        References
        ----------
        PLAXIS 2D Reference Manual, appendix B.

        Examples
        --------
        >>> import pathlib, tempfile
        >>> from grain import cyclic_clay
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     file = pathlib.Path(folder, "dss.txt")
        ...     n = file.write_text("my clay, DSS\\n0 2\\n0 1\\n0 100\\n15 2\\n0.8 1\\n0.4 100\\n")
        ...     contours = cyclic_clay.CyclicContours.read(file)
        >>> [c.strain for c in contours.contours]
        [0.0, 0.15]
        """
        return cls([StrainContour(*raw) for raw in call("cyclic_contours_read", _text(path))])

    def strain(self, stress_ratio: float, cycles: float) -> float | None:
        """The cyclic strain after a number of cycles of one amplitude.

        Parameters
        ----------
        stress_ratio : float
            tau_cy / s_u, >= 0.
        cycles : float
            Number of cycles, >= 1.

        Returns
        -------
        float or None
            gamma_cy [-], linear between two contours; None beyond the failure contour.

        References
        ----------
        Andersen (2015).

        Examples
        --------
        >>> from grain import cyclic_clay
        >>> contours = cyclic_clay.CyclicContours([cyclic_clay.StrainContour(0.0, [1], [0.0]),
        ...                                        cyclic_clay.StrainContour(0.15, [1], [0.8])])
        >>> round(contours.strain(0.4, 50), 3), contours.strain(0.9, 1)
        (0.075, None)
        """
        if not (stress_ratio >= 0 and cycles >= 1):
            raise ModelError(f"CyclicContours: stress_ratio must be >= 0 and cycles >= 1, got {stress_ratio} and {cycles}")
        result: float | None = call("cyclic_strain", self._raw(), float(stress_ratio), float(cycles))
        return result

    def cycles_to_strain(self, stress_ratio: float, strain: float) -> float | None:
        """The number of cycles of one amplitude that gives a strain.

        Parameters
        ----------
        stress_ratio : float
            tau_cy / s_u, >= 0.
        strain : float
            Cyclic strain [-], > 0.

        Returns
        -------
        float or None
            The first such number, 1 when the first cycle exceeds the strain; None when it is never reached.

        References
        ----------
        Andersen (2015).

        Examples
        --------
        >>> from grain import cyclic_clay
        >>> contours = cyclic_clay.CyclicContours([cyclic_clay.StrainContour(0.0, [1, 100], [0.0, 0.0]),
        ...                                        cyclic_clay.StrainContour(0.15, [1, 100], [0.8, 0.4])])
        >>> round(contours.cycles_to_strain(0.6, 0.15), 6), contours.cycles_to_strain(0.2, 0.15)
        (10.0, None)
        """
        if not (stress_ratio >= 0 and strain > 0):
            raise ModelError(f"CyclicContours: stress_ratio must be >= 0 and strain > 0, got {stress_ratio} and {strain}")
        result: float | None = call("cyclic_cycles_to_strain", self._raw(), float(stress_ratio), float(strain))
        return result

@_strict
@dataclasses.dataclass(frozen=True)
class LoadParcel:
    """The cycles of a storm that share one amplitude.

    Attributes
    ----------
    load_ratio : float
        Amplitude of the load over the largest of the storm, F / F_max, in (0, 1].
    cycles : float
        Number of cycles, >= 1.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> cyclic_clay.LoadParcel(0.62, 25).cycles
    25
    """

    load_ratio: float
    cycles: float

    def __post_init__(self) -> None:
        if not 0 < self.load_ratio <= 1:
            raise ModelError(f"LoadParcel: load_ratio = F / F_max must lie in (0, 1], got {self.load_ratio}")
        if not self.cycles >= 1:
            raise ModelError(f"LoadParcel: cycles must be >= 1, got {self.cycles}")

@dataclasses.dataclass(frozen=True)
class ParcelAccumulation:
    """What one parcel of a storm adds (result of :func:`accumulate_strain`).

    Attributes
    ----------
    stress_ratio : float
        tau_cy / s_u of the parcel.
    start_strain, start_cycles : float
        Strain after the increment of the first cycle, and the number of cycles of this amplitude alone that
        gives it; zero for the first parcel.
    end_strain, end_cycles : float
        The same at the end of the parcel.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> cyclic_clay.ParcelAccumulation(0.4, 0.01, 2.0, 0.02, 12.0).end_cycles
    12.0
    """

    stress_ratio: float
    start_strain: float
    start_cycles: float
    end_strain: float
    end_cycles: float

@dataclasses.dataclass(frozen=True)
class StrainAccumulation:
    """The strain accumulated by a storm (result of :func:`accumulate_strain`).

    Attributes
    ----------
    scale : float
        chi = tau_cy / s_u under the largest load.
    parcels : tuple of ParcelAccumulation
        The parcels done, those before the failure if there is one.
    failed : bool
        The storm passes the failure contour.
    equivalent_cycles : float
        N_eq, the number of cycles of the last parcel done that gives the final strain on its own.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> cyclic_clay.StrainAccumulation(0.6, (), True, 0.0).failed
    True
    """

    scale: float
    parcels: tuple[ParcelAccumulation, ...]
    failed: bool
    equivalent_cycles: float

def _accumulation(contours: CyclicContours, storm: Sequence[LoadParcel], scale: float | None) -> StrainAccumulation:
    raw = call("cyclic_accumulation", contours._raw(), [(float(p.load_ratio), float(p.cycles)) for p in storm], scale)
    return StrainAccumulation(raw["scale"], tuple(ParcelAccumulation(**p) for p in raw["parcels"]), raw["failed"],
                              raw["equivalent_cycles"])

def accumulate_strain(contours: CyclicContours, storm: Sequence[LoadParcel], scale: float) -> StrainAccumulation:
    """Accumulate the strain of a storm at a given scale (step 1).

    From one parcel to the next, the strain takes the increment of the first cycle, then follows the
    number of cycles that gives it under the new amplitude alone.

    Parameters
    ----------
    contours : CyclicContours
        The contours of the clay.
    storm : sequence of LoadParcel
        By increasing load, the last one at ``load_ratio`` = 1.
    scale : float
        chi = tau_cy / s_u under the largest load, > 0.

    Returns
    -------
    StrainAccumulation

    References
    ----------
    Andersen (2015), 3rd McClelland Lecture, as told by the PLAXIS 2D Reference Manual, 6.1.4, and by
    Rasch (2016), Modelling of cyclic soil degradation, TU Delft.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> contours = cyclic_clay.CyclicContours([cyclic_clay.StrainContour(0.0, [1, 1e4], [0.0, 0.0]),
    ...                                        cyclic_clay.StrainContour(0.15, [1, 1e4], [0.9, 0.3])])
    >>> result = cyclic_clay.accumulate_strain(contours, [cyclic_clay.LoadParcel(0.5, 100), cyclic_clay.LoadParcel(1, 5)], 0.6)
    >>> result.failed, [round(p.end_strain, 4) for p in result.parcels]
    (False, [0.075, 0.1282])
    """
    return _accumulation(contours, storm, float(scale))

def storm_at_failure(contours: CyclicContours, storm: Sequence[LoadParcel]) -> StrainAccumulation:
    """Scale a storm until it brings the clay to failure, and give N_eq (step 1).

    Parameters
    ----------
    contours : CyclicContours
        The contours of the clay.
    storm : sequence of LoadParcel
        By increasing load, the last one at ``load_ratio`` = 1.

    Returns
    -------
    StrainAccumulation
        At the smallest scale that reaches the failure contour: ``scale`` is the cyclic strength
        tau_cy,f / s_u of the storm, ``equivalent_cycles`` N_eq.

    References
    ----------
    As :func:`accumulate_strain`.

    Examples
    --------
    >>> # one parcel is its own equivalent
    >>> from grain import cyclic_clay
    >>> contours = cyclic_clay.CyclicContours([cyclic_clay.StrainContour(0.0, [1, 1e4], [0.0, 0.0]),
    ...                                        cyclic_clay.StrainContour(0.15, [1, 1e4], [0.9, 0.3])])
    >>> result = cyclic_clay.storm_at_failure(contours, [cyclic_clay.LoadParcel(1, 100)])
    >>> round(result.scale, 6), result.equivalent_cycles
    (0.6, 100.0)
    """
    return _accumulation(contours, storm, None)

@_strict
@dataclasses.dataclass(frozen=True)
class ContourDiagram:
    """The strains of tests with an average and a cyclic stress, after a number of cycles (step 2).

    Attributes
    ----------
    cycles : float
        Number of cycles N, >= 1.
    average_strain : sequence of float
        Contours of the average strain gamma_a [-], increasing, 0 among them; negative in extension.
    cyclic_strain : sequence of float
        Contours of the cyclic strain gamma_cy [-], increasing from 0.
    nodes : sequence of sequence of (float, float)
        ``nodes[i][j]`` = (tau_a, tau_cy) / s_u where the average contour i crosses the cyclic contour j.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> diagram = cyclic_clay.ContourDiagram(1, [0, 0.15], [0, 0.15], [[(0, 0), (0, 0.8)], [(0.9, 0), (0.4, 0.7)]])
    >>> diagram.mobilisation
    0.0
    """

    cycles: float
    average_strain: Sequence[float]
    cyclic_strain: Sequence[float]
    nodes: Sequence[Sequence[tuple[float, float]]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "average_strain", _floats(self.average_strain))
        object.__setattr__(self, "cyclic_strain", _floats(self.cyclic_strain))
        object.__setattr__(self, "nodes", tuple(tuple((float(a), float(cy)) for a, cy in line) for line in self.nodes))
        call("cyclic_diagram_check", self._raw())

    def _raw(self) -> dict[str, Any]:
        return {"cycles": float(self.cycles), "average_strain": list(self.average_strain),
                "cyclic_strain": list(self.cyclic_strain), "nodes": [list(line) for line in self.nodes]}

    @property
    def mobilisation(self) -> float:
        """tau_0 / s_u, the shear stress in place: the average stress at the node of zero strains [-]."""
        result: float = call("cyclic_diagram_check", self._raw())
        return result

@_strict
@dataclasses.dataclass(frozen=True)
class ContourDiagrams:
    """The diagrams of the triaxial and simple shear tests of a clay.

    Attributes
    ----------
    triaxial, simple_shear : sequence of ContourDiagram
        By increasing number of cycles, with the same contours. The diagram at another number is
        interpolated node by node, linearly in log N.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> cyclic_clay.ContourDiagrams(triaxial=[], simple_shear=[]).triaxial
    ()
    """

    triaxial: Sequence[ContourDiagram]
    simple_shear: Sequence[ContourDiagram]

    def __post_init__(self) -> None:
        object.__setattr__(self, "triaxial", tuple(self.triaxial))
        object.__setattr__(self, "simple_shear", tuple(self.simple_shear))

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> ContourDiagrams:
        """Read the diagrams of a text file of the PLAXIS tool.

        Parameters
        ----------
        path : path-like
            The number of diagrams; then for each one its number of cycles, a line « number (odd: triaxial,
            even: simple shear), average contours, cyclic contours », and a line per node « cyclic contour,
            average contour, gamma_cy, gamma_a in %, tau_a / s_u, tau_cy / s_u ».

        Returns
        -------
        ContourDiagrams

        Raises
        ------
        grain.ModelError
            Another content; the message names the line.

        References
        ----------
        PLAXIS 2D Reference Manual, appendix B.

        Examples
        --------
        >>> import pathlib, tempfile
        >>> from grain import cyclic_clay
        >>> text = "1\\n10\\n2 2 2\\n1 1 0 0 0 0\\n1 2 0 15 0.7 0\\n2 1 15 0 0 0.6\\n2 2 15 15 0.3 0.5\\n"
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     file = pathlib.Path(folder, "diagrams.txt")
        ...     n = file.write_text(text)
        ...     diagrams = cyclic_clay.ContourDiagrams.read(file)
        >>> len(diagrams.triaxial), diagrams.simple_shear[0].nodes[1][1]
        (0, (0.3, 0.5))
        """
        raw = call("cyclic_diagrams_read", _text(path))
        return cls(**{kind: [ContourDiagram(**d) for d in raw[kind]] for kind in ("triaxial", "simple_shear")})

def diagram_at(diagrams: Sequence[ContourDiagram], cycles: float) -> ContourDiagram:
    """Interpolate the diagrams of one kind of test at a number of cycles.

    Parameters
    ----------
    diagrams : sequence of ContourDiagram
        By increasing number of cycles, with the same contours.
    cycles : float
        Number of cycles, between those of the first and the last diagrams.

    Returns
    -------
    ContourDiagram
        Each node interpolated linearly in log N.

    References
    ----------
    PLAXIS 2D Reference Manual, 6.1.4.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> nodes = lambda k: [[(0, 0), (0, 0.8 * k)], [(0.9 * k, 0), (0.4 * k, 0.7 * k)]]
    >>> first, last = (cyclic_clay.ContourDiagram(n, [0, 0.15], [0, 0.15], nodes(k)) for n, k in ((1, 1.0), (100, 0.5)))
    >>> round(cyclic_clay.diagram_at([first, last], 10).nodes[0][1][1], 6)
    0.6
    """
    return ContourDiagram(**call("cyclic_diagram_at", [d._raw() for d in diagrams], float(cycles)))

class CurveKind(Choice):
    """The stresses and strains a curve is drawn with."""

    CYCLIC = "cyclic"
    AVERAGE = "average"
    TOTAL = "total"

@_strict
@dataclasses.dataclass(frozen=True)
class StressStrainCurve:
    """A stress-strain curve the model is set on (step 3).

    Attributes
    ----------
    strain : sequence of float
        Shear strains [-], from 0, increasing; positive in extension too.
    stress_ratio : sequence of float
        Shear stresses over s_u; the first one is that of the state in place, the last one the strength.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> cyclic_clay.StressStrainCurve([0, 0.01, 0.15], [0, 0.4, 0.8]).strength
    0.8
    """

    strain: Sequence[float]
    stress_ratio: Sequence[float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "strain", _floats(self.strain))
        object.__setattr__(self, "stress_ratio", _floats(self.stress_ratio))
        if len(self.strain) != len(self.stress_ratio) or not self.strain:
            raise ModelError("StressStrainCurve: strain and stress_ratio must have the same length, not zero, "
                             f"got {len(self.strain)} and {len(self.stress_ratio)}")

    @property
    def strength(self) -> float:
        """The last stress ratio [-]."""
        return self.stress_ratio[-1]

    def _raw(self) -> list[tuple[float, float]]:
        return list(zip(self.strain, self.stress_ratio))

def stress_strain_curve(diagrams: Sequence[ContourDiagram], cycles: float, slope: float,
                        kind: CurveKind | str = CurveKind.TOTAL, *, steps: int = 20) -> StressStrainCurve:
    """Read the stress-strain curve of a stress path in contour diagrams (step 2).

    The path leaves the state in place, (tau_0, 0), and goes straight to the edge of failure.

    Parameters
    ----------
    diagrams : sequence of ContourDiagram
        The diagrams of one kind of test, whose numbers of cycles frame ``cycles``.
    cycles : float
        Number of cycles, N_eq of :func:`storm_at_failure`.
    slope : float
        d tau_cy / d tau_a of the loading; negative towards extension, infinite without change of the average.
    kind : CurveKind or str
        The curve: total by default.
    steps : int
        Points after the state in place, equally spaced in stress, >= 1.

    Returns
    -------
    StressStrainCurve

    References
    ----------
    PLAXIS 2D Reference Manual, 6.1.4; Rasch (2016), chapter 5.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> diagram = cyclic_clay.ContourDiagram(1, [0, 0.15], [0, 0.15], [[(0, 0), (0, 0.8)], [(0.9, 0), (0.9, 0.8)]])
    >>> curve = cyclic_clay.stress_strain_curve([diagram], 1, 1.0, "cyclic", steps=2)
    >>> [round(v, 4) for v in curve.strain], [round(v, 4) for v in curve.stress_ratio]
    ([0.0, 0.075, 0.15], [0.0, 0.4, 0.8])
    """
    kind = coerce(CurveKind, kind, "stress_strain_curve: kind")
    points = call("cyclic_curve", [d._raw() for d in diagrams], float(cycles), float(slope), str(kind), int(steps))
    return StressStrainCurve([p[0] for p in points], [p[1] for p in points])

class ReferenceTest(Choice):
    """The tests whose strengths the NGI-ADP model takes."""

    COMPRESSION = "compression"
    SIMPLE_SHEAR = "simple_shear"
    EXTENSION = "extension"

@dataclasses.dataclass(frozen=True)
class CyclicFit:
    """The NGI-ADP model set on three curves (result of :func:`fit`), stresses over s_u.

    Attributes
    ----------
    shear_modulus : float
        G / s_u.
    strength_compression, strength_simple_shear, strength_extension : float
        Strengths of the three tests over s_u.
    gamma_f_compression, gamma_f_simple_shear, gamma_f_extension : float
        Shear strains at failure [-].
    tau_0 : float
        Shear stress in place over s_u.
    gap : float
        Root mean square of the gaps on tau / s_u at the points of the curves.

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> result = cyclic_clay.CyclicFit(400.0, 1.0, 0.8, 0.6, 0.06, 0.1, 0.08, 0.0, 0.0)
    >>> material = result.ngi_adp()
    >>> round(result.active_strength() * material.compression_ratio, 6), round(material.extension_ratio * result.active_strength(), 6)
    (1.0, 0.6)
    """

    shear_modulus: float
    strength_compression: float
    strength_simple_shear: float
    strength_extension: float
    gamma_f_compression: float
    gamma_f_simple_shear: float
    gamma_f_extension: float
    tau_0: float
    gap: float

    def _material(self, compression_ratio: float) -> dict[str, float]:
        result: dict[str, float] = call("cyclic_ngi_adp", dataclasses.asdict(self), float(compression_ratio))
        return result

    def ngi_adp(self, compression_ratio: float = 0.99) -> NgiAdp:
        """The parameters of the NGI-ADP material that has these strengths and strains.

        Parameters
        ----------
        compression_ratio : float
            s_u^C / s_u^A, the rounding of the corners of the Tresca surface, < 1.

        Returns
        -------
        grain.geo.NgiAdp
            To be given to a :class:`grain.geo.SoilMaterial` whose ``c`` is ``active_strength() * s_u``.

        Examples
        --------
        >>> from grain import cyclic_clay
        >>> result = cyclic_clay.CyclicFit(400.0, 1.0, 0.8, 0.6, 0.06, 0.1, 0.08, 0.0, 0.0)
        >>> round(result.ngi_adp().shear_modulus_ratio, 6)
        396.0
        """
        raw = self._material(compression_ratio)
        del raw["active_strength"]
        return NgiAdp(**raw)

    def active_strength(self, compression_ratio: float = 0.99) -> float:
        """s_u^A / s_u of this material [-].

        Parameters
        ----------
        compression_ratio : float
            That given to :meth:`ngi_adp`.

        Returns
        -------
        float

        Examples
        --------
        >>> from grain import cyclic_clay
        >>> result = cyclic_clay.CyclicFit(400.0, 1.0, 0.8, 0.6, 0.06, 0.1, 0.08, 0.0, 0.0)
        >>> round(result.active_strength(), 6)
        1.010101
        """
        return self._material(compression_ratio)["active_strength"]

    def stress_ratio(self, test: ReferenceTest | str, strain: float) -> float:
        """tau / s_u of the model at a strain of one of the tests.

        Parameters
        ----------
        test : ReferenceTest or str
            The test.
        strain : float
            Shear strain [-], >= 0.

        Returns
        -------
        float

        References
        ----------
        Grimstad, Andresen & Jostad (2012).

        Examples
        --------
        >>> from grain import cyclic_clay
        >>> result = cyclic_clay.CyclicFit(400.0, 1.0, 0.8, 0.6, 0.06, 0.1, 0.08, 0.0, 0.0)
        >>> result.stress_ratio("simple_shear", 0.1)
        0.8
        """
        strength, gamma_f, tau_0 = {
            ReferenceTest.COMPRESSION: (self.strength_compression, self.gamma_f_compression, self.tau_0),
            ReferenceTest.SIMPLE_SHEAR: (self.strength_simple_shear, self.gamma_f_simple_shear, 0.0),
            ReferenceTest.EXTENSION: (self.strength_extension, self.gamma_f_extension, -self.tau_0),
        }[coerce(ReferenceTest, test, "CyclicFit.stress_ratio: test")]
        result: float = call("cyclic_model_stress", float(strain), self.shear_modulus, strength, gamma_f, tau_0)
        return result

def fit(compression: StressStrainCurve, simple_shear: StressStrainCurve, extension: StressStrainCurve, *,
        shear_modulus: float | None = None) -> CyclicFit:
    """Set the NGI-ADP model on the curves of the three tests, by least squares on the stresses (step 3).

    The strengths are the ends of the curves; the strains at failure and the modulus, common to the three
    tests, are fitted.

    Parameters
    ----------
    compression, simple_shear, extension : StressStrainCurve
        Triaxial compression, simple shear and triaxial extension. The curves of compression and extension
        leave the same state in place: their first stresses are opposite.
    shear_modulus : float, optional
        G / s_u imposed, that of the small strains for example; fitted by default.

    Returns
    -------
    CyclicFit

    References
    ----------
    Jostad, Torgersrud, Engin & Hofstede (2015), as told by the PLAXIS 2D Reference Manual, 6.1.4;
    Grimstad, Andresen & Jostad (2012).

    Examples
    --------
    >>> from grain import cyclic_clay
    >>> curve = cyclic_clay.StressStrainCurve([0, 0.002, 0.01, 0.04, 0.15], [0, 0.3, 0.55, 0.75, 0.8])
    >>> result = cyclic_clay.fit(curve, curve, curve)
    >>> result.strength_simple_shear, result.gap < 0.02
    (0.8, True)
    """
    return CyclicFit(**call("cyclic_fit", compression._raw(), simple_shear._raw(), extension._raw(), shear_modulus))
