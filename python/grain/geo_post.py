"""Post-processing of a 2D geotechnical calculation: values at the nodes and sections of the soil.

The stresses of a phase are known at its stress points (:class:`grain.geo.StressPoints`).
:func:`nodal_values` recovers a quantity at the nodes of the mesh, for a contour;
:func:`section` reads the soil along a straight line and gives the resultant of its stresses,
the axial force, the shear force and the bending moment of a wall or a column of soil modelled
in volume. :func:`write_paraview` and :func:`write_csv` give the results to other programs.

SI units: m, Pa, N/m; stresses positive in tension.

A horizontal section of a layer 4 m thick, 1 m above its base, carries the weight above it:

>>> from grain import geo, geo_post
>>> soil = geo.SoilMaterial("sable", model="linear_elastic", gamma_unsat=18e3, E=30e6, nu=0.3)
>>> mesh = geo.mesh_layered_rectangle((0, 5), (0, 4), element_size=1.0)
>>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: soil})
>>> result = geo.run(geo.Project("couche", mesh=mesh, phases=[k0]))["K0"]
>>> cut = geo_post.section(result, (0, 1), (5, 1))
>>> round(cut.total_forces().normal)  # -18e3 x 3 x 5
-270000
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt

from grain import _grain
from grain._enums import Choice, coerce
from grain._guard import keywords
from grain.errors import ModelError, _from_extension

if TYPE_CHECKING:
    from grain.geo import Phase, PhaseResults, ProjectResults

__all__ = ["Recovery", "SectionForces", "Section", "section", "nodal_values",
           "ExportContent", "CsvStyle", "write_paraview", "write_csv"]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

class Recovery(Choice):
    """How a quantity known at the stress points is carried to the nodes."""

    EXTRAPOLATION = "extrapolation"
    PATCH = "patch"

class ExportContent(Choice):
    """What an exported table holds."""

    SOIL = "soil"
    STRESS_POINTS = "stress_points"
    STRUCTURES = "structures"

class CsvStyle(Choice):
    """The notation of the numbers in a table."""

    STANDARD = "standard"
    FRENCH = "french"

class SectionForces(NamedTuple):
    """The resultant of the stresses across a section, per metre out of plane.

    With t the direction from the start of the line to its end and n the normal to its left,
    N n + V t is the force the soil on the left applies to the soil on the right.

    Attributes
    ----------
    normal : float
        N, the integral of the normal stress [N/m], tension positive.
    shear : float
        V, the integral of the shear stress t . sigma n [N/m].
    moment : float
        M, the integral of the normal stress times the abscissa counted from the middle of the line
        [N m/m]. It changes sign with the direction of the line; N and V do not.
    length : float
        The length of the line inside the active soil [m].

    Notes
    -----
    Axisymmetric project: N and V in N/rad, M in N m/rad.
    """

    normal: float
    shear: float
    moment: float
    length: float

@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Section:
    """The soil along a straight line, made by :func:`section`.

    The line is cut at the sides of the elements it crosses. Each piece carries 3 points (T6) or
    5 (T15), its ends included: a quantity that jumps from one soil to the next has its two values
    at the abscissa of the jump.

    Attributes
    ----------
    start, end : tuple of float
        The ends of the line (x, y) [m].
    s : ndarray
        The abscissa of each point from ``start`` [m], increasing.
    x, y : ndarray
        The position of each point [m].
    element : ndarray of int
        The element each point is read in, a row of ``Mesh.elements``.
    recovery : Recovery
        How the stresses are carried to the nodes.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    s: FloatArray
    x: FloatArray
    y: FloatArray
    element: IntArray
    recovery: Recovery
    _weights: FloatArray
    _results: PhaseResults

    def __repr__(self) -> str:
        return f"Section({self.start} -> {self.end}, {len(self.s)} points)"

    def values(self, stress_point_values: npt.ArrayLike) -> FloatArray:
        """A quantity known at the stress points, along the section.

        Parameters
        ----------
        stress_point_values : array_like
            One value per stress point of the phase: a column of ``stress_points``, or any array
            computed from them (``stress_points.effective_stress().q``).

        Returns
        -------
        ndarray
            One value per point of the section; NaN where the quantity has none.
        """
        nodal = _element_values(self._results, stress_point_values, self.recovery)
        rows = [nodal[int(e)] for e in self.element]
        missing = [float("nan")] * self._weights.shape[1]
        table = np.asarray([row if row else missing for row in rows], dtype=np.float64).reshape(self._weights.shape)
        return np.asarray(np.sum(self._weights * table, axis=1), dtype=np.float64)

    def nodal(self, values: npt.ArrayLike) -> FloatArray:
        """A quantity known at the nodes of the mesh, along the section, by the shape functions.

        Parameters
        ----------
        values : array_like, shape (n,) or (n, k)
            One value, or one row, per node of the mesh (``results.displacement``).

        Returns
        -------
        ndarray, shape (points,) or (points, k)
            The values along the section.
        """
        table = np.asarray(values, dtype=np.float64)
        if table.ndim not in (1, 2) or len(table) != len(self._results.mesh.nodes):
            raise ModelError(f"values: one row per node of the mesh expected ({len(self._results.mesh.nodes)})")
        nodes = self._results.mesh.elements[self.element]
        return np.asarray(np.einsum("pi,pi...->p...", self._weights, table[nodes]), dtype=np.float64)

    def effective_forces(self) -> SectionForces:
        """The resultant of the effective stresses across the section.

        Returns
        -------
        SectionForces
            N, V and M.
        """
        points = self._results.stress_points
        return self._forces(points.sxx, points.syy, points.sxy)

    def total_forces(self) -> SectionForces:
        """The resultant of the total stresses sigma = sigma' - p_w across the section.

        Returns
        -------
        SectionForces
            N, V and M: they balance the loads and the weight of the part on one side of a section
            that cuts the model in two, to the accuracy of the mesh.
        """
        points = self._results.stress_points
        return self._forces(points.sxx - points.p_w, points.syy - points.p_w, points.sxy)

    def _forces(self, xx: FloatArray, yy: FloatArray, xy: FloatArray) -> SectionForces:
        r = self._results
        from grain.geo import ModelType

        nxx, nyy, nxy = (_element_values(r, v, self.recovery) for v in (xx, yy, xy))
        return SectionForces(*_grain.geo_section_forces(r.mesh._raw(), self.start, self.end, r.element_active.tolist(),
                                                        nxx, nyy, nxy, r.model_type is ModelType.AXISYMMETRY))

@keywords
def section(results: PhaseResults, start: tuple[float, float], end: tuple[float, float], *,
            recovery: Recovery | str = Recovery.EXTRAPOLATION) -> Section:
    """The soil of a phase along the straight line from ``start`` to ``end``.

    Parameters
    ----------
    results : PhaseResults
        The results of the phase.
    start, end : tuple of float
        The ends of the line (x, y) [m]; the parts outside the active soil are left out.
    recovery : Recovery or str, optional
        How the stresses are carried to the nodes before they are read on the line.

    Returns
    -------
    Section
        The points of the line, the quantities and the resultants of the stresses there.

    Raises
    ------
    ModelError
        The ends coincide, or the line does not cross the active soil.

    Notes
    -----
    A line along the boundary between two soils reads the one on its left, and the one on its right
    where there is no active soil on the left.

    See Also
    --------
    nodal_values : A quantity at the nodes of the mesh.

    References
    ----------
    Zienkiewicz and Zhu, Int. J. Numer. Meth. Eng. 33 (1992), 1331-1364: the superconvergent patch
    recovery.

    Examples
    --------
    >>> from grain import geo, geo_post
    >>> soil = geo.SoilMaterial("sable", model="linear_elastic", gamma_unsat=18e3, E=30e6, nu=0.3)
    >>> mesh = geo.mesh_layered_rectangle((0, 5), (0, 4), element_size=1.0)
    >>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: soil})
    >>> result = geo.run(geo.Project("couche", mesh=mesh, phases=[k0]))["K0"]
    >>> cut = geo_post.section(result, (2, 0), (2, 4))
    >>> [round(float(v)) for v in cut.values(result.stress_points.syy)[[0, -1]]]  # base and surface
    [-72000, 0]
    """
    a, b = (float(start[0]), float(start[1])), (float(end[0]), float(end[1]))
    try:
        raw = _grain.geo_mesh_section(results.mesh._raw(), a, b, results.element_active.tolist())
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    if not raw["pieces"]:
        raise ModelError(f"section: the line from {a} to {b} does not cross the active soil")
    s = np.asarray([p[0] for p in raw["points"]], dtype=np.float64)
    element = np.asarray([raw["pieces"][p[1]][0] for p in raw["points"]], dtype=np.int64)
    share = s / np.hypot(b[0] - a[0], b[1] - a[1])
    return Section(start=a, end=b, s=s, x=a[0] + share * (b[0] - a[0]), y=a[1] + share * (b[1] - a[1]),
                   element=element, recovery=coerce(Recovery, recovery, "recovery"),
                   _weights=np.asarray(raw["weights"], dtype=np.float64), _results=results)

@keywords
def nodal_values(results: PhaseResults, stress_point_values: npt.ArrayLike, *,
                 recovery: Recovery | str = Recovery.EXTRAPOLATION) -> FloatArray:
    """A quantity known at the stress points of a phase, carried to the nodes of the mesh.

    Parameters
    ----------
    results : PhaseResults
        The results of the phase.
    stress_point_values : array_like
        One value per stress point: a column of ``results.stress_points``, or any array computed
        from them.
    recovery : Recovery or str, optional
        The extrapolation of each element, or the patch recovery of Zienkiewicz and Zhu.

    Returns
    -------
    ndarray, shape (n,)
        One value per node: inside a soil, the value recovered from its elements; on a boundary, the
        mean over the soils around the node; NaN at the nodes of no active soil.

    See Also
    --------
    section : Along a line, where the two values of a boundary are kept apart.

    References
    ----------
    Zienkiewicz and Zhu, Int. J. Numer. Meth. Eng. 33 (1992), 1331-1364: the superconvergent patch
    recovery.

    Examples
    --------
    >>> from grain import geo, geo_post
    >>> soil = geo.SoilMaterial("sable", model="linear_elastic", gamma_unsat=18e3, E=30e6, nu=0.3)
    >>> mesh = geo.mesh_layered_rectangle((0, 5), (0, 4), element_size=1.0)
    >>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: soil})
    >>> result = geo.run(geo.Project("couche", mesh=mesh, phases=[k0]))["K0"]
    >>> syy = geo_post.nodal_values(result, result.stress_points.syy)
    >>> round(float(syy.min()))  # at the base: -18e3 x 4
    -72000
    """
    nodal = _element_values(results, stress_point_values, coerce(Recovery, recovery, "recovery"))
    return np.asarray(_grain.geo_nodal_means(results.mesh._raw(), nodal), dtype=np.float64)

@keywords
def write_paraview(results: ProjectResults, path: str | Path, *,
                   recovery: Recovery | str = Recovery.EXTRAPOLATION) -> list[Path]:
    """Write the results of every phase for ParaView, as VTK files.

    Open in ParaView the collections: ``<path>_sol.pvd`` (the soil), ``<path>_points.pvd`` (the
    stress points) and ``<path>_structures.pvd``; their time is the number of the phase, from 1.
    Each reads one VTU file per phase written beside it; the states kept during a phase
    (``CalculationOptions.kept_steps``) come before it, at a time that grows with their step from
    the number of the phase before: played in ParaView, they animate the whole calculation. The
    views in time of a dynamic phase make ``<path>_dynamique_<phase>.pvd``, in seconds.

    Parameters
    ----------
    results : ProjectResults
        The results of the project; the phases that were not calculated are left out.
    path : str or Path
        The beginning of the names of the files, without extension; its folder exists.
    recovery : Recovery or str, optional
        How the quantities of the stress points are carried to the nodes of the soil.

    Returns
    -------
    list of Path
        The files written, the collections first.

    Raises
    ------
    ModelError
        A file cannot be written.

    Notes
    -----
    The mesh is written with its own elements, quadratic (T6) or quartic (T15): raise "Nonlinear
    Subdivision Level" in ParaView to see their curved fields. The positions are not deformed;
    "Warp By Vector" with ``displacement [m]`` deforms them. SI units, in the names of the fields.
    Fields of the structures: ``kind`` is 0 for a plate, 1 a geogrid, 2 an interface, 3 an embedded
    beam, 4 an anchor, 5 a point spring, 6 a line spring; ``index`` is its
    number from 1 in its list.

    See Also
    --------
    write_csv : The same values as a table.

    References
    ----------
    Kitware, VTK File Formats: XML UnstructuredGrid files and PVD collections.

    Examples
    --------
    >>> import tempfile
    >>> from grain import geo, geo_post
    >>> soil = geo.SoilMaterial("sable", model="linear_elastic", gamma_unsat=18e3, E=30e6, nu=0.3)
    >>> mesh = geo.mesh_layered_rectangle((0, 5), (0, 4), element_size=1.0)
    >>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: soil})
    >>> results = geo.run(geo.Project("couche", mesh=mesh, phases=[k0]))
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     [p.name for p in geo_post.write_paraview(results, f"{folder}/couche")]
    ['couche_sol.pvd', 'couche_points.pvd', 'couche_sol_001.vtu', 'couche_points_001.vtu']
    """
    method = coerce(Recovery, recovery, "recovery")
    try:
        return [Path(p) for p in results._calculation.write_paraview(str(path), method.value)]
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None

@keywords
def write_csv(results: ProjectResults, path: str | Path, *, phase: int | str | Phase,
              content: ExportContent | str = ExportContent.SOIL, style: CsvStyle | str = CsvStyle.STANDARD,
              recovery: Recovery | str = Recovery.EXTRAPOLATION) -> Path:
    """Write the results of a phase as a table, one line per point.

    Parameters
    ----------
    results : ProjectResults
        The results of the project.
    path : str or Path
        The file, replaced if it exists.
    phase : int, str or Phase
        The phase, as ``results[phase]``: its number from 1, its name or itself.
    content : ExportContent or str, optional
        The nodes of the soil, its stress points or the structures.
    style : CsvStyle or str, optional
        The separator of the columns and the decimal mark.
    recovery : Recovery or str, optional
        How the quantities of the stress points are carried to the nodes of the soil.

    Returns
    -------
    Path
        The file written.

    Raises
    ------
    NotFoundError
        No such phase in the results.
    ModelError
        The phase was not calculated, or has nothing of that content.

    Notes
    -----
    The first line names the columns with their unit, SI; a cell is empty where the quantity has no
    object. The numbers are the shortest that read back to the same value.

    See Also
    --------
    write_paraview : The results on their mesh, for ParaView.

    References
    ----------
    RFC 4180, Common Format and MIME Type for Comma-Separated Values files; the French style is what a
    spreadsheet reads with French regional settings.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> from grain import geo, geo_post
    >>> soil = geo.SoilMaterial("sable", model="linear_elastic", gamma_unsat=18e3, E=30e6, nu=0.3)
    >>> mesh = geo.mesh_layered_rectangle((0, 5), (0, 4), element_size=1.0)
    >>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: soil})
    >>> results = geo.run(geo.Project("couche", mesh=mesh, phases=[k0]))
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     file = geo_post.write_csv(results, f"{folder}/couche.csv", phase="K0", content="stress_points")
    ...     file.read_text(encoding="utf-8").split(",")[:7]
    ['x [m]', 'y [m]', 'element', 'cluster', 'material', 'status', 'sxx [Pa]']
    """
    wanted = results[phase]
    number = next(i for i, r in enumerate(results) if r is wanted)
    what, notation = coerce(ExportContent, content, "content"), coerce(CsvStyle, style, "style")
    separator, decimal = (";", ",") if notation is CsvStyle.FRENCH else (",", ".")
    try:
        text = results._calculation.csv(number, what.value, coerce(Recovery, recovery, "recovery").value, separator, decimal)
    except (ValueError, RuntimeError) as e:
        raise _from_extension(e) from None
    if text.count("\n") < 2:
        raise ModelError(f"write_csv: phase {wanted.phase.name!r} has no result of content {what.value!r}")
    file = Path(path)
    file.write_text(text, encoding="utf-8", newline="")
    return file

def _element_values(results: PhaseResults, values: npt.ArrayLike, recovery: Recovery) -> list[list[float]]:
    """The values at the nodes of each element, recovered from one value per stress point."""
    column = np.asarray(values, dtype=np.float64)
    element = results.stress_points.element
    if column.shape != element.shape:
        raise ModelError(f"values: one per stress point of the phase expected ({len(element)}), got the shape "
                         f"{column.shape}")
    of_element: list[list[float]] = [[] for _ in range(len(results.mesh.elements))]
    for e, v in zip(element.tolist(), column.tolist(), strict=True):
        of_element[e].append(v)
    recovered: list[list[float]] = _grain.geo_recovered_values(results.mesh._raw(), of_element, recovery.value)
    return recovered
