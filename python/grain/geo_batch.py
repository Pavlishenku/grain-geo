"""Independent geotechnical projects calculated in one batch.

:func:`run_batch` calculates several projects, side by side on the cores of the machine, and returns their
results in the order given. They are those of :func:`grain.geo.run`, bit for bit, whatever the number of
projects calculated at once. A project that is refused keeps its error and does not stop the others.

The settlement q H / E_oed of a layer for three moduli:

>>> from grain import geo, geo_batch
>>> def layer(E):
...     soil = geo.SoilMaterial("argile", model="linear_elastic", E=E, nu=0.0)
...     mesh = geo.mesh_layered_rectangle((0, 1), (0, 4), element_size=1.0)
...     k0 = geo.Phase("K0", kind="k0_procedure", soil={1: soil})
...     fill = geo.Phase("remblai", parent=k0, soil={1: soil}, line_loads=[geo.LineLoad((0, 4), (1, 4), qy=-50e3)])
...     return geo.Project(f"E = {E / 1e6:g} MPa", mesh=mesh, phases=[k0, fill])
>>> batch = geo_batch.run_batch([layer(E) for E in (5e6, 10e6, 20e6)])
>>> [round(-1e3 * float(b.results["remblai"].displacement[:, 1].min()), 3) for b in batch]
[40.0, 20.0, 10.0]
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from grain import _grain
from grain._enums import Choice
from grain._guard import keywords
from grain.errors import ModelError, NotFoundError, _from_extension
from grain.geo import CalculationOptions, CalculationProgress, Project, ProjectResults, _project_results

__all__ = ["BatchStatus", "BatchResult", "BatchResults", "run_batch"]

class BatchStatus(Choice):
    """How the calculation of a project of a batch ended."""

    CALCULATED = "calculated"
    REFUSED = "refused"
    STOPPED = "stopped"

@dataclasses.dataclass(frozen=True)
class BatchResult:
    """The outcome of a project of a batch.

    Attributes
    ----------
    project : Project
        The project.
    status : BatchStatus
        How its calculation ended.
    results : ProjectResults or None
        Its results; those reached when the batch was stopped during the calculation, None for a
        project refused or never begun.
    error : ModelError or None
        Why the project was refused, the error :func:`grain.geo.run` raises.
    duration : float
        The time the calculation took [s].
    """

    project: Project
    status: BatchStatus
    results: ProjectResults | None
    error: ModelError | None
    duration: float

    @property
    def completed(self) -> bool:
        """Whether every phase was calculated to its end."""
        return self.status is BatchStatus.CALCULATED and self.results is not None and all(r.completed for r in self.results)

class BatchResults(Sequence[BatchResult]):
    """The outcomes of a batch, in the order of its projects: ``batch[1]`` (numbered from 1) or
    ``batch[project]``; iterable.

    Examples
    --------
    >>> from grain import geo, geo_batch
    >>> soil = geo.SoilMaterial("argile", model="linear_elastic", E=10e6, nu=0.3)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 4), element_size=1.0)
    >>> column = geo.Project("colonne", mesh=mesh, phases=[geo.Phase("K0", kind="k0_procedure", soil={1: soil})])
    >>> batch = geo_batch.run_batch([column])
    >>> len(batch), batch[1] is batch[column], batch[column].completed
    (1, True, True)
    """

    def __init__(self, results: Sequence[BatchResult]) -> None:
        self._results = tuple(results)

    def __len__(self) -> int:
        return len(self._results)

    def __iter__(self) -> Iterator[BatchResult]:
        return iter(self._results)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, Project):
            for r in self._results:
                if r.project is key:
                    return r
            raise NotFoundError(f"BatchResults: project {key.title!r} is not in the batch")
        if isinstance(key, int) and not isinstance(key, bool):
            if not 1 <= key <= len(self._results):
                raise NotFoundError(f"BatchResults: project {key} out of 1 .. {len(self._results)}")
            return self._results[key - 1]
        raise TypeError("BatchResults: index by number (from 1) or Project")

    def __repr__(self) -> str:
        done = sum(r.completed for r in self._results)
        return f"BatchResults({done} of {len(self._results)} projects completed)"

class _Progress:
    """The progress callable of :func:`run_batch` as the extension calls it: the indices mapped to the
    project and its Phase, and what it raised, which the extension could not tell from its own errors."""

    def __init__(self, projects: Sequence[Project], user: Callable[[Project, CalculationProgress], bool | None]) -> None:
        self._projects = projects
        self._user = user
        self.raised: Exception | None = None

    def __call__(self, project: int, phase: int, step: int, iterations: int, sum_m_stage: float, sum_msf: float,
                 time: float) -> bool | None:
        p = self._projects[project]
        try:
            return self._user(p, CalculationProgress(p.phases[phase], step, iterations, sum_m_stage, sum_msf, time))
        except Exception as e:
            self.raised = e
            raise

@keywords
def run_batch(projects: Sequence[Project], *, simultaneous: int | None = None, options: CalculationOptions | None = None,
              progress: Callable[[Project, CalculationProgress], bool | None] | None = None) -> BatchResults:
    """Calculate independent projects, several at once.

    Each calculation takes the next project of the list until none is left. Side by side they share the
    threads of the machine, unless ``options.threads`` says how many each one uses: many small projects
    gain the most, a single one nothing.

    Parameters
    ----------
    projects : sequence of Project
        The projects, each given once.
    simultaneous : int or None
        How many are calculated at once, at least 1 (None: as many as the machine has threads).
        All the results are held in memory.
    options : CalculationOptions or None
        Control parameters, the same for every project (None: the defaults).
    progress : callable or None
        Called with the project and a :class:`grain.geo.CalculationProgress` after every accepted step,
        never twice at once. Returning False stops the batch: the calculations under way return the state
        they reached, the others do not begin. An exception it raises stops the batch and is raised again.

    Returns
    -------
    BatchResults
        One :class:`BatchResult` per project, in the order given.

    Raises
    ------
    grain.ModelError
        A project given twice, or ``simultaneous`` below 1. A project refused by the kernel raises nothing:
        see :attr:`BatchResult.error`.

    Examples
    --------
    >>> from grain import geo, geo_batch
    >>> soil = geo.SoilMaterial("argile", model="linear_elastic", E=10e6, nu=0.3)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 4), element_size=1.0)
    >>> def column(name):
    ...     return geo.Project(name, mesh=mesh, phases=[geo.Phase("K0", kind="k0_procedure", soil={1: soil})])
    >>> good, empty = column("bon"), column("vide")
    >>> empty.phases[0].soil.clear()
    >>> batch = geo_batch.run_batch([good, empty])
    >>> [str(b.status) for b in batch], type(batch[2].error).__name__
    (['calculated', 'refused'], 'ModelError')
    """
    given = list(projects)
    if len({id(p) for p in given}) != len(given):
        raise ModelError("run_batch: a project is given twice")
    if simultaneous is not None and (isinstance(simultaneous, bool) or simultaneous < 1):
        raise ModelError(f"run_batch: simultaneous = {simultaneous}, expected at least 1")
    opts = options if options is not None else CalculationOptions()
    relay = None if progress is None else _Progress(given, progress)
    try:
        raw = _grain.geo_run_batch([p._raw() for p in given], opts._raw(), simultaneous or 0, relay)
    except (ValueError, RuntimeError) as e:
        if relay is not None and relay.raised is not None:
            raise relay.raised from None
        raise _from_extension(e) from None
    return BatchResults([
        BatchResult(project, BatchStatus(status), None if calculation is None else _project_results(project, calculation),
                    ModelError(message) if message else None, seconds)
        for project, (status, calculation, message, seconds) in zip(given, raw)])
