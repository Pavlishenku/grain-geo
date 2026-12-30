"""The journal of a geotechnical calculation: settings, convergence step by step, warnings, durations.

Each phase calculated by :func:`grain.geo.run` carries its :class:`PhaseJournal`
(``results[i].journal``): what it was calculated with, every step tried in order, accepted or
not, with the global error after each iteration, and how long it took. :func:`journal_text`
writes the journal of the whole calculation as a text to keep with the results.

>>> from grain import geo, geo_journal
>>> soil = geo.SoilMaterial("argile", model="mohr_coulomb", gamma_unsat=18e3, E=10e6, nu=0.3, c=5e3, phi=0.4)
>>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 4), element_size=1.0)
>>> k0 = geo.Phase("K0", kind="k0_procedure", soil={1: soil})
>>> load = geo.Phase("charge", parent=k0, soil={1: soil},
...                  line_loads=[geo.LineLoad((0, 4), (1, 4), qy=-50e3)])
>>> results = geo.run(geo.Project("couche", mesh=mesh, phases=[k0, load]))
>>> journal = results["charge"].journal
>>> sum(t.outcome is geo_journal.TrialOutcome.ACCEPTED for t in journal.trials) == results["charge"].steps
True
>>> all(t.errors[-1] <= journal.tolerance for t in journal.trials if t.outcome == "accepted")
True
>>> geo_journal.journal_text(results).splitlines()[2].startswith("durée des phases")
True
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

from grain._enums import Choice

if TYPE_CHECKING:
    from grain.geo import ProjectResults

__all__ = ["TrialOutcome", "StepTrial", "PhaseJournal", "journal_text"]

class TrialOutcome(Choice):
    """What became of a step tried."""

    ACCEPTED = "accepted"
    NOT_CONVERGED = "not_converged"
    TOO_LONG = "too_long"
    TURNS_BACK = "turns_back"
    RECALCULATED = "recalculated"

class StepTrial(NamedTuple):
    """A step tried from the state the phase had reached.

    Attributes
    ----------
    start : float
        Sum M_stage at its start [-]; Sum Msf in a safety phase.
    increment : float
        The increment of the same sum [-]; the one reached, under arc length.
    time_increment : float
        Its duration in the time of the soil [s]; 0 for a step without duration.
    arc_length : bool
        Whether it is made under arc length, instead of under the load or the time.
    second_try : bool
        Whether the same increment had just failed: made again with the line search.
    iterations : int
        Its iterations.
    errors : tuple of float
        The global error after each iteration [-], to compare with ``PhaseJournal.tolerance``: the
        largest one of the balances of forces and, in the coupled phases, of water. Empty in a
        thermal phase, whose solver gives none.
    outcome : TrialOutcome
        What became of it.
    duration : float
        How long it took to calculate [s].
    """

    start: float
    increment: float
    time_increment: float
    arc_length: bool
    second_try: bool
    iterations: int
    errors: tuple[float, ...]
    outcome: TrialOutcome
    duration: float

class PhaseJournal(NamedTuple):
    """How a phase was calculated.

    Attributes
    ----------
    calculated : bool
        False when the phase was not reached: everything else is then empty.
    started : datetime.datetime or None
        When its calculation began (UTC).
    duration : float
        How long it took [s].
    unknowns : int
        The free displacements and rotations, with the pressures of a phase that calculates them;
        the temperatures of a thermal phase; 0 for the K0 procedure.
    tolerance, first_step : float
        The tolerated global error and the first increment of Sum M_stage, those of the phase
        when it sets its own (:class:`grain.geo.PhaseControl`).
    local_error : bool
        Whether the errors at the stress points were controlled too.
    max_steps, max_iterations, threads : int
        The limits on the steps and on the iterations of a step, and the threads used.
    trials : tuple of StepTrial
        The steps tried, in order; those accepted are the steps of ``PhaseResults.history`` (a step
        of a dynamic phase may be divided into several).
    warnings : tuple of str
        What to know of the phase besides why it stopped, in French.
    """

    calculated: bool
    started: datetime.datetime | None
    duration: float
    unknowns: int
    tolerance: float
    first_step: float
    local_error: bool
    max_steps: int
    max_iterations: int
    threads: int
    trials: tuple[StepTrial, ...]
    warnings: tuple[str, ...]

    @classmethod
    def _of(cls, raw: Mapping[str, Any]) -> PhaseJournal:
        trials = tuple(StepTrial(start, increment, time_increment, arc_length, second_try, iterations, tuple(errors),
                                 TrialOutcome(outcome), duration)
                       for start, increment, time_increment, arc_length, second_try, iterations, errors, outcome, duration
                       in raw["trials"])
        started = datetime.datetime.fromtimestamp(raw["started"], datetime.timezone.utc) if raw["calculated"] else None
        return cls(calculated=raw["calculated"], started=started, duration=raw["duration"], unknowns=raw["unknowns"],
                   tolerance=raw["tolerance"], first_step=raw["first_step"], local_error=raw["local_error"],
                   max_steps=raw["max_steps"], max_iterations=raw["max_iterations"], threads=raw["threads"],
                   trials=trials, warnings=tuple(raw["warnings"]))

def journal_text(results: ProjectResults) -> str:
    """The journal of a calculation as a text, in French.

    The model, then for each phase its settings, its result, why it stopped, its warnings and a
    line per step tried: its start, increment, iterations, last error, duration and outcome.

    Parameters
    ----------
    results : ProjectResults
        The results of :func:`grain.geo.run`.

    Returns
    -------
    str
        The text, to print or to write to a file.
    
    Examples
    --------
    >>> from grain import geo, geo_journal
    >>> soil = geo.SoilMaterial("sable", model="linear_elastic", gamma_unsat=18e3, E=20e6, nu=0.3)
    >>> mesh = geo.mesh_layered_rectangle((0, 1), (0, 2), element_size=1.0)
    >>> weight = geo.Phase("poids propre", kind="gravity_loading", soil={1: soil})
    >>> text = geo_journal.journal_text(geo.run(geo.Project("colonne", mesh=mesh, phases=[weight])))
    >>> "Phase 0 « poids propre » : chargement par la gravité" in text
    True
    """
    text: str = results._calculation.journal()
    return text
