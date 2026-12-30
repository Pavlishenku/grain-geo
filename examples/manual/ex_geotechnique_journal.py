# A block of clay compressed beyond its strength 2 c: the journal shows the steps accepted, then the
# steps refused and shortened until the phase stops.
from grain import geo, geo_journal
from grain.units import MPa, kPa

c, load = 20 * kPa, 50 * kPa
clay = geo.SoilMaterial("clay", model=geo.SoilModel.MOHR_COULOMB, gamma_unsat=0.0, E=30 * MPa, nu=0.25, c=c, phi=0.0)
mesh = geo.mesh_layered_rectangle((0, 1), (0, 1), element_size=1.0)
supports = geo.BoundaryConditions(x_min=geo.Fixity.NORMAL, x_max=geo.Fixity.FREE,
                                  y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.FREE)
start = geo.Phase("start", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: clay})
press = geo.Phase("press", parent=start, soil={1: clay}, arc_length=False,
                  line_loads=[geo.LineLoad((0, 1), (1, 1), qy=-load)])
r = geo.run(geo.Project("block", mesh=mesh, phases=[start, press], boundary=supports))

journal = r["press"].journal
accepted = [t for t in journal.trials if t.outcome is geo_journal.TrialOutcome.ACCEPTED]
refused = len(journal.trials) - len(accepted)
print(f"{len(accepted)} steps accepted, {refused} trials refused, {journal.unknowns} unknowns")
for t in journal.trials[:8]:
    print(f"  from {t.start:.3f} to {t.start + t.increment:.3f}: {t.iterations} iteration(s), {t.outcome}")
reached = accepted[-1].start + accepted[-1].increment
print(f"last load accepted {reached * load / kPa:.2f} kPa, strength 2 c = {2 * c / kPa:.0f} kPa")
print(r["press"].message)
assert reached * load < 1.01 * 2 * c and reached * load > 0.99 * 2 * c

text = geo_journal.journal_text(r)
assert "Phase 1 « press »" in text
