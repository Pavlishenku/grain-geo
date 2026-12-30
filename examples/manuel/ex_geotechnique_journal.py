# Un bloc d'argile comprimé au-delà de sa résistance 2 c : le journal montre les pas acceptés, puis
# les pas refusés et raccourcis jusqu'à l'arrêt de la phase.
from grain import geo, geo_journal
from grain.units import MPa, kPa

c, charge = 20 * kPa, 50 * kPa
argile = geo.SoilMaterial("argile", model=geo.SoilModel.MOHR_COULOMB, gamma_unsat=0.0, E=30 * MPa, nu=0.25, c=c, phi=0.0)
maillage = geo.mesh_layered_rectangle((0, 1), (0, 1), element_size=1.0)
appuis = geo.BoundaryConditions(x_min=geo.Fixity.NORMAL, x_max=geo.Fixity.FREE,
                                y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.FREE)
debut = geo.Phase("début", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: argile})
presse = geo.Phase("presse", parent=debut, soil={1: argile}, arc_length=False,
                   line_loads=[geo.LineLoad((0, 1), (1, 1), qy=-charge)])
r = geo.run(geo.Project("bloc", mesh=maillage, phases=[debut, presse], boundary=appuis))

journal = r["presse"].journal
acceptes = [t for t in journal.trials if t.outcome is geo_journal.TrialOutcome.ACCEPTED]
refuses = len(journal.trials) - len(acceptes)
print(f"{len(acceptes)} pas acceptés, {refuses} essais refusés, {journal.unknowns} inconnues")
for t in journal.trials[:8]:
    print(f"  de {t.start:.3f} à {t.start + t.increment:.3f} : {t.iterations} itération(s), {t.outcome}")
atteint = acceptes[-1].start + acceptes[-1].increment
print(f"dernière charge acceptée {atteint * charge / kPa:.2f} kPa, résistance 2 c = {2 * c / kPa:.0f} kPa")
print(r["presse"].message)
assert atteint * charge < 1.01 * 2 * c and atteint * charge > 0.99 * 2 * c

texte = geo_journal.journal_text(r)
assert "Phase 1 « presse »" in texte
