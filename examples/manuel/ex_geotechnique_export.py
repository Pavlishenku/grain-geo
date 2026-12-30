# Export d'une charge sur deux couches : fichiers pour ParaView, étapes de la charge comprises,
# tableau relu avec le module csv.
import csv
import tempfile

from grain import geo, geo_post

sable = geo.SoilMaterial("sable", E=30e6, nu=0.3, c=2e3, phi=0.6, gamma_unsat=18e3)
limon = geo.SoilMaterial("limon", E=10e6, nu=0.3, c=15e3, phi=0.45, gamma_unsat=17e3)
maillage = geo.mesh_layered_rectangle((0, 12), (0, 6), element_size=1.0, layer_boundaries=[3])
sols = {1: sable, 2: limon}
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sols)
charge = geo.Phase("remblai", parent=k0, soil=sols, line_loads=[geo.LineLoad((0, 6), (3, 6), qy=-40e3)])
resultats = geo.run(geo.Project("deux couches", mesh=maillage, phases=[k0, charge]),
                    options=geo.CalculationOptions(kept_steps=3))
for etat in resultats["remblai"].kept_steps:
    print(f"étape {etat.steps} sur {resultats['remblai'].steps} : ΣMstage = {etat.sum_m_stage:.2f}, "
          f"tassement maximal {-etat.displacement[:, 1].min() * 1e3:.2f} mm")

with tempfile.TemporaryDirectory() as dossier:
    for fichier in geo_post.write_paraview(resultats, f"{dossier}/remblai"):
        print(fichier.name)
    tableau = geo_post.write_csv(resultats, f"{dossier}/remblai.csv", phase="remblai")
    with tableau.open(encoding="utf-8", newline="") as f:
        lignes = list(csv.DictReader(f))

limite = [li for li in lignes if float(li["x [m]"]) == 0 and float(li["y [m]"]) == 3]
for li in limite:  # deux lignes au nœud de la limite des couches, une par sol
    print(f"cluster {li['cluster']} : sxx = {float(li['sxx [Pa]']) / 1e3:.1f} kPa, uy = "
          f"{float(li['displacement_y [m]']) * 1e3:.2f} mm")
