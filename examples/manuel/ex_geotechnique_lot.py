# Trois profondeurs de fouille calculées à la fois : un projet et un maillage par variante, soulèvement
# du fond comparé à sa forme fermée.
from grain import geo, geo_batch
from grain.units import MPa, kN

E, nu, gamma, H_argile = 20 * MPa, 0.3, 18 * kN, 8.0
sable = geo.SoilMaterial("sable", model=geo.SoilModel.LINEAR_ELASTIC, E=E, nu=nu, gamma_unsat=gamma)
argile = geo.SoilMaterial("argile", model=geo.SoilModel.LINEAR_ELASTIC, E=E, nu=nu, gamma_unsat=gamma)


def fouille(profondeur: float) -> geo.Project:
    """Une couche de sable de cette profondeur, excavée sur toute la largeur au-dessus de l'argile."""
    maillage = geo.mesh_layered_rectangle((0, 1), (0, H_argile + profondeur), element_size=1.0,
                                          layer_boundaries=[H_argile])
    k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: argile, 2: sable})
    excavation = geo.Phase("excavation", parent=k0, soil={1: argile})
    return geo.Project(f"fouille de {profondeur:g} m", mesh=maillage, phases=[k0, excavation])


profondeurs = [1.0, 2.0, 3.0]
lot = geo_batch.run_batch([fouille(p) for p in profondeurs])
for profondeur, r in zip(profondeurs, lot):
    assert r.completed and r.results is not None, r.error
    fond = r.project.mesh.nodes[:, 1] == H_argile
    soulevement = r.results["excavation"].displacement[fond, 1].mean()
    attendu = gamma * profondeur * H_argile * (1 + nu) * (1 - 2 * nu) / (E * (1 - nu))
    print(f"{r.project.title} : soulèvement {1e3 * soulevement:.2f} mm (forme fermée {1e3 * attendu:.2f} mm)")
    assert abs(soulevement - attendu) < 1e-6 * attendu
