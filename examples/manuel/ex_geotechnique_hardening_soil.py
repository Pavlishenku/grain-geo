# Hardening Soil : une colonne de sable de 4 m, normalement consolidée par la procédure K0
# (c = 0, φ = 35°, E50_ref = Eoed_ref = 30 MPa, Eur_ref = 90 MPa, m = 0,5), reçoit en tête une
# charge de 100 kPa, sans déplacement latéral. Chaque point suit le chemin K0nc avec la raideur
# tangente E_oed = Eoed_ref (σ'_v / p_ref)^m : le tassement fermé s'intègre sur la hauteur.
# Puis la même colonne, surconsolidée par un POP de 50 kPa, recharge sous 40 kPa : élastique,
# et tasse moins avec la raideur aux petites déformations (HSsmall).
import dataclasses
import math

from grain import geo

H, B, gamma, q = 4.0, 0.5, 20e3, 100e3
raideur = geo.HardeningSoil(E50_ref=30e6, Eoed_ref=30e6, Eur_ref=90e6, m=0.5)


def colonne(sol: geo.SoilMaterial, charge: float) -> tuple[geo.Mesh, geo.PhaseResults]:
    maillage = geo.mesh_layered_rectangle((0, B), (0, H), element_size=0.25)
    k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sol})
    charge_phase = geo.Phase("charge", parent=k0, soil={1: sol},
                             line_loads=[geo.LineLoad((0, H), (B, H), qy=-charge)])
    projet = geo.Project("colonne", mesh=maillage, phases=[k0, charge_phase])
    return maillage, geo.run(projet)["charge"]


sable = geo.SoilMaterial("sable", model=geo.SoilModel.HARDENING_SOIL, c=0.0, phi=math.radians(35),
                         gamma_unsat=gamma, gamma_sat=gamma, hardening=raideur)
maillage, r = colonne(sable, q)
tete = maillage.nodes[:, 1] == H
m, p_ref, E = raideur.m, raideur.p_ref, raideur.Eoed_ref
ferme = -p_ref ** m * ((gamma * H + q) ** (2 - m) - q ** (2 - m) - (gamma * H) ** (2 - m)) / (
    E * (1 - m) * (2 - m) * gamma)
tassement = r.displacement[tete, 1].mean()
print(f"tassement normalement consolidé : {tassement * 1e3:.3f} mm (forme fermée {ferme * 1e3:.3f} mm)")
points = r.stress_points
profond = points.y < H - 0.5
print(f"points sur le cap : {(points.status[profond] == geo.PlasticStatus.CAP).mean():.0%}")
print(f"σ'_h / σ'_v : {(points.sxx[profond] / points.syy[profond]).mean():.4f} "
      f"(K0nc = {1 - math.sin(math.radians(35)):.4f})")

surconsolide = geo.SoilMaterial("sable", model=geo.SoilModel.HARDENING_SOIL, c=0.0, phi=math.radians(35),
                                gamma_unsat=gamma, gamma_sat=gamma, hardening=raideur, POP=50e3)
_, r2 = colonne(surconsolide, 40e3)
elastique = (r2.stress_points.status[r2.stress_points.y < H - 0.5] == geo.PlasticStatus.ELASTIC).mean()
print(f"surconsolidé (POP = 50 kPa) sous 40 kPa : {r2.displacement[tete, 1].mean() * 1e3:.3f} mm, "
      f"{elastique:.0%} des points élastiques")

petites = dataclasses.replace(raideur, small_strain=geo.SmallStrainStiffness(G0_ref=120e6, gamma_07=1.5e-4))
_, r3 = colonne(dataclasses.replace(surconsolide, hardening=petites), 40e3)
rapport = r3.stress_points.stiffness_ratio
print(f"avec HSsmall : {r3.displacement[tete, 1].mean() * 1e3:.3f} mm, "
      f"G / G_ur de {rapport.min():.2f} à {rapport.max():.2f}")
assert abs(tassement / ferme - 1) < 5e-3
assert abs(r3.displacement[tete, 1].mean()) < abs(r2.displacement[tete, 1].mean())
