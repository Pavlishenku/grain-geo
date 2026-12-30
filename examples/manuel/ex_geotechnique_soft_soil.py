# Soft Soil : une colonne d'argile molle de 4 m, normalement consolidée par la procédure K0
# (c = 0, φ = 25°, λ* = 0,1, κ* = 0,02), reçoit en tête 50 kPa puis 50 kPa de plus (déplacements
# remis à zéro), sans déplacement latéral. Chaque point suit le chemin K0nc, où p' est
# proportionnel à σ'_v : ε = -λ* ln(σ'_v1 / σ'_v0), et le tassement fermé s'intègre sur la hauteur.
# Puis la même colonne, surconsolidée par un POP de 60 kPa (c = 10 kPa), recharge sous 40 kPa :
# élastique, avec le module E_ur = 3 (1 - 2 ν_ur)(p' + c cot φ) / κ*. Enfin, avec le fluage de Soft
# Soil Creep (μ* = 0,004), chargée en un jour puis laissée dix ans sous sa charge.
import math

from grain import geo

H, B, gamma = 4.0, 0.5, 16e3
indices = geo.SoftSoil(lambda_star=0.1, kappa_star=0.02, nu_ur=0.15)


def colonne(sol: geo.SoilMaterial, charges: list[float]) -> tuple[geo.Mesh, geo.PhaseResults]:
    maillage = geo.mesh_layered_rectangle((0, B), (0, H), element_size=0.25)
    phases = [geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sol})]
    total = 0.0
    for i, q in enumerate(charges):
        total += q
        phases.append(geo.Phase(f"charge {i + 1}", parent=phases[-1], soil={1: sol}, reset_displacements=i > 0,
                                line_loads=[geo.LineLoad((0, H), (B, H), qy=-total)]))
    projet = geo.Project("colonne", mesh=maillage, phases=phases)
    return maillage, geo.run(projet)[phases[-1].name]


argile = geo.SoilMaterial("argile", model=geo.SoilModel.SOFT_SOIL, c=0.0, phi=math.radians(25),
                          gamma_unsat=gamma, gamma_sat=gamma, soft_soil=indices)
q1, q2 = 50e3, 50e3
maillage, r = colonne(argile, [q1, q2])
tete = maillage.nodes[:, 1] == H


def G(x: float) -> float:
    return ((gamma * H + x) * math.log(gamma * H + x) - x * math.log(x)) / gamma


ferme = -indices.lambda_star * (G(q1 + q2) - G(q1))
tassement = r.displacement[tete, 1].mean()
print(f"tassement sous q2 : {tassement * 1e3:.3f} mm (forme fermée {ferme * 1e3:.3f} mm)")
points = r.stress_points
print(f"points sur le cap : {(points.status == geo.PlasticStatus.CAP).mean():.0%}")
print(f"σ'_h / σ'_v : {(points.sxx / points.syy).mean():.4f} (K0nc = {1 - math.sin(math.radians(25)):.4f})")

surconsolidee = geo.SoilMaterial("argile", model=geo.SoilModel.SOFT_SOIL, c=10e3, phi=math.radians(25),
                                 gamma_unsat=gamma, gamma_sat=gamma, soft_soil=indices, POP=60e3)
_, r2 = colonne(surconsolidee, [40e3])
elastique = (r2.stress_points.status == geo.PlasticStatus.ELASTIC).mean()
print(f"surconsolidée (POP = 60 kPa) sous 40 kPa : {r2.displacement[tete, 1].mean() * 1e3:.3f} mm, "
      f"{elastique:.0%} des points élastiques")

JOUR = 86400.0
fluante = geo.SoilMaterial("argile", model=geo.SoilModel.SOFT_SOIL, c=10e3, phi=math.radians(25), gamma_unsat=gamma,
                           gamma_sat=gamma, POP=60e3,
                           soft_soil=geo.SoftSoil(lambda_star=0.1, kappa_star=0.02, creep=geo.Creep(mu_star=0.004)))
depart = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: fluante})
charge = geo.Phase("charge", parent=depart, soil={1: fluante}, duration=JOUR,
                   line_loads=[geo.LineLoad((0, H), (B, H), qy=-40e3)])
attente = geo.Phase("dix ans", parent=charge, soil={1: fluante}, duration=3650 * JOUR,
                    line_loads=charge.line_loads, control=geo.PhaseControl(first_step=0.001))
r3 = geo.run(geo.Project("fluage", mesh=maillage, phases=[depart, charge, attente]))
print("avec fluage : " + ", ".join(f"{p.displacement[tete, 1].mean() * 1e3:.2f} mm à {p.time / JOUR:.0f} jours"
                                   for p in (r3["charge"], r3["dix ans"])))
assert abs(tassement / ferme - 1) < 1e-3
