# Calage d'un sable de Hardening Soil sur trois essais triaxiaux drainés (grain.calibration).
# Les mesures sont fabriquées : l'hyperbole du modèle pour E50 = 30 MPa à 100 kPa, m = 0,5 et
# φ' = 35°, plus une erreur connue de quelques kPa, alternée. Le calage part de paramètres faux et
# doit les retrouver, à la précision que donnent les mesures.
import math

from grain import calibration, geo, lab

E50_ref, m, phi, R_f = 30e6, 0.5, math.radians(35), 0.9


def mesures(cellule: float, erreur: float) -> list[tuple[float, float]]:
    """Le déviateur mesuré à la pression de cellule donnée, ε_a en abscisse."""
    q_f = cellule * 2 * math.sin(phi) / (1 - math.sin(phi))
    E_i, q_a = 2 * E50_ref * (cellule / 100e3) ** m / (2 - R_f), q_f / R_f
    deformations = (0.001, 0.002, 0.004, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05)
    return [(e, min(q_f, E_i * e / (1 + E_i * e / q_a)) + erreur * (-1) ** k) for k, e in enumerate(deformations)]


essais = [
    calibration.Experiment(lab.Triaxial(cellule, axial_strain=0.05, preconsolidation=2000e3, steps=50),
                           [calibration.Curve(mesures(cellule, 3e3), scale=3e3)], name=f"CD {cellule / 1e3:.0f}")
    for cellule in (50e3, 100e3, 300e3)]

depart = geo.SoilMaterial("sable", model=geo.SoilModel.HARDENING_SOIL, c=0.0, phi=math.radians(30),
                          hardening=geo.HardeningSoil(E50_ref=15e6, Eoed_ref=15e6, Eur_ref=45e6, m=0.7, R_f=R_f))
calage = calibration.calibrate(depart, essais, [
    calibration.Parameter("hardening.E50_ref", 15e6, 5e6, 80e6,
                          tied={"hardening.Eoed_ref": 1.0, "hardening.Eur_ref": 3.0}),
    calibration.Parameter("hardening.m", 0.7, 0.3, 1.0),
    calibration.Parameter("phi", math.radians(30), math.radians(25), math.radians(45))])

E, puissance, frottement = calage.estimates
# les écarts types ; nan : les mesures ne déterminent pas le paramètre
s_E, s_m, s_phi = (e.deviation or math.nan for e in calage.estimates)
print(f"E50 = {E.value / 1e6:.1f} ± {s_E / 1e6:.1f} MPa (30)")
print(f"m = {puissance.value:.2f} ± {s_m:.2f} (0,50)")
print(f"φ' = {math.degrees(frottement.value):.1f} ± {math.degrees(s_phi):.1f}° (35)")
print(f"écart-type des résidus : {3 * math.sqrt(calage.variance):.1f} kPa (erreur posée : 3,0 kPa)")
print(f"corrélation E50 - φ' : {calage.correlation[0, 2]:.2f}")
assert calage.converged
assert abs(E.value - E50_ref) < 3 * s_E and abs(puissance.value - m) < 3 * s_m
assert abs(frottement.value - phi) < 3 * s_phi
# le matériau calé sert au projet comme un autre
loi = calage.material.hardening
assert loi is not None and loi.Eur_ref == 3 * loi.E50_ref
