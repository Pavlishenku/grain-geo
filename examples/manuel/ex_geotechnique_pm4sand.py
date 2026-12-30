# Liquéfaction d'un sable propre de (N1)60 = 14 (PM4Sand) : ses paramètres tirés du pénétromètre, sa courbe de
# résistance cyclique, l'effet de la contrainte verticale, puis une couche de 5 m secouée par sa base.
from grain import geo, geo_dynamics, liquefaction
from grain.units import kPa

resistance = liquefaction.resistance_of_blow_count(14)
loi = liquefaction.pm4sand_of_blow_count(14)
print(f"résistance attendue CRR = {resistance:.3f}")
print(f"D_R = {loi.relative_density:.2f}, G_0 = {loi.shear_coefficient:.0f}, h_p0 = {loi.contraction_rate:.2f}")
sable = geo.SoilMaterial("sable", model=geo.SoilModel.PM4SAND, pm4sand=loi, gamma_unsat=19e3, gamma_sat=20e3,
                         drainage=geo.Drainage.UNDRAINED_A)

# nombre de cycles jusqu'à la liquéfaction, en cisaillement simple sous 1 atm
print("CSR     N (r_u = 95 %)   N (3 %)")
for point in liquefaction.strength_curve(sable, [0.10, 0.12, resistance, 0.20, 0.25]):
    assert point.cycles_to_pressure is not None and point.cycles_to_strain is not None
    print(f"{point.stress_ratio:.3f} {point.cycles_to_pressure:12.1f} {point.cycles_to_strain:12.1f}")
sous_400 = liquefaction.cyclic_resistance(sable, test=liquefaction.CyclicShear(vertical_pressure=400 * kPa))
print(f"sous 400 kPa : CRR = {sous_400:.3f}, K_σ = {sous_400 / resistance:.2f}")

# une couche saturée de 5 m : mise en place par une procédure K0 avec un Mohr-Coulomb, puis le séisme
en_place = geo.SoilMaterial("sable en place", c=100.0, phi=loi.phi_cv, K0=0.5, gamma_unsat=19e3, gamma_sat=20e3)
nappe = geo.PhreaticLevel([(0, 5), (1, 5)])
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: en_place}, phreatic_level=nappe)
secousse = geo_dynamics.ImposedMotion(geo_dynamics.HarmonicSignal(2.0, amplitude=0.10 * 9.81))
lie = geo_dynamics.SideBoundary.TIED
dynamique = geo_dynamics.Dynamics(
    duration=5.0, time_step=0.01,
    boundaries=geo_dynamics.DynamicBoundaries(x_min=lie, x_max=lie, base=geo_dynamics.RigidBase(x=secousse)),
    output=geo_dynamics.DynamicOutput(stress_points=[(0.5, 0.2), (0.5, 1.8), (0.5, 3.8)]))
seisme = geo.Phase("séisme", kind=geo.PhaseKind.DYNAMIC, parent=initiale, soil={1: sable}, phreatic_level=nappe,
                   dynamics=dynamique)
maillage = geo.mesh_layered_rectangle((0, 1), (0, 5), element_size=1.0)
resultat = geo.run(geo.Project("couche", mesh=maillage, phases=[initiale, seisme]))["séisme"].dynamics
assert resultat is not None
for suivi in resultat.stress_points:
    r_u = 1 - suivi.syy / suivi.syy[0]
    print(f"à {5 - suivi.position[1]:.1f} m : r_u = {r_u[100]:.2f} à 1 s, {r_u[200]:.2f} à 2 s, {r_u[-1]:.2f} à 5 s")
base = resultat.stress_points[0]
assert 0.9 < (1 - base.syy / base.syy[0]).max() < 1
