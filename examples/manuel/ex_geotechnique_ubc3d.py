# Liquéfaction d'un sable propre de (N1)60 = 14 (UBC3D-PLM) : ses paramètres tirés du pénétromètre, le facteur de
# densification calé sur la résistance attendue, puis une couche de 5 m secouée par sa base.
import dataclasses

from grain import geo, geo_dynamics, liquefaction
from grain.units import kPa

resistance = liquefaction.resistance_of_blow_count(14)
correlations = dataclasses.replace(liquefaction.ubc3d_of_blow_count(14), post_liquefaction_factor=0.02)
print(f"K_G = {correlations.K_G:.0f}, K_B = {correlations.K_B:.0f}, K_Gp = {correlations.K_Gp:.0f}, R_f = {correlations.R_f:.2f}")


def sable(densification: float) -> geo.SoilMaterial:
    loi = dataclasses.replace(correlations, densification_factor=densification)
    return geo.SoilMaterial("sable", model=geo.SoilModel.UBC3D_PLM, ubc3d=loi, gamma_unsat=19e3, gamma_sat=20e3,
                            drainage=geo.Drainage.UNDRAINED_A)


# f_dens : la résistance à 15 cycles sous 1 atm, K0 = 0,5, doit être celle de la corrélation
essai = liquefaction.CyclicShear(vertical_pressure=101.3 * kPa, K0=0.5)
print(f"résistance attendue CRR = {resistance:.3f}")
f_cale = liquefaction.densification_factor(correlations, resistance, test=essai)
for f_dens in (0.45, f_cale, 1.0):
    point = liquefaction.strength_curve(sable(f_dens), [resistance], essai)[0]
    assert point.cycles_to_pressure is not None
    print(f"f_dens = {f_dens:.2f} : r_u = 0,95 en {point.cycles_to_pressure:.1f} cycles")

# une couche saturée de 5 m : mise en place par une procédure K0 avec un Mohr-Coulomb, puis le séisme
en_place = geo.SoilMaterial("sable en place", c=100.0, phi=correlations.phi_cv, K0=0.5, gamma_unsat=19e3, gamma_sat=20e3)
nappe = geo.PhreaticLevel([(0, 5), (1, 5)])
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: en_place}, phreatic_level=nappe)
secousse = geo_dynamics.ImposedMotion(geo_dynamics.HarmonicSignal(2.0, amplitude=0.10 * 9.81))
lie = geo_dynamics.SideBoundary.TIED
dynamique = geo_dynamics.Dynamics(
    duration=5.0, time_step=0.01,
    boundaries=geo_dynamics.DynamicBoundaries(x_min=lie, x_max=lie, base=geo_dynamics.RigidBase(x=secousse)),
    output=geo_dynamics.DynamicOutput(stress_points=[(0.5, 0.2), (0.5, 1.8), (0.5, 3.8)]))
seisme = geo.Phase("séisme", kind=geo.PhaseKind.DYNAMIC, parent=initiale, soil={1: sable(f_cale)}, phreatic_level=nappe,
                   dynamics=dynamique)
maillage = geo.mesh_layered_rectangle((0, 1), (0, 5), element_size=1.0)
resultat = geo.run(geo.Project("couche", mesh=maillage, phases=[initiale, seisme]))["séisme"].dynamics
assert resultat is not None
for suivi in resultat.stress_points:
    r_u = 1 - suivi.syy / suivi.syy[0]
    print(f"à {5 - suivi.position[1]:.1f} m : r_u = {r_u[100]:.2f} à 1 s, {r_u[200]:.2f} à 2 s, {r_u[-1]:.2f} à 5 s")
base = resultat.stress_points[0]
assert 0.8 < (1 - base.syy / base.syy[0]).max() < 1
