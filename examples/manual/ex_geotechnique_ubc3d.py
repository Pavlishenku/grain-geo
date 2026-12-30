# Liquefaction of a clean sand of (N1)60 = 14 (UBC3D-PLM): its parameters from the penetration test, the
# densification factor set on the expected resistance, then a layer of 5 m shaken at its base.
import dataclasses

from grain import geo, geo_dynamics, liquefaction
from grain.units import kPa

resistance = liquefaction.resistance_of_blow_count(14)
correlations = dataclasses.replace(liquefaction.ubc3d_of_blow_count(14), post_liquefaction_factor=0.02)
print(f"K_G = {correlations.K_G:.0f}, K_B = {correlations.K_B:.0f}, K_Gp = {correlations.K_Gp:.0f}, R_f = {correlations.R_f:.2f}")


def sand(densification: float) -> geo.SoilMaterial:
    law = dataclasses.replace(correlations, densification_factor=densification)
    return geo.SoilMaterial("sand", model=geo.SoilModel.UBC3D_PLM, ubc3d=law, gamma_unsat=19e3, gamma_sat=20e3,
                            drainage=geo.Drainage.UNDRAINED_A)


# f_dens: the resistance at 15 cycles under 1 atm, K0 = 0.5, must be that of the correlation
test = liquefaction.CyclicShear(vertical_pressure=101.3 * kPa, K0=0.5)
print(f"expected resistance CRR = {resistance:.3f}")
f_set = liquefaction.densification_factor(correlations, resistance, test=test)
for f_dens in (0.45, f_set, 1.0):
    point = liquefaction.strength_curve(sand(f_dens), [resistance], test)[0]
    assert point.cycles_to_pressure is not None
    print(f"f_dens = {f_dens:.2f}: r_u = 0.95 in {point.cycles_to_pressure:.1f} cycles")

# a saturated layer of 5 m: put in place by a K0 procedure with a Mohr-Coulomb, then the earthquake
placed = geo.SoilMaterial("sand in place", c=100.0, phi=correlations.phi_cv, K0=0.5, gamma_unsat=19e3, gamma_sat=20e3)
water = geo.PhreaticLevel([(0, 5), (1, 5)])
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: placed}, phreatic_level=water)
shaking = geo_dynamics.ImposedMotion(geo_dynamics.HarmonicSignal(2.0, amplitude=0.10 * 9.81))
tied = geo_dynamics.SideBoundary.TIED
shaken = geo_dynamics.Dynamics(
    duration=5.0, time_step=0.01,
    boundaries=geo_dynamics.DynamicBoundaries(x_min=tied, x_max=tied, base=geo_dynamics.RigidBase(x=shaking)),
    output=geo_dynamics.DynamicOutput(stress_points=[(0.5, 0.2), (0.5, 1.8), (0.5, 3.8)]))
quake = geo.Phase("earthquake", kind=geo.PhaseKind.DYNAMIC, parent=initial, soil={1: sand(f_set)}, phreatic_level=water,
                   dynamics=shaken)
mesh = geo.mesh_layered_rectangle((0, 1), (0, 5), element_size=1.0)
result = geo.run(geo.Project("layer", mesh=mesh, phases=[initial, quake]))["earthquake"].dynamics
assert result is not None
for tracked in result.stress_points:
    r_u = 1 - tracked.syy / tracked.syy[0]
    print(f"at {5 - tracked.position[1]:.1f} m: r_u = {r_u[100]:.2f} at 1 s, {r_u[200]:.2f} at 2 s, {r_u[-1]:.2f} at 5 s")
base = result.stress_points[0]
assert 0.8 < (1 - base.syy / base.syy[0]).max() < 1
