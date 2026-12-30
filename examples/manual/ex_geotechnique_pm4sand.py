# Liquefaction of a clean sand of (N1)60 = 14 (PM4Sand): its parameters from the penetration test, its cyclic
# strength curve, the effect of the vertical stress, then a layer of 5 m shaken at its base.
from grain import geo, geo_dynamics, liquefaction
from grain.units import kPa

resistance = liquefaction.resistance_of_blow_count(14)
law = liquefaction.pm4sand_of_blow_count(14)
print(f"expected resistance CRR = {resistance:.3f}")
print(f"D_R = {law.relative_density:.2f}, G_0 = {law.shear_coefficient:.0f}, h_p0 = {law.contraction_rate:.2f}")
sand = geo.SoilMaterial("sand", model=geo.SoilModel.PM4SAND, pm4sand=law, gamma_unsat=19e3, gamma_sat=20e3,
                        drainage=geo.Drainage.UNDRAINED_A)

# number of cycles to liquefaction, in simple shear under 1 atm
print("CSR     N (r_u = 95%)   N (3%)")
for point in liquefaction.strength_curve(sand, [0.10, 0.12, resistance, 0.20, 0.25]):
    assert point.cycles_to_pressure is not None and point.cycles_to_strain is not None
    print(f"{point.stress_ratio:.3f} {point.cycles_to_pressure:12.1f} {point.cycles_to_strain:12.1f}")
at_400 = liquefaction.cyclic_resistance(sand, test=liquefaction.CyclicShear(vertical_pressure=400 * kPa))
print(f"under 400 kPa: CRR = {at_400:.3f}, K_σ = {at_400 / resistance:.2f}")

# a saturated layer of 5 m: put in place by a K0 procedure with a Mohr-Coulomb, then the earthquake
placed = geo.SoilMaterial("sand in place", c=100.0, phi=law.phi_cv, K0=0.5, gamma_unsat=19e3, gamma_sat=20e3)
water = geo.PhreaticLevel([(0, 5), (1, 5)])
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: placed}, phreatic_level=water)
shaking = geo_dynamics.ImposedMotion(geo_dynamics.HarmonicSignal(2.0, amplitude=0.10 * 9.81))
tied = geo_dynamics.SideBoundary.TIED
shaken = geo_dynamics.Dynamics(
    duration=5.0, time_step=0.01,
    boundaries=geo_dynamics.DynamicBoundaries(x_min=tied, x_max=tied, base=geo_dynamics.RigidBase(x=shaking)),
    output=geo_dynamics.DynamicOutput(stress_points=[(0.5, 0.2), (0.5, 1.8), (0.5, 3.8)]))
quake = geo.Phase("earthquake", kind=geo.PhaseKind.DYNAMIC, parent=initial, soil={1: sand}, phreatic_level=water,
                  dynamics=shaken)
mesh = geo.mesh_layered_rectangle((0, 1), (0, 5), element_size=1.0)
result = geo.run(geo.Project("layer", mesh=mesh, phases=[initial, quake]))["earthquake"].dynamics
assert result is not None
for tracked in result.stress_points:
    r_u = 1 - tracked.syy / tracked.syy[0]
    print(f"at {5 - tracked.position[1]:.1f} m: r_u = {r_u[100]:.2f} at 1 s, {r_u[200]:.2f} at 2 s, {r_u[-1]:.2f} at 5 s")
base = result.stress_points[0]
assert 0.9 < (1 - base.syy / base.syy[0]).max() < 1
