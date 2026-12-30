# Footing on two layers: sensitivity, variation of parameters and reliability.
import math

from grain import geo, geo_study as gs, lem
from grain.units import MPa, kN, kPa, m, mm

# 1. half a footing, 1 m wide, on 2 m of sand and 6 m of clay; a permanent load and a variable load
sand = geo.SoilMaterial("sand", gamma_unsat=18 * kN / m**3, E=40 * MPa, nu=0.3, c=3 * kPa, phi=math.radians(35))
clay = geo.SoilMaterial("clay", gamma_unsat=18 * kN / m**3, E=15 * MPa, nu=0.3, c=20 * kPa, phi=math.radians(24))
mesh = geo.mesh_layered_rectangle((0, 10), (0, 8), layer_boundaries=[6], element_size=1.0)
soil = {1: clay, 2: sand}
G = geo.LineLoad((0, 8), (1, 8), qy=-120 * kPa)
Q = geo.LineLoad((0, 8), (1, 8), qy=-50 * kPa, category=geo.LoadCategory.VARIABLE_UNFAVOURABLE)
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil)
service = geo.Phase("loaded footing", parent=k0, soil=soil, line_loads=[G, Q])
safety = geo.Phase("safety", kind=geo.PhaseKind.SAFETY, parent=service)
project = geo.Project("footing", mesh=mesh, phases=[k0, service, safety])

# 2. sensitivity: which parameters matter, for the settlement and for the safety?
E_clay, E_sand = gs.MaterialParameter(clay, "E"), gs.MaterialParameter(sand, "E")
variable = gs.LoadFactor(geo.LoadCategory.VARIABLE_UNFAVOURABLE, name="variable load")
ranges = [gs.ParameterRange(E_clay, 11 * MPa, 20 * MPa), gs.ParameterRange(E_sand, 30 * MPa, 50 * MPa),
          gs.ParameterRange(gs.MaterialParameter(sand, "phi"), math.radians(33), math.radians(37)),
          gs.ParameterRange(gs.MaterialParameter(clay, "c"), 15 * kPa, 25 * kPa), gs.ParameterRange(variable, 0.7, 1.3)]
settlement = gs.Criterion(gs.CriterionQuantity.VERTICAL_DISPLACEMENT, service, point=(0, 8), name="settlement")
factor = gs.Criterion(gs.CriterionQuantity.SAFETY_FACTOR, safety, name="safety")
s = gs.sensitivity(project, ranges, [settlement, factor], threshold=0.8)
print("score [%]        settlement     safety")
for p, (t, f) in zip(ranges, s.score.T):
    print(f"{p.parameter.label:16s} {100 * t:8.0f} {100 * f:10.0f}")

# 3. the envelope of the settlement over the combinations of the parameters retained
v = gs.variation(project, s.retained[0], [settlement])
print(f"settlement: {-v.envelopes[0].highest / mm:.0f} to {-v.envelopes[0].lowest / mm:.0f} mm over {len(v.runs)} calculations")

# 4. the probability of more than 45 mm: the design point, then draws around it
random = gs.RandomModel([gs.RandomVariable(E_clay, lem.Distribution(lem.Law.LOGNORMAL, 15 * MPa, 3 * MPa)),
                         gs.RandomVariable(E_sand, lem.Distribution(lem.Law.LOGNORMAL, 40 * MPa, 6 * MPa)),
                         gs.RandomVariable(variable, lem.Distribution(lem.Law.LOGNORMAL, 1.0, 0.2))])
r = gs.importance_sampling(project, random, gs.FailureLimit(settlement, -45 * mm, gs.FailureSide.BELOW), samples=100)
f = r.design_point
print(f"FORM: beta = {f.beta:.2f}, E clay = {f.parameters[0] / MPa:.1f} MPa, variable load x {f.parameters[2]:.2f}")
assert r.estimate is not None and f.converged
print(f"draws: P_f = {r.estimate.failure_probability:.1e}, coefficient of variation {100 * r.estimate.coefficient_of_variation:.0f} %")
