# Semelle sur deux couches : sensibilité, variation de paramètres et fiabilité.
import math

from grain import geo, geo_study as gs, lem
from grain.units import MPa, kN, kPa, m, mm

# 1. une demi-semelle de 1 m sur 2 m de sable et 6 m d'argile ; une charge permanente et une charge variable
sable = geo.SoilMaterial("sable", gamma_unsat=18 * kN / m**3, E=40 * MPa, nu=0.3, c=3 * kPa, phi=math.radians(35))
argile = geo.SoilMaterial("argile", gamma_unsat=18 * kN / m**3, E=15 * MPa, nu=0.3, c=20 * kPa, phi=math.radians(24))
maillage = geo.mesh_layered_rectangle((0, 10), (0, 8), layer_boundaries=[6], element_size=1.0)
sol = {1: argile, 2: sable}
G = geo.LineLoad((0, 8), (1, 8), qy=-120 * kPa)
Q = geo.LineLoad((0, 8), (1, 8), qy=-50 * kPa, category=geo.LoadCategory.VARIABLE_UNFAVOURABLE)
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
service = geo.Phase("semelle chargée", parent=k0, soil=sol, line_loads=[G, Q])
securite = geo.Phase("sécurité", kind=geo.PhaseKind.SAFETY, parent=service)
projet = geo.Project("semelle", mesh=maillage, phases=[k0, service, securite])

# 2. sensibilité : quels paramètres comptent, pour le tassement et pour la sécurité ?
E_argile, E_sable = gs.MaterialParameter(argile, "E"), gs.MaterialParameter(sable, "E")
variable = gs.LoadFactor(geo.LoadCategory.VARIABLE_UNFAVOURABLE, name="charge variable")
plages = [gs.ParameterRange(E_argile, 11 * MPa, 20 * MPa), gs.ParameterRange(E_sable, 30 * MPa, 50 * MPa),
          gs.ParameterRange(gs.MaterialParameter(sable, "phi"), math.radians(33), math.radians(37)),
          gs.ParameterRange(gs.MaterialParameter(argile, "c"), 15 * kPa, 25 * kPa), gs.ParameterRange(variable, 0.7, 1.3)]
tassement = gs.Criterion(gs.CriterionQuantity.VERTICAL_DISPLACEMENT, service, point=(0, 8), name="tassement")
coefficient = gs.Criterion(gs.CriterionQuantity.SAFETY_FACTOR, securite, name="sécurité")
s = gs.sensitivity(projet, plages, [tassement, coefficient], threshold=0.8)
print("score [%]         tassement   sécurité")
for p, (t, f) in zip(plages, s.score.T):
    print(f"{p.parameter.label:16s} {100 * t:8.0f} {100 * f:10.0f}")

# 3. l'enveloppe du tassement sur les combinaisons des paramètres retenus
v = gs.variation(projet, s.retained[0], [tassement])
print(f"tassement : {-v.envelopes[0].highest / mm:.0f} à {-v.envelopes[0].lowest / mm:.0f} mm sur {len(v.runs)} calculs")

# 4. la probabilité de dépasser 45 mm : le point de conception, puis des tirages autour de lui
alea = gs.RandomModel([gs.RandomVariable(E_argile, lem.Distribution(lem.Law.LOGNORMAL, 15 * MPa, 3 * MPa)),
                       gs.RandomVariable(E_sable, lem.Distribution(lem.Law.LOGNORMAL, 40 * MPa, 6 * MPa)),
                       gs.RandomVariable(variable, lem.Distribution(lem.Law.LOGNORMAL, 1.0, 0.2))])
r = gs.importance_sampling(projet, alea, gs.FailureLimit(tassement, -45 * mm, gs.FailureSide.BELOW), samples=100)
f = r.design_point
print(f"FORM : beta = {f.beta:.2f}, E argile = {f.parameters[0] / MPa:.1f} MPa, charge variable x {f.parameters[2]:.2f}")
assert r.estimate is not None and f.converged
print(f"tirages : P_f = {r.estimate.failure_probability:.1e}, coefficient de variation {100 * r.estimate.coefficient_of_variation:.0f} %")
