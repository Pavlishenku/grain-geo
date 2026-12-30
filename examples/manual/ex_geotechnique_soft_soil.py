# Soft Soil: a 4 m soft clay column, normally consolidated by the K0 procedure (c = 0, φ = 25°,
# λ* = 0.1, κ* = 0.02), receives 50 kPa at its top, then 50 kPa more (displacements reset),
# without lateral displacement. Every point follows the K0nc path, where p' is proportional to
# σ'_v: ε = -λ* ln(σ'_v1 / σ'_v0), and the closed-form settlement is integrated over the height.
# Then the same column, overconsolidated by a POP of 60 kPa (c = 10 kPa), is reloaded under
# 40 kPa: elastic, with the modulus E_ur = 3 (1 - 2 ν_ur)(p' + c cot φ) / κ*. Last, with the creep of
# Soft Soil Creep (μ* = 0.004), loaded in one day, then left ten years under its load.
import math

from grain import geo

H, B, gamma = 4.0, 0.5, 16e3
indices = geo.SoftSoil(lambda_star=0.1, kappa_star=0.02, nu_ur=0.15)


def column(soil: geo.SoilMaterial, loads: list[float]) -> tuple[geo.Mesh, geo.PhaseResults]:
    mesh = geo.mesh_layered_rectangle((0, B), (0, H), element_size=0.25)
    phases = [geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: soil})]
    total = 0.0
    for i, q in enumerate(loads):
        total += q
        phases.append(geo.Phase(f"load {i + 1}", parent=phases[-1], soil={1: soil}, reset_displacements=i > 0,
                                line_loads=[geo.LineLoad((0, H), (B, H), qy=-total)]))
    project = geo.Project("column", mesh=mesh, phases=phases)
    return mesh, geo.run(project)[phases[-1].name]


clay = geo.SoilMaterial("clay", model=geo.SoilModel.SOFT_SOIL, c=0.0, phi=math.radians(25),
                        gamma_unsat=gamma, gamma_sat=gamma, soft_soil=indices)
q1, q2 = 50e3, 50e3
mesh, r = column(clay, [q1, q2])
top = mesh.nodes[:, 1] == H


def G(x: float) -> float:
    return ((gamma * H + x) * math.log(gamma * H + x) - x * math.log(x)) / gamma


closed = -indices.lambda_star * (G(q1 + q2) - G(q1))
settlement = r.displacement[top, 1].mean()
print(f"settlement under q2: {settlement * 1e3:.3f} mm (closed form {closed * 1e3:.3f} mm)")
points = r.stress_points
print(f"points on the cap: {(points.status == geo.PlasticStatus.CAP).mean():.0%}")
print(f"σ'_h / σ'_v: {(points.sxx / points.syy).mean():.4f} (K0nc = {1 - math.sin(math.radians(25)):.4f})")

overconsolidated = geo.SoilMaterial("clay", model=geo.SoilModel.SOFT_SOIL, c=10e3, phi=math.radians(25),
                                    gamma_unsat=gamma, gamma_sat=gamma, soft_soil=indices, POP=60e3)
_, r2 = column(overconsolidated, [40e3])
elastic = (r2.stress_points.status == geo.PlasticStatus.ELASTIC).mean()
print(f"overconsolidated (POP = 60 kPa) under 40 kPa: {r2.displacement[top, 1].mean() * 1e3:.3f} mm, "
      f"{elastic:.0%} of the points elastic")

DAY = 86400.0
creeping = geo.SoilMaterial("clay", model=geo.SoilModel.SOFT_SOIL, c=10e3, phi=math.radians(25), gamma_unsat=gamma,
                            gamma_sat=gamma, POP=60e3,
                            soft_soil=geo.SoftSoil(lambda_star=0.1, kappa_star=0.02, creep=geo.Creep(mu_star=0.004)))
start = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: creeping})
load = geo.Phase("load", parent=start, soil={1: creeping}, duration=DAY,
                 line_loads=[geo.LineLoad((0, H), (B, H), qy=-40e3)])
wait = geo.Phase("ten years", parent=load, soil={1: creeping}, duration=3650 * DAY,
                 line_loads=load.line_loads, control=geo.PhaseControl(first_step=0.001))
r3 = geo.run(geo.Project("creep", mesh=mesh, phases=[start, load, wait]))
print("with creep: " + ", ".join(f"{p.displacement[top, 1].mean() * 1e3:.2f} mm at {p.time / DAY:.0f} days"
                                 for p in (r3["load"], r3["ten years"])))
assert abs(settlement / closed - 1) < 1e-3
