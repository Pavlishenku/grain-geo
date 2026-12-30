# Hardening Soil: a 4 m sand column, normally consolidated by the K0 procedure
# (c = 0, φ = 35°, E50_ref = Eoed_ref = 30 MPa, Eur_ref = 90 MPa, m = 0.5), receives a 100 kPa
# load at its top, without lateral displacement. Every point follows the K0nc path with the
# tangent stiffness E_oed = Eoed_ref (σ'_v / p_ref)^m: the closed-form settlement is integrated
# over the height. Then the same column, overconsolidated by a POP of 50 kPa, is reloaded under
# 40 kPa: elastic, and settles less with the stiffness at small strains (HSsmall).
import dataclasses
import math

from grain import geo

H, B, gamma, q = 4.0, 0.5, 20e3, 100e3
stiffness = geo.HardeningSoil(E50_ref=30e6, Eoed_ref=30e6, Eur_ref=90e6, m=0.5)


def column(soil: geo.SoilMaterial, load: float) -> tuple[geo.Mesh, geo.PhaseResults]:
    mesh = geo.mesh_layered_rectangle((0, B), (0, H), element_size=0.25)
    k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: soil})
    loading = geo.Phase("load", parent=k0, soil={1: soil},
                             line_loads=[geo.LineLoad((0, H), (B, H), qy=-load)])
    project = geo.Project("column", mesh=mesh, phases=[k0, loading])
    return mesh, geo.run(project)["load"]


sand = geo.SoilMaterial("sand", model=geo.SoilModel.HARDENING_SOIL, c=0.0, phi=math.radians(35),
                         gamma_unsat=gamma, gamma_sat=gamma, hardening=stiffness)
mesh, r = column(sand, q)
top = mesh.nodes[:, 1] == H
m, p_ref, E = stiffness.m, stiffness.p_ref, stiffness.Eoed_ref
closed = -p_ref ** m * ((gamma * H + q) ** (2 - m) - q ** (2 - m) - (gamma * H) ** (2 - m)) / (
    E * (1 - m) * (2 - m) * gamma)
settlement = r.displacement[top, 1].mean()
print(f"normally consolidated settlement: {settlement * 1e3:.3f} mm (closed form {closed * 1e3:.3f} mm)")
points = r.stress_points
deep = points.y < H - 0.5
print(f"points on the cap: {(points.status[deep] == geo.PlasticStatus.CAP).mean():.0%}")
print(f"σ'_h / σ'_v: {(points.sxx[deep] / points.syy[deep]).mean():.4f} "
      f"(K0nc = {1 - math.sin(math.radians(35)):.4f})")

overconsolidated = geo.SoilMaterial("sand", model=geo.SoilModel.HARDENING_SOIL, c=0.0, phi=math.radians(35),
                                gamma_unsat=gamma, gamma_sat=gamma, hardening=stiffness, POP=50e3)
_, r2 = column(overconsolidated, 40e3)
elastic = (r2.stress_points.status[r2.stress_points.y < H - 0.5] == geo.PlasticStatus.ELASTIC).mean()
print(f"overconsolidated (POP = 50 kPa) under 40 kPa: {r2.displacement[top, 1].mean() * 1e3:.3f} mm, "
      f"{elastic:.0%} of the points elastic")

small = dataclasses.replace(stiffness, small_strain=geo.SmallStrainStiffness(G0_ref=120e6, gamma_07=1.5e-4))
_, r3 = column(dataclasses.replace(overconsolidated, hardening=small), 40e3)
ratio = r3.stress_points.stiffness_ratio
print(f"with HSsmall: {r3.displacement[top, 1].mean() * 1e3:.3f} mm, "
      f"G / G_ur from {ratio.min():.2f} to {ratio.max():.2f}")
assert abs(settlement / closed - 1) < 5e-3
assert abs(r3.displacement[top, 1].mean()) < abs(r2.displacement[top, 1].mean())
