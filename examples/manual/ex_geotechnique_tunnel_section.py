# Tunnel driven in a top heading then a bench: three-centred profile, ribs and sprayed concrete,
# bolts, temporary floor; then the same profile driven by a shield.
import math

from grain import geo
from grain import geo_tunnel as tn
from grain.units import GPa, MPa, kN, kPa

# 1. the section, from crown to invert: vault, side wall, then the tangent arc that closes on the axis
section = tn.TunnelSection([tn.Arc(5.0, 90), tn.Arc(7.0, 30), tn.Arc(2.0, 40)], start=(0, 5), origin=(0, -20),
                           symmetry=tn.Symmetry.MIRRORED, dividers=[((-9, 0), (9, 0))],
                           bolts=[tn.RadialBolts(7, 4.0, 15, 165)],
                           refinement=0.4).closed_by_tangent_arc()
layout, invert = section.layout(), section.segments[-1]
assert isinstance(invert, tn.Arc)
print(f"section {layout.area:.1f} m², height {layout.y_max - layout.y_min:.2f} m, "
      f"invert radius {invert.radius:.2f} m")

# 2. the support: HEB 160 ribs every 1.5 m in 25 cm of sprayed concrete
parts = [tn.LiningPart("HEB 160", E=210 * GPa, A=54.3e-4, I=2492e-8, height=0.16, spacing=1.5, gamma=78.5 * kN),
           tn.LiningPart.layer("sprayed concrete", E=15 * GPa, thickness=0.25, gamma=24 * kN)]
bolt = geo.EmbeddedBeamMaterial("bolt", E=200 * GPa, A=4.9e-4, I=1.9e-8, gamma=0.0, D=0.051, spacing=1.5,
                                  resistance=geo.PileResistance(T_max_head=150 * kN, T_max_foot=150 * kN))
supports = tn.TunnelSupports(lining=tn.combined_lining("ribs and concrete", parts), bolt=bolt,
                                temporary=geo.PlateMaterial("temporary floor", EA=2e9, EI=4e6))
tunnel = tn.Tunnel("gallery", section, supports)

# 3. the model, and the phases of the method: the support is installed 1 m from the face
marl = geo.SoilMaterial("marl", E=150 * MPa, nu=0.3, c=40 * kPa, phi=math.radians(28), gamma_unsat=21 * kN, K0=0.7)
soil = geo.SoilPolygon([(-40, -50), (40, -50), (40, 0), (-40, 0)])
meshed = geo.mesh_geometry(tunnel.added_to(geo.Geometry([soil])),
                             options=geo.MeshOptions(element_type=geo.ElementType.T6))
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={c.number: marl for c in meshed.partition.clusters})
ratio = tn.panet_deconfinement(distance=1.0, radius=5.0)
print(f"deconfinement ratio at installation: {ratio:.2f}")


def calculate(method: tn.TunnelMethod) -> tuple[tuple[geo.Phase, ...], geo.ProjectResults]:
    """The phases of the construction and their results."""
    phases = tunnel.phases(meshed.partition, k0, method)
    project = geo.Project("gallery", mesh=meshed.mesh, phases=[k0, *phases], structures=tunnel.structures)
    return phases, geo.run(project)


phases, res = calculate(tn.Deconfinement(ratio))
surface = meshed.mesh.nodes[:, 1] > -1e-9
for p in phases:
    print(f"{p.name:26s} {len(p.structures):3d} structures, surface settlement "
          f"{-res[p].displacement[surface, 1].min() * 1e3:4.1f} mm at most")

# 4. the share of each in the most compressed section
forces = [res[phases[-1]].structures.plate_forces(p) for p in tunnel.lining_plates]
N, M = min((float(n), float(m)) for f in forces for n, m in zip(f.N.ravel(), f.M.ravel()))
rib, concrete = tn.lining_part_forces(parts, N, 0.0, M)
print(f"N = {N / kN:.0f} kN/m, M = {M / kN:.1f} kN m/m")
print(f"  one rib : {rib.N / kN:.0f} kN, "
      f"fibres {rib.sigma_left / MPa:.0f} and {rib.sigma_right / MPa:.0f} MPa")
print(f"  concrete: {concrete.N / kN:.0f} kN/m, "
      f"fibres {concrete.sigma_left / MPa:.1f} and {concrete.sigma_right / MPa:.1f} MPa")
assert abs(rib.N / 1.5 + concrete.N - N) < 1e-6 * abs(N)

# 5. the shield (volume loss), the grouting of the tail void, the segments
phases_t, res_t = calculate(tn.ShieldTunnelling(loss=0.005, grout_pressure=250 * kPa, grout_pressure_inc=15 * kPa))
print("shield:", ", ".join(p.name.split(", ")[1] for p in phases_t))
assert all(r.completed for r in (*(res[p] for p in phases), *(res_t[p] for p in phases_t)))
