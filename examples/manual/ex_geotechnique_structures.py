# Structures of the 2D geotechnical project: a plate as a Timoshenko beam on supports, a block
# sliding on an interface, then an anchored sheet-pile wall in an excavation (interfaces,
# prestressed anchor, excavation in two passes).
import math
import numpy as np
from grain import geo
from grain.units import kN, kPa, MPa


def rectangle(x0: float, y0: float, x1: float, y1: float) -> geo.SoilPolygon:
    return geo.SoilPolygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def elastic(name: str, gamma: float) -> geo.SoilMaterial:
    # a stiff elastic soil of unit weight gamma
    return geo.SoilMaterial(name, model=geo.SoilModel.LINEAR_ELASTIC, E=1e9, nu=0.3, gamma_unsat=gamma, gamma_sat=gamma)


# 1. A 4 m plate on two supports (near-rigid fixed-end anchors), loaded by its weight w; the soil
#    block under the plate is inactive, the one below carries the supports
line = geo.GeometryLine((0, 0), (4, 0), refinement=0.4)
supports = [geo.GeometryPoint((0, 0)), geo.GeometryPoint((2, 0)), geo.GeometryPoint((4, 0))]
g = geo.Geometry([rectangle(0, -1, 4, 0), rectangle(0, -2, 4, -1)], lines=[line], points=supports)
m = geo.mesh_geometry(g)
below = [c.number for c in m.partition.clusters if c.interior[1] < -1]
soil = {below[0]: geo.SoilMaterial("soil", model=geo.SoilModel.LINEAR_ELASTIC, E=10 * MPa, nu=0.3,
                                   gamma_unsat=0, gamma_sat=0)}
slab = geo.PlateMaterial("slab", EA=30e9 * 0.8, EI=30e9 * 0.8**3 / 12, nu=0.2, w=50 * kN)
plate = geo.Plate("slab", line, slab)
rigid = geo.AnchorMaterial("support", EA=1e15)
support = [geo.Anchor(f"support {i}", supports[i], geo.FixedEnd((0, -1), 1.0), rigid) for i in (0, 2)]
structures: list[geo.Structure] = [plate, *support]
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil)
weight = geo.Phase("weight", parent=k0, soil=soil, structures=structures)
r = geo.run(geo.Project("beam", mesh=m.mesh, phases=[k0, weight], structures=structures),
            options=geo.CalculationOptions(tolerance=1e-9))["weight"]
middle = m.mesh.node_of(supports[1])
kGA = 5 * slab.EA / (12 * (1 + slab.nu))
w, L = slab.w, 4.0
deflection = 5 * w * L**4 / (384 * slab.EI) + w * L**2 / (8 * kGA)
f = r.structures.plate_forces(plate)
print(f"midspan deflection: {-r.displacement[middle, 1] * 1e3:.5f} mm (Timoshenko: {deflection * 1e3:.5f} mm)")
print(f"midspan moment: {f.M[f.nodes == middle][0] / kN:.3f} kN m/m (w L²/8 = {w * L**2 / 8 / kN:.3f})")
print(f"support reaction: {r.structures.anchor_force(support[0]) / kN:.3f} kN/m (compression)")
assert math.isclose(-r.displacement[middle, 1], deflection, rel_tol=1e-6)

# 2. A heavy 2 m block laid on a base through an interface (R_inter = 0.8), pushed by a
#    prescribed displacement of its top: it slides under H = c_i L + W tan(phi_i)
base = geo.GeometryLine((1, 1), (3, 1), interface_left=True)  # the block is left of the line
top = geo.GeometryLine((1, 1.5), (3, 1.5))
m = geo.mesh_geometry(geo.Geometry([rectangle(0, 0, 4, 1), rectangle(1, 1, 3, 1.5)], lines=[base, top]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T6))
upper = [c.number for c in m.partition.clusters if c.interior[1] > 1]
ground = {c.number: elastic("base", 20 * kN)
          for c in m.partition.clusters if c.number not in upper}
block = {upper[0]: elastic("block", 80 * kN)}
contact = geo.SoilMaterial("contact", E=10 * MPa, nu=0.3, c=2 * kPa, phi=math.radians(20))
interface = geo.Interface("footing", base, R_inter=0.8, material=contact)
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=ground)
laid = geo.Phase("block laid", parent=k0, soil={**ground, **block}, structures=[interface])
push = geo.Phase("push", parent=laid, soil={**ground, **block}, structures=[interface],
                 prescribed_displacements=[geo.PrescribedDisplacement(top, ux=0.02)])
r = geo.run(geo.Project("block", mesh=m.mesh, phases=[k0, laid, push], structures=[interface]),
            options=geo.CalculationOptions(tolerance=1e-9))["push"]
s = r.structures.interface_stresses(interface)
nodes = m.mesh.nodes
h = np.hypot(*(nodes[s.nodes[:, -1]] - nodes[s.nodes[:, 0]]).T)
H = abs(float(np.sum(s.tau @ np.array([1, 4, 1]) / 6 * h)))  # Simpson's rule per edge
c_i, tan_i, W = 0.8 * contact.c, 0.8 * math.tan(contact.phi), 80 * kN * 2 * 0.5
print("sliding pairs:", int(np.sum(s.status == geo.InterfaceStatus.SLIP)), "of", s.status.size)
print(f"sliding force: {H / kN:.4f} kN/m (c_i L + W tan(phi_i) = {(c_i * 2 + W * tan_i) / kN:.4f})")
print(f"mean slip: {np.mean(s.slip) * 1e3:.2f} mm")
assert math.isclose(H, c_i * 2 + W * tan_i, rel_tol=1e-6)

# 3. An 8 m sheet-pile wall in sand, 4 m excavation in two passes, an anchor prestressed 1 m below
#    the head: interfaces on both sides (R_inter = 0.67), K0, wall, pass 1, anchor, pass 2
wall_line = geo.GeometryLine((10, 12), (10, 4), refinement=0.5, interface_left=True, interface_right=True)
head = geo.GeometryPoint((10, 11))
g = geo.Geometry([rectangle(0, 10, 10, 12), rectangle(0, 8, 10, 10), rectangle(10, 8, 20, 12),
                  rectangle(0, 0, 20, 8)], lines=[wall_line], points=[head])
m = geo.mesh_geometry(g, options=geo.MeshOptions(element_type=geo.ElementType.T6))
sand = geo.SoilMaterial("sand", gamma_unsat=18 * kN, gamma_sat=20 * kN, E=40 * MPa, nu=0.3,
                        c=5 * kPa, phi=math.radians(32), psi=math.radians(2))
clusters = {c.number: c for c in m.partition.clusters}
pass1 = [n for n, c in clusters.items() if c.interior[0] < 10 and c.interior[1] > 10]
pass2 = [n for n, c in clusters.items() if c.interior[0] < 10 and 8 < c.interior[1] < 10]
everything = {n: sand for n in clusters}
wall = geo.Plate("wall", wall_line, geo.PlateMaterial("AZ 18", EA=3.8e9, EI=7.6e7, nu=0.0, w=1.4 * kN))
excavation_side = geo.Interface("excavation side", wall_line, side=geo.InterfaceSide.RIGHT, R_inter=0.67)
retained_side = geo.Interface("retained side", wall_line, side=geo.InterfaceSide.LEFT, R_inter=0.67)
anchor = geo.Anchor("anchor", head, geo.FixedEnd((1, -0.4), 10.0),
                    geo.AnchorMaterial("anchor", EA=2e8, spacing=2.5, F_max_tension=400 * kN))
screen: list[geo.Structure] = [wall, excavation_side, retained_side]
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=everything)
placed = geo.Phase("wall", parent=k0, soil=everything, structures=screen)
p1 = geo.Phase("pass 1", parent=placed, soil={n: sand for n in clusters if n not in pass1}, structures=screen)
anchored = geo.Phase("anchor", parent=p1, soil=p1.soil, structures=[*screen, anchor], prestress={anchor: 150 * kN})
p2 = geo.Phase("pass 2", parent=anchored, soil={n: sand for n in clusters if n not in pass1 + pass2},
               structures=[*screen, anchor])
phases = [k0, placed, p1, anchored, p2]
res = geo.run(geo.Project("excavation", mesh=m.mesh, phases=phases, structures=[*screen, anchor]))
wall_head = m.mesh.edges_of(wall_line)[0].nodes[0]
for p in phases[1:]:
    rp = res[p.name]
    f = rp.structures.plate_forces(wall)
    print(f"{p.name:8s}: completed {rp.completed}, u_x at the head {rp.displacement[wall_head, 0] * 1e3:7.2f} mm, "
          f"|M| max {np.abs(f.M).max() / kN:6.1f} kN m/m, anchor {rp.structures.anchor_force(anchor) * 2.5 / kN:6.1f} kN")
assert math.isclose(res["anchor"].structures.anchor_force(anchor), 150 * kN / 2.5, rel_tol=1e-12)
s = res["pass 2"].structures.interface_stresses(excavation_side)
print("excavation side, sliding pairs:", int(np.sum(s.status == geo.InterfaceStatus.SLIP)), "of", s.status.size)
