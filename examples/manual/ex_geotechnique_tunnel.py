# Circular tunnel in plane strain: the lining installed after a partial deconfinement
# (convergence-confinement method), then the volume loss simulated by its contraction.
import math

import numpy as np

from grain import geo
from grain.units import MPa, kN, kPa

R, axis = 3.0, -15.0  # radius and level of the axis [m]
marl = geo.SoilMaterial("marl", E=80 * MPa, nu=0.3, c=20 * kPa, phi=math.radians(28), gamma_unsat=20 * kN, K0=0.7)
contour = [geo.GeometryLine((s * R, axis), (-s * R, axis), arc_angle=180, refinement=0.4) for s in (1, -1)]
ground = geo.SoilPolygon([(-40, -40), (40, -40), (40, 0), (-40, 0)])
mesh = geo.mesh_geometry(geo.Geometry([ground], lines=contour)).mesh
centre = np.array([mesh.nodes[list(n[:3])].mean(axis=0) for n in mesh.elements])
inside = np.hypot(centre[:, 0], centre[:, 1] - axis) < R
core = int(mesh.element_cluster[inside][0])
whole = {c: marl for c in range(1, mesh.cluster_count + 1)}
dug = {c: marl for c in whole if c != core}
concrete = geo.PlateMaterial("segments", EA=20e9 * 0.3, EI=20e9 * 0.3**3 / 12, nu=0.2)
ring = [geo.Plate(name, line, concrete) for name, line in zip(("crown", "invert"), contour)]

# 1. excavation stopped at the deconfinement ratio, then the lining: it carries less as the ratio grows
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=whole)
radius = mesh.nodes - np.array([0, axis])
wall = np.flatnonzero(np.abs(np.hypot(*radius.T) - R) < 1e-6)
print("ratio  mean convergence [mm]   mean N [kN/m]")
forces = []
for ratio in (0.2, 0.5, 0.8):
    excavation = geo.Phase("excavation", parent=k0, soil=dug, sum_m_stage=ratio)
    lined = geo.Phase("lining", parent=excavation, soil=dug, structures=ring)
    res = geo.run(geo.Project("tunnel", mesh=mesh, phases=[k0, excavation, lined], structures=ring))
    u_r = (res["lining"].displacement[wall] * radius[wall]).sum(axis=1) / R
    N = np.mean([res["lining"].structures.plate_forces(p).N.mean() for p in ring])
    print(f"{ratio:.1f}    {-u_r.mean() * 1e3:6.2f}                     {N / kN:7.1f}")
    forces.append(N)
assert forces[0] < forces[1] < forces[2] < 0  # decreasing compression

# 2. contraction: in a nearly incompressible soil, the settlement trough at the surface has the
# volume lost around the ring
loss = 0.01
clay = geo.SoilMaterial("clay", model=geo.SoilModel.LINEAR_ELASTIC, E=20 * MPa, nu=0.495, gamma_unsat=0.0)
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={c: clay for c in whole})
contraction = geo.Phase("contraction", parent=k0, soil={c: clay for c in dug}, structures=ring,
                        contraction={p: loss for p in ring})
res = geo.run(geo.Project("volume loss", mesh=mesh, phases=[k0, contraction], structures=ring))
surface = np.flatnonzero(mesh.nodes[:, 1] > -1e-9)
surface = surface[mesh.nodes[surface, 0].argsort()]
settlement = -res["contraction"].displacement[surface, 1]
x = mesh.nodes[surface, 0]
trough = float(np.sum(np.diff(x) * (settlement[1:] + settlement[:-1]) / 2))
volume = loss * math.pi * R**2
print(f"trough: {settlement.max() * 1e3:.1f} mm at most, {trough:.3f} m³/m; volume lost {volume:.3f} m³/m")
assert abs(trough / volume - 1) < 0.05
