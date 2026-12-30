# Plate hinges: two 3 m spans under their weight, on three supports, hinged on the middle
# support by a rotational spring, then by a free hinge; compared with the Timoshenko solution of two
# simply supported spans loaded by the moment of the hinge.
import math
from grain import geo
from grain.units import kN, MPa


def rectangle(x0: float, y0: float, x1: float, y1: float) -> geo.SoilPolygon:
    return geo.SoilPolygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


L = 3.0
left, right = geo.GeometryLine((0, 0), (L, 0), refinement=0.4), geo.GeometryLine((L, 0), (2 * L, 0), refinement=0.4)
points = [geo.GeometryPoint((0, 0)), geo.GeometryPoint((L, 0)), geo.GeometryPoint((2 * L, 0))]
m = geo.mesh_geometry(geo.Geometry([rectangle(0, -1, 2 * L, 0), rectangle(0, -2, 2 * L, -1)],
                                   lines=[left, right], points=points))
below = [c.number for c in m.partition.clusters if c.interior[1] < -1]
soil = {below[0]: geo.SoilMaterial("soil", model=geo.SoilModel.LINEAR_ELASTIC, E=10 * MPa, nu=0.3,
                                     gamma_unsat=0, gamma_sat=0)}
slab = geo.PlateMaterial("slab", EA=30e9 * 0.8, EI=30e9 * 0.8**3 / 12, nu=0.2, w=50 * kN)
rigid = geo.AnchorMaterial("support", EA=1e15)
supports = [geo.Anchor(f"support {i}", p, geo.FixedEnd((0, -1), 1.0), rigid) for i, p in enumerate(points)]

# end rotation of a simply supported span: w L^3 / (24 EI) - M f, f = L / (3 EI) + 1 / (kGA L)
kGA = 5 * slab.EA / (12 * (1 + slab.nu))
f = L / (3 * slab.EI) + 1 / (kGA * L)
phi0 = slab.w * L**3 / (24 * slab.EI)
for hinge in (geo.Hinge(k_phi=1e9), geo.Hinge()):
    plates = [geo.Plate("left", left, slab, hinge_end=hinge), geo.Plate("right", right, slab)]
    structures: list[geo.Structure] = [*plates, *supports]
    k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil)
    weight = geo.Phase("weight", parent=k0, soil=soil, structures=structures)
    r = geo.run(geo.Project("hinge", mesh=m.mesh, phases=[k0, weight], structures=structures),
                options=geo.CalculationOptions(tolerance=1e-9))["weight"]
    state = r.structures.plate_hinges(plates[0]).end
    assert state is not None
    M = 2 * hinge.k_phi * phi0 / (1 + 2 * hinge.k_phi * f)  # the rotation jump is 2 phi
    print(f"k_phi = {hinge.k_phi:.0e} N m/rad/m: M = {state.M / kN:.4f} kN m/m (closed form {M / kN:.4f}), "
          f"end rotation {state.rotation * 1e6:.3f} µrad ({(phi0 - M * f) * 1e6:.3f}), "
          f"end reaction {-r.structures.anchor_force(supports[0]) / kN:.3f} kN/m ({(slab.w * L / 2 - M / L) / kN:.3f})")
    assert math.isclose(state.M, M, rel_tol=1e-5, abs_tol=1e-6)
