# First calculation: a 2 m fill (36 kPa) placed on a 10 m clay layer, loaded over its whole width; the
# settlement follows the oedometric formula q H / E_oed.
import math
from grain import geo
from grain.units import kN, kPa, MPa, mm

clay = geo.SoilMaterial("clay", gamma_unsat=18 * kN, gamma_sat=20 * kN, E=10 * MPa, nu=0.3,
                        c=5 * kPa, phi=math.radians(25))
mesh = geo.mesh_layered_rectangle((0, 20), (-10, 0), element_size=1.0)

initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: clay})
fill = geo.Phase("fill", parent=initial, soil={1: clay},
                 line_loads=[geo.LineLoad((0, 0), (20, 0), qy=-36 * kPa)])
r = geo.run(geo.Project("first calculation", mesh=mesh, phases=[initial, fill]))["fill"]

E_oed = clay.E * (1 - clay.nu) / ((1 + clay.nu) * (1 - 2 * clay.nu))
expected = 36 * kPa * 10 / E_oed
settlement = -r.displacement[:, 1].min()
print(f"phase completed: {r.completed}")
print(f"settlement: {settlement / mm:.2f} mm (formula: {expected / mm:.2f} mm)")
assert math.isclose(settlement, expected, rel_tol=1e-6)
