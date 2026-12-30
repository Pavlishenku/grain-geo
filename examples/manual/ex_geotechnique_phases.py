# Phase operations: nil step after the K0 procedure, change of a cluster's material, then imposed
# swelling of the lower layer; each result is compared with its closed form.
from grain import geo
from grain.units import MPa, kN, kPa

E, nu, H1, H = 20 * MPa, 0.25, 3.0, 5.0
clay = geo.SoilMaterial("clay", model=geo.SoilModel.LINEAR_ELASTIC, E=E, nu=nu,
                          gamma_unsat=18 * kN, gamma_sat=18 * kN)
treated = geo.SoilMaterial("treated clay", model=geo.SoilModel.LINEAR_ELASTIC, E=4 * E, nu=nu,
                           gamma_unsat=18 * kN, gamma_sat=18 * kN)
mesh = geo.mesh_layered_rectangle((0, 1), (0, H), element_size=0.5, layer_boundaries=[H1])
top = mesh.nodes[:, 1] > H - 1e-9

# 1. K0 procedure on horizontal layers, then a nil step: the K0 state is in equilibrium
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: clay, 2: clay})
nil = geo.Phase("nil step", parent=k0, soil={1: clay, 2: clay})
# 2. the lower layer is treated (E x 4): nothing moves, its stiffness serves afterwards
treatment = geo.Phase("treatment", parent=nil, soil={1: treated, 2: clay})
# 3. the treated soil swells by 3e-3 in volume, displacements counted from the phase's start
swelling = geo.Phase("swelling", parent=treatment, soil={1: treated, 2: clay},
                       volumetric_strain={1: 3e-3}, reset_displacements=True)
res = geo.run(geo.Project("layers", mesh=mesh, phases=[k0, nil, treatment, swelling]))

still = abs(res["nil step"].displacement).max() < 1e-12
print("nil step: no displacement (< 1e-12 m):", still)
assert still
assert abs(res["treatment"].displacement).max() < 1e-12

u = res["swelling"].displacement[top, 1].mean()
expected = H1 * 3e-3 / 3 * (1 + nu) / (1 - nu)  # free vertical swelling, laterally confined
print(f"surface heave: {u * 1e3:.4f} mm (closed form {expected * 1e3:.4f} mm)")
assert abs(u - expected) < 1e-8 * expected
sp = res["swelling"].stress_points
lower = mesh.element_cluster[sp.element] == 1
dsxx = (sp.sxx - res["treatment"].stress_points.sxx)[lower]
expected_sxx = -4 * E * 3e-3 / (3 * (1 - nu))
print(f"Δσxx in the treated layer: {dsxx.mean() / kPa:.2f} kPa (closed form {expected_sxx / kPa:.2f} kPa)")
assert abs(dsxx - expected_sxx).max() < 1e-6 * abs(expected_sxx)
