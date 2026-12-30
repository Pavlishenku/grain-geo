# Natural frequencies of three soil layers, tied sides: period of the site, effective masses, and Rayleigh
# damping fitted on the two first shear modes.
from grain import geo
from grain import geo_dynamics as gd

G = 9.81
layers = [("gravel", 21e3, 450.0, 8.0), ("sand", 19e3, 280.0, 7.0), ("silt", 18e3, 160.0, 5.0)]  # γ, V_s, thickness

soils, levels, nu = {}, [0.0], 0.3
for i, (name, gamma, v_s, thickness) in enumerate(layers, 1):
    modulus = 2 * (1 + nu) * gamma / G * v_s**2
    soils[i] = geo.SoilMaterial(name, model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=gamma, E=modulus, nu=nu)
    levels.append(levels[-1] + thickness)
mesh = geo.mesh_layered_rectangle((0, 2), (0, levels[-1]), layer_boundaries=levels[1:-1], element_size=1.0)

initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=soils)
natural = geo.Phase("modes", kind=geo.PhaseKind.MODAL, parent=initial,
                    modal=gd.ModalAnalysis(modes=6, tied_sides=True))
modes = geo.run(geo.Project("site", mesh=mesh, phases=[initial, natural]))["modes"].modal

print("  f [Hz]   T [s]    mass x    mass y")
for f, period, (mx, my) in zip(modes.frequencies, modes.periods, modes.effective_mass_ratio):
    print(f"{f:8.2f} {period:7.3f} {mx:8.1%} {my:9.1%}")

shear = modes.frequencies[modes.effective_mass_ratio[:, 0] > 1e-6]
damping = gd.RayleighDamping.from_ratios(0.05, float(shear[0]), 0.05, float(shear[1]))
print(f"Rayleigh at 5 %: alpha = {damping.alpha:.3f} 1/s, beta = {damping.beta:.3e} s")
