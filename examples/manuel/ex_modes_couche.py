# Fréquences propres de trois couches de sol, bords liés : période du site, masses effectives, et amortissement
# de Rayleigh calé sur les deux premiers modes de cisaillement.
from grain import geo
from grain import geo_dynamics as gd

G = 9.81
couches = [("grave", 21e3, 450.0, 8.0), ("sable", 19e3, 280.0, 7.0), ("limon", 18e3, 160.0, 5.0)]  # γ, V_s, épaisseur

sols, cotes, nu = {}, [0.0], 0.3
for i, (nom, gamma, v_s, epaisseur) in enumerate(couches, 1):
    module = 2 * (1 + nu) * gamma / G * v_s**2
    sols[i] = geo.SoilMaterial(nom, model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=gamma, E=module, nu=nu)
    cotes.append(cotes[-1] + epaisseur)
maillage = geo.mesh_layered_rectangle((0, 2), (0, cotes[-1]), layer_boundaries=cotes[1:-1], element_size=1.0)

initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=sols)
propres = geo.Phase("modes", kind=geo.PhaseKind.MODAL, parent=initiale,
                    modal=gd.ModalAnalysis(modes=6, tied_sides=True))
modes = geo.run(geo.Project("site", mesh=maillage, phases=[initiale, propres]))["modes"].modal

print("  f [Hz]   T [s]   masse x   masse y")
for f, periode, (mx, my) in zip(modes.frequencies, modes.periods, modes.effective_mass_ratio):
    print(f"{f:8.2f} {periode:7.3f} {mx:8.1%} {my:9.1%}")

cisaillement = modes.frequencies[modes.effective_mass_ratio[:, 0] > 1e-6]
amortissement = gd.RayleighDamping.from_ratios(0.05, float(cisaillement[0]), 0.05, float(cisaillement[1]))
print(f"Rayleigh à 5 % : alpha = {amortissement.alpha:.3f} 1/s, beta = {amortissement.beta:.3e} s")
