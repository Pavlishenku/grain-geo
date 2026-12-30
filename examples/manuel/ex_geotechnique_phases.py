# Opérations de phase : pas nul après la procédure K0, changement de matériau d'un groupe, puis
# gonflement imposé de la couche inférieure ; chaque résultat est comparé à sa forme fermée.
from grain import geo
from grain.units import MPa, kN, kPa

E, nu, H1, H = 20 * MPa, 0.25, 3.0, 5.0
argile = geo.SoilMaterial("argile", model=geo.SoilModel.LINEAR_ELASTIC, E=E, nu=nu,
                          gamma_unsat=18 * kN, gamma_sat=18 * kN)
traitee = geo.SoilMaterial("argile traitée", model=geo.SoilModel.LINEAR_ELASTIC, E=4 * E, nu=nu,
                           gamma_unsat=18 * kN, gamma_sat=18 * kN)
maillage = geo.mesh_layered_rectangle((0, 1), (0, H), element_size=0.5, layer_boundaries=[H1])
haut = maillage.nodes[:, 1] > H - 1e-9

# 1. procédure K0 sur des couches horizontales, puis pas nul : l'état K0 est en équilibre
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: argile, 2: argile})
nul = geo.Phase("pas nul", parent=k0, soil={1: argile, 2: argile})
# 2. la couche inférieure est traitée (E x 4) : rien ne bouge, sa raideur sert ensuite
traitement = geo.Phase("traitement", parent=nul, soil={1: traitee, 2: argile})
# 3. le sol traité gonfle de 3e-3 en volume, déplacements comptés depuis le début de la phase
gonflement = geo.Phase("gonflement", parent=traitement, soil={1: traitee, 2: argile},
                       volumetric_strain={1: 3e-3}, reset_displacements=True)
res = geo.run(geo.Project("couches", mesh=maillage, phases=[k0, nul, traitement, gonflement]))

immobile = abs(res["pas nul"].displacement).max() < 1e-12
print("pas nul : aucun déplacement (< 1e-12 m) :", immobile)
assert immobile
assert abs(res["traitement"].displacement).max() < 1e-12

u = res["gonflement"].displacement[haut, 1].mean()
attendu = H1 * 3e-3 / 3 * (1 + nu) / (1 - nu)  # gonflement libre vertical, confiné latéralement
print(f"soulèvement de surface : {u * 1e3:.4f} mm (forme fermée {attendu * 1e3:.4f} mm)")
assert abs(u - attendu) < 1e-8 * attendu
sp = res["gonflement"].stress_points
inferieur = maillage.element_cluster[sp.element] == 1
dsxx = (sp.sxx - res["traitement"].stress_points.sxx)[inferieur]
attendu_sxx = -4 * E * 3e-3 / (3 * (1 - nu))
print(f"Δσxx dans la couche traitée : {dsxx.mean() / kPa:.2f} kPa (forme fermée {attendu_sxx / kPa:.2f} kPa)")
assert abs(dsxx - attendu_sxx).max() < 1e-6 * abs(attendu_sxx)
