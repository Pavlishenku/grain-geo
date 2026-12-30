# Cavité cylindrique sous pression en axisymétrie (cylindre épais de Lamé) : x est le rayon, les
# bords supérieur et inférieur sont sur rouleaux (déformation axiale nulle), le bord extérieur libre.
from grain import geo
from grain.units import MPa

a, b, h, p, E, nu = 1.5, 4.0, 1.0, 1 * MPa, 100 * MPa, 0.3
paroi = geo.GeometryLine((a, 0), (a, h))
geometrie = geo.Geometry([geo.SoilPolygon([(a, 0), (b, 0), (b, h), (a, h)], refinement=0.5)], lines=[paroi])
maillage = geo.mesh_geometry(geometrie).mesh  # T15 par défaut
sol = geo.SoilMaterial("sol", model=geo.SoilModel.LINEAR_ELASTIC, E=E, nu=nu, gamma_unsat=0, gamma_sat=0)
initiale = geo.Phase("initiale", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: sol})
pression = geo.Phase("pression", parent=initiale, soil={1: sol},
                     line_loads=[geo.LineLoad((a, 0), (a, h), qx=p)])  # pousse la paroi vers l'extérieur
bords = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE,
                               y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.NORMAL)
projet = geo.Project("cavité", mesh=maillage, phases=[initiale, pression], boundary=bords,
                     model_type=geo.ModelType.AXISYMMETRY)
r = geo.run(projet)["pression"]

A = p * a * a / (b * b - a * a)
sur_paroi = abs(maillage.nodes[:, 0] - a) < 1e-9
u = r.displacement[sur_paroi, 0].mean()
attendu = (1 + nu) * A / E * ((1 - 2 * nu) * a + b * b / a)
print(f"expansion de la paroi : {u * 1e3:.5f} mm (Lamé {attendu * 1e3:.5f} mm)")
assert abs(u - attendu) < 1e-6 * attendu
haut = abs(maillage.nodes[:, 1] - h) < 1e-9
Ry = r.reaction[haut, 1].sum()  # rouleaux du dessus : sigma_z = 2 nu A sur r dr de a à b, par radian
print(f"réaction verticale du dessus : {abs(Ry) / 1e3:.3f} kN/rad (forme fermée nu p a² = {nu * p * a * a / 1e3:.3f})")
assert abs(abs(Ry) - nu * p * a * a) < 1e-6 * nu * p * a * a
