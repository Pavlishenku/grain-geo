# Rotules de plaques : deux travées de 3 m sous leur poids, sur trois appuis, articulées sur
# l'appui central par un ressort rotationnel, puis par une rotule libre ; comparaison au calcul
# de Timoshenko de deux travées bi-appuyées chargées par le moment de la rotule.
import math
from grain import geo
from grain.units import kN, MPa


def rectangle(x0: float, y0: float, x1: float, y1: float) -> geo.SoilPolygon:
    return geo.SoilPolygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


L = 3.0
gauche, droite = geo.GeometryLine((0, 0), (L, 0), refinement=0.4), geo.GeometryLine((L, 0), (2 * L, 0), refinement=0.4)
points = [geo.GeometryPoint((0, 0)), geo.GeometryPoint((L, 0)), geo.GeometryPoint((2 * L, 0))]
m = geo.mesh_geometry(geo.Geometry([rectangle(0, -1, 2 * L, 0), rectangle(0, -2, 2 * L, -1)],
                                   lines=[gauche, droite], points=points))
dessous = [c.number for c in m.partition.clusters if c.interior[1] < -1]
sol = {dessous[0]: geo.SoilMaterial("sol", model=geo.SoilModel.LINEAR_ELASTIC, E=10 * MPa, nu=0.3,
                                    gamma_unsat=0, gamma_sat=0)}
dalle = geo.PlateMaterial("dalle", EA=30e9 * 0.8, EI=30e9 * 0.8**3 / 12, nu=0.2, w=50 * kN)
rigide = geo.AnchorMaterial("appui", EA=1e15)
appuis = [geo.Anchor(f"appui {i}", p, geo.FixedEnd((0, -1), 1.0), rigide) for i, p in enumerate(points)]

# rotation d'extrémité d'une travée bi-appuyée : w L^3 / (24 EI) - M f, f = L / (3 EI) + 1 / (kGA L)
kGA = 5 * dalle.EA / (12 * (1 + dalle.nu))
f = L / (3 * dalle.EI) + 1 / (kGA * L)
phi0 = dalle.w * L**3 / (24 * dalle.EI)
for rotule in (geo.Hinge(k_phi=1e9), geo.Hinge()):
    plaques = [geo.Plate("gauche", gauche, dalle, hinge_end=rotule), geo.Plate("droite", droite, dalle)]
    structures: list[geo.Structure] = [*plaques, *appuis]
    k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
    poids = geo.Phase("poids", parent=k0, soil=sol, structures=structures)
    r = geo.run(geo.Project("rotule", mesh=m.mesh, phases=[k0, poids], structures=structures),
                options=geo.CalculationOptions(tolerance=1e-9))["poids"]
    etat = r.structures.plate_hinges(plaques[0]).end
    assert etat is not None
    M = 2 * rotule.k_phi * phi0 / (1 + 2 * rotule.k_phi * f)  # le saut de rotation vaut 2 phi
    print(f"k_phi = {rotule.k_phi:.0e} N m/rad/m : M = {etat.M / kN:.4f} kN m/m (forme fermée {M / kN:.4f}), "
          f"rotation de l'extrémité {etat.rotation * 1e6:.3f} µrad ({(phi0 - M * f) * 1e6:.3f}), "
          f"réaction d'extrémité {-r.structures.anchor_force(appuis[0]) / kN:.3f} kN/m ({(dalle.w * L / 2 - M / L) / kN:.3f})")
    assert math.isclose(etat.M, M, rel_tol=1e-5, abs_tol=1e-6)
