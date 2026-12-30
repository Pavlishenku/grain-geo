# Structures du projet géotechnique 2D : une plaque en poutre de Timoshenko sur appuis, un bloc
# qui glisse sur une interface, puis un rideau ancré dans une fouille (interfaces, tirant
# précontraint, excavation en deux phases).
import math
import numpy as np
from grain import geo
from grain.units import kN, kPa, MPa


def rectangle(x0: float, y0: float, x1: float, y1: float) -> geo.SoilPolygon:
    return geo.SoilPolygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def elastique(nom: str, gamma: float) -> geo.SoilMaterial:
    # un sol élastique raide de poids volumique gamma
    return geo.SoilMaterial(nom, model=geo.SoilModel.LINEAR_ELASTIC, E=1e9, nu=0.3, gamma_unsat=gamma, gamma_sat=gamma)


# 1. Une plaque de 4 m sur deux appuis (tirants à extrémité fixe quasi rigides), chargée par son
#    poids w ; le bloc de sol sous la plaque est inactif, celui du dessous porte les appuis
ligne = geo.GeometryLine((0, 0), (4, 0), refinement=0.4)
appuis = [geo.GeometryPoint((0, 0)), geo.GeometryPoint((2, 0)), geo.GeometryPoint((4, 0))]
g = geo.Geometry([rectangle(0, -1, 4, 0), rectangle(0, -2, 4, -1)], lines=[ligne], points=appuis)
m = geo.mesh_geometry(g)
dessous = [c.number for c in m.partition.clusters if c.interior[1] < -1]
sol = {dessous[0]: geo.SoilMaterial("sol", model=geo.SoilModel.LINEAR_ELASTIC, E=10 * MPa, nu=0.3,
                                    gamma_unsat=0, gamma_sat=0)}
dalle = geo.PlateMaterial("dalle", EA=30e9 * 0.8, EI=30e9 * 0.8**3 / 12, nu=0.2, w=50 * kN)
plaque = geo.Plate("dalle", ligne, dalle)
rigide = geo.AnchorMaterial("appui", EA=1e15)
appui = [geo.Anchor(f"appui {i}", appuis[i], geo.FixedEnd((0, -1), 1.0), rigide) for i in (0, 2)]
structures: list[geo.Structure] = [plaque, *appui]
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
poids = geo.Phase("poids", parent=k0, soil=sol, structures=structures)
r = geo.run(geo.Project("poutre", mesh=m.mesh, phases=[k0, poids], structures=structures),
            options=geo.CalculationOptions(tolerance=1e-9))["poids"]
milieu = m.mesh.node_of(appuis[1])
kGA = 5 * dalle.EA / (12 * (1 + dalle.nu))
w, L = dalle.w, 4.0
fleche = 5 * w * L**4 / (384 * dalle.EI) + w * L**2 / (8 * kGA)
f = r.structures.plate_forces(plaque)
print(f"flèche au milieu : {-r.displacement[milieu, 1] * 1e3:.5f} mm (Timoshenko : {fleche * 1e3:.5f} mm)")
print(f"moment au milieu : {f.M[f.nodes == milieu][0] / kN:.3f} kN m/m (w L²/8 = {w * L**2 / 8 / kN:.3f})")
print(f"réaction d'appui : {r.structures.anchor_force(appui[0]) / kN:.3f} kN/m (compression)")
assert math.isclose(-r.displacement[milieu, 1], fleche, rel_tol=1e-6)

# 2. Un bloc pesant de 2 m posé sur un socle par une interface (R_inter = 0,8), poussé par un
#    déplacement imposé de son dessus : il glisse sous H = c_i L + W tan(phi_i)
base = geo.GeometryLine((1, 1), (3, 1), interface_left=True)  # le bloc est à gauche de la ligne
dessus = geo.GeometryLine((1, 1.5), (3, 1.5))
m = geo.mesh_geometry(geo.Geometry([rectangle(0, 0, 4, 1), rectangle(1, 1, 3, 1.5)], lines=[base, dessus]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T6))
haut = [c.number for c in m.partition.clusters if c.interior[1] > 1]
socle = {c.number: elastique("socle", 20 * kN)
         for c in m.partition.clusters if c.number not in haut}
bloc = {haut[0]: elastique("bloc", 80 * kN)}
contact = geo.SoilMaterial("contact", E=10 * MPa, nu=0.3, c=2 * kPa, phi=math.radians(20))
interface = geo.Interface("semelle", base, R_inter=0.8, material=contact)
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=socle)
pose = geo.Phase("bloc posé", parent=k0, soil={**socle, **bloc}, structures=[interface])
pousse = geo.Phase("poussée", parent=pose, soil={**socle, **bloc}, structures=[interface],
                   prescribed_displacements=[geo.PrescribedDisplacement(dessus, ux=0.02)])
r = geo.run(geo.Project("bloc", mesh=m.mesh, phases=[k0, pose, pousse], structures=[interface]),
            options=geo.CalculationOptions(tolerance=1e-9))["poussée"]
s = r.structures.interface_stresses(interface)
noeuds = m.mesh.nodes
h = np.hypot(*(noeuds[s.nodes[:, -1]] - noeuds[s.nodes[:, 0]]).T)
H = abs(float(np.sum(s.tau @ np.array([1, 4, 1]) / 6 * h)))  # règle de Simpson par arête
c_i, tan_i, W = 0.8 * contact.c, 0.8 * math.tan(contact.phi), 80 * kN * 2 * 0.5
print("paires en glissement :", int(np.sum(s.status == geo.InterfaceStatus.SLIP)), "sur", s.status.size)
print(f"effort de glissement : {H / kN:.4f} kN/m (c_i L + W tan(phi_i) = {(c_i * 2 + W * tan_i) / kN:.4f})")
print(f"glissement moyen : {np.mean(s.slip) * 1e3:.2f} mm")
assert math.isclose(H, c_i * 2 + W * tan_i, rel_tol=1e-6)

# 3. Rideau de 8 m dans un sable, fouille de 4 m en deux passes, tirant précontraint à 1 m sous la
#    tête : interfaces des deux côtés (R_inter = 0,67), K0, rideau, 1re passe, tirant, 2e passe
rideau = geo.GeometryLine((10, 12), (10, 4), refinement=0.5, interface_left=True, interface_right=True)
tete = geo.GeometryPoint((10, 11))
g = geo.Geometry([rectangle(0, 10, 10, 12), rectangle(0, 8, 10, 10), rectangle(10, 8, 20, 12),
                  rectangle(0, 0, 20, 8)], lines=[rideau], points=[tete])
m = geo.mesh_geometry(g, options=geo.MeshOptions(element_type=geo.ElementType.T6))
sable = geo.SoilMaterial("sable", gamma_unsat=18 * kN, gamma_sat=20 * kN, E=40 * MPa, nu=0.3,
                         c=5 * kPa, phi=math.radians(32), psi=math.radians(2))
amas = {c.number: c for c in m.partition.clusters}
passe1 = [n for n, c in amas.items() if c.interior[0] < 10 and c.interior[1] > 10]
passe2 = [n for n, c in amas.items() if c.interior[0] < 10 and 8 < c.interior[1] < 10]
tout = {n: sable for n in amas}
paroi = geo.Plate("rideau", rideau, geo.PlateMaterial("AZ 18", EA=3.8e9, EI=7.6e7, nu=0.0, w=1.4 * kN))
cote_fouille = geo.Interface("côté fouille", rideau, side=geo.InterfaceSide.RIGHT, R_inter=0.67)
cote_terre = geo.Interface("côté terre", rideau, side=geo.InterfaceSide.LEFT, R_inter=0.67)
tirant = geo.Anchor("tirant", tete, geo.FixedEnd((1, -0.4), 10.0),
                    geo.AnchorMaterial("tirant", EA=2e8, spacing=2.5, F_max_tension=400 * kN))
ecran: list[geo.Structure] = [paroi, cote_fouille, cote_terre]
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=tout)
pose = geo.Phase("rideau", parent=k0, soil=tout, structures=ecran)
p1 = geo.Phase("passe 1", parent=pose, soil={n: sable for n in amas if n not in passe1}, structures=ecran)
ancre = geo.Phase("tirant", parent=p1, soil=p1.soil, structures=[*ecran, tirant], prestress={tirant: 150 * kN})
p2 = geo.Phase("passe 2", parent=ancre, soil={n: sable for n in amas if n not in passe1 + passe2},
               structures=[*ecran, tirant])
phases = [k0, pose, p1, ancre, p2]
res = geo.run(geo.Project("fouille", mesh=m.mesh, phases=phases, structures=[*ecran, tirant]))
tete_rideau = m.mesh.edges_of(rideau)[0].nodes[0]
for p in phases[1:]:
    rp = res[p.name]
    f = rp.structures.plate_forces(paroi)
    print(f"{p.name:8s} : terminée {rp.completed}, u_x en tête {rp.displacement[tete_rideau, 0] * 1e3:7.2f} mm, "
          f"|M| max {np.abs(f.M).max() / kN:6.1f} kN m/m, tirant {rp.structures.anchor_force(tirant) * 2.5 / kN:6.1f} kN")
assert math.isclose(res["tirant"].structures.anchor_force(tirant), 150 * kN / 2.5, rel_tol=1e-12)
s = res["passe 2"].structures.interface_stresses(cote_fouille)
print("côté fouille, paires en glissement :", int(np.sum(s.status == geo.InterfaceStatus.SLIP)), "sur", s.status.size)
