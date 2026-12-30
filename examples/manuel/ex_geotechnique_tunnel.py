# Tunnel circulaire en déformations planes : le revêtement posé après un déconfinement partiel
# (méthode convergence-confinement), puis la perte de volume simulée par sa contraction.
import math

import numpy as np

from grain import geo
from grain.units import MPa, kN, kPa

R, axe = 3.0, -15.0  # rayon et cote de l'axe [m]
marne = geo.SoilMaterial("marne", E=80 * MPa, nu=0.3, c=20 * kPa, phi=math.radians(28), gamma_unsat=20 * kN, K0=0.7)
contour = [geo.GeometryLine((s * R, axe), (-s * R, axe), arc_angle=180, refinement=0.4) for s in (1, -1)]
sol = geo.SoilPolygon([(-40, -40), (40, -40), (40, 0), (-40, 0)])
maillage = geo.mesh_geometry(geo.Geometry([sol], lines=contour)).mesh
centre = np.array([maillage.nodes[list(n[:3])].mean(axis=0) for n in maillage.elements])
dans = np.hypot(centre[:, 0], centre[:, 1] - axe) < R
noyau = int(maillage.element_cluster[dans][0])
tout = {c: marne for c in range(1, maillage.cluster_count + 1)}
creuse = {c: marne for c in tout if c != noyau}
beton = geo.PlateMaterial("voussoirs", EA=20e9 * 0.3, EI=20e9 * 0.3**3 / 12, nu=0.2)
anneau = [geo.Plate(nom, ligne, beton) for nom, ligne in zip(("voûte", "radier"), contour)]

# 1. excavation arrêtée au taux de déconfinement, puis revêtement : il porte d'autant moins
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=tout)
rayon = maillage.nodes - np.array([0, axe])
paroi = np.flatnonzero(np.abs(np.hypot(*rayon.T) - R) < 1e-6)
print("taux   convergence moyenne [mm]   N moyen [kN/m]")
efforts = []
for taux in (0.2, 0.5, 0.8):
    creusement = geo.Phase("creusement", parent=k0, soil=creuse, sum_m_stage=taux)
    pose = geo.Phase("revêtement", parent=creusement, soil=creuse, structures=anneau)
    res = geo.run(geo.Project("tunnel", mesh=maillage, phases=[k0, creusement, pose], structures=anneau))
    u_r = (res["revêtement"].displacement[paroi] * rayon[paroi]).sum(axis=1) / R
    N = np.mean([res["revêtement"].structures.plate_forces(p).N.mean() for p in anneau])
    print(f"{taux:.1f}    {-u_r.mean() * 1e3:6.2f}                     {N / kN:7.1f}")
    efforts.append(N)
assert efforts[0] < efforts[1] < efforts[2] < 0  # compression décroissante

# 2. contraction : dans un sol presque incompressible, la cuvette de tassement en surface a le
# volume perdu autour de l'anneau
perte = 0.01
argile = geo.SoilMaterial("argile", model=geo.SoilModel.LINEAR_ELASTIC, E=20 * MPa, nu=0.495, gamma_unsat=0.0)
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={c: argile for c in tout})
contraction = geo.Phase("contraction", parent=k0, soil={c: argile for c in creuse}, structures=anneau,
                        contraction={p: perte for p in anneau})
res = geo.run(geo.Project("perte de volume", mesh=maillage, phases=[k0, contraction], structures=anneau))
surface = np.flatnonzero(maillage.nodes[:, 1] > -1e-9)
surface = surface[maillage.nodes[surface, 0].argsort()]
tassement = -res["contraction"].displacement[surface, 1]
x = maillage.nodes[surface, 0]
cuvette = float(np.sum(np.diff(x) * (tassement[1:] + tassement[:-1]) / 2))
volume = perte * math.pi * R**2
print(f"cuvette : {tassement.max() * 1e3:.1f} mm au plus, {cuvette:.3f} m³/m ; volume perdu {volume:.3f} m³/m")
assert abs(cuvette / volume - 1) < 0.05
