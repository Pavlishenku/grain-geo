# Paroi butonnée : états limites ultimes de l'Eurocode 7 par facteurs partiels.
import math

from grain import geo, geo_design as gd
from grain.units import kPa, kN, MPa, m

# 1. une fouille de 5 m, sa paroi de 9 m et un buton à 1 m de profondeur ; une surcharge variable derrière elle
paroi = geo.GeometryLine((0, 0), (0, -9), interface_left=True, interface_right=True)
tete = geo.GeometryPoint((0, -1))
terrain = geo.Geometry(
    [geo.SoilPolygon([(-10, -20), (0, -20), (0, 0), (-10, 0)]),
     geo.SoilPolygon([(0, -20), (25, -20), (25, 0), (0, 0)])],
    lines=[paroi, geo.GeometryLine((-10, -2), (0, -2)), geo.GeometryLine((-10, -5), (0, -5))], points=[tete])
maillage = geo.mesh_geometry(terrain, options=geo.MeshOptions(element_type=geo.ElementType.T6))
sable = geo.SoilMaterial("sable limoneux", gamma_unsat=19 * kN / m**3, E=40 * MPa, nu=0.3,
                         c=5 * kPa, phi=math.radians(32))
palplanche = geo.PlateMaterial("palplanches", EA=3e9, EI=4e7,
                               strength=geo.PlateStrength(Mp=330 * kN, Np_compression=3e6, Np_tension=3e6))
ecran = geo.Plate("écran", paroi, palplanche)
contacts = [geo.Interface(cote.value, paroi, side=cote, R_inter=0.67) for cote in geo.InterfaceSide]
buton = geo.Anchor("buton", tete, geo.FixedEnd((-1, 0), 5.0),
                   geo.AnchorMaterial("tube", EA=5e8, spacing=3.0, F_max_compression=500 * kN))

# 2. les phases de service, en valeurs caractéristiques ; la surcharge est déclarée variable
sol = {c.number: sable for c in maillage.partition.clusters}
haut, bas = (maillage.partition.cluster_at((-5, y)).number for y in (-1, -3))
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
surcharge = geo.LineLoad((1, 0), (8, 0), qy=-20 * kPa, category=geo.LoadCategory.VARIABLE_UNFAVOURABLE)
avant = geo.Phase("paroi et avant-fouille", parent=k0, soil={n: s for n, s in sol.items() if n != haut},
                  structures=[ecran, *contacts], line_loads=[surcharge])
fouille = geo.Phase("fouille", parent=avant, soil={n: s for n, s in sol.items() if n not in (haut, bas)},
                    structures=[ecran, *contacts, buton], line_loads=[surcharge])

# 3. une phase de calcul par approche, à la suite de la phase de service
resistances = gd.ResistanceFactors(plate=1.0, anchor=1.1)
approches = [gd.DesignApproach.eurocode_7(nom, resistances=resistances) for nom in ("da1_1", "da1_2", "da2")]
calcul = [a.phase(fouille) for a in approches]
res = geo.run(geo.Project("fouille butonnée", mesh=maillage.mesh, phases=[k0, avant, fouille, *calcul],
                          structures=[ecran, *contacts, buton]))

# 4. le terrain tient, et les structures ?
for approche, phase in zip(approches, calcul):
    print(f"{phase.name:22s} {'vérifiée' if res[phase].completed else 'ruine du terrain'}")
    for v in approche.structure_checks(res, phase):
        unite, effort, valeur = ("kN m/m", "M", v.M) if v.structure is ecran else ("kN", "N", v.N)
        print(f"  {v.structure.name:7s} {effort} = {valeur / kN:6.0f} {unite:7s} E_d/R_d = {v.utilisation:.2f}")
assert all(res[p].completed for p in calcul)
