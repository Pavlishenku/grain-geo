# Tunnel creusé en calotte puis stross : profil à trois centres, cintres et béton projeté, boulons,
# radier provisoire ; puis le même profil creusé au tunnelier.
import math

from grain import geo
from grain import geo_tunnel as tn
from grain.units import GPa, MPa, kN, kPa

# 1. la section, de la clé au radier : voûte, piédroit, puis l'arc tangent qui ferme sur l'axe
section = tn.TunnelSection([tn.Arc(5.0, 90), tn.Arc(7.0, 30), tn.Arc(2.0, 40)], start=(0, 5), origin=(0, -20),
                           symmetry=tn.Symmetry.MIRRORED, dividers=[((-9, 0), (9, 0))],
                           bolts=[tn.RadialBolts(7, 4.0, 15, 165)],
                           refinement=0.4).closed_by_tangent_arc()
trace, radier = section.layout(), section.segments[-1]
assert isinstance(radier, tn.Arc)
print(f"section {trace.area:.1f} m², hauteur {trace.y_max - trace.y_min:.2f} m, "
      f"rayon du radier {radier.radius:.2f} m")

# 2. le soutènement : des HEB 160 tous les 1,5 m dans 25 cm de béton projeté
parties = [tn.LiningPart("HEB 160", E=210 * GPa, A=54.3e-4, I=2492e-8, height=0.16, spacing=1.5, gamma=78.5 * kN),
           tn.LiningPart.layer("béton projeté", E=15 * GPa, thickness=0.25, gamma=24 * kN)]
boulon = geo.EmbeddedBeamMaterial("boulon", E=200 * GPa, A=4.9e-4, I=1.9e-8, gamma=0.0, D=0.051, spacing=1.5,
                                  resistance=geo.PileResistance(T_max_head=150 * kN, T_max_foot=150 * kN))
soutenement = tn.TunnelSupports(lining=tn.combined_lining("cintres et béton", parties), bolt=boulon,
                                temporary=geo.PlateMaterial("radier provisoire", EA=2e9, EI=4e6))
tunnel = tn.Tunnel("galerie", section, soutenement)

# 3. le modèle, et les phases de la méthode : le soutènement est posé à 1 m du front
marne = geo.SoilMaterial("marne", E=150 * MPa, nu=0.3, c=40 * kPa, phi=math.radians(28), gamma_unsat=21 * kN, K0=0.7)
sol = geo.SoilPolygon([(-40, -50), (40, -50), (40, 0), (-40, 0)])
maillage = geo.mesh_geometry(tunnel.added_to(geo.Geometry([sol])),
                             options=geo.MeshOptions(element_type=geo.ElementType.T6))
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={c.number: marne for c in maillage.partition.clusters})
taux = tn.panet_deconfinement(distance=1.0, radius=5.0)
print(f"taux de déconfinement à la pose : {taux:.2f}")


def calcul(methode: tn.TunnelMethod) -> tuple[tuple[geo.Phase, ...], geo.ProjectResults]:
    """Les phases de la construction et leurs résultats."""
    phases = tunnel.phases(maillage.partition, k0, methode)
    projet = geo.Project("galerie", mesh=maillage.mesh, phases=[k0, *phases], structures=tunnel.structures)
    return phases, geo.run(projet)


phases, res = calcul(tn.Deconfinement(taux))
surface = maillage.mesh.nodes[:, 1] > -1e-9
for p in phases:
    print(f"{p.name:26s} {len(p.structures):3d} structures, tassement en surface "
          f"{-res[p].displacement[surface, 1].min() * 1e3:4.1f} mm au plus")

# 4. la part de chacun dans la section la plus comprimée
efforts = [res[phases[-1]].structures.plate_forces(p) for p in tunnel.lining_plates]
N, M = min((float(n), float(m)) for f in efforts for n, m in zip(f.N.ravel(), f.M.ravel()))
cintre, beton = tn.lining_part_forces(parties, N, 0.0, M)
print(f"N = {N / kN:.0f} kN/m, M = {M / kN:.1f} kN m/m")
print(f"  un cintre : {cintre.N / kN:.0f} kN, "
      f"fibres {cintre.sigma_left / MPa:.0f} et {cintre.sigma_right / MPa:.0f} MPa")
print(f"  le béton  : {beton.N / kN:.0f} kN/m, "
      f"fibres {beton.sigma_left / MPa:.1f} et {beton.sigma_right / MPa:.1f} MPa")
assert abs(cintre.N / 1.5 + beton.N - N) < 1e-6 * abs(N)

# 5. le tunnelier : bouclier (perte de volume), injection du vide annulaire, voussoirs
phases_t, res_t = calcul(tn.ShieldTunnelling(loss=0.005, grout_pressure=250 * kPa, grout_pressure_inc=15 * kPa))
print("tunnelier :", ", ".join(p.name.split(", ")[1] for p in phases_t))
assert all(r.completed for r in (*(res[p] for p in phases), *(res_t[p] for p in phases_t)))
