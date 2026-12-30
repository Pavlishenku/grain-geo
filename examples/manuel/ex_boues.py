# Un bassin de résidus fins : remplissage en deux ans, tassement sous le poids propre, puis couche de sable de
# couverture. Quelle hauteur de boue le bassin a-t-il reçue, et quand peut-il être fermé ?
from grain import slurry

AN = 365 * 86400.0

boue = slurry.Soil("résidus fins", G_s=2.75, compressibility=slurry.Compressibility(A=3.5, B=-0.21, Z=80.0),
                   permeability=slurry.Permeability(C=3.0e-10, D=4.0))
sable = slurry.Soil("sable", G_s=2.65, compressibility=slurry.Compressibility(A=0.8, B=-0.02, Z=500.0),
                    permeability=slurry.Permeability(C=1e-5, D=3.0))

remplissage = slurry.Lift(boue, height=20.0, e_0=5.5, duration=2 * AN)
couverture = slurry.Lift(sable, height=1.0, e_0=0.78, start=3 * AN)
bassin = slurry.Deposit([remplissage, couverture])
calcul = bassin.consolidate(20 * AN, times=[2 * AN, 5 * AN])

for annees in (2, 5):
    # le dernier état à cette date
    etat = [e for e in calcul.history if e.time <= annees * AN][-1]
    print(f"{annees} ans : {etat.deposited_height:.1f} m déposés, surface à {etat.height:.2f} m, "
          f"surpression à la base {etat.base_excess_pressure / 1e3:.0f} kPa")
print(f"hauteur finale : {calcul.final_height:.2f} m")

# 95 % du tassement final
final = calcul.history[-1].deposited_height - calcul.final_height
fermeture = next(e for e in calcul.history if e.time > 3 * AN and e.settlement >= 0.95 * final)
print(f"95 % du tassement après {fermeture.time / AN:.1f} ans")

# le même bassin sur un tapis drainant
draine = slurry.Deposit([remplissage, couverture], drained_base=True).consolidate(20 * AN)
fermeture = next(e for e in draine.history if e.time > 3 * AN and e.settlement >= 0.95 * final)
print(f"avec une base drainée : {fermeture.time / AN:.1f} ans")

# le profil à la fin du remplissage
for p in calcul.profiles[0].points[::33]:
    print(f"z = {p.elevation:5.2f} m : e = {p.e:.2f}, sigma' = {p.effective_stress / 1e3:5.1f} kPa, u = {p.excess_pressure / 1e3:5.1f} kPa")
