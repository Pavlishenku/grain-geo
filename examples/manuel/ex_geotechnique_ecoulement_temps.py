# Charges variables dans le temps : une nappe captive de 0,5 m d'épaisseur et 10 m de long
# (k = 1e-5 m/s, S_s = 1e-4 /m, diffusivité D = k/S_s = 0,1 m²/s) au repos sous h0 = 2 m ; la
# rivière qui la borde monte de r = 0,1 m/s pendant 10 s. Le solide semi-infini de Carslaw et
# Jaeger donne h − h0 = 4 r t i²erfc(x / 2√(D t)). La même montée donnée par un tableau
# (un hydrogramme lu d'un fichier, par exemple) donne les mêmes charges.
import math

import numpy as np

from grain import geo

L, b, k, Ss, h0, r, t_fin = 10.0, 0.5, 1e-5, 1e-4, 2.0, 0.1, 10.0
maillage = geo.mesh_layered_rectangle((0, L), (0, b), element_size=0.1)
sol = {1: geo.FlowMaterial(k_x=k, specific_storage=Ss)}
instants = [t_fin * s / 40 for s in range(41)]
repos = geo.PhreaticLevel([(0, h0), (L, h0)])


def charges(variation: geo.TimeVariation) -> np.ndarray:
    riviere = geo.HeadBoundary((0, 0), (0, b), h0, variation=variation)
    ecoulement = geo.GroundwaterFlow(maillage, sol, [riviere])
    return ecoulement.transient(repos, instants, options=geo.FlowOptions(theta=0.5))[-1].head


def i2erfc(z: float) -> float:
    return ((1 + 2 * z * z) * math.erfc(z) - 2 * z * math.exp(-z * z) / math.sqrt(math.pi)) / 4


h = charges(geo.LinearVariation(rate=r))
x = maillage.nodes[:, 0]
exact = h0 + 4 * r * t_fin * np.array([i2erfc(v / (2 * math.sqrt(k / Ss * t_fin))) for v in x])
ecart = float(np.max(np.abs(h - exact)))
print(f"montée linéaire, Crank-Nicolson en 40 pas : écart à Carslaw et Jaeger {ecart:.1e} m pour 1 m")
assert ecart < 1.2e-4
for xi in (0.5, 1.0, 2.0):
    n = int(np.argmin(np.abs(x - xi)))
    print(f"  x = {x[n]:.1f} m : h − h0 = {h[n] - h0:.4f} m (exact {exact[n] - h0:.4f} m)")
tableau = geo.TableVariation(times=(0.0, t_fin), values=(0.0, r * t_fin))
print(f"même montée par un tableau : écart {float(np.max(np.abs(charges(tableau) - h))):.1e} m")
