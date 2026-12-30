<p align="center"><img src="https://raw.githubusercontent.com/Pavlishenku/grain-geo/main/.github/banner.png" alt="grain" width="100%"></p>

# grain

Calcul géotechnique 2D aux éléments finis. Noyau C++20, API Python.

## Installation

```sh
pip install grain-geo
```

Python 3.11 à 3.14, Linux x86-64 et Windows 64 bits. Le paquet s'importe par `import grain`.
Depuis les sources (compilateur C++20) : `pip install .`

## Exemple

```python
import math
from grain import geo

argile = geo.SoilMaterial("argile", gamma_unsat=18e3, gamma_sat=20e3, E=10e6, nu=0.3,
                          c=5e3, phi=math.radians(25))
maillage = geo.mesh_layered_rectangle((0, 20), (-10, 0), element_size=1.0)

initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: argile})
remblai = geo.Phase("remblai", parent=initial, soil={1: argile},
                    line_loads=[geo.LineLoad((0, 0), (20, 0), qy=-36e3)])   # 36 kPa

r = geo.run(geo.Project("remblai", mesh=maillage, phases=[initial, remblai]))["remblai"]
print(r.completed, r.displacement[:, 1].min())                              # tassement [m]
```

## Interface graphique

Windows 10 et 11 (64 bits) : décompresser `dist/grain_graphique-1.0.0-windows-x64.zip` et lancer
`grain_graphique.bat`.

## Documentation

https://pavlishenku.github.io/grain-geo

## Avertissement

Fourni sans garantie. Vérifier les résultats par un calcul indépendant avant toute utilisation.

## Licence

MIT, voir [`LICENSE`](LICENSE).
