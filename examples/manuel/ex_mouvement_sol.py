# Un accélérogramme corrigé et filtré, transmis par 20 m de sable : fréquence de résonance de la colonne,
# spectres de réponse au rocher et en surface.
import math

import numpy as np

from grain import geo
from grain import geo_dynamics as gd
from grain import ground_motion as gm

# un enregistrement synthétique en g, avec un décalage de l'appareil ; un fichier AT2 ou SMC se lirait par
# gm.MotionRecord.from_file("station.AT2").motion()
dt = 0.01
t = np.arange(1601) * dt
secousse = np.where(t < 8, np.sin(math.pi * t / 8) ** 2 * np.sin(2 * math.pi * (1.0 * t + 0.35 * t**2)), 0.0)
brut = gm.GroundMotion(dt, 9.80665 * (0.12 * secousse + 0.001))
rocher = brut.filtered(gm.Butterworth(low=0.1, high=20.0)).baseline_corrected(degree=2)
for nom, mouvement in (("enregistrement", brut), ("corrigé", rocher)):
    m = mouvement.measures()
    print(f"{nom} : PGA {m.peak_acceleration:.2f} m/s²"
          f", PGV {m.peak_velocity:.3f} m/s, PGD {m.peak_displacement:.3f} m, "
          f"Arias {m.arias_intensity:.3f} m/s, durée {m.significant_duration:.1f} s")

# la colonne de sol : V_s = 200 m/s, première fréquence propre V_s / 4H = 2,5 Hz
rho, vs, nu = 1900.0, 200.0, 0.3
sable = geo.SoilMaterial("sable", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=9.81 * rho,
                         E=2 * (1 + nu) * rho * vs**2, nu=nu,
                         rayleigh=gd.RayleighDamping.from_ratios(0.05, 2.5, 0.05, 10.0))
maillage = geo.mesh_layered_rectangle((0, 1), (0, 20), element_size=1.0)
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sable})
bords = gd.DynamicBoundaries(x_min=gd.SideBoundary.TIED, x_max=gd.SideBoundary.TIED,
                             base=gd.RigidBase(x=rocher.imposed()))
seisme = geo.Phase("séisme", kind=geo.PhaseKind.DYNAMIC, parent=initiale, soil={1: sable}, dynamics=gd.Dynamics(
    duration=16.0, time_step=dt, substeps=1, boundaries=bords, output=gd.DynamicOutput(points=[(0.5, 20)])))
d = geo.run(geo.Project("colonne", mesh=maillage, phases=[initiale, seisme]))["séisme"].dynamics
surface = gm.GroundMotion(d.time_step, d.nodes[0].acceleration[:, 0])

h = gm.transfer_function(rocher, surface)
k = h.amplification.argmax()
print(f"amplification maximale {h.amplification[k]:.1f} à {h.frequencies[k]:.2f} Hz")
periodes = [0.1, 0.2, 0.4, 1.0]
bas, haut = (x.response_spectrum(periodes, damping=0.05).acceleration for x in (rocher, surface))
for periode, a, b in zip(periodes, bas, haut):
    print(f"T = {periode:.1f} s : S_a {a:.2f} m/s² au rocher, {b:.2f} m/s² en surface")
