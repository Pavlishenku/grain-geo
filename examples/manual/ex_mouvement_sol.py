# An accelerogram corrected and filtered, carried by 20 m of sand: resonance frequency of the column,
# response spectra at the rock and at the surface.
import math

import numpy as np

from grain import geo
from grain import geo_dynamics as gd
from grain import ground_motion as gm

# a synthetic record in g, with an offset of the instrument; an AT2 or SMC file would be read by
# gm.MotionRecord.from_file("station.AT2").motion()
dt = 0.01
t = np.arange(1601) * dt
shaking = np.where(t < 8, np.sin(math.pi * t / 8) ** 2 * np.sin(2 * math.pi * (1.0 * t + 0.35 * t**2)), 0.0)
raw = gm.GroundMotion(dt, 9.80665 * (0.12 * shaking + 0.001))
rock = raw.filtered(gm.Butterworth(low=0.1, high=20.0)).baseline_corrected(degree=2)
for name, motion in (("record", raw), ("corrected", rock)):
    m = motion.measures()
    print(f"{name}: PGA {m.peak_acceleration:.2f} m/s²"
          f", PGV {m.peak_velocity:.3f} m/s, PGD {m.peak_displacement:.3f} m, "
          f"Arias {m.arias_intensity:.3f} m/s, duration {m.significant_duration:.1f} s")

# the soil column: V_s = 200 m/s, first natural frequency V_s / 4H = 2.5 Hz
rho, vs, nu = 1900.0, 200.0, 0.3
sand = geo.SoilMaterial("sand", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=9.81 * rho,
                         E=2 * (1 + nu) * rho * vs**2, nu=nu,
                         rayleigh=gd.RayleighDamping.from_ratios(0.05, 2.5, 0.05, 10.0))
mesh = geo.mesh_layered_rectangle((0, 1), (0, 20), element_size=1.0)
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sand})
sides = gd.DynamicBoundaries(x_min=gd.SideBoundary.TIED, x_max=gd.SideBoundary.TIED,
                             base=gd.RigidBase(x=rock.imposed()))
quake = geo.Phase("earthquake", kind=geo.PhaseKind.DYNAMIC, parent=initial, soil={1: sand}, dynamics=gd.Dynamics(
    duration=16.0, time_step=dt, substeps=1, boundaries=sides, output=gd.DynamicOutput(points=[(0.5, 20)])))
d = geo.run(geo.Project("column", mesh=mesh, phases=[initial, quake]))["earthquake"].dynamics
surface = gm.GroundMotion(d.time_step, d.nodes[0].acceleration[:, 0])

h = gm.transfer_function(rock, surface)
k = h.amplification.argmax()
print(f"largest amplification {h.amplification[k]:.1f} at {h.frequencies[k]:.2f} Hz")
periods = [0.1, 0.2, 0.4, 1.0]
low, high = (x.response_spectrum(periods, damping=0.05).acceleration for x in (rock, surface))
for period, a, b in zip(periods, low, high):
    print(f"T = {period:.1f} s: S_a {a:.2f} m/s² at the rock, {b:.2f} m/s² at the surface")
