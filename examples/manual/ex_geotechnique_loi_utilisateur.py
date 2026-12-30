# A law written in C, compiled then loaded: perfectly plastic von Mises, under a strip footing.
import math
import pathlib
import subprocess
import tempfile

from grain import geo, geo_user
from grain.units import MPa, kPa

SOURCE = r"""
#include <math.h>
#include <stdio.h>
#include "udsm.h"

/* E, nu, c: q <= sqrt(3) c; one state variable, the cumulated plastic multiplier */
GRAIN_UDSM_EXPORT int udsm(int task, const GrainUdsmContext* at, const double* props, int nprops, const double* sig0,
                           const double* state0, int nstate, const double* deps, double dt, double pw, double* sig,
                           double* state, double* D, double* pw_out, double* Kw_n, int* status) {
  double K, G, mean, volume, s[6], q, limit, kept;
  int i, j;
  if (at->model != 1) return 1;
  if (task == GRAIN_UDSM_STATE_COUNT) { *status = 1; return 0; }
  if (task == GRAIN_UDSM_ATTRIBUTES) { *status = GRAIN_UDSM_REENTRANT | GRAIN_UDSM_REDUCES; return 0; }
  K = props[0] / (3 * (1 - 2 * props[1])), G = props[0] / (2 * (1 + props[1]));
  if (task == GRAIN_UDSM_INITIALISE) state[0] = 0;
  if (task == GRAIN_UDSM_ELASTIC)
    for (i = 0; i < 6; ++i)
      for (j = 0; j < 6; ++j) D[6 * i + j] = (i < 3 && j < 3 ? K - 2 * G / 3 : 0) + (i == j ? (i < 3 ? 2 * G : G) : 0);
  if (task != GRAIN_UDSM_UPDATE) return 0;
  mean = (sig0[0] + sig0[1] + sig0[2]) / 3, volume = deps[0] + deps[1] + deps[2];
  for (i = 0; i < 6; ++i) s[i] = i < 3 ? sig0[i] - mean + 2 * G * (deps[i] - volume / 3) : sig0[i] + G * deps[i];
  q = sqrt(1.5 * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + 2 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])));
  limit = sqrt(3.0) * props[2] / at->msf;
  kept = q > limit ? limit / q : 1;
  for (i = 0; i < 6; ++i) sig[i] = kept * s[i] + (i < 3 ? mean + K * volume : 0);
  state[0] = state0[0] + (q > limit ? (q - limit) / (3 * G) : 0);
  *status = q > limit ? GRAIN_UDSM_FAILURE : GRAIN_UDSM_ELASTIC_POINT;
  return 0;
}

GRAIN_UDSM_EXPORT int udsm_describe(int model, int item, int index, char* text, int size) {
  static const char* const names[] = {"E", "nu", "c"};
  static const char* const units[] = {"Pa", "-", "Pa"};
  if (item == GRAIN_UDSM_MODEL_COUNT) return 1;
  if (item == GRAIN_UDSM_PARAMETER_COUNT) return 3;
  if (item == GRAIN_UDSM_MODEL_NAME) snprintf(text, size, "von Mises");
  if (item == GRAIN_UDSM_PARAMETER_NAME) snprintf(text, size, "%s", names[index - 1]);
  if (item == GRAIN_UDSM_PARAMETER_UNIT) snprintf(text, size, "%s", units[index - 1]);
  if (item == GRAIN_UDSM_STATE_NAME) snprintf(text, size, "eps_q^p");
  if (item == GRAIN_UDSM_STATE_UNIT) snprintf(text, size, "-");
  return 0;
}
"""

folder = pathlib.Path(tempfile.mkdtemp())
(folder / "von_mises.c").write_text(SOURCE, encoding="utf-8")
subprocess.run(["cc", "-O2", "-shared", "-fPIC", f"-I{geo_user.interface_header().parent}", str(folder / "von_mises.c"),
                "-o", str(folder / "von_mises.so"), "-lm"], check=True)

library = geo_user.UserModelLibrary(folder / "von_mises.so")
for law in library:
    print(f"{law.name}: parameters {', '.join(f'{p.name} [{p.unit}]' for p in law.parameters)}; state {law.state[0].name}")
c = 25 * kPa
von_mises = library.model("von Mises", {"E": 20 * MPa, "nu": 0.45, "c": c})
clay = geo.SoilMaterial("clay", model=geo.SoilModel.USER_DEFINED, drainage=geo.Drainage.NON_POROUS, gamma_unsat=0.0,
                        gamma_sat=0.0, K0=1.0, user_model=von_mises)

# half of a flexible footing 2 m wide: the limit load is (2 + pi) c
grid = geo.mesh_layered_rectangle((0, 6), (-3, 0), element_size=0.5, vertical_cuts=[1.0])
soils = {1: clay, 2: clay}
limit = (2 + math.pi) * c
initial = geo.Phase("initial", kind=geo.PhaseKind.GRAVITY_LOADING, soil=soils)
service = geo.Phase("service", parent=initial, soil=soils, line_loads=[geo.LineLoad((0, 0), (1, 0), qy=-limit / 1.5)])
collapse = geo.Phase("collapse", parent=service, soil=soils, line_loads=[geo.LineLoad((0, 0), (1, 0), qy=-1.5 * limit)])
results = geo.run(geo.Project("footing", mesh=grid, phases=[initial, service, collapse]))
points = results[service].stress_points
print(f"in service: settlement {-1000 * results[service].displacement[:, 1].min():.1f} mm, "
      f"eps_q^p at most {100 * points.user_state[:, 0].max():.2f} %")
load = (1 / 1.5 + results[collapse].sum_m_stage * (1.5 - 1 / 1.5)) * limit
print(f"limit load: {load / c:.2f} c, theory {2 + math.pi:.2f} c")
