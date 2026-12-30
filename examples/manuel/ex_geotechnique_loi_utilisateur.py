# Une loi écrite en C, compilée puis chargée : von Mises parfaitement plastique, sous une semelle filante.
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

/* E, nu, c : q <= sqrt(3) c ; une variable d'état, le multiplicateur plastique cumulé */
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

dossier = pathlib.Path(tempfile.mkdtemp())
(dossier / "von_mises.c").write_text(SOURCE, encoding="utf-8")
subprocess.run(["cc", "-O2", "-shared", "-fPIC", f"-I{geo_user.interface_header().parent}", str(dossier / "von_mises.c"),
                "-o", str(dossier / "von_mises.so"), "-lm"], check=True)

bibliotheque = geo_user.UserModelLibrary(dossier / "von_mises.so")
for loi in bibliotheque:
    print(f"{loi.name} : paramètres {', '.join(f'{p.name} [{p.unit}]' for p in loi.parameters)} ; état {loi.state[0].name}")
c = 25 * kPa
von_mises = bibliotheque.model("von Mises", {"E": 20 * MPa, "nu": 0.45, "c": c})
argile = geo.SoilMaterial("argile", model=geo.SoilModel.USER_DEFINED, drainage=geo.Drainage.NON_POROUS, gamma_unsat=0.0,
                          gamma_sat=0.0, K0=1.0, user_model=von_mises)

# la moitié d'une semelle souple de 2 m de large : la charge limite est (2 + pi) c
maillage = geo.mesh_layered_rectangle((0, 6), (-3, 0), element_size=0.5, vertical_cuts=[1.0])
sols = {1: argile, 2: argile}
limite = (2 + math.pi) * c
initiale = geo.Phase("initiale", kind=geo.PhaseKind.GRAVITY_LOADING, soil=sols)
service = geo.Phase("service", parent=initiale, soil=sols, line_loads=[geo.LineLoad((0, 0), (1, 0), qy=-limite / 1.5)])
rupture = geo.Phase("rupture", parent=service, soil=sols, line_loads=[geo.LineLoad((0, 0), (1, 0), qy=-1.5 * limite)])
resultats = geo.run(geo.Project("semelle", mesh=maillage, phases=[initiale, service, rupture]))
points = resultats[service].stress_points
print(f"en service : tassement {-1000 * resultats[service].displacement[:, 1].min():.1f} mm, "
      f"eps_q^p au plus {100 * points.user_state[:, 0].max():.2f} %")
charge = (1 / 1.5 + resultats[rupture].sum_m_stage * (1.5 - 1 / 1.5)) * limite
print(f"charge limite : {charge / c:.2f} c, théorie {2 + math.pi:.2f} c")
