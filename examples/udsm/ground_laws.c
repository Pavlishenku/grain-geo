/* A library of two soil models for Grain: Drucker-Prager and Maxwell (ground_laws.h).
 *
 * Linux:   cc -O2 -shared -fPIC -I<folder of udsm.h> ground_laws.c -o ground_laws.so -lm
 * Windows: cl /O2 /LD /I<folder of udsm.h> ground_laws.c */
#include "udsm.h"

#include "ground_laws.h"

#include <stdio.h>

enum { DRUCKER_PRAGER = 1, MAXWELL = 2 };

static int refuse(const GrainUdsmContext* at, const char* why) {
  if (at->message) snprintf(at->message, (size_t)at->message_size, "%s", why);
  return 1;
}

static int drucker_prager_model(int task, const GrainUdsmContext* at, const double* props, const double* sig0,
                                const double* state0, const double* deps, double* sig, double* state, double* D,
                                int* status) {
  const DruckerPrager m = drucker_prager(props[0], props[1], props[2], props[3], props[4], at->msf);
  double slip, swelling, after[6];
  switch (task) {
    case GRAIN_UDSM_INITIALISE: state[0] = state[1] = 0; break;
    case GRAIN_UDSM_UPDATE:
      *status = drucker_prager_update(&m, sig0, deps, sig, &slip, &swelling, NULL);
      state[0] = state0[0] + slip;
      state[1] = state0[1] + swelling;
      break;
    case GRAIN_UDSM_TANGENT: drucker_prager_update(&m, sig0, deps, after, &slip, &swelling, D); break;
    case GRAIN_UDSM_ELASTIC: isotropic_matrix(m.e.K, 2 * m.e.G, D); break;
  }
  return 0;
}

static int maxwell_model(int task, const double* props, const double* sig0, const double* deps, double dt, double* sig, double* D,
                         int* status) {
  const Elasticity e = elasticity(props[0], props[1]);
  double after[6];
  switch (task) {
    case GRAIN_UDSM_UPDATE:
      maxwell_update(&e, props[2], sig0, deps, dt, sig, NULL);
      *status = GRAIN_UDSM_ELASTIC_POINT;
      break;
    case GRAIN_UDSM_TANGENT: maxwell_update(&e, props[2], sig0, deps, dt, after, D); break;
    case GRAIN_UDSM_ELASTIC: isotropic_matrix(e.K, 2 * e.G, D); break;
  }
  return 0;
}

GRAIN_UDSM_EXPORT int udsm(int task, const GrainUdsmContext* at, const double* props, int nprops, const double* sig0, const double* state0,
                           int nstate, const double* deps, double dt, double pw, double* sig, double* state, double* D, double* pw_out,
                           double* Kw_n, int* status) {
  const int expected = at->model == DRUCKER_PRAGER ? 5 : 3;
  (void)nstate, (void)pw, (void)pw_out, (void)Kw_n;
  if (at->model != DRUCKER_PRAGER && at->model != MAXWELL) return refuse(at, "modèle inconnu");
  if (task == GRAIN_UDSM_STATE_COUNT) {
    *status = at->model == DRUCKER_PRAGER ? 2 : 0;
    return 0;
  }
  if (task == GRAIN_UDSM_ATTRIBUTES) {
    *status = GRAIN_UDSM_HAS_TANGENT | GRAIN_UDSM_REENTRANT |
              (at->model == DRUCKER_PRAGER ? GRAIN_UDSM_UNSYMMETRIC | GRAIN_UDSM_REDUCES : GRAIN_UDSM_TIME_DEPENDENT);
    return 0;
  }
  if (nprops != expected) return refuse(at, "nombre de paramètres");
  if (!(props[0] > 0) || !(props[1] > -1 && props[1] < 0.5)) return refuse(at, "E doit être positif et nu dans ]-1 ; 0,5[");
  if (at->model == DRUCKER_PRAGER) return drucker_prager_model(task, at, props, sig0, state0, deps, sig, state, D, status);
  if (!(props[2] > 0)) return refuse(at, "le temps de relaxation doit être positif");
  return maxwell_model(task, props, sig0, deps, dt, sig, D, status);
}

GRAIN_UDSM_EXPORT int udsm_describe(int model, int item, int index, char* text, int size) {
  static const char* const names[2][5] = {{"E", "nu", "c", "phi", "psi"}, {"E", "nu", "tau"}};
  static const char* const units[2][5] = {{"Pa", "-", "Pa", "°", "°"}, {"Pa", "-", "s"}};
  static const char* const states[2] = {"eps_q^p", "eps_v^p"};
  const char* answer = "";
  if (item == GRAIN_UDSM_MODEL_COUNT) return 2;
  if (model < 1 || model > 2) return 0;
  if (item == GRAIN_UDSM_PARAMETER_COUNT) return model == DRUCKER_PRAGER ? 5 : 3;
  if (item == GRAIN_UDSM_MODEL_NAME) answer = model == DRUCKER_PRAGER ? "Drucker-Prager" : "Maxwell";
  if (item == GRAIN_UDSM_PARAMETER_NAME && index >= 1 && index <= 5) answer = names[model - 1][index - 1];
  if (item == GRAIN_UDSM_PARAMETER_UNIT && index >= 1 && index <= 5) answer = units[model - 1][index - 1];
  if (item == GRAIN_UDSM_STATE_NAME && index >= 1 && index <= 2) answer = states[index - 1];
  if (item == GRAIN_UDSM_STATE_UNIT) answer = "-";
  if (text && size > 0) snprintf(text, (size_t)size, "%s", answer ? answer : "");
  return 0;
}
