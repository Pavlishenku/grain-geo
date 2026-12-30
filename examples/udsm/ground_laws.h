/* Two laws written as a user of Grain would, in plain C, without any part of its
 * kernel. Stresses tension positive, six components xx, yy, zz, xy, yz, zx; any
 * consistent units.
 *
 * Drucker-Prager with associated or non-associated flow, matched to Mohr-Coulomb in plane strain
 * (Drucker and Prager 1952). With q = sqrt(3 J2) and p = -tr(sigma) / 3:
 *   f = q - alpha p - k <= 0, flow of g = q - beta p,
 *   alpha = 3 sqrt(3) tan(phi) / r, k = 3 sqrt(3) c / r, r = sqrt(9 + 12 tan^2(phi)).
 * The match is exact at failure for an associated flow, psi = phi.
 *
 * Maxwell: the deviator relaxes, ds/dt = 2 G de/dt - s / tau, the volume is elastic;
 * integrated exactly for a constant rate of strain. */
#ifndef GROUND_LAWS_H
#define GROUND_LAWS_H

#include <math.h>
#include <string.h>

typedef struct {
  double K, G;
} Elasticity;

static inline Elasticity elasticity(double E, double nu) {
  Elasticity e;
  e.K = E / (3 * (1 - 2 * nu));
  e.G = E / (2 * (1 + nu));
  return e;
}

/* a K I x I + b 2 G (I - I x I / 3) on the strains with gamma = 2 epsilon, row by row */
static inline void isotropic_matrix(double K, double two_G, double* D) {
  int i, j;
  memset(D, 0, 36 * sizeof *D);
  for (i = 0; i < 3; ++i) {
    for (j = 0; j < 3; ++j) D[6 * i + j] = K - two_G / 3;
    D[7 * i] += two_G;
    D[7 * (i + 3)] = two_G / 2;
  }
}

/* s: the deviator of sigma; returns the mean stress */
static inline double deviator(const double* sigma, double* s) {
  const double mean = (sigma[0] + sigma[1] + sigma[2]) / 3;
  int i;
  for (i = 0; i < 6; ++i) s[i] = sigma[i] - (i < 3 ? mean : 0);
  return mean;
}

static inline double equivalent(const double* s) {
  return sqrt(1.5 * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + 2 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])));
}

/* ---- Drucker-Prager ---- */

typedef struct {
  Elasticity e;
  double alpha, beta, k;
} DruckerPrager;

/* c and the tangents of phi and psi divided by msf */
static inline DruckerPrager drucker_prager(double E, double nu, double c, double phi, double psi, double msf) {
  const double degree = 3.14159265358979323846 / 180;
  const double f = tan(phi * degree) / msf, d = tan(psi * degree) / msf;
  const double r = sqrt(9 + 12 * f * f);
  DruckerPrager m;
  m.e = elasticity(E, nu);
  m.alpha = 3 * sqrt(3.0) * f / r;
  m.beta = 3 * sqrt(3.0) * d / sqrt(9 + 12 * d * d);
  m.k = 3 * sqrt(3.0) * c / msf / r;
  return m;
}

/* returns 0 elastic, 1 on the cone, 2 at its apex; `slip` the plastic multiplier; D may be null */
static inline int drucker_prager_update(const DruckerPrager* m, const double* sigma0, const double* d_eps, double* sigma, double* slip,
                                 double* swelling, double* D) {
  const double K = m->e.K, two_G = 2 * m->e.G, H = 3 * m->e.G + m->alpha * m->beta * K;
  double s[6], n[6], De[36], q, p, f;
  int i, j;
  isotropic_matrix(K, two_G, De);
  for (i = 0; i < 6; ++i) {
    sigma[i] = sigma0[i];
    for (j = 0; j < 6; ++j) sigma[i] += De[6 * i + j] * d_eps[j];
  }
  p = -deviator(sigma, s);
  q = equivalent(s);
  f = q - m->alpha * p - m->k;
  *slip = *swelling = 0;
  if (D) memcpy(D, De, sizeof De);
  if (f <= 0) return 0;
  *slip = f / H;
  if (q - 3 * m->e.G * *slip < 0) { /* beyond the apex p = -k / alpha */
    const double apex = -m->k / m->alpha;
    *slip = q / (3 * m->e.G);
    *swelling = (apex - p) / K;
    for (i = 0; i < 6; ++i) sigma[i] = i < 3 ? -apex : 0;
    if (D) memset(D, 0, 36 * sizeof *D);
    return 2;
  }
  *swelling = m->beta * *slip;
  for (i = 0; i < 6; ++i) {
    n[i] = 1.5 * s[i] / q;
    sigma[i] -= *slip * (two_G * n[i] + (i < 3 ? m->beta * K : 0));
  }
  if (D) {
    /* the derivative of the return: 2 G slip dn/d(eps), then the two gradients */
    const double shrink = 3 * m->e.G * *slip / q;
    isotropic_matrix(K, two_G * (1 - shrink), D);
    for (i = 0; i < 6; ++i)
      for (j = 0; j < 6; ++j) {
        const double flow = two_G * n[i] + (i < 3 ? m->beta * K : 0), load = two_G * n[j] + (j < 3 ? m->alpha * K : 0);
        D[6 * i + j] += shrink * two_G * two_G * n[i] * n[j] / (3 * m->e.G) - flow * load / H;
      }
  }
  return 1;
}

/* ---- Maxwell ---- */

static inline void maxwell_update(const Elasticity* e, double tau, const double* sigma0, const double* d_eps, double dt, double* sigma, double* D) {
  const double kept = exp(-dt / tau), gained = dt > 0 ? tau / dt * (1 - kept) : 1; /* of the old deviator, of the new one */
  double s[6], M[36];
  const double mean = deviator(sigma0, s);
  int i, j;
  isotropic_matrix(e->K, 2 * e->G * gained, M);
  for (i = 0; i < 6; ++i) {
    sigma[i] = (i < 3 ? mean : 0) + kept * s[i];
    for (j = 0; j < 6; ++j) sigma[i] += M[6 * i + j] * d_eps[j];
  }
  if (D) memcpy(D, M, sizeof M);
}

#endif
