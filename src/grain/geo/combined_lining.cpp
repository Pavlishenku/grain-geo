#include "combined_lining.h"

#include <cmath>

#include "../core.h"

namespace grain::geo {
namespace {

struct Stiffness {
  double axial = 0, bending = 0;
};
Stiffness stiffness_of(const LiningPart& p) {
  const double modulus = p.E / ((1 - p.nu * p.nu) * p.spacing);
  return {modulus * p.A, modulus * p.I};
}
Stiffness total_of(const std::vector<LiningPart>& parts) {
  Stiffness sum;
  for (const LiningPart& p : parts) {
    const Stiffness s = stiffness_of(p);
    sum.axial += s.axial, sum.bending += s.bending;
  }
  return sum;
}

void check(const std::vector<LiningPart>& parts) {
  if (parts.empty()) throw Error("revêtement combiné : aucune partie");
  for (const LiningPart& p : parts) {
    const auto refuse = [&](const char* what) { throw Error("revêtement combiné, partie « " + p.name + " » : " + what); };
    const auto positive = [](double v) { return v > 0 && std::isfinite(v); };
    if (!positive(p.E)) refuse("module E strictement positif attendu");
    if (!(p.nu >= 0 && p.nu < 0.5)) refuse("coefficient de Poisson dans [0 ; 0,5[ attendu");
    if (!positive(p.A) || !positive(p.I) || !positive(p.height)) refuse("section, inertie et hauteur strictement positives attendues");
    if (!positive(p.spacing)) refuse("espacement strictement positif attendu");
    if (!(p.gamma >= 0) || !std::isfinite(p.gamma)) refuse("poids volumique positif ou nul attendu");
  }
}

}

LiningPart lining_layer(const std::string& name, double E, double nu, double t, double gamma) {
  LiningPart p;
  p.name = name, p.E = E, p.nu = nu, p.gamma = gamma;
  p.A = p.height = t;
  p.I = t * t * t / 12;
  return p;
}

PlateMaterial combined_lining(const std::string& name, const std::vector<LiningPart>& parts) {
  check(parts);
  const Stiffness sum = total_of(parts);
  PlateMaterial m;
  m.name = name;
  m.EA = sum.axial, m.EI = sum.bending;
  for (const LiningPart& p : parts) m.w += p.gamma * p.A / p.spacing;
  return m;
}

std::vector<LiningPartForces> lining_part_forces(const std::vector<LiningPart>& parts, double N, double Q, double M) {
  check(parts);
  const Stiffness sum = total_of(parts);
  std::vector<LiningPartForces> out;
  for (const LiningPart& p : parts) {
    const Stiffness s = stiffness_of(p);
    LiningPartForces f;
    f.N = N * p.spacing * s.axial / sum.axial;
    f.M = M * p.spacing * s.bending / sum.bending;
    f.Q = Q * p.spacing * s.bending / sum.bending;
    const double bending = f.M * p.height / (2 * p.I);
    f.sigma_left = f.N / p.A - bending, f.sigma_right = f.N / p.A + bending;
    out.push_back(f);
  }
  return out;
}

}
