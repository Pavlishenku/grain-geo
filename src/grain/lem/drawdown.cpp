#include "grain/lem/drawdown.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"
#include "grain/lem/analysis.h"

namespace grain::lem {

namespace {

void check(bool ok, const std::string& msg) { require(ok, "vidange rapide : " + msg); }

double rad(double angle) { return angle * kPi / 180; }

const SlopeMaterial& material_of(const PreparedSlope& slope, const Slice& s) {
  return slope.model.materials[static_cast<std::size_t>(s.material)];
}

void check_materials(const SlopeModel& m) {
  bool some = false;
  for (const SlopeMaterial& s : m.materials) {
    if (!s.consolidated_undrained) continue;
    some = true;
    const std::string who = "matériau « " + s.name + " » : ";
    check(s.strength == SlopeMaterial::Strength::MohrCoulomb && s.phi > 0,
          who + "l'enveloppe non drainée attend une résistance effective de Mohr-Coulomb avec frottement");
    check(s.consolidated_undrained->c_R >= 0 && s.consolidated_undrained->phi_R >= 0 &&
              s.consolidated_undrained->phi_R < s.phi,
          who + "c_R positive et phi_R dans [0, phi'[ attendus");
  }
  check(some, "aucun matériau n'a d'enveloppe non drainée (c_R, phi_R)");
}

std::vector<double> limits(const SlicedMass& mass) {
  std::vector<double> x;
  for (const Slice& s : mass.slices) x.push_back(s.base_right.x);
  x.pop_back();
  return x;
}

}

double undrained_strength(const SlopeMaterial& m, double sigma_fc, double tau_fc) {
  const double phi = rad(m.phi), phi_R = rad(m.consolidated_undrained->phi_R);
  const double sin_phi = std::sin(phi), cos_phi = std::cos(phi), scale = cos_phi / (1 - std::sin(phi_R));
  const double isotropic =
      scale * (m.consolidated_undrained->c_R * std::cos(phi_R) + sigma_fc * std::sin(phi_R));
  const double failure = m.c + sigma_fc * std::tan(phi);
  const double minor_c = sigma_fc + tau_fc * (sin_phi - 1) / cos_phi;
  const double minor_f = (sigma_fc - m.c * cos_phi) * (1 - sin_phi);
  if (minor_c <= 0 || minor_f <= 0) return std::max(0.0, std::min(isotropic, failure));
  const double K_c = (sigma_fc + tau_fc * (sin_phi + 1) / cos_phi) / minor_c;
  const double K_f = (sigma_fc + m.c * cos_phi) * (1 + sin_phi) / minor_f;
  return ((K_f - K_c) * isotropic + (K_c - 1) * failure) / (K_f - 1);
}

DrawdownResult rapid_drawdown(const SlopeModel& before, const geo::PhreaticLevel& after, const SlipSurface& surface,
                              const AnalysisOptions& options) {
  check_options(options);
  check(options.method != Method::Sarma, "méthode à tranches verticales attendue, pas celle de Sarma");
  check_materials(before);
  SlopeModel lowered = before;
  lowered.phreatic = after;
  const PreparedSlope high(before), low(lowered);
  const SlidingMass mass =
      sliding_mass(low, surface, options, limits(sliding_mass(high, surface, options).sliced));
  const SlidingMass wet = sliding_mass(high, surface, options, limits(mass.sliced));
  const std::size_t n = mass.sliced.slices.size();
  check(wet.sliced.slices.size() == n, "les tranches diffèrent avant et après la vidange");

  DrawdownResult out;
  out.before = analyse_mass(high, surface, wet, base_strengths(high, wet.sliced), options);
  std::vector<BaseStrength> strength = base_strengths(low, mass.sliced);
  const std::vector<BaseStrength> effective = strength;
  out.undrained_strength.assign(n, kNotComputed);
  out.drained.assign(n, false);
  for (std::size_t i = 0; i < n; ++i) {
    const SlopeMaterial& m = material_of(low, mass.sliced.slices[i]);
    if (!m.consolidated_undrained) continue;
    const SliceResult& s = out.before.slices[i];
    out.undrained_strength[i] = undrained_strength(m, s.N / s.length - s.u, s.S / s.length);
    strength[i] = {out.undrained_strength[i], 0, strength[i].u};
  }
  AnalysisOptions rest = options;
  rest.direction = out.before.direction;
  out.undrained = analyse_mass(low, surface, mass, strength, rest);
  for (std::size_t i = 0; i < n; ++i) {
    if (std::isnan(out.undrained_strength[i])) continue;
    const SliceResult& s = out.undrained.slices[i];
    const double drained = effective[i].c + (s.N / s.length - effective[i].u) * effective[i].tan_phi;
    if (drained >= out.undrained_strength[i]) continue;
    out.drained[i] = true;
    strength[i] = effective[i];
  }
  out.after = analyse_mass(low, surface, mass, strength, rest);
  out.factor = out.after.factor;
  return out;
}

}
