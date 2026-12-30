#include "grain/geo/stress_measures.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kNoDeviator = 1e-12;

double ratio(double mobilised, double strength) {
  return mobilised < strength ? mobilised / strength : 1;
}

double hoek_brown_radius(const HoekBrownParameters& p, double eta, double s_c) {
  const HoekBrownConstants k = hoek_brown_constants(p, eta);
  double low = 0, high = k.sigma_t - s_c;
  constexpr int kBisections = 60;
  for (int i = 0; i < kBisections; ++i) {
    const double tau = (low + high) / 2;
    const double strength = p.sigma_ci * std::pow(std::max(k.s - k.m_b * (s_c + tau) / p.sigma_ci, 0.0), k.a);
    (2 * tau < strength ? low : high) = tau;
  }
  return (low + high) / 2;
}

double jointed_rock_ratio(const JointedRockParameters& p, const Stress4& sigma) {
  double largest = 0;
  const double none = kNoDeviator * sigma.cwiseAbs().maxCoeff();
  for (const JointSet& j : p.joints) {
    const JointTraction t = joint_traction(j.dip, sigma);
    const double tau = std::fabs(t.shear);
    if (tau > none) largest = std::max(largest, ratio(tau, j.c - t.normal * std::tan(j.phi)));
  }
  if (p.matrix) {
    const Eigen::Vector3d s = principal_values(sigma);
    const double centre = (s(0) + s(2)) / 2, radius = (s(0) - s(2)) / 2;
    if (radius > none) largest = std::max(largest, ratio(radius, p.matrix->c * std::cos(p.matrix->phi) - centre * std::sin(p.matrix->phi)));
  }
  return largest;
}

}

StressMeasures stress_measures(const Stress4& sigma) {
  const Eigen::Vector3d s = principal_values(sigma);
  StressMeasures m;
  m.s_1 = s(2), m.s_2 = s(1), m.s_3 = s(0);
  m.p = -s.sum() / 3;
  const Eigen::Vector3d d = s.array() + m.p;
  const double J2 = d.squaredNorm() / 2, none = kNoDeviator * sigma.cwiseAbs().maxCoeff();
  m.q = std::sqrt(3 * J2);
  m.lode = m.q > none ? std::asin(std::clamp(-1.5 * std::sqrt(3.0) * d.prod() / std::pow(J2, 1.5), -1.0, 1.0)) / 3 : kNaN;
  const double cosine = sigma(1) - sigma(0), sine = -2 * sigma(3);
  if (std::hypot(cosine, sine) > none) {
    m.direction = std::atan2(sine, cosine) / 2;
    if (m.direction <= -kPi / 2) m.direction += kPi;
  } else {
    m.direction = kNaN;
  }
  return m;
}

StrainMeasures strain_measures(const Strain4& eps) {
  const Eigen::Vector3d e = principal_values(Stress4(eps(0), eps(1), eps(2), eps(3) / 2));
  StrainMeasures m;
  m.e_1 = e(2), m.e_2 = e(1), m.e_3 = e(0);
  m.volumetric = e.sum();
  const Eigen::Vector3d d = e.array() - m.volumetric / 3;
  m.shear = std::sqrt(2 * d.squaredNorm());
  m.deviatoric = m.shear / std::sqrt(3.0);
  return m;
}

double relative_shear(const PointModel& pm, const Stress4& sigma) {
  PointState at;
  at.sigma = sigma;
  return relative_shear(pm, at);
}

double relative_shear(const PointModel& pm, const PointState& at) {
  const Stress4& sigma = at.sigma;
  if (!pm.plastic || pm.user) return kNaN;
  if (pm.jointed_rock) return jointed_rock_ratio(*pm.jointed_rock, sigma);
  if (pm.ngi_adp) return std::min(ngi_adp_stress_level(*pm.ngi_adp, sigma), 1.0);
  if (pm.concrete) {
    const auto& [p, L_eq] = *pm.concrete;
    return std::min(concrete_utilisation(p, sigma, started(p, at.concrete), L_eq).compression, 1.0);
  }
  if (pm.pm4sand) return std::min(pm4sand_stress_level(*pm.pm4sand, sigma), 1.0);
  if (pm.pm4silt) return std::min(pm4silt_stress_level(*pm.pm4silt, sigma, at.pm4silt), 1.0);
  if (pm.norsand) return std::min(norsand_stress_level(*pm.norsand, sigma), 1.0);
  if (pm.ubc3d) return std::min(ubc3d_stress_level(*pm.ubc3d, sigma), 1.0);
  if (pm.sanisand_ms) return std::min(sanisand_ms_stress_level(*pm.sanisand_ms, sigma, at.sanisand_ms), 1.0);
  if (pm.casm) return std::min(casm_stress_level(pm.casm->p, sigma), 1.0);
  if (pm.hypoplastic) return std::min(hypoplastic_stress_level(*pm.hypoplastic, sigma), 1.0);
  const Eigen::Vector3d s = principal_values(sigma);
  const double centre = (s(0) + s(2)) / 2, radius = (s(0) - s(2)) / 2;
  if (pm.hoek_brown) return ratio(radius, hoek_brown_radius(*pm.hoek_brown, at.hardening.gamma_p, centre));
  return ratio(radius, pm.strength.c * std::cos(pm.strength.phi) - centre * std::sin(pm.strength.phi));
}

}
