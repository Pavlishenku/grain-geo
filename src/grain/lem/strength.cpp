#include "grain/lem/strength.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"
#include "grain/geo/hoek_brown.h"

namespace grain::lem {

namespace {

using Strength = SlopeMaterial::Strength;

double tan_deg(double angle) { return std::tan(angle * kPi / 180); }

geo::HoekBrownParameters rock_parameters(const SlopeMaterial::HoekBrown& r) {
  geo::HoekBrownParameters p;
  p.E = 1, p.nu = 0, p.sigma_psi = 1;
  p.sigma_ci = r.sigma_ci, p.m_i = r.m_i, p.GSI = r.GSI, p.D = r.D;
  return p;
}

EnvelopePoint table_at(const std::vector<Point2>& t, double sigma) {
  std::size_t i = 1;
  while (i + 1 < t.size() && sigma >= t[i].x) ++i;
  const double slope = (t[i].y - t[i - 1].y) / (t[i].x - t[i - 1].x);
  return {t[i - 1].y + slope * (sigma - t[i - 1].x), slope};
}

EnvelopePoint hoek_brown_at(const SlopeMaterial::HoekBrown& rock, double sigma) {
  const geo::HoekBrownConstants k = geo::hoek_brown_constants(rock_parameters(rock));
  struct Point {
    double sigma, tau, slope;
  };
  const auto at = [&](double s3) {
    const double x = k.m_b * s3 / rock.sigma_ci + k.s;
    const double difference = rock.sigma_ci * std::pow(x, k.a), d = 1 + k.a * k.m_b * std::pow(x, k.a - 1);
    return Point{s3 + difference / (d + 1), difference * std::sqrt(d) / (d + 1), (d - 1) / (2 * std::sqrt(d))};
  };
  double lo = -k.sigma_t, hi = std::max(sigma, 0.0);
  constexpr int kBisections = 200;
  for (int i = 0; i < kBisections && hi - lo > 0; ++i) {
    const double mid = lo + (hi - lo) / 2;
    if (mid <= lo || mid >= hi) break;
    (at(mid).sigma < sigma ? lo : hi) = mid;
  }
  const Point p = at(hi);
  return {p.tau + p.slope * (sigma - p.sigma), p.slope};
}

SlopeMaterial::Inclined inclined_at(const std::vector<SlopeMaterial::Inclined>& t, double angle) {
  if (angle <= t.front().angle) return t.front();
  for (std::size_t i = 1; i < t.size(); ++i)
    if (angle <= t[i].angle) {
      const double w = (angle - t[i - 1].angle) / (t[i].angle - t[i - 1].angle);
      return {angle, t[i - 1].c + w * (t[i].c - t[i - 1].c), t[i - 1].phi + w * (t[i].phi - t[i - 1].phi)};
    }
  return t.back();
}

double suction_cohesion(const SlopeMaterial& m, double suction, double gamma_w) {
  const double s = std::min(suction, m.max_suction);
  switch (m.suction) {
    case SlopeMaterial::Suction::Ignored: return 0;
    case SlopeMaterial::Suction::Fredlund: return s * tan_deg(m.phi_b);
    case SlopeMaterial::Suction::Vanapalli: break;
  }
  const double S = geo::hydraulic_state(m.retention, -s, gamma_w).S;
  return s * (S - m.retention.S_res) / (m.retention.S_sat - m.retention.S_res) * tan_deg(m.phi);
}

void check(bool ok, const std::string& msg) { require(ok, "équilibre limite : " + msg); }

void validate_envelope(const std::vector<Point2>& t, const std::string& who) {
  check(t.size() >= 2 && t.front().x == 0, who + "enveloppe d'au moins deux points, depuis sigma' = 0, attendue");
  for (std::size_t i = 0; i < t.size(); ++i)
    check(std::isfinite(t[i].x) && std::isfinite(t[i].y) && t[i].y >= 0 &&
              (i == 0 || (t[i].x > t[i - 1].x && t[i].y >= t[i - 1].y)),
          who + "enveloppe : sigma' croissant et tau non décroissant attendus");
}

void validate_anisotropy(const std::vector<SlopeMaterial::Inclined>& t, const std::string& who) {
  check(!t.empty(), who + "anisotropie : au moins une inclinaison attendue");
  for (std::size_t i = 0; i < t.size(); ++i) {
    check(std::fabs(t[i].angle) <= 90 && (i == 0 || t[i].angle > t[i - 1].angle),
          who + "anisotropie : inclinaisons croissantes dans [-90, 90] degrés attendues");
    check(t[i].c >= 0 && std::isfinite(t[i].c) && t[i].phi >= 0 && t[i].phi < 90,
          who + "anisotropie : cohésion positive et frottement dans [0, 90[ degrés attendus");
  }
}

}

bool nonlinear(const SlopeMaterial& m) { return m.strength == Strength::Envelope || m.strength == Strength::HoekBrown; }

EnvelopePoint envelope_at(const SlopeMaterial& m, double effective_stress) {
  const double sigma = std::max(effective_stress, 0.0);
  const EnvelopePoint p = m.strength == Strength::HoekBrown ? hoek_brown_at(m.rock, sigma) : table_at(m.envelope, sigma);
  return {p.tau + p.slope * (effective_stress - sigma), p.slope};
}

BaseStrength base_strength(const SlopeMaterial& m, const BaseState& at, double gamma_w) {
  const double u = std::max(at.u, 0.0);
  switch (m.strength) {
    case Strength::Impenetrable: return {0, 0, u};
    case Strength::Envelope:
    case Strength::HoekBrown: {
      const EnvelopePoint p = envelope_at(m, at.effective_stress);
      return {p.tau - p.slope * at.effective_stress, p.slope, u};
    }
    case Strength::Anisotropic: {
      const SlopeMaterial::Inclined s = inclined_at(m.anisotropy, at.angle);
      return {s.c, tan_deg(s.phi), u};
    }
    case Strength::MohrCoulomb: break;
  }
  const double c = m.c + m.c_inc * std::max(0.0, m.y_ref - at.at.y);
  return {at.u < 0 ? c + suction_cohesion(m, -at.u, gamma_w) : c, tan_deg(m.phi), u};
}

void validate_strength(const SlopeMaterial& m) {
  const std::string who = "matériau « " + m.name + " » : ";
  check(std::isfinite(m.c) && m.c >= 0 && std::isfinite(m.c_inc) && m.c_inc >= 0 && std::isfinite(m.y_ref),
        who + "cohésion et son accroissement positifs attendus");
  check(m.phi >= 0 && m.phi < 90, who + "angle de frottement dans [0, 90[ degrés attendu");
  if (m.strength == Strength::Envelope) validate_envelope(m.envelope, who);
  if (m.strength == Strength::Anisotropic) validate_anisotropy(m.anisotropy, who);
  if (m.strength == Strength::HoekBrown) geo::validate_hoek_brown(rock_parameters(m.rock));
  if (m.suction == SlopeMaterial::Suction::Ignored) return;
  check(m.strength == Strength::MohrCoulomb && m.pore_water == SlopeMaterial::PoreWater::Model,
        who + "la succion attend une résistance de Mohr-Coulomb et l'eau du modèle");
  check(m.phi_b >= 0 && m.phi_b < 90, who + "angle phi_b dans [0, 90[ degrés attendu");
  check(m.max_suction >= 0, who + "succion maximale positive attendue");
  if (m.suction == SlopeMaterial::Suction::Vanapalli) geo::validate(m.retention);
}

}
