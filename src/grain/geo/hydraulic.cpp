#include "grain/geo/hydraulic.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kLinearisedDecades = 4.0;
constexpr double kLinearisedPermeabilityTarget = 1e-2;
constexpr double kLinearisedMinimumHpk = 0.5;
constexpr double kLinearisedReferenceSuction = 1.0;

void check(bool ok, const std::string& msg) {
  if (!ok) throw Error("modèle hydraulique : " + msg);
}

struct Hermite {
  double value = 0, slope = 0;
};

Hermite monotone_cubic(const std::vector<double>& x, const std::vector<double>& y, double t) {
  const std::size_t n = x.size();
  if (t <= x.front()) return {y.front(), 0.0};
  if (t >= x.back()) return {y.back(), 0.0};
  auto secant = [&](std::size_t k) { return (y[k + 1] - y[k]) / (x[k + 1] - x[k]); };
  auto slope = [&](std::size_t k) {
    if (k == 0) return secant(0);
    if (k == n - 1) return secant(n - 2);
    const double d0 = secant(k - 1), d1 = secant(k);
    if (d0 * d1 <= 0) return 0.0;
    const double h0 = x[k] - x[k - 1], h1 = x[k + 1] - x[k];
    const double w0 = 2 * h1 + h0, w1 = h1 + 2 * h0;
    return (w0 + w1) / (w0 / d0 + w1 / d1);
  };
  const std::size_t k = static_cast<std::size_t>(std::upper_bound(x.begin(), x.end(), t) - x.begin()) - 1;
  const double h = x[k + 1] - x[k], s = (t - x[k]) / h;
  const double m0 = slope(k) * h, m1 = slope(k + 1) * h;
  const double h00 = (1 + 2 * s) * (1 - s) * (1 - s), h10 = s * (1 - s) * (1 - s);
  const double h01 = s * s * (3 - 2 * s), h11 = s * s * (s - 1);
  const double d00 = 6 * s * (s - 1), d10 = (1 - s) * (1 - 3 * s), d01 = -d00, d11 = s * (3 * s - 2);
  return {h00 * y[k] + h10 * m0 + h01 * y[k + 1] + h11 * m1,
          (d00 * y[k] + d10 * m0 + d01 * y[k + 1] + d11 * m1) / h};
}

Hermite van_genuchten_Se(const HydraulicModel& m, double psi) {
  const double gm = 1 - 1 / m.g_n;
  const double a = std::pow(m.g_a * psi, m.g_n);
  const double Se = std::pow(1 + a, -gm);
  const double dSe = -gm * m.g_n * m.g_a * std::pow(m.g_a * psi, m.g_n - 1) * std::pow(1 + a, -gm - 1);
  return {Se, dSe};
}

double van_genuchten_k_rel(const HydraulicModel& m, double Se) {
  const double gm = 1 - 1 / m.g_n;
  const double inner = 1 - std::pow(1 - std::pow(Se, 1 / gm), gm);
  return std::max(std::pow(Se, m.g_l) * inner * inner, kMinRelativePermeability);
}

}

void validate(const HydraulicModel& m) {
  check(std::isfinite(m.S_sat) && std::isfinite(m.S_res) && 0 <= m.S_res && m.S_res < m.S_sat && m.S_sat <= 1,
        "il faut 0 <= S_res < S_sat <= 1");
  using K = HydraulicModel::Kind;
  switch (m.kind) {
    case K::Saturated: break;
    case K::VanGenuchten:
      check(std::isfinite(m.g_a) && m.g_a > 0, "g_a doit être > 0 [1/m]");
      check(std::isfinite(m.g_n) && m.g_n > 1, "g_n doit être > 1");
      check(std::isfinite(m.g_l), "g_l doit être fini");
      break;
    case K::LinearisedVanGenuchten:
      check(std::isfinite(m.h_ps) && m.h_ps > 0, "h_ps doit être > 0 [m]");
      check(std::isfinite(m.h_pk) && m.h_pk > 0, "h_pk doit être > 0 [m]");
      break;
    case K::Gardner: check(std::isfinite(m.alpha_G) && m.alpha_G > 0, "alpha_G doit être > 0 [1/m]"); break;
    case K::Table: {
      const std::size_t n = m.table_psi.size();
      check(n >= 2 && m.table_S.size() == n && m.table_k_rel.size() == n,
            "la table demande au moins 2 lignes (psi, S, k_rel)");
      check(m.table_psi[0] == 0, "la table commence à psi = 0");
      for (std::size_t k = 0; k < n; ++k) {
        const std::string row = " (ligne " + std::to_string(k + 1) + ")";
        check(std::isfinite(m.table_psi[k]) && (k == 0 || m.table_psi[k] > m.table_psi[k - 1]),
              "les succions de la table croissent strictement" + row);
        check(m.table_S[k] >= m.S_res && m.table_S[k] <= m.S_sat && (k == 0 || m.table_S[k] <= m.table_S[k - 1]),
              "S de la table décroît dans [S_res, S_sat]" + row);
        check(m.table_k_rel[k] > 0 && m.table_k_rel[k] <= 1 && (k == 0 || m.table_k_rel[k] <= m.table_k_rel[k - 1]),
              "k_rel de la table décroît dans ]0, 1]" + row);
      }
      break;
    }
  }
}

HydraulicState hydraulic_state(const HydraulicModel& m, double p_w, double gamma_w) {
  const double psi = -p_w / gamma_w;
  using K = HydraulicModel::Kind;
  if (psi <= 0 || m.kind == K::Saturated) return {m.S_sat, 0.0, 1.0};
  switch (m.kind) {
    case K::VanGenuchten: {
      const Hermite se = van_genuchten_Se(m, psi);
      const double span = m.S_sat - m.S_res;
      return {m.S_res + span * se.value, -span * se.slope / gamma_w, van_genuchten_k_rel(m, se.value)};
    }
    case K::LinearisedVanGenuchten: {
      const double S = m.S_sat - psi / m.h_ps;
      const double k_rel = psi < m.h_pk ? std::pow(10.0, -kLinearisedDecades * psi / m.h_pk) : kMinRelativePermeability;
      if (S <= m.S_res) return {m.S_res, 0.0, k_rel};
      return {S, 1.0 / (m.h_ps * gamma_w), k_rel};
    }
    case K::Gardner: {
      const double Se = std::exp(-m.alpha_G * psi);
      const double span = m.S_sat - m.S_res;
      return {m.S_res + span * Se, span * m.alpha_G * Se / gamma_w, Se};
    }
    case K::Table: {
      const Hermite S = monotone_cubic(m.table_psi, m.table_S, psi);
      const Hermite k = monotone_cubic(m.table_psi, m.table_k_rel, psi);
      return {S.value, -S.slope / gamma_w, std::max(k.value, 0.0)};
    }
    case K::Saturated: break;
  }
  return {m.S_sat, 0.0, 1.0};
}

HydraulicModel linearised_from_van_genuchten(const HydraulicModel& vg) {
  validate(vg);
  check(vg.kind == HydraulicModel::Kind::VanGenuchten, "la linéarisation part d'un modèle de Van Genuchten");
  HydraulicModel lin = vg;
  lin.kind = HydraulicModel::Kind::LinearisedVanGenuchten;
  const double span = vg.S_sat - vg.S_res;
  const double S1 = vg.S_res + span * van_genuchten_Se(vg, kLinearisedReferenceSuction).value;
  lin.h_ps = 1 / (vg.S_sat - S1);
  double lo = 0, hi = 1;
  auto k_at = [&](double psi) { return van_genuchten_k_rel(vg, van_genuchten_Se(vg, psi).value); };
  while (k_at(hi) > kLinearisedPermeabilityTarget && hi < 1e12) hi *= 2;
  for (int it = 0; it < 200 && hi - lo > 1e-14 * hi; ++it) {
    const double mid = 0.5 * (lo + hi);
    (k_at(mid) > kLinearisedPermeabilityTarget ? lo : hi) = mid;
  }
  lin.h_pk = std::max(0.5 * (lo + hi), kLinearisedMinimumHpk);
  return lin;
}

}
