#include "grain/geo/viscoelastic.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "grain/core.h"

namespace grain::geo {
namespace {

constexpr double kSmallStep = 1e-3;

struct Compliance {
  double shear = 0, bulk = 0;
};

double inverse_bulk(const KelvinUnit& u) { return u.K ? 1 / *u.K : 0; }

Compliance elastic_compliance(double E, double nu) { return {2 * (1 + nu) / E, 3 * (1 - 2 * nu) / E}; }

struct YoungPoisson {
  double E, nu;
};
YoungPoisson young_poisson(const Compliance& c) {
  const double E = 9 / (3 * c.shear + c.bulk);
  return {E, E * c.shear / 2 - 1};
}

Strain4 strain_of(const Compliance& c, const Stress4& sigma) {
  const double mean = (sigma(0) + sigma(1) + sigma(2)) / 3;
  Strain4 out = c.shear / 2 * (sigma - mean * Stress4(1, 1, 1, 0));
  out(3) *= 2;
  out.head<3>().array() += mean * c.bulk / 3;
  return out;
}

double deviatoric_norm(const Stress4& t) {
  const double xy = t(0) - t(1), yz = t(1) - t(2), zx = t(2) - t(0);
  return std::sqrt((xy * xy + yz * yz + zx * zx) / 2 + 3 * t(3) * t(3));
}

struct StepWeights {
  double relaxed = 0, linear = 0;
};
StepWeights step_weights(const KelvinUnit& u, double dt) {
  const double x = dt / u.retardation_time();
  const double d = -std::expm1(-x);
  return {d, x < kSmallStep ? x / 2 - x * x / 6 + x * x * x / 24 : 1 - d / x};
}

Compliance step_compliance(const Viscoelasticity& v, double E, double nu, double dt) {
  Compliance out = elastic_compliance(E, nu);
  for (const KelvinUnit& u : v.units) {
    const double c = step_weights(u, dt).linear;
    out.shear += c / u.G, out.bulk += c * inverse_bulk(u);
  }
  return out;
}

}

void validate_viscoelasticity(const Viscoelasticity& v) {
  require(!v.units.empty() && v.units.size() <= static_cast<std::size_t>(kMaxKelvinUnits),
          "la viscoélasticité compte de 1 à " + std::to_string(kMaxKelvinUnits) + " éléments de Kelvin-Voigt");
  for (const KelvinUnit& u : v.units) {
    require(std::isfinite(u.G) && u.G > 0, "le module de cisaillement G d'un élément de Kelvin-Voigt doit être strictement positif");
    require(std::isfinite(u.eta) && u.eta > 0, "la viscosité eta d'un élément de Kelvin-Voigt doit être strictement positive");
    require(!u.K || (std::isfinite(*u.K) && *u.K > 0), "le module volumique K d'un élément de Kelvin-Voigt doit être strictement positif");
  }
}

LongTermElasticity long_term_elasticity(const Viscoelasticity& v, double E, double nu) {
  Compliance c = elastic_compliance(E, nu);
  for (const KelvinUnit& u : v.units) c.shear += 1 / u.G, c.bulk += inverse_bulk(u);
  const YoungPoisson e = young_poisson(c);
  return {e.E, e.nu};
}

double equivalent_delayed_strain(const ViscoelasticState& at) {
  const Strain4 e = at.delayed();
  const double xy = e(0) - e(1), yz = e(1) - e(2), zx = e(2) - e(0);
  return std::sqrt(2 * (xy * xy + yz * yz + zx * zx) + 3 * e(3) * e(3)) / 3;
}

ViscoelasticUpdate viscoelastic_update(const Viscoelasticity& v, double E, double nu, const StrengthReturn& strength,
                                       const Stress4& sigma_n, const ViscoelasticState& start, const Strain4& d_eps, double dt) {
  ViscoelasticUpdate out;
  out.state = start;
  if (!start.started) {
    out.state = {};
    out.state.started = true;
    out.state.reference = sigma_n;
  }
  if (!(dt > 0)) {
    out.state.rate.setZero();
    out.update = strength(E, nu, sigma_n + elastic_matrix(E, nu) * d_eps);
    return out;
  }
  Strain4 held = Strain4::Zero();
  for (std::size_t i = 0; i < v.units.size(); ++i) {
    const KelvinUnit& u = v.units[i];
    const Strain4 change = step_weights(u, dt).relaxed *
                           (strain_of({1 / u.G, inverse_bulk(u)}, sigma_n - out.state.reference) - out.state.strain[i]);
    out.state.strain[i] += change;
    held += change;
  }
  const YoungPoisson step = young_poisson(step_compliance(v, E, nu, dt));
  out.update = strength(step.E, step.nu, sigma_n + elastic_matrix(step.E, step.nu) * (d_eps - held));
  const Stress4 d_sigma = out.update.sigma - sigma_n;
  out.state.rate = d_sigma / dt;
  for (std::size_t i = 0; i < v.units.size(); ++i) {
    const KelvinUnit& u = v.units[i];
    out.state.strain[i] += step_weights(u, dt).linear * strain_of({1 / u.G, inverse_bulk(u)}, d_sigma);
  }
  return out;
}

double viscoelastic_step_error(const Viscoelasticity& v, double E, double nu, const ViscoelasticState& start, const Stress4& d_sigma, double dt) {
  if (!(dt > 0)) return 0;
  const Compliance step = step_compliance(v, E, nu, dt);
  double shear = 0, bulk = 0;
  for (const KelvinUnit& u : v.units) {
    const StepWeights w = step_weights(u, dt);
    shear += (w.relaxed - w.linear) / u.G, bulk += (w.relaxed - w.linear) * inverse_bulk(u);
  }
  const Stress4 departure = d_sigma - start.rate * dt;
  const double mean = (departure(0) + departure(1) + departure(2)) / 3;
  return std::max(shear / step.shear * deviatoric_norm(departure), bulk / step.bulk * std::fabs(mean));
}

}
