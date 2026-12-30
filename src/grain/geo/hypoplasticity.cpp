#include "grain/geo/hypoplasticity.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <string>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kSmallestSubstep = 1e-7;
constexpr int kMostSubsteps = 20000;
constexpr double kPerturbation = 1e-5;
constexpr double kLeastPerturbation = 1e-11;
constexpr double kLeastDeterminant = 1e-6;
constexpr double kIntergranularWeight = 0.1;

using Tensor = Eigen::Vector4d;
const Tensor kUnit(1, 1, 1, 0);
double contraction(const Tensor& a, const Tensor& b) { return a(0) * b(0) + a(1) * b(1) + a(2) * b(2) + 2 * a(3) * b(3); }
double norm(const Tensor& a) { return std::sqrt(contraction(a, a)); }
double trace(const Tensor& a) { return a(0) + a(1) + a(2); }
Tensor tensor_of_strain(const Strain4& e) { return {e(0), e(1), e(2), e(3) / 2}; }

struct Variables {
  Tensor sigma = Tensor::Zero();
  double e = 0;
  Tensor h = Tensor::Zero();
  Variables moved(const Variables& rate, double size) const {
    return {sigma + size * rate.sigma, e + size * rate.e, h + size * rate.h};
  }
};
double pressure(const Tensor& sigma) { return -trace(sigma) / 3; }

double normally_consolidated_density(const HypoplasticParameters& par) {
  const double a = hypoplastic_a(par);
  const HypoplasticClay& c = *par.clay;
  return (c.lambda - c.kappa) / (c.lambda + c.kappa) * (3 + a * a) / (a * std::numbers::sqrt3);
}
double isotropic_loading(const HypoplasticParameters& par) {
  const double a = hypoplastic_a(par);
  return 3 + a * a - normally_consolidated_density(par) * a * std::numbers::sqrt3;
}
double shear_factor(const HypoplasticParameters& par) { return par.clay ? 2 * isotropic_loading(par) / (9 * par.clay->r) : 1; }
double equivalent_pressure(const HypoplasticClay& c, double e) {
  return kHypoplasticReferencePressure * std::exp((c.N - std::log1p(e)) / c.lambda);
}

struct Obliquity {
  double F = 1, deviator = 0;
};
Obliquity obliquity(const Tensor& s) {
  const Tensor d = s - kUnit / 3;
  const double d2 = contraction(d, d);
  Obliquity o;
  o.deviator = std::sqrt(d2);
  const double tan_psi = std::numbers::sqrt3 * o.deviator, t2 = tan_psi * tan_psi;
  const double cubes = 3 * d(2) * (d(0) * d(1) - d(3) * d(3));
  const double cos_3_theta = d2 > 0 ? std::clamp(-std::sqrt(6.0) * cubes / (d2 * o.deviator), -1.0, 1.0) : 1;
  const double root = t2 / 8 + (2 - t2) / (2 + std::numbers::sqrt2 * tan_psi * cos_3_theta);
  o.F = std::max(std::sqrt(std::max(root, 0.0)) - tan_psi / (2 * std::numbers::sqrt2), 0.0);
  return o;
}

double stiffness_factor(const HypoplasticParameters& par, double p, double e) {
  if (par.clay) return 3 * p / par.clay->lambda / isotropic_loading(par);
  const double a = hypoplastic_a(par), e_i = hypoplastic_void_ratios(par, p).e_i;
  const double isotropic = 3 + a * a - a * std::numbers::sqrt3 * std::pow((par.e_i0 - par.e_d0) / (par.e_c0 - par.e_d0), par.alpha);
  return par.h_s / par.n * std::pow(e_i / e, par.beta) * (1 + e_i) / e_i * std::pow(3 * p / par.h_s, 1 - par.n) / isotropic;
}

double nonlinearity(const HypoplasticParameters& par, const Tensor& sigma) {
  const double a = hypoplastic_a(par), least = a * std::numbers::sqrt3 / (3 + a * a);
  const double I1 = trace(sigma), I2 = (contraction(sigma, sigma) - I1 * I1) / 2;
  const double p = pressure(sigma), det = sigma(2) * (sigma(0) * sigma(1) - sigma(3) * sigma(3));
  const double I3 = std::min(det, -kLeastDeterminant * p * p * p);
  const double sine2 = std::pow(std::sin(par.phi_c), 2);
  return least + (least - 1) * (I1 * I2 + 9 * I3) * (1 - sine2) / (8 * I3 * sine2);
}

struct Stiffness {
  double identity = 0, dyad = 0;
  Tensor s, N;
  Tensor linear(const Tensor& strain) const { return identity * strain + dyad * contraction(s, strain) * s; }
};
Stiffness clay_stiffness(const HypoplasticParameters& par, const Variables& y) {
  Stiffness k;
  k.s = y.sigma / trace(y.sigma);
  const double p = pressure(y.sigma), a2 = std::pow(hypoplastic_a(par), 2), scale = stiffness_factor(par, p, y.e);
  const double c1 = shear_factor(par), c2 = 1 + (1 - c1) * 3 / a2;
  k.identity = 3 * c1 * scale;
  k.dyad = 3 * c2 * a2 * scale;
  const double F = obliquity(k.s).F, s2 = contraction(k.s, k.s);
  const Tensor flow = 2 * k.s - kUnit / 3 - k.s / 3 * (6 * s2 - 1) / (F * F / a2 + s2);
  const double alpha = std::log2(normally_consolidated_density(par));
  const double f_d = std::pow(2 * p / equivalent_pressure(*par.clay, y.e), alpha);
  k.N = f_d * nonlinearity(par, y.sigma) / norm(flow) * k.linear(flow);
  return k;
}
Stiffness stiffness(const HypoplasticParameters& par, const Variables& y) {
  if (par.clay) return clay_stiffness(par, y);
  Stiffness k;
  k.s = y.sigma / trace(y.sigma);
  const Obliquity o = obliquity(k.s);
  const double p = pressure(y.sigma), a = hypoplastic_a(par), scale = stiffness_factor(par, p, y.e) / contraction(k.s, k.s);
  const CharacteristicVoidRatios c = hypoplastic_void_ratios(par, p);
  const double f_d = std::pow(std::max(y.e - c.e_d, 0.0) / (c.e_c - c.e_d), par.alpha);
  k.identity = scale * o.F * o.F;
  k.dyad = scale * a * a;
  k.N = scale * f_d * o.F * a * (2 * k.s - kUnit / 3);
  return k;
}

Variables rate(const HypoplasticParameters& par, const Variables& y, const Tensor& strain) {
  const Stiffness k = stiffness(par, y);
  Variables r;
  r.e = (1 + y.e) * trace(strain);
  if (!par.intergranular) {
    r.sigma = k.linear(strain) + k.N * norm(strain);
    return r;
  }
  const IntergranularStrain& g = *par.intergranular;
  const double size = norm(y.h), rho = std::min(size / g.R, 1.0), share = std::pow(rho, g.chi);
  const Tensor u = size > 0 ? Tensor(y.h / size) : Tensor(Tensor::Zero());
  const double along = contraction(u, strain);
  r.sigma = (share * g.m_T + (1 - share) * g.m_R) * k.linear(strain);
  r.h = strain;
  if (along > 0) {
    r.sigma += share * along * ((1 - g.m_T) * k.linear(u) + k.N);
    r.h -= std::pow(rho, g.beta_R) * along * u;
  } else {
    r.sigma += share * along * (g.m_R - g.m_T) * k.linear(u);
  }
  return r;
}

double least_compression(const Tensor& sigma) {
  const double centre = (sigma(0) + sigma(1)) / 2, radius = std::hypot((sigma(0) - sigma(1)) / 2, sigma(3));
  return -std::max(centre + radius, sigma(2));
}

Tensor floored(const Tensor& sigma) {
  const double p = pressure(sigma);
  if (p >= kHypoplasticPressureFloor) return sigma;
  const Tensor held = sigma + (p - kHypoplasticPressureFloor) * kUnit;
  const double least = least_compression(held), wanted = kLeastPrincipalRatio * kHypoplasticPressureFloor;
  if (least >= wanted) return held;
  const Tensor isotropic = -kHypoplasticPressureFloor * kUnit;
  return isotropic + (kHypoplasticPressureFloor - wanted) / (kHypoplasticPressureFloor - least) * (held - isotropic);
}

Variables substep(const HypoplasticParameters& par, const Variables& y, const Tensor& strain, double size, double* error) {
  const Variables k1 = rate(par, y, strain);
  Variables guess = y.moved(k1, size);
  guess.sigma = floored(guess.sigma);
  const Variables k2 = rate(par, guess, strain);
  Variables end = y.moved(k1, size / 2).moved(k2, size / 2);
  end.sigma = floored(end.sigma);
  if (par.intergranular) {
    const double length = norm(end.h);
    if (length > par.intergranular->R) end.h *= par.intergranular->R / length;
  }
  if (error) {
    *error = std::max(norm(k2.sigma - k1.sigma) / norm(end.sigma), std::fabs(k2.e - k1.e) / y.e) * size / 2;
    if (par.intergranular)
      *error = std::max(*error, kIntergranularWeight * norm(k2.h - k1.h) / par.intergranular->R * size / 2);
  }
  return end;
}

Variables variables(const HypoplasticParameters& par, const Stress4& sigma, const HypoplasticState& state) {
  return {floored(sigma - par.p_t * kUnit), state.e, tensor_of_strain(state.h)};
}

HypoplasticState started(const HypoplasticParameters& par, const Stress4& sigma, const HypoplasticState& state) {
  return state.initialised ? state : hypoplastic_initial_state(par, sigma);
}

double small_strain_ratio(const HypoplasticParameters& par) { return par.intergranular ? par.intergranular->m_R : 1; }

void need(bool ok, const char* message) {
  if (!ok) throw Error(std::string("hypoplasticité : ") + message);
}

void validate_intergranular(const IntergranularStrain& g) {
  need(g.R > 0, "déformation intergranulaire : R doit être positif");
  need(g.m_T >= 1 && g.m_R >= g.m_T, "déformation intergranulaire : il faut 1 <= m_T <= m_R");
  need(g.beta_R > 0 && g.chi > 0, "déformation intergranulaire : les exposants beta_R et chi doivent être positifs");
}

void validate_clay(const HypoplasticParameters& p) {
  const HypoplasticClay& c = *p.clay;
  need(c.kappa > 0 && c.lambda > c.kappa, "argile : il faut 0 < kappa* < lambda*");
  need(c.N > 0, "argile : l'ordonnée N de la compression isotrope à 1 kPa doit être positive");
  need(c.r > 0, "argile : le rapport des modules r doit être positif");
  need(normally_consolidated_density(p) > 1, "argile : phi_c, lambda* et kappa* donnent un exposant alpha négatif ; diminuez kappa*");
  const double a2 = std::pow(hypoplastic_a(p), 2), c1 = shear_factor(p);
  need(c1 + (a2 + 3 * (1 - c1)) > 0, "argile : r est trop petit, la rigidité devient négative loin de l'axe isotrope");
  if (c.ocr)
    need(*c.ocr >= 1, "argile : le rapport de surconsolidation doit être au moins égal à 1");
  else
    need(p.e_0 > 0, "l'indice des vides initial e_0 doit être positif");
}

}

void validate_hypoplastic(const HypoplasticParameters& p) {
  need(p.phi_c > 0 && p.phi_c < std::numbers::pi / 2, "l'angle de frottement critique phi_c doit être compris dans ]0 ; 90[ degrés");
  need(p.p_t >= 0, "la cohésion apparente p_t ne peut pas être négative");
  if (p.intergranular) validate_intergranular(*p.intergranular);
  if (p.clay) return validate_clay(p);
  need(p.h_s > 0, "la dureté des grains h_s doit être positive");
  need(p.n > 0 && p.n < 1, "l'exposant n doit être compris dans ]0 ; 1[");
  need(p.e_d0 > 0 && p.e_d0 < p.e_c0 && p.e_c0 < p.e_i0, "les indices des vides doivent vérifier 0 < e_d0 < e_c0 < e_i0");
  need(p.alpha > 0 && p.beta > 0, "les exposants alpha et beta doivent être positifs");
  const double a = hypoplastic_a(p);
  need(3 + a * a - a * std::numbers::sqrt3 * std::pow((p.e_i0 - p.e_d0) / (p.e_c0 - p.e_d0), p.alpha) > 0,
       "phi_c, alpha et les indices des vides donnent une rigidité négative (f_s)");
  if (p.e_0_given == HypoplasticParameters::VoidRatio::AtZeroPressure)
    need(p.e_0 >= p.e_d0 && p.e_0 <= p.e_i0, "l'indice des vides initial e_0 doit être compris entre e_d0 et e_i0");
  else
    need(p.e_0 > 0, "l'indice des vides initial e_0 doit être positif");
}

CharacteristicVoidRatios hypoplastic_void_ratios(const HypoplasticParameters& p, double pressure) {
  if (p.clay) {
    const auto on_the_line = [&](double at) { return std::expm1(p.clay->N - p.clay->lambda * std::log(at / kHypoplasticReferencePressure)); };
    return {on_the_line(pressure), on_the_line(2 * pressure), 0};
  }
  const double factor = std::exp(-std::pow(3 * pressure / p.h_s, p.n));
  return {p.e_i0 * factor, p.e_c0 * factor, p.e_d0 * factor};
}

double hypoplastic_a(const HypoplasticParameters& p) {
  const double sine = std::sin(p.phi_c);
  return std::sqrt(3.0 / 8) * (3 - sine) / sine;
}

double hypoplastic_normal_consolidation_ratio(const HypoplasticParameters& par, const Stress4& sigma) {
  if (!par.clay) throw Error("hypoplasticité : la surface d'état n'est définie que pour une argile");
  const Tensor held = floored(sigma - par.p_t * kUnit);
  const Stiffness k = clay_stiffness(par, {held, hypoplastic_void_ratios(par, pressure(held)).e_c});
  const Tensor twice(1, 1, 1, 2);
  Tangent4 A = k.dyad * k.s * k.s.cwiseProduct(twice).transpose() + held / par.clay->lambda * kUnit.transpose();
  A.diagonal().array() += k.identity;
  const Tensor strain = A.partialPivLu().solve(k.N);
  return 2 * std::pow(norm(strain), 1 / std::log2(normally_consolidated_density(par)));
}

HypoplasticState hypoplastic_initial_state(const HypoplasticParameters& par, const Stress4& sigma) {
  const double p = pressure(floored(sigma - par.p_t * kUnit));
  const CharacteristicVoidRatios c = hypoplastic_void_ratios(par, p);
  HypoplasticState st;
  st.initialised = true;
  if (par.clay)
    st.e = par.clay->ocr ? hypoplastic_void_ratios(par, *par.clay->ocr * p).e_i : par.e_0;
  else
    st.e = par.e_0_given == HypoplasticParameters::VoidRatio::InPlace ? par.e_0 : par.e_0 * c.e_c / par.e_c0;
  if (par.clay && !(st.e > 0 && st.e <= c.e_i * (1 + 1e-12)))
    throw Error("hypoplasticité : l'indice des vides en place de l'argile doit être positif et sous sa compression isotrope, à la pression du sol");
  if (!(st.e >= c.e_d * (1 - 1e-12) && st.e <= c.e_i * (1 + 1e-12)))
    throw Error("hypoplasticité : l'indice des vides en place sort de l'intervalle [e_d ; e_i] à la pression du sol");
  if (!par.intergranular) return st;
  const double R = par.intergranular->R;
  if (par.mobilised == HypoplasticParameters::Mobilisation::Isotropic) st.h = -R / std::numbers::sqrt3 * kUnit;
  if (par.mobilised == HypoplasticParameters::Mobilisation::Vertical) st.h(1) = -R;
  return st;
}

double hypoplastic_mobilisation(const HypoplasticParameters& p, const HypoplasticState& state) {
  return p.intergranular ? norm(tensor_of_strain(state.h)) / p.intergranular->R : 1;
}

Tangent4 hypoplastic_elastic_tangent(const HypoplasticParameters& par, const Stress4& sigma, const HypoplasticState& state) {
  const Stiffness k = stiffness(par, variables(par, sigma, started(par, sigma, state)));
  Tangent4 D = k.dyad * k.s * k.s.transpose();
  D.diagonal() += k.identity * Eigen::Vector4d(1, 1, 1, 0.5);
  return small_strain_ratio(par) * D;
}

double hypoplastic_modulus(const HypoplasticParameters& par, const Stress4& sigma, const HypoplasticState& state) {
  const Variables y = variables(par, sigma, started(par, sigma, state));
  const double G = 1.5 * shear_factor(par) * small_strain_ratio(par) * stiffness_factor(par, pressure(y.sigma), y.e);
  return 2 * (1 + hypoplastic_poisson(par)) * G;
}

double hypoplastic_poisson(const HypoplasticParameters& p) {
  const double bulk = 3 + std::pow(hypoplastic_a(p), 2), shear = 3 * shear_factor(p);
  return (bulk - shear) / (2 * bulk + shear);
}

double hypoplastic_stress_level(const HypoplasticParameters& par, const Stress4& sigma) {
  const Tensor held = floored(sigma - par.p_t * kUnit);
  const Obliquity o = obliquity(held / trace(held));
  return o.F > 0 ? hypoplastic_a(par) * o.deviator / o.F : HUGE_VAL;
}

HypoplasticUpdate hypoplastic_update(const HypoplasticParameters& par, const Stress4& sigma_n, const HypoplasticState& state,
                                     const Strain4& d_eps) {
  const HypoplasticState start = started(par, sigma_n, state);
  const Tensor strain = tensor_of_strain(d_eps);
  Variables at = variables(par, sigma_n, start);
  HypoplasticUpdate out;
  if (d_eps == Strain4::Zero()) {
    out.sigma = at.sigma + par.p_t * kUnit;
    out.state = start;
    out.D = hypoplastic_elastic_tangent(par, sigma_n, start);
    return out;
  }
  const double beside = std::max(kPerturbation * norm(strain), kLeastPerturbation);
  std::array<Variables, 4> others;
  std::array<Tensor, 4> strains;
  for (int k = 0; k < 4; ++k) {
    others[static_cast<std::size_t>(k)] = at;
    strains[static_cast<std::size_t>(k)] = strain + tensor_of_strain(beside * Strain4::Unit(k));
  }
  double done = 0, size = 1;
  while (1 - done > kSmallestSubstep) {
    if (++out.substeps > kMostSubsteps) throw Error("hypoplasticité : l'intégration de la loi ne converge pas ; réduisez le pas");
    size = std::min(size, 1 - done);
    double error = 0;
    const Variables end = substep(par, at, strain, size, &error);
    const double factor = std::clamp(0.9 * std::sqrt(kHypoplasticTolerance / std::max(error, 1e-16)), 0.1, 2.0);
    if (!(error <= kHypoplasticTolerance) && size > kSmallestSubstep) {
      size = std::max(size * (std::isfinite(error) ? factor : 0.1), kSmallestSubstep);
      continue;
    }
    for (std::size_t k = 0; k < others.size(); ++k) others[k] = substep(par, others[k], strains[k], size, nullptr);
    at = end;
    done += size;
    size *= factor;
  }
  if (!(at.e > 0)) throw Error("hypoplasticité : l'indice des vides devient négatif");
  out.sigma = at.sigma + par.p_t * kUnit;
  out.state = {true, at.e, {at.h(0), at.h(1), at.h(2), 2 * at.h(3)}};
  for (int k = 0; k < 4; ++k) out.D.col(k) = (others[static_cast<std::size_t>(k)].sigma - at.sigma) / beside;
  const bool swept = !par.intergranular || (contraction(at.h, strain) > 0 &&
                                            std::pow(hypoplastic_mobilisation(par, out.state), par.intergranular->chi) >= 0.5);
  out.status = pressure(at.sigma) <= kHypoplasticPressureFloor * (1 + 1e-9) ? HypoplasticStatus::PressureFloor
               : swept                                                     ? HypoplasticStatus::Flow
                                                                           : HypoplasticStatus::SmallStrain;
  return out;
}

}
