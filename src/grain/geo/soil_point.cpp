#include "grain/geo/soil_point.h"

#include <cmath>
#include <mutex>
#include <tuple>
#include <vector>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kDegree = kPi / 180;
constexpr double kApexStiffnessFraction = 1e-2;

constexpr std::size_t kCalibrationCacheSize = 256;

Tangent4 volumetric_projector() {
  Tangent4 P = Tangent4::Zero();
  P.topLeftCorner<3, 3>().setOnes();
  return P;
}

bool is_hardening_soil(const SoilMaterial& m) { return m.model == SoilMaterial::Model::HardeningSoil; }
bool is_soft_soil(const SoilMaterial& m) { return m.model == SoilMaterial::Model::SoftSoil; }
bool is_cam_clay(const SoilMaterial& m) { return m.model == SoilMaterial::Model::ModifiedCamClay; }
bool is_jointed_rock(const SoilMaterial& m) { return m.model == SoilMaterial::Model::JointedRock; }
bool is_hoek_brown(const SoilMaterial& m) { return m.model == SoilMaterial::Model::HoekBrown; }
bool is_sekiguchi_ohta(const SoilMaterial& m) { return m.model == SoilMaterial::Model::SekiguchiOhta; }
bool is_pm4sand(const SoilMaterial& m) { return m.model == SoilMaterial::Model::Pm4Sand; }
bool is_pm4silt(const SoilMaterial& m) { return m.model == SoilMaterial::Model::Pm4Silt; }
UserState user_memory(const UserLaw& law, const UserPoint& at, const PointState& state) {
  return state.user.initialised ? state.user : law.initialised(at, state.sigma);
}
bool is_norsand(const SoilMaterial& m) { return m.model == SoilMaterial::Model::NorSand; }
bool is_sanisand_ms(const SoilMaterial& m) { return m.model == SoilMaterial::Model::SanisandMs; }
bool is_ubc3d(const SoilMaterial& m) { return m.model == SoilMaterial::Model::Ubc3dPlm; }
bool is_hypoplastic(const SoilMaterial& m) { return m.model == SoilMaterial::Model::Hypoplastic; }
bool is_ngi_adp(const SoilMaterial& m) { return m.model == SoilMaterial::Model::NgiAdp; }

MohrCoulombParameters reduced_strength(double c, double phi, double psi, double tensile_strength, double msf) {
  MohrCoulombParameters s;
  s.c = c / msf;
  s.phi = msf == 1 ? phi : std::atan(std::tan(phi) / msf);
  s.psi = std::min(psi, s.phi);
  s.tensile_strength = tensile_strength / msf;
  return s;
}

bool same_parameters(const HardeningSoilParameters& a, const HardeningSoilParameters& b) {
  auto fields = [](const HardeningSoilParameters& p) {
    return std::tie(p.E50_ref, p.Eoed_ref, p.Eur_ref, p.m, p.nu_ur, p.p_ref, p.K0_nc, p.c, p.phi, p.psi, p.R_f,
                    p.tensile_strength, p.e_init, p.e_max, p.cap, p.G0_ref, p.gamma_07);
  };
  return fields(a) == fields(b);
}

bool same_parameters(const SoftSoilParameters& a, const SoftSoilParameters& b) {
  auto fields = [](const SoftSoilParameters& p) {
    return std::tie(p.lambda_star, p.kappa_star, p.nu_ur, p.K0_nc, p.c, p.phi, p.psi, p.tensile_strength,
                    p.mu_star, p.tau);
  };
  return fields(a) == fields(b);
}

template <class Model, class Parameters, class Calibrate>
std::shared_ptr<const Model> memoised(const Parameters& p, Calibrate calibrate) {
  static std::mutex mutex;
  static std::vector<std::shared_ptr<const Model>> cache;
  const std::lock_guard<std::mutex> lock(mutex);
  for (const auto& model : cache)
    if (same_parameters(model->p, p)) return model;
  auto model = std::make_shared<const Model>(calibrate(p));
  if (cache.size() >= kCalibrationCacheSize) cache.erase(cache.begin());
  cache.push_back(model);
  return model;
}

}

bool is_concrete(const SoilMaterial& m) { return m.model == SoilMaterial::Model::Concrete; }
bool is_user_defined(const SoilMaterial& m) { return m.model == SoilMaterial::Model::UserDefined; }

bool follows_time(const SoilMaterial& m) {
  return is_creeping(m) || is_concrete(m) || m.rock_creep || m.swelling || m.viscoelasticity || (is_user_defined(m) && user_law(m.user)->time_dependent());
}
bool starts_from_stress_in_place(const SoilMaterial& m) {
  return is_pm4sand(m) || is_pm4silt(m) || is_norsand(m) || is_ubc3d(m) || is_hypoplastic(m) || is_sanisand_ms(m);
}
bool is_barcelona(const SoilMaterial& m) { return m.model == SoilMaterial::Model::Barcelona; }
bool is_casm(const SoilMaterial& m) { return m.model == SoilMaterial::Model::Casm; }

namespace {

CasmModel casm_model(const SoilMaterial& m) { return {m.casm.law, m.casm.e_0, m.casm.Gamma}; }

double casm_void_ratio(const CasmModel& m, const HardeningState& k) { return (1 + m.e_0) * std::exp(k.volumetric_strain) - 1; }

BarcelonaModel barcelona_model(const SoilMaterial& m) { return {m.barcelona.law, m.barcelona.e_0, m.barcelona.p_0_star}; }

Stress4 barcelona_stress(const BarcelonaModel& b, const Stress4& sigma, const PointSuction& suction) {
  return b.p.stress == BarcelonaParameters::Stress::Net ? Stress4(sigma + suction.active * Stress4(1, 1, 1, 0)) : sigma;
}

BarcelonaModuli barcelona_moduli_at(const BarcelonaModel& b, const PointState& at) {
  const UnsaturatedState& u = at.barcelona;
  return barcelona_moduli(b.p, barcelona_stress(b, at.sigma, u.suction), u.started ? u.e : b.e_0);
}

double young_modulus(const BarcelonaModuli& k) { return 9 * k.K * k.G / (3 * k.K + k.G); }

}

double wetting_overshoot(const PointState& before, double p_w) {
  constexpr double kFraction = 0.01, kLeastStress = 10e3;
  if (!before.barcelona.started || before.barcelona.suction.s <= 0 || p_w <= 0) return 0;
  return std::min(p_w, before.barcelona.suction.s) /
         (kFraction * std::max(-(before.sigma(0) + before.sigma(1) + before.sigma(2)) / 3, kLeastStress));
}

void count_suction(const SoilMaterial& m, double active, PointState& point) {
  double& counted = point.barcelona.suction.active;
  if (m.barcelona.law.stress == BarcelonaParameters::Stress::Net) {
    point.sigma -= (active - counted) * Stress4(1, 1, 1, 0);
    point.p_excess -= active - counted;
  }
  counted = active;
}

void start_barcelona(const PointModel& pm, PointSuction suction, const Stress4& preconsolidation, PointState& point) {
  if (!pm.barcelona) return;
  const BarcelonaModel& b = *pm.barcelona;
  const auto pressure = [&](const Stress4& sigma) {
    return barcelona_equivalent_pressure(b.p, barcelona_stress(b, sigma, suction), suction.s);
  };
  const double p_0 = std::max({pressure(point.sigma), preconsolidation.isZero() ? 0.0 : pressure(preconsolidation), kMinimumPressure});
  point.hardening.p_p = std::max({barcelona_saturated_pressure(b.p, p_0, suction.s), b.p_0_star.value_or(0), b.p.p_c});
  UnsaturatedState& u = point.barcelona;
  u = {};
  u.started = true;
  u.e = b.e_0;
  u.s_0 = std::max(suction.s, b.p.suction_increase ? b.p.suction_increase->s_0 : 0.0);
  u.suction = suction;
}

bool plane_strain_only(const SoilMaterial& m) { return is_pm4sand(m) || is_pm4silt(m); }
std::string sand_law_name(const SoilMaterial& m) {
  return is_hypoplastic(m) ? "hypoplastique" : is_sanisand_ms(m) ? "SANISAND-MS" : is_norsand(m) ? "NorSand" : is_ubc3d(m) ? "UBC3D-PLM" : is_pm4silt(m) ? "PM4Silt" : "PM4Sand";
}
std::string sand_law_soil(const SoilMaterial& m) { return (is_hypoplastic(m) ? "sol " : "") + sand_law_name(m); }
std::string the_sand_law(const SoilMaterial& m) {
  return is_hypoplastic(m) ? "la loi hypoplastique" : (is_ubc3d(m) ? "l'" : "le ") + sand_law_name(m);
}

double skeleton_poisson(const SoilMaterial& m) {
  if (is_hardening_soil(m)) return m.hardening.nu_ur;
  if (const auto a = anisotropic_elasticity(m)) return isotropic_equivalent(*a).nu;
  if (is_sekiguchi_ohta(m)) return m.sekiguchi_ohta.nu_ur;
  if (is_pm4sand(m)) return m.pm4sand.nu;
  if (is_pm4silt(m)) return m.pm4silt.nu;
  if (is_concrete(m)) return m.concrete.nu;
  if (is_norsand(m)) return m.norsand.nu;
  if (is_sanisand_ms(m)) return m.sanisand_ms.nu;
  if (is_ubc3d(m)) return ubc3d_poisson(m.ubc3d);
  if (is_hypoplastic(m)) return hypoplastic_poisson(m.hypoplastic);
  if (is_barcelona(m)) return m.barcelona.law.nu;
  if (is_casm(m)) return m.casm.law.nu;
  return is_soft_soil(m) ? m.soft_soil.nu_ur : m.nu;
}

double skeleton_modulus(const SoilMaterial& m, double y, const PointState& at) {
  if (is_hardening_soil(m)) return m.hardening.Eur_ref;
  if (is_soft_soil(m)) return soft_soil_modulus(soft_soil_parameters(m, y), at.sigma);
  if (is_concrete(m)) return concrete_modulus(m.concrete, started(m.concrete, at.concrete).age);
  if (is_cam_clay(m)) {
    const CamClayModel cc = cam_clay_model(m);
    return modified_cam_clay_modulus(cc.p, at.sigma, cam_clay_void_ratio(cc, at.hardening));
  }
  if (is_sekiguchi_ohta(m)) return sekiguchi_ohta_modulus(sekiguchi_ohta_parameters(m), at.sigma);
  if (is_pm4sand(m)) return 2 * (1 + m.pm4sand.nu) * pm4sand_shear_modulus(m.pm4sand, at.sigma, at.pm4sand);
  if (is_pm4silt(m)) return 2 * (1 + m.pm4silt.nu) * pm4silt_shear_modulus(m.pm4silt, at.sigma, at.pm4silt);
  if (is_norsand(m)) return 2 * (1 + m.norsand.nu) * norsand_shear_modulus(m.norsand, at.sigma);
  if (is_sanisand_ms(m)) return 2 * (1 + m.sanisand_ms.nu) * sanisand_ms_shear_modulus(m.sanisand_ms, at.sigma, at.sanisand_ms);
  if (is_ubc3d(m)) return 2 * (1 + ubc3d_poisson(m.ubc3d)) * ubc3d_shear_modulus(m.ubc3d, at.sigma);
  if (is_hypoplastic(m)) return hypoplastic_modulus(m.hypoplastic, at.sigma, at.hypoplastic);
  if (is_barcelona(m)) return young_modulus(barcelona_moduli_at(barcelona_model(m), at));
  if (is_casm(m)) return casm_modulus(m.casm.law, at.sigma, casm_void_ratio(casm_model(m), at.hardening));
  if (const auto a = anisotropic_elasticity(m)) return isotropic_equivalent(*a).E;
  if (is_user_defined(m)) {
    UserPoint place;
    place.y = y, place.OCR = m.OCR, place.POP = m.POP;
    const auto law = user_law(m.user);
    const Tangent4 D = law->elastic(place, at.sigma, user_memory(*law, place, at));
    return D.topLeftCorner<3, 3>().sum() / 9 * 3 * (1 - 2 * m.nu);
  }
  return modulus_at(m, y);
}

double undrained_poisson(const SoilMaterial& m) {
  if (!m.skempton_B) return m.nu_u;
  const double nu = skeleton_poisson(m);
  const double B = *m.skempton_B, a = B * (1 - 2 * nu);
  return (3 * nu + a) / (3 - a);
}

double water_stiffness(const SoilMaterial& m, double y, const PointState& at) {
  const double nu_u = undrained_poisson(m), nu = skeleton_poisson(m);
  const double K = skeleton_modulus(m, y, at) / (3 * (1 - 2 * nu));
  return 3 * (nu_u - nu) / ((1 - 2 * nu_u) * (1 + nu)) * K;
}

HardeningSoilParameters hardening_parameters(const SoilMaterial& m, double y) {
  const SoilMaterial::HardeningSoil& h = m.hardening;
  HardeningSoilParameters p;
  p.E50_ref = h.E50_ref;
  p.Eoed_ref = h.Eoed_ref;
  p.Eur_ref = h.Eur_ref;
  p.m = h.m;
  p.nu_ur = h.nu_ur;
  p.p_ref = h.p_ref;
  p.K0_nc = h.K0_nc.value_or(1 - std::sin(m.phi * kDegree));
  p.c = cohesion_at(m, y);
  p.phi = m.phi * kDegree;
  p.psi = m.psi * kDegree;
  p.R_f = h.R_f;
  p.tensile_strength = m.tensile_strength;
  p.e_init = h.e_init;
  p.e_max = h.e_max;
  if (h.small_strain) p.G0_ref = h.small_strain->G0_ref, p.gamma_07 = h.small_strain->gamma_07;
  if (m.drainage == SoilMaterial::Drainage::UndrainedB) {
    p.phi = p.psi = 0;
    p.m = 0;
    p.cap = false;
  }
  return p;
}

std::shared_ptr<const HardeningSoilModel> calibrated_hardening(const HardeningSoilParameters& p) {
  return memoised<HardeningSoilModel>(p, hardening_soil_model);
}

bool is_creeping(const SoilMaterial& m) {
  return (is_soft_soil(m) && m.soft_soil.creep) || (is_sekiguchi_ohta(m) && m.sekiguchi_ohta.viscosity);
}

SoftSoilParameters soft_soil_parameters(const SoilMaterial& m, double y) {
  const SoilMaterial::SoftSoil& s = m.soft_soil;
  SoftSoilParameters p;
  p.lambda_star = s.lambda_star;
  p.kappa_star = s.kappa_star;
  p.nu_ur = s.nu_ur;
  p.K0_nc = s.K0_nc.value_or(0);
  if (s.creep) p.mu_star = s.creep->mu_star, p.tau = s.creep->tau;
  p.c = cohesion_at(m, y);
  p.phi = m.phi * kDegree;
  p.psi = m.psi * kDegree;
  p.tensile_strength = m.tensile_strength;
  return p;
}

std::shared_ptr<const SoftSoilModel> calibrated_soft_soil(const SoftSoilParameters& p) {
  return memoised<SoftSoilModel>(p, soft_soil_model);
}

double critical_state_sine(double M) { return 3 * M / (6 + M); }

CamClayModel cam_clay_model(const SoilMaterial& m) {
  const SoilMaterial::ModifiedCamClay& s = m.modified_cam_clay;
  CamClayModel out;
  out.p.lambda = s.lambda;
  out.p.kappa = s.kappa;
  out.p.nu = m.nu;
  out.p.M = s.M;
  out.e0 = s.e0;
  return out;
}

SekiguchiOhtaParameters sekiguchi_ohta_parameters(const SoilMaterial& m) {
  const SoilMaterial::SekiguchiOhta& s = m.sekiguchi_ohta;
  SekiguchiOhtaParameters p;
  p.lambda_star = s.lambda_star;
  p.kappa_star = s.kappa_star;
  p.nu_ur = s.nu_ur;
  p.M = s.M;
  p.K0_nc = s.K0_nc.value_or(1 - critical_state_sine(s.M));
  if (s.viscosity) p.alpha_star = s.viscosity->alpha_star, p.reference_rate = s.viscosity->reference_rate;
  return p;
}

double initial_sekiguchi_ohta_pressure(const SekiguchiOhtaParameters& p, const Stress4& sigma,
                                       const Stress4& preconsolidation) {
  return std::max(sekiguchi_ohta_equivalent_pressure(p, sigma), sekiguchi_ohta_equivalent_pressure(p, preconsolidation));
}

double cam_clay_void_ratio(const CamClayModel& m, const HardeningState& k) {
  return (1 + m.e0) * std::exp(k.volumetric_strain) - 1;
}

double initial_cam_clay_pressure(const CamClayModel& m, const Stress4& sigma, const Stress4& preconsolidation) {
  return std::max(modified_cam_clay_equivalent_pressure(m.p, sigma),
                  modified_cam_clay_equivalent_pressure(m.p, preconsolidation));
}

double initial_casm_pressure(const CasmModel& m, const Stress4& sigma, const Stress4& preconsolidation) {
  const double in_place = casm_equivalent_pressure(m.p, sigma);
  return std::max(in_place, m.Gamma ? casm_preconsolidation(m.p, *m.Gamma, sigma, m.e_0)
                                    : casm_equivalent_pressure(m.p, preconsolidation));
}

double initial_cap_pressure(const SoftSoilModel& m, const Stress4& sigma, const Stress4& preconsolidation) {
  return std::max(soft_soil_cap_pressure(m, sigma), soft_soil_cap_pressure(m, preconsolidation));
}

HardeningState initial_hardening(const HardeningSoilModel& m, const Stress4& sigma, const Stress4& preconsolidation) {
  HardeningState k;
  k.gamma_p = std::max(hardening_shear_measure(m, sigma), hardening_shear_measure(m, preconsolidation));
  if (m.p.cap) k.p_p = std::max(hardening_cap_pressure(m, sigma), hardening_cap_pressure(m, preconsolidation));
  return k;
}

double cohesion_at(const SoilMaterial& m, double y) { return y < m.y_ref ? m.c + m.c_inc * (m.y_ref - y) : m.c; }

double undrained_strength_at(const SoilMaterial& m, double y, const PointState& at) {
  return m.shansep ? shansep_strength(*m.shansep, at.consolidation) : cohesion_at(m, y);
}

double modulus_at(const SoilMaterial& m, double y) {
  if (is_ngi_adp(m)) return 2 * (1 + m.nu_u) * m.ngi_adp.shear_modulus_ratio * cohesion_at(m, y);
  const double E = m.drainage == SoilMaterial::Drainage::UndrainedC ? m.E_u : m.E;
  return y < m.y_ref ? E + m.E_inc * (m.y_ref - y) : E;
}

bool carries_pore_pressure(const SoilMaterial& m) {
  return m.drainage != SoilMaterial::Drainage::UndrainedC && m.drainage != SoilMaterial::Drainage::NonPorous;
}

bool generates_excess_pressure(const SoilMaterial& m) {
  return m.drainage == SoilMaterial::Drainage::UndrainedA || m.drainage == SoilMaterial::Drainage::UndrainedB;
}

bool consolidates(const SoilMaterial& m, const Phase& phase) {
  if (keeps_construction(phase.type) || m.drainage == SoilMaterial::Drainage::UndrainedC) return false;
  return !generates_excess_pressure(m) || phase.ignore_undrained || has_pressure_field(phase);
}

HoekBrownParameters hoek_brown_parameters(const SoilMaterial& m) {
  const SoilMaterial::HoekBrown& h = m.hoek_brown;
  HoekBrownParameters p;
  p.E = m.E;
  p.nu = m.nu;
  p.sigma_ci = h.sigma_ci;
  p.m_i = h.m_i;
  p.GSI = h.GSI;
  p.D = h.D;
  p.psi_max = h.psi_max * kDegree;
  p.sigma_psi = h.sigma_psi;
  p.softening = h.softening;
  if (p.softening && p.softening->psi_max) *p.softening->psi_max *= kDegree;
  return p;
}

std::optional<AnisotropicElasticity> anisotropic_elasticity(const SoilMaterial& m) {
  if (is_jointed_rock(m)) return jointed_rock_elasticity(jointed_rock_parameters(m));
  if (m.model != SoilMaterial::Model::LinearElastic || !m.anisotropy) return std::nullopt;
  return AnisotropicElasticity{m.anisotropy->law, m.anisotropy->dip * kDegree};
}

JointedRockParameters jointed_rock_parameters(const SoilMaterial& m, double msf) {
  JointedRockParameters p;
  p.rock = m.jointed_rock.rock;
  const auto strength = [&](const auto& given, auto out) {
    const MohrCoulombParameters s =
        reduced_strength(given.c, given.phi * kDegree, given.psi * kDegree, given.tensile_strength.value_or(0), msf);
    out.c = s.c, out.phi = s.phi, out.psi = msf == 1 ? given.psi * kDegree : s.psi;
    if (given.tensile_strength) out.tensile_strength = s.tensile_strength;
    return out;
  };
  for (const SoilMaterial::JointedRock::Joint& j : m.jointed_rock.joints) {
    p.joints.push_back(strength(j, JointSet{}));
    p.joints.back().dip = j.dip * kDegree;
  }
  if (m.jointed_rock.matrix) p.matrix = strength(*m.jointed_rock.matrix, RockMatrix{});
  return p;
}

NgiAdpParameters ngi_adp_parameters(const SoilMaterial& m, double y, double msf) {
  return ngi_adp_parameters_of(m, undrained_strength_at(m, y, PointState{}), msf);
}

NgiAdpParameters ngi_adp_parameters_of(const SoilMaterial& m, double s_u, double msf) {
  const SoilMaterial::NgiAdp& a = m.ngi_adp;
  NgiAdpParameters p;
  p.G = a.shear_modulus_ratio * s_u;
  p.nu = m.nu_u;
  p.s_A = s_u / msf;
  p.s_P = a.passive_ratio * p.s_A;
  p.s_DSS = a.simple_shear_ratio * p.s_A;
  p.s_C = a.compression_ratio * p.s_A;
  p.tau_0 = a.mobilisation * s_u;
  p.gamma_C = a.gamma_f_compression;
  p.gamma_E = a.gamma_f_extension;
  p.gamma_DSS = a.gamma_f_simple_shear;
  return p;
}

bool has_shear_hardening(const SoilMaterial& m) {
  using Model = SoilMaterial::Model;
  return m.model == Model::HardeningSoil || m.model == Model::NgiAdp ||
         (m.model == Model::HoekBrown && m.hoek_brown.softening);
}

bool has_preconsolidation(const SoilMaterial& m) {
  using Model = SoilMaterial::Model;
  if (m.model == Model::HardeningSoil) return m.drainage != SoilMaterial::Drainage::UndrainedB;
  return m.model == Model::SoftSoil || m.model == Model::ModifiedCamClay || m.model == Model::SekiguchiOhta ||
         m.model == Model::Barcelona || m.model == Model::Casm;
}

double point_shear_strength(const PointModel& pm, const Stress4& sigma, double gamma_p) {
  if (!pm.plastic) return 0;
  if (pm.user) return principal_values(sigma).cwiseAbs().maxCoeff() / 2;
  if (pm.jointed_rock) return jointed_rock_shear_strength(*pm.jointed_rock, sigma);
  if (!pm.hoek_brown) return mohr_coulomb_shear_strength(pm.strength, sigma);
  const HoekBrownParameters& p = *pm.hoek_brown;
  const HoekBrownConstants k = hoek_brown_constants(p, gamma_p);
  const double X = std::max(k.s - k.m_b * principal_values(sigma)(0) / p.sigma_ci, 0.0);
  return p.sigma_ci * std::pow(X, k.a) / 2;
}

namespace {

const PointState kUnstressed;

double frozen_modulus(const HardeningSoilParameters& p, const PointState& start) {
  return p.Eur_ref * hardening_stiffness_factor(p, principal_values(start.sigma)(0));
}

PointModel frozen(PointModel pm, double E) {
  pm.E = pm.strength.E = E;
  return pm;
}

}

PointModel point_model(const SoilMaterial& m, double y, const PointModelOptions& options) {
  using D = SoilMaterial::Drainage;
  PointModel pm;
  const bool total = m.drainage == D::UndrainedC;
  pm.E = modulus_at(m, y);
  pm.nu = total ? m.nu_u : m.nu;
  const PointState& start = options.start ? *options.start : kUnstressed;
  if (generates_excess_pressure(m) && !options.ignore_undrained) pm.water_stiffness = water_stiffness(m, y, start);
  if (is_hardening_soil(m)) {
    const HardeningSoilParameters hp = hardening_parameters(m, y);
    pm.E = hp.Eur_ref;
    pm.nu = hp.nu_ur;
    pm.plastic = true;
    const bool cut_off = options.safety && hardening_dilatancy_cut_off(hp, start.hardening);
    pm.strength = reduced_strength(hp.c, hp.phi, cut_off ? 0 : hp.psi, hp.tensile_strength, options.msf);
    pm.strength.E = pm.E;
    pm.strength.nu = pm.nu;
    if (options.safety) return frozen(pm, frozen_modulus(hp, start));
    pm.hardening = calibrated_hardening(hp);
    return pm;
  }
  if (is_soft_soil(m)) {
    const SoftSoilParameters sp = soft_soil_parameters(m, y);
    pm.E = 0;
    pm.nu = sp.nu_ur;
    pm.plastic = true;
    pm.strength = reduced_strength(sp.c, sp.phi, sp.psi, sp.tensile_strength, options.msf);
    pm.strength.nu = pm.nu;
    if (options.safety) return frozen(pm, soft_soil_modulus(sp, start.sigma));
    pm.soft_soil = calibrated_soft_soil(sp);
    return pm;
  }
  if (is_cam_clay(m)) {
    pm.cam_clay = cam_clay_model(m);
    pm.E = 0;
    pm.nu = m.nu;
    pm.plastic = true;
    pm.strength = reduced_strength(0, std::asin(critical_state_sine(pm.cam_clay->p.M)), 0, 0, 1);
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (is_casm(m)) {
    pm.casm = casm_model(m);
    pm.E = 0;
    pm.nu = m.casm.law.nu;
    pm.plastic = true;
    pm.strength = reduced_strength(0, std::asin(critical_state_sine(m.casm.law.M)), 0, 0, 1);
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (is_sekiguchi_ohta(m)) {
    pm.sekiguchi_ohta = sekiguchi_ohta_parameters(m);
    pm.E = 0;
    pm.nu = pm.sekiguchi_ohta->nu_ur;
    pm.plastic = true;
    pm.strength = reduced_strength(0, std::asin(critical_state_sine(pm.sekiguchi_ohta->M)), 0, 0, 1);
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (is_norsand(m)) {
    pm.norsand = m.norsand;
    pm.E = 0;
    pm.nu = m.norsand.nu;
    pm.plastic = true;
    pm.strength = reduced_strength(0, std::asin(critical_state_sine(m.norsand.M_tc)), 0, 0, 1);
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (is_ubc3d(m)) {
    pm.ubc3d = m.ubc3d;
    pm.E = 0;
    pm.nu = ubc3d_poisson(m.ubc3d);
    pm.plastic = true;
    pm.strength = reduced_strength(m.ubc3d.c, m.ubc3d.phi_p, 0, 0, 1);
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (is_barcelona(m)) {
    pm.barcelona = barcelona_model(m);
    pm.E = 0;
    pm.nu = m.barcelona.law.nu;
    pm.plastic = true;
    pm.strength = reduced_strength(0, std::asin(critical_state_sine(m.barcelona.law.M)), 0, 0, 1);
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (is_sanisand_ms(m)) {
    pm.sanisand_ms = m.sanisand_ms;
    pm.E = 0;
    pm.nu = m.sanisand_ms.nu;
    pm.plastic = true;
    pm.strength = reduced_strength(0, std::asin(critical_state_sine(m.sanisand_ms.M)), 0, 0, 1);
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (is_hypoplastic(m)) {
    const HypoplasticParameters& p = m.hypoplastic;
    pm.hypoplastic = p;
    pm.E = 0;
    pm.nu = hypoplastic_poisson(p);
    pm.plastic = true;
    pm.strength = reduced_strength(p.p_t * std::tan(p.phi_c), p.phi_c, 0, 0, 1);
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (is_pm4silt(m)) {
    pm.pm4silt = m.pm4silt;
    pm.E = 0;
    pm.nu = m.pm4silt.nu;
    pm.plastic = true;
    pm.strength = reduced_strength(0, m.pm4silt.phi_cv, 0, 0, 1);
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (is_pm4sand(m)) {
    pm.pm4sand = m.pm4sand;
    pm.E = 0;
    pm.nu = m.pm4sand.nu;
    pm.plastic = true;
    pm.strength = reduced_strength(0, m.pm4sand.phi_cv, 0, 0, 1);
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (is_concrete(m)) {
    const ConcreteParameters& p = m.concrete;
    pm.concrete = {p, p.L_eq.value_or(options.element_length.value_or(1))};
    pm.strength = concrete_surface(p, started(p, start.concrete), pm.concrete->L_eq);
    pm.E = pm.strength.E;
    pm.nu = p.nu;
    pm.plastic = true;
    return pm;
  }
  if (is_user_defined(m)) {
    pm.user = user_law(m.user);
    UserPoint& at = pm.user_point;
    at.element = options.element, at.point = options.point, at.phase = options.phase;
    at.x = options.x, at.y = y;
    at.undrained = pm.water_stiffness > 0;
    at.OCR = m.OCR, at.POP = m.POP;
    at.length = options.element_length.value_or(1);
    at.msf = options.msf;
    pm.E = 0;
    pm.plastic = true;
    if (!at.undrained) return pm;
    if (const auto own = pm.user->water_stiffness(at, start.sigma, user_memory(*pm.user, at, start))) pm.water_stiffness = *own;
    return pm;
  }
  pm.swelling = m.swelling;
  pm.viscoelasticity = m.viscoelasticity;
  if (m.rock_creep) pm.rock_creep = m.rock_creep, pm.celsius = {m.rock_creep->temperature, m.rock_creep->temperature};
  if (is_hoek_brown(m)) {
    pm.hoek_brown = hoek_brown_parameters(m);
    if (auto& q = pm.hoek_brown->softening; q && q->length && options.element_length)
      q->eta_r *= *q->length / *options.element_length;
    pm.plastic = true;
    pm.strength.E = pm.E;
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (is_ngi_adp(m)) {
    pm.ngi_adp = ngi_adp_parameters_of(m, undrained_strength_at(m, y, start), options.msf);
    pm.E = 2 * (1 + pm.nu) * pm.ngi_adp->G;
    pm.ngi_adp->perfectly_plastic = options.safety;
    pm.plastic = true;
    pm.strength.c = pm.ngi_adp->s_A;
    pm.strength.E = pm.E;
    pm.strength.nu = pm.nu;
    return pm;
  }
  if (const auto a = anisotropic_elasticity(m)) {
    const IsotropicElasticity e = isotropic_equivalent(*a);
    pm.E = pm.strength.E = e.E;
    pm.nu = pm.strength.nu = e.nu;
    pm.anisotropic = anisotropic_stiffness(*a);
    pm.plastic = is_jointed_rock(m);
    if (pm.plastic) pm.jointed_rock = jointed_rock_parameters(m, options.msf);
    return pm;
  }
  pm.plastic = m.model == SoilMaterial::Model::MohrCoulomb;
  if (!pm.plastic) return pm;
  const bool tresca = m.drainage == D::UndrainedB || m.drainage == D::UndrainedC;
  const double phi = tresca ? 0.0 : m.phi * kDegree;
  const double psi = tresca ? 0.0 : m.psi * kDegree;
  const double c = tresca ? undrained_strength_at(m, y, start) : cohesion_at(m, y);
  pm.strength = reduced_strength(c, phi, psi, m.tensile_strength, options.msf);
  pm.strength.E = pm.E;
  pm.strength.nu = pm.nu;
  return pm;
}

Tangent4 elastic_tangent(const PointModel& pm, const PointState& state) {
  if (pm.user)
    return pm.user->elastic(pm.user_point, state.sigma, user_memory(*pm.user, pm.user_point, state)) +
           pm.water_stiffness * volumetric_projector();
  if (pm.anisotropic) return *pm.anisotropic + pm.water_stiffness * volumetric_projector();
  if (pm.concrete) {
    const ConcreteParameters& p = pm.concrete->p;
    return elastic_matrix(concrete_modulus(p, started(p, state.concrete).age), pm.nu);
  }
  if (pm.norsand) return norsand_elastic_tangent(*pm.norsand, state.sigma) + pm.water_stiffness * volumetric_projector();
  if (pm.sanisand_ms)
    return sanisand_ms_elastic_tangent(*pm.sanisand_ms, state.sigma, state.sanisand_ms) + pm.water_stiffness * volumetric_projector();
  if (pm.ubc3d) return ubc3d_elastic_tangent(*pm.ubc3d, state.sigma) + pm.water_stiffness * volumetric_projector();
  if (pm.hypoplastic)
    return hypoplastic_elastic_tangent(*pm.hypoplastic, state.sigma, state.hypoplastic) + pm.water_stiffness * volumetric_projector();
  if (pm.barcelona) {
    const BarcelonaModuli k = barcelona_moduli_at(*pm.barcelona, state);
    return elastic_matrix(young_modulus(k), (3 * k.K - 2 * k.G) / (2 * (3 * k.K + k.G)));
  }
  if (pm.pm4silt)
    return pm4silt_elastic_tangent(*pm.pm4silt, state.sigma, state.pm4silt) + pm.water_stiffness * volumetric_projector();
  if (pm.pm4sand)
    return pm4sand_elastic_tangent(*pm.pm4sand, state.sigma, state.pm4sand) + pm.water_stiffness * volumetric_projector();
  const double E =
      pm.soft_soil  ? soft_soil_modulus(pm.soft_soil->p, state.sigma)
      : pm.cam_clay ? modified_cam_clay_modulus(pm.cam_clay->p, state.sigma, cam_clay_void_ratio(*pm.cam_clay, state.hardening))
      : pm.casm     ? casm_modulus(pm.casm->p, state.sigma, casm_void_ratio(*pm.casm, state.hardening))
      : pm.sekiguchi_ohta ? sekiguchi_ohta_modulus(*pm.sekiguchi_ohta, state.sigma)
                          : pm.E;
  return elastic_matrix(E, pm.nu) + pm.water_stiffness * volumetric_projector();
}

Tangent4 vibration_tangent(const PointModel& pm, const PointState& state) {
  if (!pm.hardening) return elastic_tangent(pm, state);
  const HardeningSoilParameters& p = pm.hardening->p;
  return elastic_matrix(hardening_vibration_modulus(p, state.sigma), p.nu_ur) + pm.water_stiffness * volumetric_projector();
}

namespace {

PlasticStatus hardening_status(const PointModel& pm, HardeningStatus s) {
  switch (s) {
    case HardeningStatus::Elastic: return PlasticStatus::Elastic;
    case HardeningStatus::ShearHardening: return PlasticStatus::ShearHardening;
    case HardeningStatus::Cap: return PlasticStatus::Cap;
    case HardeningStatus::MohrCoulomb: return PlasticStatus::MohrCoulomb;
    case HardeningStatus::TensionCutOff: return tension_status(pm.strength);
  }
  return PlasticStatus::Elastic;
}

PlasticStatus soft_soil_status(const PointModel& pm, SoftSoilStatus s) {
  switch (s) {
    case SoftSoilStatus::Elastic: return PlasticStatus::Elastic;
    case SoftSoilStatus::Cap: return PlasticStatus::Cap;
    case SoftSoilStatus::MohrCoulomb: return PlasticStatus::MohrCoulomb;
    case SoftSoilStatus::TensionCutOff: return tension_status(pm.strength);
  }
  return PlasticStatus::Elastic;
}

PlasticStatus cam_clay_status(ModifiedCamClayStatus s) {
  switch (s) {
    case ModifiedCamClayStatus::Elastic: return PlasticStatus::Elastic;
    case ModifiedCamClayStatus::Yield: return PlasticStatus::Cap;
    case ModifiedCamClayStatus::TensionCutOff: return PlasticStatus::TensionCutOff;
  }
  return PlasticStatus::Elastic;
}

PlasticStatus casm_status(CasmStatus s, double stress_level) {
  switch (s) {
    case CasmStatus::Elastic: return PlasticStatus::Elastic;
    case CasmStatus::Yield: return stress_level >= 1 ? PlasticStatus::MohrCoulomb : PlasticStatus::Cap;
    case CasmStatus::PressureFloor: return PlasticStatus::TensionCutOff;
  }
  return PlasticStatus::Elastic;
}

PlasticStatus sekiguchi_ohta_status(SekiguchiOhtaStatus s) {
  switch (s) {
    case SekiguchiOhtaStatus::Elastic: return PlasticStatus::Elastic;
    case SekiguchiOhtaStatus::Yield: return PlasticStatus::Cap;
    case SekiguchiOhtaStatus::CriticalState: return PlasticStatus::MohrCoulomb;
    case SekiguchiOhtaStatus::TensionCutOff: return PlasticStatus::Apex;
  }
  return PlasticStatus::Elastic;
}

PlasticStatus norsand_status(NorSandStatus s) {
  switch (s) {
    case NorSandStatus::Elastic: return PlasticStatus::Elastic;
    case NorSandStatus::Yield: return PlasticStatus::ShearHardening;
    case NorSandStatus::PressureFloor: return PlasticStatus::TensionCutOff;
  }
  return PlasticStatus::Elastic;
}

PlasticStatus sanisand_ms_status(SanisandMsStatus s) {
  switch (s) {
    case SanisandMsStatus::Elastic: return PlasticStatus::Elastic;
    case SanisandMsStatus::Plastic: return PlasticStatus::ShearHardening;
    case SanisandMsStatus::PressureFloor: return PlasticStatus::TensionCutOff;
  }
  return PlasticStatus::Elastic;
}

PlasticStatus hypoplastic_status(HypoplasticStatus s, double stress_level) {
  switch (s) {
    case HypoplasticStatus::SmallStrain: return PlasticStatus::Elastic;
    case HypoplasticStatus::Flow: return stress_level >= 1 ? PlasticStatus::MohrCoulomb : PlasticStatus::ShearHardening;
    case HypoplasticStatus::PressureFloor: return PlasticStatus::TensionCutOff;
  }
  return PlasticStatus::Elastic;
}

PlasticStatus ubc3d_status(Ubc3dStatus s) {
  switch (s) {
    case Ubc3dStatus::Elastic: return PlasticStatus::Elastic;
    case Ubc3dStatus::Primary:
    case Ubc3dStatus::Secondary: return PlasticStatus::ShearHardening;
    case Ubc3dStatus::Peak: return PlasticStatus::MohrCoulomb;
    case Ubc3dStatus::PressureFloor: return PlasticStatus::TensionCutOff;
  }
  return PlasticStatus::Elastic;
}

PlasticStatus pm4_status(Pm4Status s) {
  switch (s) {
    case Pm4Status::Elastic: return PlasticStatus::Elastic;
    case Pm4Status::Plastic: return PlasticStatus::ShearHardening;
    case Pm4Status::Bounding: return PlasticStatus::MohrCoulomb;
  }
  return PlasticStatus::Elastic;
}

PlasticStatus hoek_brown_status(HoekBrownStatus s) {
  switch (s) {
    case HoekBrownStatus::Elastic: return PlasticStatus::Elastic;
    case HoekBrownStatus::Failure: return PlasticStatus::MohrCoulomb;
    case HoekBrownStatus::TensionApex: return PlasticStatus::Apex;
  }
  return PlasticStatus::Elastic;
}

StressUpdate rock_return(const PointModel& pm, double E, double nu, const Stress4& trial) {
  const Tangent4 elastic = elastic_matrix(E, nu);
  if (!pm.plastic) return {trial, elastic, PlasticStatus::Elastic};
  StressUpdate out;
  if (pm.hoek_brown) {
    HoekBrownParameters p = *pm.hoek_brown;
    p.E = E, p.nu = nu;
    const HoekBrownUpdate r = hoek_brown_update(p, trial, Strain4::Zero());
    out = {r.sigma, r.D, hoek_brown_status(r.status)};
  } else {
    MohrCoulombParameters p = pm.strength;
    p.E = E, p.nu = nu;
    out = mohr_coulomb_update(p, trial, Strain4::Zero());
  }
  if (out.status == PlasticStatus::Apex || out.status == PlasticStatus::TensionCutOff)
    out.D += kApexStiffnessFraction * elastic;
  return out;
}

void update_barcelona(const PointModel& pm, PointState committed, const Strain4& d_eps, const PointSuction& suction,
                      PointState& out) {
  const BarcelonaModel& b = *pm.barcelona;
  if (!committed.barcelona.started) start_barcelona(pm, committed.barcelona.suction, Stress4::Zero(), committed);
  const UnsaturatedState& n = committed.barcelona;
  const BarcelonaUpdate r = barcelona_update(b.p, barcelona_stress(b, committed.sigma, n.suction),
                                             {committed.hardening.p_p, n.s_0, n.e}, n.suction.s, suction.s, d_eps);
  const bool net = b.p.stress == BarcelonaParameters::Stress::Net;
  const Stress4 unit(1, 1, 1, 0);
  out.sigma = net ? Stress4(r.sigma - suction.active * unit) : r.sigma;
  out.D = r.D;
  out.hardening.p_p = r.state.p_0;
  out.hardening.volumetric_strain = committed.hardening.volumetric_strain + d_eps(0) + d_eps(1) + d_eps(2);
  out.barcelona = {true, r.state.e, r.state.s_0, suction, net ? Stress4(r.D_s - suction.slope * unit) : r.D_s};
  out.status = r.status == BarcelonaStatus::Elastic           ? PlasticStatus::Elastic
               : r.status == BarcelonaStatus::SuctionIncrease ? PlasticStatus::ShearHardening
                                                              : PlasticStatus::Cap;
}

}

PointState update_point(const PointModel& pm, const PointState& committed, const Strain4& d_eps, double dt, int iteration,
                        const PointSuction* suction) {
  PointState out;
  out.hardening = committed.hardening;
  out.consolidation = committed.consolidation;
  out.pm4sand = committed.pm4sand;
  out.pm4silt = committed.pm4silt;
  out.norsand = committed.norsand;
  out.ubc3d = committed.ubc3d;
  out.hypoplastic = committed.hypoplastic;
  out.sanisand_ms = committed.sanisand_ms;
  out.concrete = committed.concrete;
  out.creep_strain = committed.creep_strain;
  out.barcelona = committed.barcelona;
  std::optional<double> own_excess;
  if (pm.user) {
    UserIncrement step;
    step.d_eps = d_eps, step.dt = dt, step.iteration = iteration;
    step.p_excess = committed.p_excess, step.saturation = committed.saturation;
    step.suction = std::max(-committed.p_water.value_or(0), 0.0);
    out.user = user_memory(*pm.user, pm.user_point, committed);
    if (pm.plastic) {
      UserUpdate r = pm.user->update(pm.user_point, committed.sigma, out.user, step);
      out.sigma = r.sigma;
      out.D = r.D;
      out.status = r.status;
      out.user = std::move(r.state);
      own_excess = r.p_excess;
    } else {
      out.D = pm.user->elastic(pm.user_point, committed.sigma, out.user);
      out.sigma = committed.sigma + out.D * d_eps;
      out.user.strain += d_eps, out.user.time += dt, ++out.user.step;
    }
  } else if (pm.rock_creep) {
    const StrengthReturn strength = [&pm](double E, double nu, const Stress4& trial) { return rock_return(pm, E, nu, trial); };
    const CreepUpdate r = rock_creep_update(*pm.rock_creep, pm.E, pm.nu, strength, committed.sigma, d_eps, dt, pm.celsius);
    out.sigma = r.update.sigma;
    out.D = r.update.D;
    out.status = r.update.status;
    out.creep_strain += r.strain;
  } else if (pm.swelling) {
    const StrengthReturn strength = [&pm](double E, double nu, const Stress4& trial) { return rock_return(pm, E, nu, trial); };
    const SwellingUpdate r = swelling_update(*pm.swelling, pm.E, pm.nu, strength, committed.sigma, committed.swelling, d_eps, dt);
    out.sigma = r.update.sigma;
    out.D = r.update.D;
    out.status = r.update.status;
    out.swelling = r.state;
  } else if (pm.viscoelasticity) {
    const StrengthReturn strength = [&pm](double E, double nu, const Stress4& trial) { return rock_return(pm, E, nu, trial); };
    const ViscoelasticUpdate r = viscoelastic_update(*pm.viscoelasticity, pm.E, pm.nu, strength, committed.sigma, committed.viscoelastic, d_eps, dt);
    out.sigma = r.update.sigma;
    out.D = r.update.D;
    out.status = r.update.status;
    out.viscoelastic = r.state;
  } else if (pm.plastic && pm.hardening) {
    const HardeningUpdate r = hardening_soil_update(*pm.hardening, committed.sigma, committed.hardening, d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.hardening = r.state;
    out.stiffness_ratio = r.stiffness_ratio;
    out.status = hardening_status(pm, r.status);
    if (r.status == HardeningStatus::TensionCutOff) out.D += kApexStiffnessFraction * elastic_matrix(pm.E, pm.nu);
  } else if (pm.plastic && pm.soft_soil) {
    const SoftSoilUpdate r = soft_soil_update(*pm.soft_soil, committed.sigma, committed.hardening.p_p, d_eps, dt);
    out.sigma = r.sigma;
    out.D = r.D;
    out.hardening.p_p = r.p_p;
    out.status = soft_soil_status(pm, r.status);
    if (r.status == SoftSoilStatus::TensionCutOff)
      out.D += kApexStiffnessFraction * elastic_matrix(soft_soil_modulus(pm.soft_soil->p, r.sigma), pm.nu);
  } else if (pm.plastic && pm.cam_clay) {
    const CamClayModel& cc = *pm.cam_clay;
    const ModifiedCamClayUpdate r = modified_cam_clay_update(
        cc.p, committed.sigma, committed.hardening.p_p, cam_clay_void_ratio(cc, committed.hardening), d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.hardening.p_p = r.p_c;
    out.hardening.volumetric_strain = committed.hardening.volumetric_strain + d_eps(0) + d_eps(1) + d_eps(2);
    out.status = cam_clay_status(r.status);
    if (r.status == ModifiedCamClayStatus::TensionCutOff)
      out.D += kApexStiffnessFraction * elastic_matrix(modified_cam_clay_modulus(cc.p, r.sigma, r.e), pm.nu);
  } else if (pm.plastic && pm.casm) {
    const CasmParameters& p = pm.casm->p;
    const CasmUpdate r = casm_update(p, committed.sigma, committed.hardening.p_p, casm_void_ratio(*pm.casm, committed.hardening), d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.hardening.p_p = r.p_0;
    out.hardening.volumetric_strain = committed.hardening.volumetric_strain + d_eps(0) + d_eps(1) + d_eps(2);
    out.status = casm_status(r.status, casm_stress_level(p, r.sigma));
  } else if (pm.plastic && pm.barcelona) {
    update_barcelona(pm, committed, d_eps, suction ? *suction : committed.barcelona.suction, out);
  } else if (pm.plastic && pm.sekiguchi_ohta) {
    const SekiguchiOhtaParameters& so = *pm.sekiguchi_ohta;
    const SekiguchiOhtaUpdate r = sekiguchi_ohta_update(so, committed.sigma, committed.hardening.p_p, d_eps, dt);
    out.sigma = r.sigma;
    out.D = r.D;
    out.hardening.p_p = r.p_p;
    out.status = sekiguchi_ohta_status(r.status);
    if (r.vertex || r.status == SekiguchiOhtaStatus::TensionCutOff)
      out.D += kApexStiffnessFraction * elastic_matrix(sekiguchi_ohta_modulus(so, r.sigma), pm.nu);
  } else if (pm.plastic && pm.norsand) {
    const NorSandUpdate r = norsand_update(*pm.norsand, committed.sigma, committed.norsand, d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.norsand = r.state;
    out.status = norsand_status(r.status);
  } else if (pm.plastic && pm.sanisand_ms) {
    const SanisandMsUpdate r = sanisand_ms_update(*pm.sanisand_ms, committed.sigma, committed.sanisand_ms, d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.sanisand_ms = r.state;
    out.status = sanisand_ms_status(r.status);
  } else if (pm.plastic && pm.hypoplastic) {
    const HypoplasticUpdate r = hypoplastic_update(*pm.hypoplastic, committed.sigma, committed.hypoplastic, d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.hypoplastic = r.state;
    out.status = hypoplastic_status(r.status, hypoplastic_stress_level(*pm.hypoplastic, r.sigma));
  } else if (pm.plastic && pm.ubc3d) {
    const Ubc3dUpdate r = ubc3d_update(*pm.ubc3d, committed.sigma, committed.ubc3d, d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.ubc3d = r.state;
    out.status = ubc3d_status(r.status);
  } else if (pm.plastic && pm.pm4sand) {
    const Pm4SandUpdate r = pm4sand_update(*pm.pm4sand, committed.sigma, committed.pm4sand, d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.pm4sand = r.state;
    out.status = pm4_status(r.status);
  } else if (pm.plastic && pm.pm4silt) {
    const Pm4SiltUpdate r = pm4silt_update(*pm.pm4silt, committed.sigma, committed.pm4silt, d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.pm4silt = r.state;
    out.status = pm4_status(r.status);
  } else if (pm.plastic && pm.concrete) {
    const ConcreteUpdate r = concrete_update(pm.concrete->p, pm.concrete->L_eq, committed.sigma, committed.concrete, d_eps, dt);
    out.sigma = r.sigma;
    out.D = r.D;
    out.concrete = r.state;
    out.status = r.status;
    const Tangent4 elastic = elastic_matrix(pm.E, pm.nu);
    if (r.status == PlasticStatus::TensionCutOff) out.D += kApexStiffnessFraction * elastic;
    const Stress4 held = elastic * r.exchange;
    if (const double stiffness = held.dot(r.exchange); stiffness > 0)
      out.D += kApexStiffnessFraction / stiffness * held * held.transpose();
  } else if (pm.plastic && pm.hoek_brown) {
    const HoekBrownUpdate r = hoek_brown_update(*pm.hoek_brown, committed.sigma, d_eps, committed.hardening.gamma_p);
    out.sigma = r.sigma;
    out.D = r.D;
    out.hardening.gamma_p = r.eta;
    out.status = hoek_brown_status(r.status);
    if (r.status == HoekBrownStatus::TensionApex) out.D += kApexStiffnessFraction * elastic_matrix(pm.E, pm.nu);
  } else if (pm.plastic && pm.ngi_adp) {
    const NgiAdpUpdate r = ngi_adp_update(*pm.ngi_adp, committed.sigma, committed.hardening.gamma_p, d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.hardening.gamma_p = r.gamma_p;
    out.status = r.status;
  } else if (pm.plastic && pm.jointed_rock) {
    const StressUpdate r = jointed_rock_update(*pm.jointed_rock, committed.sigma, d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.status = r.status;
    if (r.status == PlasticStatus::Apex || r.status == PlasticStatus::TensionCutOff)
      out.D += kApexStiffnessFraction * *pm.anisotropic;
  } else if (pm.plastic) {
    const StressUpdate r = mohr_coulomb_update(pm.strength, committed.sigma, d_eps);
    out.sigma = r.sigma;
    out.D = r.D;
    out.status = r.status;
    if (r.status == PlasticStatus::Apex || r.status == PlasticStatus::TensionCutOff)
      out.D += kApexStiffnessFraction * elastic_matrix(pm.E, pm.nu);
  } else {
    out.D = pm.anisotropic ? *pm.anisotropic : elastic_matrix(pm.E, pm.nu);
    out.sigma = committed.sigma + out.D * d_eps;
  }
  const double d_eps_v = d_eps(0) + d_eps(1) + d_eps(2);
  out.volumetric_strain = committed.volumetric_strain + d_eps_v;
  out.p_excess = own_excess.value_or(committed.p_excess - pm.water_stiffness * d_eps_v);
  out.D += pm.water_stiffness * volumetric_projector();
  return out;
}

std::vector<double> user_state_variables(const PointModel& pm, const PointState& state) {
  return pm.user ? user_memory(*pm.user, pm.user_point, state).variables : std::vector<double>{};
}

double deviatoric_stress(const PointState& point) {
  const Stress4& t = point.sigma;
  const double xy = t(0) - t(1), yz = t(1) - t(2), zx = t(2) - t(0);
  return std::sqrt((xy * xy + yz * yz + zx * zx) / 2 + 3 * t(3) * t(3));
}

bool creeps_as_rock(const PointModel& pm) { return pm.rock_creep || pm.viscoelasticity; }

double creep_error(const PointModel& pm, const PointState& before, const PointState& after, double dt) {
  if (pm.viscoelasticity)
    return viscoelastic_step_error(*pm.viscoelasticity, pm.E, pm.nu, before.viscoelastic, after.sigma - before.sigma, dt);
  if (!pm.rock_creep) return 0;
  const CreepStep step{deviatoric_stress(before), deviatoric_stress(after), pm.celsius};
  return creep_step_error(*pm.rock_creep, pm.E / (2 * (1 + pm.nu)), step, dt);
}

double swelling_error_ratio(const PointModel& pm, const PointState& before, const PointState& after, double dt) {
  if (!pm.swelling) return 0;
  const Tangent4 D = after.D - pm.water_stiffness * volumetric_projector();
  const double error = swelling_step_error(*pm.swelling, {before.sigma, before.swelling}, {after.sigma, after.swelling}, D, dt);
  return error / (kSwellingStepTolerance * pm.swelling->sigma_q0);
}

}
