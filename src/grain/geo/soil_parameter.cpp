#include "grain/geo/soil_parameter.h"

#include <charconv>
#include <map>

#include "grain/errors.h"

namespace grain::geo {

namespace {

struct Access {
  std::optional<double> (*get)(const SoilMaterial&);
  void (*set)(SoilMaterial&, double);
};

#define GRAIN_SOIL_PARAMETER(field)                                         \
  Access {                                                                  \
    [](const SoilMaterial& s) -> std::optional<double> { return field; },   \
        [](SoilMaterial& s, double value) { field = value; }                \
  }
#define GRAIN_SOIL_PARAMETER_IN(part, field)                                                                   \
  Access {                                                                                                     \
    [](const SoilMaterial& s) -> std::optional<double> { return part ? std::optional(part->field) : std::nullopt; }, \
        [](SoilMaterial& s, double value) { (part ? *part : part.emplace()).field = value; }                   \
  }

CreepMechanism& second_mechanism(SoilMaterial& s) {
  RockCreep& c = s.rock_creep ? *s.rock_creep : s.rock_creep.emplace();
  return c.second ? *c.second : c.second.emplace();
}
#define GRAIN_SECOND_MECHANISM(field)                                                             \
  Access {                                                                                        \
    [](const SoilMaterial& s) -> std::optional<double> {                                          \
      return s.rock_creep && s.rock_creep->second ? std::optional(s.rock_creep->second->field) : std::nullopt; \
    },                                                                                            \
        [](SoilMaterial& s, double value) { second_mechanism(s).field = value; }                  \
  }

HoekBrownSoftening& rock_softening(SoilMaterial& s) {
  return s.hoek_brown.softening ? *s.hoek_brown.softening : s.hoek_brown.softening.emplace();
}
HoekBrownSoftening::Strength& residual_strength(SoilMaterial& s) {
  HoekBrownSoftening& q = rock_softening(s);
  return q.strength ? *q.strength : q.strength.emplace();
}
#define GRAIN_ROCK_SOFTENING(field)                                                               \
  Access {                                                                                        \
    [](const SoilMaterial& s) -> std::optional<double> {                                          \
      return s.hoek_brown.softening ? std::optional<double>(s.hoek_brown.softening->field) : std::nullopt; \
    },                                                                                            \
        [](SoilMaterial& s, double value) { rock_softening(s).field = value; }                    \
  }
#define GRAIN_RESIDUAL_STRENGTH(field)                                                            \
  Access {                                                                                        \
    [](const SoilMaterial& s) -> std::optional<double> {                                          \
      const auto& q = s.hoek_brown.softening;                                                     \
      return q && q->strength ? std::optional(q->strength->field) : std::nullopt;                 \
    },                                                                                            \
        [](SoilMaterial& s, double value) { residual_strength(s).field = value; }                 \
  }

KelvinUnit& kelvin_unit(SoilMaterial& s, std::size_t i) {
  std::vector<KelvinUnit>& units = (s.viscoelasticity ? *s.viscoelasticity : s.viscoelasticity.emplace()).units;
  if (units.size() <= i) units.resize(i + 1);
  return units[i];
}
#define GRAIN_KELVIN_UNIT(i, field)                                                               \
  Access {                                                                                        \
    [](const SoilMaterial& s) -> std::optional<double> {                                          \
      if (!s.viscoelasticity || s.viscoelasticity->units.size() <= i) return std::nullopt;        \
      return s.viscoelasticity->units[i].field;                                                   \
    },                                                                                            \
        [](SoilMaterial& s, double value) { kelvin_unit(s, i).field = value; }                    \
  }

const std::map<std::string, Access> kParameters{
    {"E", GRAIN_SOIL_PARAMETER(s.E)},
    {"nu", GRAIN_SOIL_PARAMETER(s.nu)},
    {"E_u", GRAIN_SOIL_PARAMETER(s.E_u)},
    {"nu_u", GRAIN_SOIL_PARAMETER(s.nu_u)},
    {"c", GRAIN_SOIL_PARAMETER(s.c)},
    {"phi", GRAIN_SOIL_PARAMETER(s.phi)},
    {"psi", GRAIN_SOIL_PARAMETER(s.psi)},
    {"tensile_strength", GRAIN_SOIL_PARAMETER(s.tensile_strength)},
    {"c_inc", GRAIN_SOIL_PARAMETER(s.c_inc)},
    {"E_inc", GRAIN_SOIL_PARAMETER(s.E_inc)},
    {"K0", GRAIN_SOIL_PARAMETER(s.K0)},
    {"OCR", GRAIN_SOIL_PARAMETER(s.OCR)},
    {"POP", GRAIN_SOIL_PARAMETER(s.POP)},
    {"gamma_unsat", GRAIN_SOIL_PARAMETER(s.gamma_unsat)},
    {"gamma_sat", GRAIN_SOIL_PARAMETER(s.gamma_sat)},
    {"k_x", GRAIN_SOIL_PARAMETER(s.k_x)},
    {"k_y", GRAIN_SOIL_PARAMETER(s.k_y)},
    {"c_k", GRAIN_SOIL_PARAMETER(s.c_k)},
    {"hardening.E50_ref", GRAIN_SOIL_PARAMETER(s.hardening.E50_ref)},
    {"hardening.Eoed_ref", GRAIN_SOIL_PARAMETER(s.hardening.Eoed_ref)},
    {"hardening.Eur_ref", GRAIN_SOIL_PARAMETER(s.hardening.Eur_ref)},
    {"hardening.m", GRAIN_SOIL_PARAMETER(s.hardening.m)},
    {"hardening.nu_ur", GRAIN_SOIL_PARAMETER(s.hardening.nu_ur)},
    {"hardening.K0_nc", GRAIN_SOIL_PARAMETER(s.hardening.K0_nc)},
    {"hardening.R_f", GRAIN_SOIL_PARAMETER(s.hardening.R_f)},
    {"hardening.small_strain.G0_ref", GRAIN_SOIL_PARAMETER_IN(s.hardening.small_strain, G0_ref)},
    {"hardening.small_strain.gamma_07", GRAIN_SOIL_PARAMETER_IN(s.hardening.small_strain, gamma_07)},
    {"soft_soil.lambda_star", GRAIN_SOIL_PARAMETER(s.soft_soil.lambda_star)},
    {"soft_soil.kappa_star", GRAIN_SOIL_PARAMETER(s.soft_soil.kappa_star)},
    {"soft_soil.nu_ur", GRAIN_SOIL_PARAMETER(s.soft_soil.nu_ur)},
    {"soft_soil.K0_nc", GRAIN_SOIL_PARAMETER(s.soft_soil.K0_nc)},
    {"soft_soil.creep.mu_star", GRAIN_SOIL_PARAMETER_IN(s.soft_soil.creep, mu_star)},
    {"soft_soil.creep.tau", GRAIN_SOIL_PARAMETER_IN(s.soft_soil.creep, tau)},
    {"modified_cam_clay.lambda", GRAIN_SOIL_PARAMETER(s.modified_cam_clay.lambda)},
    {"modified_cam_clay.kappa", GRAIN_SOIL_PARAMETER(s.modified_cam_clay.kappa)},
    {"modified_cam_clay.M", GRAIN_SOIL_PARAMETER(s.modified_cam_clay.M)},
    {"modified_cam_clay.e0", GRAIN_SOIL_PARAMETER(s.modified_cam_clay.e0)},
    {"sekiguchi_ohta.lambda_star", GRAIN_SOIL_PARAMETER(s.sekiguchi_ohta.lambda_star)},
    {"sekiguchi_ohta.kappa_star", GRAIN_SOIL_PARAMETER(s.sekiguchi_ohta.kappa_star)},
    {"sekiguchi_ohta.nu_ur", GRAIN_SOIL_PARAMETER(s.sekiguchi_ohta.nu_ur)},
    {"sekiguchi_ohta.M", GRAIN_SOIL_PARAMETER(s.sekiguchi_ohta.M)},
    {"sekiguchi_ohta.K0_nc", GRAIN_SOIL_PARAMETER(s.sekiguchi_ohta.K0_nc)},
    {"sekiguchi_ohta.viscosity.alpha_star", GRAIN_SOIL_PARAMETER_IN(s.sekiguchi_ohta.viscosity, alpha_star)},
    {"sekiguchi_ohta.viscosity.reference_rate", GRAIN_SOIL_PARAMETER_IN(s.sekiguchi_ohta.viscosity, reference_rate)},
    {"pm4sand.D_R", GRAIN_SOIL_PARAMETER(s.pm4sand.D_R)},
    {"pm4sand.G_0", GRAIN_SOIL_PARAMETER(s.pm4sand.G_0)},
    {"pm4sand.h_p0", GRAIN_SOIL_PARAMETER(s.pm4sand.h_p0)},
    {"pm4sand.n_b", GRAIN_SOIL_PARAMETER(s.pm4sand.n_b)},
    {"pm4sand.n_d", GRAIN_SOIL_PARAMETER(s.pm4sand.n_d)},
    {"pm4sand.nu", GRAIN_SOIL_PARAMETER(s.pm4sand.nu)},
    {"pm4sand.Q", GRAIN_SOIL_PARAMETER(s.pm4sand.Q)},
    {"pm4sand.R", GRAIN_SOIL_PARAMETER(s.pm4sand.R)},
    {"norsand.Gamma", GRAIN_SOIL_PARAMETER(s.norsand.Gamma)},
    {"norsand.lambda", GRAIN_SOIL_PARAMETER(s.norsand.lambda)},
    {"norsand.M_tc", GRAIN_SOIL_PARAMETER(s.norsand.M_tc)},
    {"norsand.N", GRAIN_SOIL_PARAMETER(s.norsand.N)},
    {"norsand.chi_tc", GRAIN_SOIL_PARAMETER(s.norsand.chi_tc)},
    {"norsand.H_0", GRAIN_SOIL_PARAMETER(s.norsand.H_0)},
    {"norsand.H_psi", GRAIN_SOIL_PARAMETER(s.norsand.H_psi)},
    {"norsand.G_ref", GRAIN_SOIL_PARAMETER(s.norsand.G_ref)},
    {"norsand.n_G", GRAIN_SOIL_PARAMETER(s.norsand.n_G)},
    {"norsand.nu", GRAIN_SOIL_PARAMETER(s.norsand.nu)},
    {"norsand.psi_0", GRAIN_SOIL_PARAMETER(s.norsand.psi_0)},
    {"norsand.R", GRAIN_SOIL_PARAMETER(s.norsand.R)},
    {"sanisand_ms.G_0", GRAIN_SOIL_PARAMETER(s.sanisand_ms.G_0)},
    {"sanisand_ms.nu", GRAIN_SOIL_PARAMETER(s.sanisand_ms.nu)},
    {"sanisand_ms.M", GRAIN_SOIL_PARAMETER(s.sanisand_ms.M)},
    {"sanisand_ms.c", GRAIN_SOIL_PARAMETER(s.sanisand_ms.c)},
    {"sanisand_ms.lambda_c", GRAIN_SOIL_PARAMETER(s.sanisand_ms.lambda_c)},
    {"sanisand_ms.e_0", GRAIN_SOIL_PARAMETER(s.sanisand_ms.e_0)},
    {"sanisand_ms.xi", GRAIN_SOIL_PARAMETER(s.sanisand_ms.xi)},
    {"sanisand_ms.m", GRAIN_SOIL_PARAMETER(s.sanisand_ms.m)},
    {"sanisand_ms.h_0", GRAIN_SOIL_PARAMETER(s.sanisand_ms.h_0)},
    {"sanisand_ms.c_h", GRAIN_SOIL_PARAMETER(s.sanisand_ms.c_h)},
    {"sanisand_ms.n_b", GRAIN_SOIL_PARAMETER(s.sanisand_ms.n_b)},
    {"sanisand_ms.A_0", GRAIN_SOIL_PARAMETER(s.sanisand_ms.A_0)},
    {"sanisand_ms.n_d", GRAIN_SOIL_PARAMETER(s.sanisand_ms.n_d)},
    {"sanisand_ms.mu_0", GRAIN_SOIL_PARAMETER(s.sanisand_ms.mu_0)},
    {"sanisand_ms.zeta", GRAIN_SOIL_PARAMETER(s.sanisand_ms.zeta)},
    {"sanisand_ms.beta", GRAIN_SOIL_PARAMETER(s.sanisand_ms.beta)},
    {"sanisand_ms.e_in", GRAIN_SOIL_PARAMETER(s.sanisand_ms.e_in)},
    {"casm.lambda", GRAIN_SOIL_PARAMETER(s.casm.law.lambda)},
    {"casm.kappa", GRAIN_SOIL_PARAMETER(s.casm.law.kappa)},
    {"casm.nu", GRAIN_SOIL_PARAMETER(s.casm.law.nu)},
    {"casm.M", GRAIN_SOIL_PARAMETER(s.casm.law.M)},
    {"casm.n", GRAIN_SOIL_PARAMETER(s.casm.law.n)},
    {"casm.r", GRAIN_SOIL_PARAMETER(s.casm.law.r)},
    {"casm.e_0", GRAIN_SOIL_PARAMETER(s.casm.e_0)},
    {"barcelona.lambda_0", GRAIN_SOIL_PARAMETER(s.barcelona.law.lambda_0)},
    {"barcelona.kappa", GRAIN_SOIL_PARAMETER(s.barcelona.law.kappa)},
    {"barcelona.G", GRAIN_SOIL_PARAMETER(s.barcelona.law.G)},
    {"barcelona.nu", GRAIN_SOIL_PARAMETER(s.barcelona.law.nu)},
    {"barcelona.M", GRAIN_SOIL_PARAMETER(s.barcelona.law.M)},
    {"barcelona.r", GRAIN_SOIL_PARAMETER(s.barcelona.law.r)},
    {"barcelona.beta", GRAIN_SOIL_PARAMETER(s.barcelona.law.beta)},
    {"barcelona.p_c", GRAIN_SOIL_PARAMETER(s.barcelona.law.p_c)},
    {"barcelona.k", GRAIN_SOIL_PARAMETER(s.barcelona.law.k)},
    {"barcelona.kappa_s", GRAIN_SOIL_PARAMETER(s.barcelona.law.kappa_s)},
    {"barcelona.suction_increase.lambda_s", GRAIN_SOIL_PARAMETER_IN(s.barcelona.law.suction_increase, lambda_s)},
    {"barcelona.suction_increase.s_0", GRAIN_SOIL_PARAMETER_IN(s.barcelona.law.suction_increase, s_0)},
    {"barcelona.e_0", GRAIN_SOIL_PARAMETER(s.barcelona.e_0)},
    {"hypoplastic.h_s", GRAIN_SOIL_PARAMETER(s.hypoplastic.h_s)},
    {"hypoplastic.n", GRAIN_SOIL_PARAMETER(s.hypoplastic.n)},
    {"hypoplastic.e_d0", GRAIN_SOIL_PARAMETER(s.hypoplastic.e_d0)},
    {"hypoplastic.e_c0", GRAIN_SOIL_PARAMETER(s.hypoplastic.e_c0)},
    {"hypoplastic.e_i0", GRAIN_SOIL_PARAMETER(s.hypoplastic.e_i0)},
    {"hypoplastic.alpha", GRAIN_SOIL_PARAMETER(s.hypoplastic.alpha)},
    {"hypoplastic.beta", GRAIN_SOIL_PARAMETER(s.hypoplastic.beta)},
    {"hypoplastic.e_0", GRAIN_SOIL_PARAMETER(s.hypoplastic.e_0)},
    {"hypoplastic.p_t", GRAIN_SOIL_PARAMETER(s.hypoplastic.p_t)},
    {"hypoplastic.clay.lambda", GRAIN_SOIL_PARAMETER_IN(s.hypoplastic.clay, lambda)},
    {"hypoplastic.clay.kappa", GRAIN_SOIL_PARAMETER_IN(s.hypoplastic.clay, kappa)},
    {"hypoplastic.clay.N", GRAIN_SOIL_PARAMETER_IN(s.hypoplastic.clay, N)},
    {"hypoplastic.clay.r", GRAIN_SOIL_PARAMETER_IN(s.hypoplastic.clay, r)},
    {"hypoplastic.clay.ocr",
     {[](const SoilMaterial& s) { return s.hypoplastic.clay ? s.hypoplastic.clay->ocr : std::nullopt; },
      [](SoilMaterial& s, double value) { (s.hypoplastic.clay ? *s.hypoplastic.clay : s.hypoplastic.clay.emplace()).ocr = value; }}},
    {"hypoplastic.intergranular.R", GRAIN_SOIL_PARAMETER_IN(s.hypoplastic.intergranular, R)},
    {"hypoplastic.intergranular.m_R", GRAIN_SOIL_PARAMETER_IN(s.hypoplastic.intergranular, m_R)},
    {"hypoplastic.intergranular.m_T", GRAIN_SOIL_PARAMETER_IN(s.hypoplastic.intergranular, m_T)},
    {"hypoplastic.intergranular.beta_R", GRAIN_SOIL_PARAMETER_IN(s.hypoplastic.intergranular, beta_R)},
    {"hypoplastic.intergranular.chi", GRAIN_SOIL_PARAMETER_IN(s.hypoplastic.intergranular, chi)},
    {"pm4silt.s_u", GRAIN_SOIL_PARAMETER(s.pm4silt.s_u)},
    {"pm4silt.s_u_ratio", GRAIN_SOIL_PARAMETER(s.pm4silt.s_u_ratio)},
    {"pm4silt.G_0", GRAIN_SOIL_PARAMETER(s.pm4silt.G_0)},
    {"pm4silt.h_p0", GRAIN_SOIL_PARAMETER(s.pm4silt.h_p0)},
    {"pm4silt.F_su", GRAIN_SOIL_PARAMETER(s.pm4silt.F_su)},
    {"pm4silt.n_G", GRAIN_SOIL_PARAMETER(s.pm4silt.n_G)},
    {"pm4silt.h_0", GRAIN_SOIL_PARAMETER(s.pm4silt.h_0)},
    {"pm4silt.e_0", GRAIN_SOIL_PARAMETER(s.pm4silt.e_0)},
    {"pm4silt.lambda", GRAIN_SOIL_PARAMETER(s.pm4silt.lambda)},
    {"pm4silt.n_b_wet", GRAIN_SOIL_PARAMETER(s.pm4silt.n_b_wet)},
    {"pm4silt.n_b_dry", GRAIN_SOIL_PARAMETER(s.pm4silt.n_b_dry)},
    {"pm4silt.n_d", GRAIN_SOIL_PARAMETER(s.pm4silt.n_d)},
    {"pm4silt.A_d0", GRAIN_SOIL_PARAMETER(s.pm4silt.A_d0)},
    {"pm4silt.c_z", GRAIN_SOIL_PARAMETER(s.pm4silt.c_z)},
    {"pm4silt.nu", GRAIN_SOIL_PARAMETER(s.pm4silt.nu)},
    {"ubc3d.K_G", GRAIN_SOIL_PARAMETER(s.ubc3d.K_G)},
    {"ubc3d.K_B", GRAIN_SOIL_PARAMETER(s.ubc3d.K_B)},
    {"ubc3d.K_Gp", GRAIN_SOIL_PARAMETER(s.ubc3d.K_Gp)},
    {"ubc3d.m_e", GRAIN_SOIL_PARAMETER(s.ubc3d.m_e)},
    {"ubc3d.n_e", GRAIN_SOIL_PARAMETER(s.ubc3d.n_e)},
    {"ubc3d.n_p", GRAIN_SOIL_PARAMETER(s.ubc3d.n_p)},
    {"ubc3d.c", GRAIN_SOIL_PARAMETER(s.ubc3d.c)},
    {"ubc3d.R_f", GRAIN_SOIL_PARAMETER(s.ubc3d.R_f)},
    {"ubc3d.N1_60", GRAIN_SOIL_PARAMETER(s.ubc3d.N1_60)},
    {"ubc3d.f_dens", GRAIN_SOIL_PARAMETER(s.ubc3d.f_dens)},
    {"ubc3d.f_Epost", GRAIN_SOIL_PARAMETER(s.ubc3d.f_Epost)},
    {"concrete.E_28", GRAIN_SOIL_PARAMETER(s.concrete.E_28)},
    {"concrete.nu", GRAIN_SOIL_PARAMETER(s.concrete.nu)},
    {"concrete.f_c28", GRAIN_SOIL_PARAMETER(s.concrete.f_c28)},
    {"concrete.f_t28", GRAIN_SOIL_PARAMETER(s.concrete.f_t28)},
    {"concrete.f_c0n", GRAIN_SOIL_PARAMETER(s.concrete.f_c0n)},
    {"concrete.f_cfn", GRAIN_SOIL_PARAMETER(s.concrete.f_cfn)},
    {"concrete.f_cun", GRAIN_SOIL_PARAMETER(s.concrete.f_cun)},
    {"concrete.f_tun", GRAIN_SOIL_PARAMETER(s.concrete.f_tun)},
    {"concrete.G_c28", GRAIN_SOIL_PARAMETER(s.concrete.G_c28)},
    {"concrete.G_t28", GRAIN_SOIL_PARAMETER(s.concrete.G_t28)},
    {"concrete.a", GRAIN_SOIL_PARAMETER(s.concrete.a)},
    {"concrete.E_ratio", GRAIN_SOIL_PARAMETER(s.concrete.E_ratio)},
    {"concrete.f_c_ratio", GRAIN_SOIL_PARAMETER(s.concrete.f_c_ratio)},
    {"concrete.phi_cr", GRAIN_SOIL_PARAMETER(s.concrete.phi_cr)},
    {"concrete.t50_cr", GRAIN_SOIL_PARAMETER(s.concrete.t50_cr)},
    {"concrete.eps_shr", GRAIN_SOIL_PARAMETER(s.concrete.eps_shr)},
    {"concrete.t50_shr", GRAIN_SOIL_PARAMETER(s.concrete.t50_shr)},
    {"shansep.S", GRAIN_SOIL_PARAMETER_IN(s.shansep, S)},
    {"shansep.m", GRAIN_SOIL_PARAMETER_IN(s.shansep, m)},
    {"hoek_brown.sigma_ci", GRAIN_SOIL_PARAMETER(s.hoek_brown.sigma_ci)},
    {"hoek_brown.m_i", GRAIN_SOIL_PARAMETER(s.hoek_brown.m_i)},
    {"hoek_brown.GSI", GRAIN_SOIL_PARAMETER(s.hoek_brown.GSI)},
    {"hoek_brown.D", GRAIN_SOIL_PARAMETER(s.hoek_brown.D)},
    {"hoek_brown.psi_max", GRAIN_SOIL_PARAMETER(s.hoek_brown.psi_max)},
    {"hoek_brown.sigma_psi", GRAIN_SOIL_PARAMETER(s.hoek_brown.sigma_psi)},
    {"hoek_brown.softening.eta_r", GRAIN_ROCK_SOFTENING(eta_r)},
    {"hoek_brown.softening.GSI", GRAIN_ROCK_SOFTENING(GSI)},
    {"hoek_brown.softening.m_b", GRAIN_RESIDUAL_STRENGTH(m_b)},
    {"hoek_brown.softening.s", GRAIN_RESIDUAL_STRENGTH(s)},
    {"hoek_brown.softening.a", GRAIN_RESIDUAL_STRENGTH(a)},
    {"hoek_brown.softening.psi_max", GRAIN_ROCK_SOFTENING(psi_max)},
    {"hoek_brown.softening.length", GRAIN_ROCK_SOFTENING(length)},
    {"ngi_adp.shear_modulus_ratio", GRAIN_SOIL_PARAMETER(s.ngi_adp.shear_modulus_ratio)},
    {"ngi_adp.passive_ratio", GRAIN_SOIL_PARAMETER(s.ngi_adp.passive_ratio)},
    {"ngi_adp.simple_shear_ratio", GRAIN_SOIL_PARAMETER(s.ngi_adp.simple_shear_ratio)},

    {"rock_creep.temperature", GRAIN_SOIL_PARAMETER_IN(s.rock_creep, temperature)},
    {"rock_creep.A", GRAIN_SOIL_PARAMETER_IN(s.rock_creep, first.A)},
    {"rock_creep.n", GRAIN_SOIL_PARAMETER_IN(s.rock_creep, first.n)},
    {"rock_creep.sigma_ref", GRAIN_SOIL_PARAMETER_IN(s.rock_creep, first.sigma_ref)},
    {"rock_creep.Q", GRAIN_SOIL_PARAMETER_IN(s.rock_creep, first.Q)},
    {"rock_creep.threshold", GRAIN_SOIL_PARAMETER_IN(s.rock_creep, first.threshold)},
    {"rock_creep.second.A", GRAIN_SECOND_MECHANISM(A)},
    {"rock_creep.second.n", GRAIN_SECOND_MECHANISM(n)},
    {"rock_creep.second.sigma_ref", GRAIN_SECOND_MECHANISM(sigma_ref)},
    {"rock_creep.second.Q", GRAIN_SECOND_MECHANISM(Q)},
    {"rock_creep.second.threshold", GRAIN_SECOND_MECHANISM(threshold)},
    {"swelling.k_q", GRAIN_SOIL_PARAMETER_IN(s.swelling, k_q)},
    {"swelling.sigma_q0", GRAIN_SOIL_PARAMETER_IN(s.swelling, sigma_q0)},
    {"swelling.A_0", GRAIN_SOIL_PARAMETER_IN(s.swelling, A_0)},
    {"swelling.A_el", GRAIN_SOIL_PARAMETER_IN(s.swelling, A_el)},
    {"swelling.A_pl", GRAIN_SOIL_PARAMETER_IN(s.swelling, A_pl)},
    {"swelling.sigma_min", GRAIN_SOIL_PARAMETER_IN(s.swelling, sigma_min)},
    {"viscoelasticity.1.G", GRAIN_KELVIN_UNIT(0, G)},
    {"viscoelasticity.1.eta", GRAIN_KELVIN_UNIT(0, eta)},
    {"viscoelasticity.1.K", GRAIN_KELVIN_UNIT(0, K)},
    {"viscoelasticity.2.G", GRAIN_KELVIN_UNIT(1, G)},
    {"viscoelasticity.2.eta", GRAIN_KELVIN_UNIT(1, eta)},
    {"viscoelasticity.2.K", GRAIN_KELVIN_UNIT(1, K)},
    {"viscoelasticity.3.G", GRAIN_KELVIN_UNIT(2, G)},
    {"viscoelasticity.3.eta", GRAIN_KELVIN_UNIT(2, eta)},
    {"viscoelasticity.3.K", GRAIN_KELVIN_UNIT(2, K)},
    {"viscoelasticity.4.G", GRAIN_KELVIN_UNIT(3, G)},
    {"viscoelasticity.4.eta", GRAIN_KELVIN_UNIT(3, eta)},
    {"viscoelasticity.4.K", GRAIN_KELVIN_UNIT(3, K)},
};

#undef GRAIN_SOIL_PARAMETER
#undef GRAIN_SOIL_PARAMETER_IN
#undef GRAIN_SECOND_MECHANISM
#undef GRAIN_KELVIN_UNIT

std::optional<std::size_t> user_parameter(const SoilMaterial& m, const std::string& name) {
  static const std::string kPrefix = "user.parameters.";
  if (!name.starts_with(kPrefix)) return std::nullopt;
  std::size_t number = 0;
  const char* const end = name.data() + name.size();
  const auto read = std::from_chars(name.data() + kPrefix.size(), end, number);
  if (read.ec != std::errc() || read.ptr != end || number < 1 || number > m.user.parameters.size())
    throw Error("« " + name + " » n'est pas un paramètre de la loi de l'utilisateur");
  return number - 1;
}

const Access& access(const std::string& name) {
  const auto at = kParameters.find(name);
  if (at == kParameters.end()) throw Error("« " + name + " » n'est pas un paramètre de sol");
  return at->second;
}

}

void set_soil_parameter(SoilMaterial& m, const std::string& name, double value) {
  if (const auto i = user_parameter(m, name)) m.user.parameters[*i] = value;
  else access(name).set(m, value);
}

std::optional<double> soil_parameter(const SoilMaterial& m, const std::string& name) {
  if (const auto i = user_parameter(m, name)) return m.user.parameters[*i];
  return access(name).get(m);
}

}
