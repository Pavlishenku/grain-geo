#include "grain/geo/material_file.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <type_traits>
#include <utility>
#include <variant>

#include "grain/core.h"

namespace grain::geo {
namespace {

using json::Value;

template <class E>
struct Name {
  const char* key;
  E value;
};

class Writer {
 public:
  static constexpr bool reading = false;

  void required(const char* key, double v) { number(key, v); }
  void number(const char* key, double v) {
    if (!std::isfinite(v)) fail("matériau : la valeur du champ « " + std::string(key) + " » n'est pas un nombre fini");
    object_.set(key, v);
  }
  void optional(const char* key, const std::optional<double>& v) {
    if (v) number(key, *v);
  }
  void limit(const char* key, double v) {
    if (v != kUnbounded) number(key, v);
  }
  void flag(const char* key, bool v) { object_.set(key, v); }
  void text(const char* key, const std::string& v) { object_.set(key, v); }
  template <class E, std::size_t N>
  void choice(const char* key, const E& v, const Name<E> (&names)[N]) {
    for (const Name<E>& n : names)
      if (n.value == v) object_.set(key, n.key);
  }
  void numbers(const char* key, const std::vector<double>& v) {
    Value list = Value::array();
    for (double x : v) {
      require(std::isfinite(x), "matériau : une table contient une valeur qui n'est pas un nombre fini");
      list.push_back(x);
    }
    object_.set(key, list);
  }
  template <class F>
  void group(const char* key, F&& fields) {
    Writer w;
    fields(w);
    object_.set(key, w.object_);
  }
  template <class T, class F>
  void optional_group(const char* key, const std::optional<T>& v, F&& fields) {
    if (v) group(key, [&](Writer& w) { fields(w, *v); });
  }
  template <class T, class F>
  void gathered(std::initializer_list<const char*>, const std::optional<T>& v, F&& fields) {
    if (v) fields(*this, *v);
  }
  template <class T, class F>
  void list(const char* key, const std::vector<T>& all, F&& fields) {
    Value out = Value::array();
    for (const T& v : all) {
      Writer w;
      fields(w, v);
      out.push_back(w.object_);
    }
    object_.set(key, out);
  }

  const Value& object() const { return object_; }

 private:
  Value object_ = Value::object();
};

class Reader {
 public:
  static constexpr bool reading = true;

  Reader(const Value& object, std::string path, std::vector<std::string>& unknown)
      : object_(object), path_(std::move(path)), unknown_(unknown) {
    if (!object.is_object()) fail(field("") + " doit être un objet");
  }

  void required(const char* key, double& v) {
    if (!given(key)) fail(field(key) + " est absent");
    number(key, v);
  }
  void number(const char* key, double& v) {
    if (const Value* x = given(key)) v = number_of(*x, key);
  }
  void optional(const char* key, std::optional<double>& v) {
    if (const Value* x = given(key)) v = number_of(*x, key);
    else v.reset();
  }
  void limit(const char* key, double& v) {
    const Value* x = given(key);
    v = x ? number_of(*x, key) : kUnbounded;
  }
  void flag(const char* key, bool& v) {
    const Value* x = given(key);
    if (!x) return;
    if (!x->is_bool()) fail(field(key) + " doit être vrai ou faux");
    v = x->as_bool();
  }
  void text(const char* key, std::string& v) {
    if (const Value* x = given(key)) v = text_of(*x, key);
  }
  template <class E, std::size_t N>
  void choice(const char* key, E& v, const Name<E> (&names)[N]) {
    const Value* x = given(key);
    if (!x) return;
    const std::string name = text_of(*x, key);
    for (const Name<E>& n : names)
      if (name == n.key) {
        v = n.value;
        return;
      }
    std::string all;
    for (const Name<E>& n : names) all += (all.empty() ? "« " : ", « ") + std::string(n.key) + " »";
    fail(field(key) + " vaut « " + name + " » ; attendu : " + all);
  }
  void numbers(const char* key, std::vector<double>& v) {
    const Value* x = given(key);
    v.clear();
    if (!x) return;
    if (!x->is_array()) fail(field(key) + " doit être une liste de nombres");
    for (const Value& item : x->as_array()) v.push_back(number_of(item, key));
  }
  template <class F>
  void group(const char* key, F&& fields) {
    const Value* x = given(key);
    if (!x) return;
    Reader r(*x, path_ + key + ".", unknown_);
    fields(r);
    r.finish();
  }
  template <class T, class F>
  void optional_group(const char* key, std::optional<T>& v, F&& fields) {
    v.reset();
    group(key, [&](Reader& r) { fields(r, v.emplace()); });
  }
  template <class T, class F>
  void gathered(std::initializer_list<const char*> keys, std::optional<T>& v, F&& fields) {
    v.reset();
    if (std::any_of(keys.begin(), keys.end(), [&](const char* key) { return given(key) != nullptr; })) fields(*this, v.emplace());
  }
  template <class T, class F>
  void list(const char* key, std::vector<T>& all, F&& fields) {
    const Value* x = given(key);
    all.clear();
    if (!x) return;
    if (!x->is_array()) fail(field(key) + " doit être une liste");
    int rank = 0;
    for (const Value& item : x->as_array()) {
      Reader r(item, path_ + key + "[" + std::to_string(++rank) + "].", unknown_);
      fields(r, all.emplace_back());
      r.finish();
    }
  }

  void finish() {
    for (const auto& [key, value] : object_.members())
      if (!asked_.count(key)) unknown_.push_back(path_ + key);
  }

 private:
  const Value* given(const char* key) {
    asked_.insert(key);
    const Value* x = object_.get(key);
    return x && !x->is_null() ? x : nullptr;
  }
  std::string field(const std::string& key) const {
    std::string at = path_ + key;
    if (key.empty() && !at.empty()) at.pop_back();
    return at.empty() ? "matériau : l'élément" : "matériau : le champ « " + at + " »";
  }
  double number_of(const Value& x, const char* key) const {
    if (!x.is_number() || !std::isfinite(x.as_number())) fail(field(key) + " doit être un nombre");
    return x.as_number();
  }
  std::string text_of(const Value& x, const char* key) const {
    if (!x.is_string()) fail(field(key) + " doit être un texte");
    return x.as_string();
  }

  const Value& object_;
  std::string path_;
  std::vector<std::string>& unknown_;
  std::set<std::string> asked_;
};

using Model = SoilMaterial::Model;
constexpr Name<Model> kModels[] = {{"mohr_coulomb", Model::MohrCoulomb},
                                   {"lineaire_elastique", Model::LinearElastic},
                                   {"hardening_soil", Model::HardeningSoil},
                                   {"soft_soil", Model::SoftSoil},
                                   {"cam_clay_modifie", Model::ModifiedCamClay},
                                   {"hoek_brown", Model::HoekBrown},
                                   {"roche_a_joints", Model::JointedRock},
                                   {"ngi_adp", Model::NgiAdp},
                                   {"sekiguchi_ohta", Model::SekiguchiOhta},
                                   {"pm4sand", Model::Pm4Sand},
                                   {"norsand", Model::NorSand},
                                   {"ubc3d_plm", Model::Ubc3dPlm},
                                   {"pm4silt", Model::Pm4Silt},
                                   {"concrete", Model::Concrete},
                                   {"utilisateur", Model::UserDefined},
                                   {"hypoplastique", Model::Hypoplastic},
                                   {"sanisand_ms", Model::SanisandMs},
                                   {"barcelone", Model::Barcelona},
                                   {"casm", Model::Casm}};

using Drainage = SoilMaterial::Drainage;
constexpr Name<Drainage> kDrainages[] = {{"draine", Drainage::Drained},
                                         {"non_draine_a", Drainage::UndrainedA},
                                         {"non_draine_b", Drainage::UndrainedB},
                                         {"non_draine_c", Drainage::UndrainedC},
                                         {"non_poreux", Drainage::NonPorous}};

using Strength = ConcreteParameters::Strength;
constexpr Name<Strength> kStrengths[] = {{"ceb_fip", Strength::CebFip}, {"J1", Strength::J1}, {"J2", Strength::J2}, {"J3", Strength::J3}};

using VoidRatio = HypoplasticParameters::VoidRatio;
constexpr Name<VoidRatio> kVoidRatios[] = {{"pression_nulle", VoidRatio::AtZeroPressure}, {"en_place", VoidRatio::InPlace}};
using Mobilisation = HypoplasticParameters::Mobilisation;
constexpr Name<Mobilisation> kMobilisations[] = {
    {"aucune", Mobilisation::None}, {"isotrope", Mobilisation::Isotropic}, {"verticale", Mobilisation::Vertical}};

using CasmDilatancy = CasmParameters::Dilatancy;
constexpr Name<CasmDilatancy> kCasmDilatancies[] = {{"rowe", CasmDilatancy::Rowe}, {"yu", CasmDilatancy::Yu}};
using BarcelonaStress = BarcelonaParameters::Stress;
constexpr Name<BarcelonaStress> kBarcelonaStresses[] = {{"bishop", BarcelonaStress::Bishop}, {"nette", BarcelonaStress::Net}};

using Retention = HydraulicModel::Kind;
constexpr Name<Retention> kRetentions[] = {{"sature", Retention::Saturated},
                                           {"van_genuchten", Retention::VanGenuchten},
                                           {"van_genuchten_linearise", Retention::LinearisedVanGenuchten},
                                           {"gardner", Retention::Gardner},
                                           {"table", Retention::Table}};

using Freezing = FreezingCurve::Kind;
constexpr Name<Freezing> kFreezings[] = {{"exponentielle", Freezing::Exponential}, {"table", Freezing::Table}};

enum class Elasticity { Transverse, Orthotropic };
constexpr Name<Elasticity> kElasticities[] = {{"isotrope_transverse", Elasticity::Transverse}, {"orthotrope", Elasticity::Orthotropic}};

template <class F, class M>
void describe_hardening(F& f, M& h) {
  f.number("E50_ref", h.E50_ref);
  f.number("Eoed_ref", h.Eoed_ref);
  f.number("Eur_ref", h.Eur_ref);
  f.number("m", h.m);
  f.number("nu_ur", h.nu_ur);
  f.number("p_ref", h.p_ref);
  f.optional("K0_nc", h.K0_nc);
  f.number("R_f", h.R_f);
  f.number("e_init", h.e_init);
  f.limit("e_max", h.e_max);
  f.gathered({"G0_ref", "gamma_07"}, h.small_strain, [](F& g, auto& s) {
    g.number("G0_ref", s.G0_ref);
    g.number("gamma_07", s.gamma_07);
  });
}

template <class F, class M>
void describe_soft_soil(F& f, M& s) {
  f.number("lambda_star", s.lambda_star);
  f.number("kappa_star", s.kappa_star);
  f.number("nu_ur", s.nu_ur);
  f.optional("K0_nc", s.K0_nc);
  f.gathered({"mu_star", "tau"}, s.creep, [](F& g, auto& c) {
    g.number("mu_star", c.mu_star);
    g.number("tau", c.tau);
  });
}

template <class F, class M>
void describe_cam_clay(F& f, M& c) {
  f.number("lambda", c.lambda);
  f.number("kappa", c.kappa);
  f.number("M", c.M);
  f.number("e0", c.e0);
}

template <class F, class M>
void describe_hoek_brown(F& f, M& h) {
  f.number("sigma_ci", h.sigma_ci);
  f.number("m_i", h.m_i);
  f.number("GSI", h.GSI);
  f.number("D", h.D);
  f.number("psi_max", h.psi_max);
  f.number("sigma_psi", h.sigma_psi);
  f.optional_group("adoucissement", h.softening, [](F& g, auto& q) {
    g.number("eta_r", q.eta_r);
    g.optional("GSI", q.GSI);
    g.optional_group("resistance", q.strength, [](F& k, auto& r) {
      k.number("m_b", r.m_b);
      k.number("s", r.s);
      k.number("a", r.a);
    });
    g.optional("psi_max", q.psi_max);
    g.optional("longueur", q.length);
  });
}

template <class F, class M>
void describe_transverse(F& f, M& t) {
  f.number("E1", t.E1);
  f.number("nu1", t.nu1);
  f.number("E2", t.E2);
  f.number("nu2", t.nu2);
  f.number("G2", t.G2);
}

template <class F, class M>
void describe_orthotropy(F& f, M& o) {
  f.number("E1", o.E1);
  f.number("E2", o.E2);
  f.number("E3", o.E3);
  f.number("nu12", o.nu12);
  f.number("nu13", o.nu13);
  f.number("nu23", o.nu23);
  f.number("G12", o.G12);
}

template <class F, class M>
void describe_anisotropy(F& f, M& a) {
  Elasticity kind = std::holds_alternative<Orthotropy>(a.law) ? Elasticity::Orthotropic : Elasticity::Transverse;
  f.choice("type", kind, kElasticities);
  if constexpr (F::reading) {
    if (kind == Elasticity::Orthotropic) a.law = Orthotropy{};
  }
  if (kind == Elasticity::Orthotropic) describe_orthotropy(f, std::get<Orthotropy>(a.law));
  else describe_transverse(f, std::get<TransverseIsotropy>(a.law));
  f.number("dip", a.dip);
}

template <class F, class M>
void describe_joint_strength(F& f, M& j) {
  f.number("c", j.c);
  f.number("phi", j.phi);
  f.number("psi", j.psi);
  f.optional("tensile_strength", j.tensile_strength);
}

template <class F, class M>
void describe_joint(F& f, M& j) {
  f.number("dip", j.dip);
  describe_joint_strength(f, j);
}

template <class F, class M>
void describe_ngi_adp(F& f, M& a) {
  f.number("shear_modulus_ratio", a.shear_modulus_ratio);
  f.number("gamma_f_compression", a.gamma_f_compression);
  f.number("gamma_f_extension", a.gamma_f_extension);
  f.number("gamma_f_simple_shear", a.gamma_f_simple_shear);
  f.number("passive_ratio", a.passive_ratio);
  f.number("simple_shear_ratio", a.simple_shear_ratio);
  f.number("compression_ratio", a.compression_ratio);
  f.number("mobilisation", a.mobilisation);
}

template <class F, class M>
void describe_sekiguchi_ohta(F& f, M& s) {
  f.number("lambda_star", s.lambda_star);
  f.number("kappa_star", s.kappa_star);
  f.number("nu_ur", s.nu_ur);
  f.number("M", s.M);
  f.optional("K0_nc", s.K0_nc);
  f.gathered({"alpha_star", "reference_rate"}, s.viscosity, [](F& g, auto& v) {
    g.number("alpha_star", v.alpha_star);
    g.number("reference_rate", v.reference_rate);
  });
}

template <class F, class M>
void describe_pm4sand(F& f, M& p) {
  f.number("D_R", p.D_R);
  f.number("G_0", p.G_0);
  f.number("h_p0", p.h_p0);
  f.number("phi_cv", p.phi_cv);
  f.number("nu_skeleton", p.nu);
  f.number("e_max", p.e_max);
  f.number("e_min", p.e_min);
  f.number("n_b", p.n_b);
  f.number("n_d", p.n_d);
  f.optional("h_0", p.h_0);
  f.optional("A_d0", p.A_d0);
  f.optional("C_eps", p.C_eps);
  f.optional("z_max", p.z_max);
  f.number("c_z", p.c_z);
  f.number("C_GD", p.C_GD);
  f.optional("C_DR", p.C_DR);
  f.optional("C_Kaf", p.C_Kaf);
  f.number("Q", p.Q);
  f.number("R", p.R);
  f.number("m", p.m);
  f.number("C_D", p.C_D);
  f.number("p_A", p.p_A);
}

template <class F, class M>
void describe_norsand(F& f, M& p) {
  f.number("psi_0", p.psi_0);
  f.number("Gamma", p.Gamma);
  f.number("lambda", p.lambda);
  f.number("M_tc", p.M_tc);
  f.number("N", p.N);
  f.number("chi_tc", p.chi_tc);
  f.number("H_0", p.H_0);
  f.number("H_psi", p.H_psi);
  f.number("G_ref", p.G_ref);
  f.number("p_ref", p.p_ref);
  f.number("n_G", p.n_G);
  f.number("nu_skeleton", p.nu);
  f.number("R", p.R);
  f.flag("adoucissement_non_draine", p.cap_softening);
}

template <class F, class M>
void describe_barcelona(F& f, M& b) {
  auto& p = b.law;
  f.choice("contrainte", p.stress, kBarcelonaStresses);
  f.number("lambda_0", p.lambda_0);
  f.number("kappa", p.kappa);
  f.number("G", p.G);
  f.number("nu_skeleton", p.nu);
  f.number("M", p.M);
  f.number("r", p.r);
  f.number("beta", p.beta);
  f.number("p_c", p.p_c);
  f.number("k", p.k);
  f.number("kappa_s", p.kappa_s);
  f.number("p_atm", p.p_atm);
  f.optional("alpha", p.alpha);
  f.optional_group("surface_SI", p.suction_increase, [](F& g, auto& i) {
    g.number("lambda_s", i.lambda_s);
    g.number("s_0", i.s_0);
  });
  f.number("e_0", b.e_0);
  f.optional("p_0_etoile", b.p_0_star);
}

template <class F, class M>
void describe_casm(F& f, M& c) {
  auto& p = c.law;
  f.number("lambda", p.lambda);
  f.number("kappa", p.kappa);
  f.number("nu_skeleton", p.nu);
  f.number("M", p.M);
  f.number("n", p.n);
  f.number("r", p.r);
  f.optional("M_e", p.M_e);
  f.choice("dilatance", p.dilatancy, kCasmDilatancies);
  f.optional("m", p.m);
  f.number("e_0", c.e_0);
  f.optional("Gamma", c.Gamma);
}

template <class F, class M>
void describe_sanisand_ms(F& f, M& p) {
  f.number("G_0", p.G_0);
  f.number("nu_skeleton", p.nu);
  f.number("M", p.M);
  f.number("c_ratio", p.c);
  f.number("lambda_c", p.lambda_c);
  f.number("e_0", p.e_0);
  f.number("xi", p.xi);
  f.number("m", p.m);
  f.number("h_0", p.h_0);
  f.number("c_h", p.c_h);
  f.number("n_b", p.n_b);
  f.number("A_0", p.A_0);
  f.number("n_d", p.n_d);
  f.number("mu_0", p.mu_0);
  f.number("zeta", p.zeta);
  f.number("beta", p.beta);
  f.number("e_in", p.e_in);
  f.number("p_atm", p.p_atm);
}

template <class F, class M>
void describe_hypoplastic(F& f, M& p) {
  f.number("phi_c", p.phi_c);
  f.number("h_s", p.h_s);
  f.number("n", p.n);
  f.number("e_d0", p.e_d0);
  f.number("e_c0", p.e_c0);
  f.number("e_i0", p.e_i0);
  f.number("alpha", p.alpha);
  f.number("beta", p.beta);
  f.number("e_0", p.e_0);
  f.choice("e_0_donne", p.e_0_given, kVoidRatios);
  f.number("p_t", p.p_t);
  f.optional_group("deformation_intergranulaire", p.intergranular, [](F& g, auto& i) {
    g.number("R", i.R);
    g.number("m_R", i.m_R);
    g.number("m_T", i.m_T);
    g.number("beta_R", i.beta_R);
    g.number("chi", i.chi);
  });
  f.choice("mobilisation", p.mobilised, kMobilisations);
  f.optional_group("argile", p.clay, [](F& g, auto& c) {
    g.number("lambda_etoile", c.lambda);
    g.number("kappa_etoile", c.kappa);
    g.number("N", c.N);
    g.number("r", c.r);
    g.optional("OCR", c.ocr);
  });
}

template <class F, class M>
void describe_ubc3d(F& f, M& p) {
  f.number("N1_60", p.N1_60);
  f.number("phi_cv", p.phi_cv);
  f.number("K_G", p.K_G);
  f.number("K_B", p.K_B);
  f.number("K_Gp", p.K_Gp);
  f.number("phi_p", p.phi_p);
  f.number("cohesion", p.c);
  f.number("R_f", p.R_f);
  f.number("n_e", p.n_e);
  f.number("m_e", p.m_e);
  f.number("n_p", p.n_p);
  f.number("f_dens", p.f_dens);
  f.number("f_Epost", p.f_Epost);
  f.number("p_A", p.p_A);
}

template <class F, class M>
void describe_pm4silt(F& f, M& p) {
  f.optional("s_u", p.s_u);
  f.optional("s_u_ratio", p.s_u_ratio);
  f.number("G_0", p.G_0);
  f.number("h_p0", p.h_p0);
  f.number("F_su", p.F_su);
  f.number("phi_cv", p.phi_cv);
  f.number("nu_skeleton", p.nu);
  f.number("e_0", p.e_0);
  f.number("lambda", p.lambda);
  f.number("n_G", p.n_G);
  f.number("h_0", p.h_0);
  f.number("n_b_wet", p.n_b_wet);
  f.number("n_b_dry", p.n_b_dry);
  f.number("n_d", p.n_d);
  f.number("A_d0", p.A_d0);
  f.optional("r_u_max", p.r_u_max);
  f.optional("z_max", p.z_max);
  f.number("c_z", p.c_z);
  f.optional("C_eps", p.C_eps);
  f.number("C_GD", p.C_GD);
  f.number("C_Kaf", p.C_Kaf);
  f.number("m", p.m);
  f.number("p_A", p.p_A);
}

template <class F, class M>
void describe_concrete(F& f, M& p) {
  f.number("E_28", p.E_28);
  f.number("nu_skeleton", p.nu);
  f.number("f_c28", p.f_c28);
  f.number("f_t28", p.f_t28);
  f.number("G_c28", p.G_c28);
  f.number("G_t28", p.G_t28);
  f.number("phi_max", p.phi_max);
  f.number("dilatancy", p.psi);
  f.number("f_c0n", p.f_c0n);
  f.number("f_cfn", p.f_cfn);
  f.number("f_cun", p.f_cun);
  f.number("f_tun", p.f_tun);
  f.number("eps_cp_1h", p.eps_cp_1h);
  f.number("eps_cp_8h", p.eps_cp_8h);
  f.number("eps_cp_24h", p.eps_cp_24h);
  f.number("a", p.a);
  f.number("t_hydr", p.t_hydr);
  f.number("E_ratio", p.E_ratio);
  f.number("f_c_ratio", p.f_c_ratio);
  f.number("phi_cr", p.phi_cr);
  f.number("t50_cr", p.t50_cr);
  f.number("eps_shr", p.eps_shr);
  f.number("t50_shr", p.t50_shr);
  f.number("gamma_fc", p.gamma_fc);
  f.number("gamma_ft", p.gamma_ft);
  f.number("initial_age", p.initial_age);
  f.optional("L_eq", p.L_eq);
  f.choice("resistance", p.strength, kStrengths);
}

template <class F, class M>
void describe_hydraulic(F& f, M& h) {
  f.choice("type", h.kind, kRetentions);
  f.number("S_sat", h.S_sat);
  if (h.kind == Retention::Saturated) return;
  f.number("S_res", h.S_res);
  if (h.kind == Retention::VanGenuchten) {
    f.number("g_a", h.g_a);
    f.number("g_n", h.g_n);
    f.number("g_l", h.g_l);
  } else if (h.kind == Retention::LinearisedVanGenuchten) {
    f.number("h_ps", h.h_ps);
    f.number("h_pk", h.h_pk);
  } else if (h.kind == Retention::Gardner) {
    f.number("alpha_G", h.alpha_G);
  } else {
    f.numbers("psi", h.table_psi);
    f.numbers("S", h.table_S);
    f.numbers("k_rel", h.table_k_rel);
  }
}

template <class F, class M>
void describe_flow(F& f, M& m) {
  f.number("k_x", m.k_x);
  f.number("k_y", m.k_y);
  f.number("porosity", m.porosity);
  f.optional("c_k", m.c_k);
  f.group("modele_hydraulique", [&](F& g) { describe_hydraulic(g, m.hydraulic); });
}

template <class F, class M>
void describe_freezing(F& f, M& c) {
  f.choice("type", c.kind, kFreezings);
  f.number("Omega", c.impedance);
  if (c.kind == Freezing::Table) {
    f.numbers("T", c.temperatures);
    f.numbers("S_u", c.fractions);
    return;
  }
  f.number("T_f", c.freezing_temperature);
  f.number("w", c.width);
  f.number("S_u_res", c.residual);
}

template <class F, class M>
void describe_thermal(F& f, M& t) {
  f.number("rho_s", t.density);
  f.number("c_s", t.specific_heat);
  f.number("lambda_x", t.conductivity_x);
  f.number("lambda_y", t.conductivity_y);
  f.number("alpha_x", t.expansion_x);
  f.number("alpha_y", t.expansion_y);
  f.number("alpha_z", t.expansion_z);
  f.optional_group("gel", t.freezing, [](F& g, auto& c) { describe_freezing(g, c); });
}

template <class F, class M>
void describe_creep_mechanism(F& f, M& m) {
  f.required("A", m.A);
  f.required("n", m.n);
  f.required("sigma_ref", m.sigma_ref);
  f.number("Q", m.Q);
  f.number("seuil", m.threshold);
}

template <class F, class M>
void describe_rock_creep(F& f, M& c) {
  f.number("temperature", c.temperature);
  f.group("mecanisme", [&](F& g) { describe_creep_mechanism(g, c.first); });
  f.optional_group("second_mecanisme", c.second, [](F& g, auto& m) { describe_creep_mechanism(g, m); });
}

template <class F, class M>
void describe_swelling(F& f, M& s) {
  f.required("k_q", s.k_q);
  f.required("sigma_q0", s.sigma_q0);
  f.number("A_0", s.A_0);
  f.number("A_el", s.A_el);
  f.number("A_pl", s.A_pl);
  f.number("sigma_min", s.sigma_min);
}

template <class F, class M>
void describe_kelvin_unit(F& f, M& u) {
  f.required("G", u.G);
  f.required("eta", u.eta);
  f.optional("K", u.K);
}

constexpr Name<UserConvention> kConventions[] = {{"grain", UserConvention::Grain}, {"plaxis", UserConvention::Plaxis}};

template <class F, class M>
void describe_user_model(F& f, M& u) {
  f.text("bibliotheque", u.library);
  f.choice("convention", u.convention, kConventions);
  double number = u.number;
  f.number("modele", number);
  if constexpr (F::reading) {
    require(number >= 1 && number <= std::numeric_limits<int>::max() && number == std::floor(number),
            "matériau : le numéro du modèle d'une bibliothèque doit être un entier positif");
    u.number = static_cast<int>(number);
  }
  f.numbers("parametres", u.parameters);
}

template <class F, class M>
void describe_rayleigh(F& f, M& m) {
  f.number("rayleigh_alpha", m.rayleigh.alpha);
  f.number("rayleigh_beta", m.rayleigh.beta);
}

template <class F, class M>
void describe_model(F& f, M& m) {
  switch (m.model) {
    case Model::MohrCoulomb: break;
    case Model::LinearElastic:
      f.optional_group("anisotropie", m.anisotropy, [](F& g, auto& a) { describe_anisotropy(g, a); });
      break;
    case Model::HardeningSoil: f.group("hardening_soil", [&](F& g) { describe_hardening(g, m.hardening); }); break;
    case Model::SoftSoil: f.group("soft_soil", [&](F& g) { describe_soft_soil(g, m.soft_soil); }); break;
    case Model::ModifiedCamClay: f.group("cam_clay_modifie", [&](F& g) { describe_cam_clay(g, m.modified_cam_clay); }); break;
    case Model::HoekBrown: f.group("hoek_brown", [&](F& g) { describe_hoek_brown(g, m.hoek_brown); }); break;
    case Model::JointedRock:
      f.group("roche_a_joints", [&](F& g) { describe_transverse(g, m.jointed_rock.rock); });
      f.list("joints", m.jointed_rock.joints, [](F& g, auto& j) { describe_joint(g, j); });
      f.optional_group("matrice", m.jointed_rock.matrix, [](F& g, auto& r) { describe_joint_strength(g, r); });
      break;
    case Model::NgiAdp: f.group("ngi_adp", [&](F& g) { describe_ngi_adp(g, m.ngi_adp); }); break;
    case Model::SekiguchiOhta: f.group("sekiguchi_ohta", [&](F& g) { describe_sekiguchi_ohta(g, m.sekiguchi_ohta); }); break;
    case Model::Pm4Sand: f.group("pm4sand", [&](F& g) { describe_pm4sand(g, m.pm4sand); }); break;
    case Model::NorSand: f.group("norsand", [&](F& g) { describe_norsand(g, m.norsand); }); break;
    case Model::Ubc3dPlm: f.group("ubc3d_plm", [&](F& g) { describe_ubc3d(g, m.ubc3d); }); break;
    case Model::Pm4Silt: f.group("pm4silt", [&](F& g) { describe_pm4silt(g, m.pm4silt); }); break;
    case Model::Concrete: f.group("concrete", [&](F& g) { describe_concrete(g, m.concrete); }); break;
    case Model::Casm: f.group("casm", [&](F& g) { describe_casm(g, m.casm); }); break;
    case Model::Barcelona: f.group("barcelone", [&](F& g) { describe_barcelona(g, m.barcelona); }); break;
    case Model::SanisandMs: f.group("sanisand_ms", [&](F& g) { describe_sanisand_ms(g, m.sanisand_ms); }); break;
    case Model::Hypoplastic: f.group("hypoplastique", [&](F& g) { describe_hypoplastic(g, m.hypoplastic); }); break;
    case Model::UserDefined: f.group("loi_utilisateur", [&](F& g) { describe_user_model(g, m.user); }); break;
  }
}

template <class F, class M>
void describe_soil(F& f, M& m) {
  f.text("name", m.name);
  f.choice("model", m.model, kModels);
  f.required("gamma_unsat", m.gamma_unsat);
  f.required("gamma_sat", m.gamma_sat);
  f.required("E", m.E);
  f.required("nu", m.nu);
  f.number("c", m.c);
  f.number("phi", m.phi);
  f.number("psi", m.psi);
  f.number("tensile_strength", m.tensile_strength);
  f.optional("K0", m.K0);
  f.choice("drainage", m.drainage, kDrainages);
  f.number("nu_u", m.nu_u);
  f.number("E_u", m.E_u);
  f.number("c_inc", m.c_inc);
  f.number("y_ref", m.y_ref);
  f.number("OCR", m.OCR);
  f.number("POP", m.POP);
  f.optional("K0_z", m.K0_z);
  f.number("E_inc", m.E_inc);
  f.optional("skempton_B", m.skempton_B);
  describe_model(f, m);
  f.optional_group("shansep", m.shansep, [](F& g, auto& s) {
    g.number("shansep_S", s.S);
    g.number("shansep_m", s.m);
    g.number("shansep_s_u_min", s.s_u_min);
  });
  f.group("ecoulement", [&](F& g) { describe_flow(g, m); });
  describe_rayleigh(f, m);
  f.optional_group("thermique", m.thermal, [](F& g, auto& t) { describe_thermal(g, t); });
  f.optional_group("fluage_roche", m.rock_creep, [](F& g, auto& c) { describe_rock_creep(g, c); });
  f.optional_group("gonflement", m.swelling, [](F& g, auto& s) { describe_swelling(g, s); });
  f.optional_group("viscoelasticite", m.viscoelasticity, [](F& g, auto& v) {
    g.list("elements_kelvin", v.units, [](F& h, auto& u) { describe_kelvin_unit(h, u); });
  });
}

constexpr Name<PlateInteraction> kInteractions[] = {{"losange", PlateInteraction::Diamond}, {"ellipse", PlateInteraction::Ellipse}};
using Behaviour = EmbeddedBeamMaterial::Behaviour;
constexpr Name<Behaviour> kBehaviours[] = {{"pieu", Behaviour::Pile}, {"scellement", Behaviour::GroutBody}, {"cable", Behaviour::Cable}};
using Skin = EmbeddedBeamMaterial::Skin;
constexpr Name<Skin> kSkins[] = {{"lineaire", Skin::HeadToFoot}, {"table", Skin::Table}, {"sol", Skin::SoilStrength}, {"adherence", Skin::Bond}};

template <class F, class M>
void describe_plate(F& f, M& m) {
  f.text("name", m.name);
  f.required("EA", m.EA);
  f.required("EI", m.EI);
  f.number("nu", m.nu);
  f.number("w", m.w);
  f.flag("elastoplastic", m.elastoplastic);
  f.limit("Np_c", m.Np_c);
  f.limit("Np_t", m.Np_t);
  f.limit("Mp", m.Mp);
  f.choice("interaction", m.interaction, kInteractions);
  f.optional("EA2", m.EA2);
  f.number("dilatation", m.expansion);
  f.optional("d_T", m.thermal_thickness);
  describe_rayleigh(f, m);
}

template <class F, class M>
void describe_geogrid(F& f, M& m) {
  f.text("name", m.name);
  f.required("EA", m.EA);
  f.limit("Np", m.Np);
  f.number("dilatation", m.expansion);
}

template <class F, class M>
void describe_anchor(F& f, M& m) {
  f.text("name", m.name);
  f.required("EA", m.EA);
  f.required("spacing", m.spacing);
  f.limit("F_max_t", m.F_max_t);
  f.limit("F_max_c", m.F_max_c);
  f.optional("F_res_t", m.F_res_t);
  f.optional("F_res_c", m.F_res_c);
  f.number("dilatation", m.expansion);
  std::vector<double> elongations, forces;
  for (const auto& [dL, force] : m.table) elongations.push_back(dL), forces.push_back(force);
  if (F::reading || !m.table.empty()) f.numbers("allongements", elongations), f.numbers("forces", forces);
  if constexpr (F::reading) {
    require(elongations.size() == forces.size(), "matériau : la loi F(ΔL) n'a pas autant de forces que d'allongements");
    m.table.clear();
    for (std::size_t k = 0; k < forces.size(); ++k) m.table.emplace_back(elongations[k], forces[k]);
  }
}

template <class F, class M>
void describe_embedded_beam(F& f, M& m) {
  f.text("name", m.name);
  f.choice("comportement", m.behaviour, kBehaviours);
  f.required("E", m.E);
  f.required("A", m.A);
  f.required("I", m.I);
  f.required("D", m.D);
  f.number("nu", m.nu);
  f.number("gamma", m.gamma);
  f.required("spacing", m.spacing);
  f.limit("T_max_head", m.T_max_head);
  f.limit("T_max_foot", m.T_max_foot);
  f.limit("F_max", m.F_max);
  f.optional("R_S", m.R_S);
  f.optional("R_N", m.R_N);
  f.optional("K_F", m.K_F);
  f.number("dilatation", m.expansion);
  describe_rayleigh(f, m);
  if (F::reading || m.skin != Skin::HeadToFoot) f.choice("frottement", m.skin, kSkins);
  std::vector<double> distances, resistances;
  for (const auto& [s, T] : m.T_max_table) distances.push_back(s), resistances.push_back(T);
  if (F::reading || !m.T_max_table.empty()) f.numbers("distances", distances), f.numbers("T_max_table", resistances);
  if constexpr (F::reading) {
    require(distances.size() == resistances.size(), "matériau : la table T_max(s) n'a pas autant de résistances que de distances");
    m.T_max_table.clear();
    for (std::size_t k = 0; k < distances.size(); ++k) m.T_max_table.emplace_back(distances[k], resistances[k]);
  }
  if (F::reading || m.R_inter != 1) f.number("R_inter", m.R_inter);
  f.number("c_adherence", m.c_bond);
  f.number("phi_adherence", m.phi_bond);
  f.limit("N_max_t", m.N_max_t);
  f.limit("N_max_c", m.N_max_c);
}

template <class F, class M>
void describe(F& f, M& m) {
  using Material = std::remove_const_t<M>;
  if constexpr (std::is_same_v<Material, SoilMaterial>) describe_soil(f, m);
  else if constexpr (std::is_same_v<Material, PlateMaterial>) describe_plate(f, m);
  else if constexpr (std::is_same_v<Material, GeogridMaterial>) describe_geogrid(f, m);
  else if constexpr (std::is_same_v<Material, AnchorMaterial>) describe_anchor(f, m);
  else describe_embedded_beam(f, m);
}

template <class M>
Value written(const M& m) {
  Writer w;
  describe(w, m);
  return w.object();
}

template <class M>
std::vector<std::string> read_into(const Value& o, M& m) {
  std::vector<std::string> unknown;
  Reader r(o, "", unknown);
  describe(r, m);
  r.finish();
  return unknown;
}

}

Value material_json(const SoilMaterial& m) { return written(m); }
Value material_json(const PlateMaterial& m) { return written(m); }
Value material_json(const GeogridMaterial& m) { return written(m); }
Value material_json(const AnchorMaterial& m) { return written(m); }
Value material_json(const EmbeddedBeamMaterial& m) { return written(m); }

std::vector<std::string> read_material(const Value& o, SoilMaterial& m) { return read_into(o, m); }
std::vector<std::string> read_material(const Value& o, PlateMaterial& m) { return read_into(o, m); }
std::vector<std::string> read_material(const Value& o, GeogridMaterial& m) { return read_into(o, m); }
std::vector<std::string> read_material(const Value& o, AnchorMaterial& m) { return read_into(o, m); }
std::vector<std::string> read_material(const Value& o, EmbeddedBeamMaterial& m) { return read_into(o, m); }

}
