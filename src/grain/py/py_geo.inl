namespace geo_py {

using grain::geo::Point2;

class StrictDict {
 public:
  StrictDict(const py::dict& d, std::string what) : d_(d), what_(std::move(what)) {}
  template <class T>
  T get(const char* key) {
    if (!d_.contains(key)) throw py::value_error(what_ + ": missing key '" + key + "'");
    used_.insert(key);
    return d_[key].cast<T>();
  }
  bool has(const char* key) const { return d_.contains(key) && !d_[key].is_none(); }
  void done() const {
    for (const auto& kv : d_) {
      const std::string k = kv.first.cast<std::string>();
      if (!used_.count(k)) throw py::value_error(what_ + ": unknown key '" + k + "'");
    }
  }
  void skip(const char* key) { used_.insert(key); }

 private:
  py::dict d_;
  std::string what_;
  std::set<std::string> used_;
};

std::vector<Point2> points_of(const std::vector<std::pair<double, double>>& v) {
  std::vector<Point2> out;
  for (const auto& [x, y] : v) out.push_back({x, y});
  return out;
}

grain::geo::SoilMaterial::Drainage drainage_of(const std::string& name) {
  using D = grain::geo::SoilMaterial::Drainage;
  const std::pair<const char*, D> kinds[] = {{"drained", D::Drained},
                                             {"undrained_a", D::UndrainedA},
                                             {"undrained_b", D::UndrainedB},
                                             {"undrained_c", D::UndrainedC},
                                             {"non_porous", D::NonPorous}};
  for (const auto& [n, value] : kinds)
    if (name == n) return value;
  throw py::value_error("material: drainage 'drained', 'undrained_a', 'undrained_b', 'undrained_c' or 'non_porous', got '" +
                        name + "'");
}

std::optional<double> optional_of(const py::handle& h);
grain::geo::HydraulicModel hydraulic_of(const py::dict& d);
void flow_conditions_into(StrictDict& s, std::vector<grain::geo::FlowBoundary>& boundaries,
                          std::vector<grain::geo::FlowWell>& wells, std::vector<grain::geo::FlowInterface>& interfaces);

grain::geo::TransverseIsotropy transverse_isotropy_of(StrictDict& h) {
  grain::geo::TransverseIsotropy t;
  t.E1 = h.get<double>("E1");
  t.nu1 = h.get<double>("nu1");
  t.E2 = h.get<double>("E2");
  t.nu2 = h.get<double>("nu2");
  t.G2 = h.get<double>("G2");
  return t;
}

grain::geo::SoilMaterial::Anisotropy anisotropy_of(const py::dict& d) {
  StrictDict h(d, "material anisotropy");
  grain::geo::SoilMaterial::Anisotropy a;
  const std::string law = h.get<std::string>("law");
  a.dip = h.get<double>("dip");
  if (law == "transverse_isotropy") {
    a.law = transverse_isotropy_of(h);
  } else if (law == "orthotropy") {
    grain::geo::Orthotropy o;
    o.E1 = h.get<double>("E1");
    o.E2 = h.get<double>("E2");
    o.E3 = h.get<double>("E3");
    o.nu12 = h.get<double>("nu12");
    o.nu13 = h.get<double>("nu13");
    o.nu23 = h.get<double>("nu23");
    o.G12 = h.get<double>("G12");
    a.law = o;
  } else {
    throw py::value_error("material anisotropy: law 'transverse_isotropy' or 'orthotropy', got '" + law + "'");
  }
  h.done();
  return a;
}

grain::geo::SoilMaterial::NgiAdp ngi_adp_of(const py::dict& d) {
  StrictDict h(d, "material ngi_adp");
  grain::geo::SoilMaterial::NgiAdp a;
  a.shear_modulus_ratio = h.get<double>("shear_modulus_ratio");
  a.gamma_f_compression = h.get<double>("failure_strain_compression");
  a.gamma_f_extension = h.get<double>("failure_strain_extension");
  a.gamma_f_simple_shear = h.get<double>("failure_strain_simple_shear");
  a.passive_ratio = h.get<double>("passive_ratio");
  a.simple_shear_ratio = h.get<double>("simple_shear_ratio");
  a.compression_ratio = h.get<double>("compression_ratio");
  a.mobilisation = h.get<double>("mobilisation");
  h.done();
  return a;
}

grain::geo::SoilMaterial::SekiguchiOhta sekiguchi_ohta_of(const py::dict& d) {
  StrictDict h(d, "material sekiguchi_ohta");
  grain::geo::SoilMaterial::SekiguchiOhta s;
  s.lambda_star = h.get<double>("lambda_star");
  s.kappa_star = h.get<double>("kappa_star");
  s.M = h.get<double>("M");
  s.nu_ur = h.get<double>("nu_ur");
  s.K0_nc = optional_of(h.get<py::object>("K0_nc"));
  const py::object viscosity = h.get<py::object>("viscosity");
  if (!viscosity.is_none()) {
    StrictDict v(viscosity.cast<py::dict>(), "material sekiguchi_ohta viscosity");
    s.viscosity = {v.get<double>("alpha_star"), v.get<double>("reference_rate")};
    v.done();
  }
  h.done();
  return s;
}

std::vector<std::pair<const char*, double*>> pm4sand_numbers(grain::geo::Pm4SandParameters& p) {
  return {{"D_R", &p.D_R}, {"G_0", &p.G_0}, {"h_p0", &p.h_p0}, {"p_A", &p.p_A}, {"e_max", &p.e_max}, {"e_min", &p.e_min},
          {"n_b", &p.n_b}, {"n_d", &p.n_d}, {"c_z", &p.c_z}, {"phi_cv", &p.phi_cv}, {"nu", &p.nu}, {"C_GD", &p.C_GD},
          {"Q", &p.Q}, {"R", &p.R}, {"m", &p.m}, {"C_D", &p.C_D}};
}
std::vector<std::pair<const char*, std::optional<double>*>> pm4sand_options(grain::geo::Pm4SandParameters& p) {
  return {{"h_0", &p.h_0}, {"A_d0", &p.A_d0}, {"z_max", &p.z_max}, {"C_eps", &p.C_eps}, {"C_DR", &p.C_DR}, {"C_Kaf", &p.C_Kaf}};
}
grain::geo::Pm4SandParameters pm4sand_of(const py::dict& d) {
  StrictDict h(d, "material pm4sand");
  grain::geo::Pm4SandParameters p;
  for (const auto& [name, field] : pm4sand_numbers(p)) *field = h.get<double>(name);
  for (const auto& [name, field] : pm4sand_options(p)) *field = optional_of(h.get<py::object>(name));
  h.done();
  return p;
}
py::dict pm4sand_dict(grain::geo::Pm4SandParameters p) {
  py::dict d;
  for (const auto& [name, field] : pm4sand_numbers(p)) d[name] = *field;
  for (const auto& [name, field] : pm4sand_options(p)) d[name] = *field;
  return d;
}

std::vector<std::pair<const char*, double*>> pm4silt_numbers(grain::geo::Pm4SiltParameters& p) {
  return {{"G_0", &p.G_0}, {"h_p0", &p.h_p0}, {"F_su", &p.F_su}, {"p_A", &p.p_A}, {"n_G", &p.n_G}, {"h_0", &p.h_0},
          {"e_0", &p.e_0}, {"lambda", &p.lambda}, {"phi_cv", &p.phi_cv}, {"n_b_wet", &p.n_b_wet}, {"n_b_dry", &p.n_b_dry},
          {"n_d", &p.n_d}, {"A_d0", &p.A_d0}, {"c_z", &p.c_z}, {"C_GD", &p.C_GD}, {"C_Kaf", &p.C_Kaf}, {"nu", &p.nu}, {"m", &p.m}};
}
std::vector<std::pair<const char*, std::optional<double>*>> pm4silt_options(grain::geo::Pm4SiltParameters& p) {
  return {{"s_u", &p.s_u}, {"s_u_ratio", &p.s_u_ratio}, {"r_u_max", &p.r_u_max}, {"z_max", &p.z_max}, {"C_eps", &p.C_eps}};
}
grain::geo::Pm4SiltParameters pm4silt_of(const py::dict& d) {
  StrictDict h(d, "material pm4silt");
  grain::geo::Pm4SiltParameters p;
  for (const auto& [name, field] : pm4silt_numbers(p)) *field = h.get<double>(name);
  for (const auto& [name, field] : pm4silt_options(p)) *field = optional_of(h.get<py::object>(name));
  h.done();
  return p;
}

std::vector<std::pair<const char*, double*>> norsand_numbers(grain::geo::NorSandParameters& p) {
  return {{"Gamma", &p.Gamma}, {"lambda", &p.lambda}, {"M_tc", &p.M_tc}, {"N", &p.N}, {"chi_tc", &p.chi_tc},
          {"H_0", &p.H_0}, {"H_psi", &p.H_psi}, {"G_ref", &p.G_ref}, {"p_ref", &p.p_ref}, {"n_G", &p.n_G},
          {"nu", &p.nu}, {"psi_0", &p.psi_0}, {"R", &p.R}};
}
grain::geo::NorSandParameters norsand_of(const py::dict& d) {
  StrictDict h(d, "material norsand");
  grain::geo::NorSandParameters p;
  for (const auto& [name, field] : norsand_numbers(p)) *field = h.get<double>(name);
  p.cap_softening = h.get<bool>("cap_softening");
  h.done();
  return p;
}

grain::geo::SanisandMsParameters sanisand_ms_of(const py::dict& d) {
  StrictDict h(d, "material sanisand_ms");
  grain::geo::SanisandMsParameters p;
  const std::pair<const char*, double*> numbers[] = {
      {"G_0", &p.G_0}, {"nu", &p.nu}, {"M", &p.M}, {"c", &p.c}, {"lambda_c", &p.lambda_c}, {"e_0", &p.e_0},
      {"xi", &p.xi}, {"m", &p.m}, {"h_0", &p.h_0}, {"c_h", &p.c_h}, {"n_b", &p.n_b}, {"A_0", &p.A_0},
      {"n_d", &p.n_d}, {"mu_0", &p.mu_0}, {"zeta", &p.zeta}, {"beta", &p.beta}, {"e_in", &p.e_in}, {"p_atm", &p.p_atm}};
  for (const auto& [name, field] : numbers) *field = h.get<double>(name);
  h.done();
  return p;
}

grain::geo::SoilMaterial::Casm casm_of(const py::dict& d) {
  using P = grain::geo::CasmParameters;
  StrictDict c(d, "material casm");
  grain::geo::SoilMaterial::Casm out;
  P& p = out.law;
  p.lambda = c.get<double>("lambda");
  p.kappa = c.get<double>("kappa");
  p.nu = c.get<double>("nu");
  p.M = c.get<double>("M");
  p.n = c.get<double>("n");
  p.r = c.get<double>("r");
  p.M_e = optional_of(c.get<py::object>("M_e"));
  const auto dilatancy = c.get<std::string>("dilatancy");
  if (dilatancy != "rowe" && dilatancy != "yu") throw py::value_error("casm: dilatancy 'rowe' or 'yu', got '" + dilatancy + "'");
  p.dilatancy = dilatancy == "yu" ? P::Dilatancy::Yu : P::Dilatancy::Rowe;
  p.m = optional_of(c.get<py::object>("m"));
  out.e_0 = c.get<double>("e_0");
  out.Gamma = optional_of(c.get<py::object>("Gamma"));
  c.done();
  return out;
}

grain::geo::SoilMaterial::Barcelona barcelona_of(const py::dict& d) {
  using P = grain::geo::BarcelonaParameters;
  StrictDict b(d, "material barcelona");
  grain::geo::SoilMaterial::Barcelona out;
  P& p = out.law;
  const auto stress = b.get<std::string>("stress");
  if (stress != "bishop" && stress != "net") throw py::value_error("barcelona: stress 'bishop' or 'net', got '" + stress + "'");
  p.stress = stress == "net" ? P::Stress::Net : P::Stress::Bishop;
  for (const auto& [name, field] : std::initializer_list<std::pair<const char*, double*>>{
           {"lambda_0", &p.lambda_0}, {"kappa", &p.kappa}, {"G", &p.G}, {"nu", &p.nu}, {"M", &p.M}, {"r", &p.r}, {"beta", &p.beta},
           {"p_c", &p.p_c}, {"k", &p.k}, {"kappa_s", &p.kappa_s}, {"p_atm", &p.p_atm}, {"e_0", &out.e_0}})
    *field = b.get<double>(name);
  p.alpha = optional_of(b.get<py::object>("alpha"));
  out.p_0_star = optional_of(b.get<py::object>("p_0_star"));
  if (const py::object si = b.get<py::object>("suction_increase"); !si.is_none()) {
    StrictDict g(si.cast<py::dict>(), "material barcelona suction_increase");
    p.suction_increase = {g.get<double>("lambda_s"), g.get<double>("s_0")};
    g.done();
  }
  b.done();
  return out;
}

grain::geo::HypoplasticParameters hypoplastic_of(const py::dict& d) {
  using P = grain::geo::HypoplasticParameters;
  StrictDict h(d, "material hypoplastic");
  P p;
  for (const auto& [name, field] : std::initializer_list<std::pair<const char*, double*>>{
           {"phi_c", &p.phi_c}, {"h_s", &p.h_s}, {"n", &p.n}, {"e_d0", &p.e_d0}, {"e_c0", &p.e_c0}, {"e_i0", &p.e_i0},
           {"alpha", &p.alpha}, {"beta", &p.beta}, {"e_0", &p.e_0}, {"p_t", &p.p_t}})
    *field = h.get<double>(name);
  const auto given = h.get<std::string>("e_0_given");
  if (given != "zero_pressure" && given != "in_place")
    throw py::value_error("hypoplastic: e_0_given 'zero_pressure' or 'in_place', got '" + given + "'");
  p.e_0_given = given == "in_place" ? P::VoidRatio::InPlace : P::VoidRatio::AtZeroPressure;
  const auto mobilised = h.get<std::string>("mobilised");
  if (mobilised != "none" && mobilised != "isotropic" && mobilised != "vertical")
    throw py::value_error("hypoplastic: mobilised 'none', 'isotropic' or 'vertical', got '" + mobilised + "'");
  p.mobilised = mobilised == "isotropic"  ? P::Mobilisation::Isotropic
                : mobilised == "vertical" ? P::Mobilisation::Vertical
                                          : P::Mobilisation::None;
  if (const py::object ig = h.get<py::object>("intergranular"); !ig.is_none()) {
    StrictDict g(ig.cast<py::dict>(), "material hypoplastic intergranular");
    p.intergranular = {g.get<double>("R"), g.get<double>("m_R"), g.get<double>("m_T"), g.get<double>("beta_R"), g.get<double>("chi")};
    g.done();
  }
  if (const py::object clay = h.get<py::object>("clay"); !clay.is_none()) {
    StrictDict c(clay.cast<py::dict>(), "material hypoplastic clay");
    p.clay = {c.get<double>("lambda"), c.get<double>("kappa"), c.get<double>("N"), c.get<double>("r"), c.get<std::optional<double>>("ocr")};
    c.done();
  }
  h.done();
  return p;
}

std::vector<std::pair<const char*, double*>> ubc3d_numbers(grain::geo::Ubc3dParameters& p) {
  return {{"K_G", &p.K_G}, {"K_B", &p.K_B}, {"K_Gp", &p.K_Gp}, {"m_e", &p.m_e}, {"n_e", &p.n_e}, {"n_p", &p.n_p},
          {"phi_cv", &p.phi_cv}, {"phi_p", &p.phi_p}, {"c", &p.c}, {"R_f", &p.R_f}, {"p_A", &p.p_A}, {"N1_60", &p.N1_60},
          {"f_dens", &p.f_dens}, {"f_Epost", &p.f_Epost}};
}
grain::geo::Ubc3dParameters ubc3d_of(const py::dict& d) {
  StrictDict h(d, "material ubc3d");
  grain::geo::Ubc3dParameters p;
  for (const auto& [name, field] : ubc3d_numbers(p)) *field = h.get<double>(name);
  h.done();
  return p;
}
py::dict ubc3d_dict(grain::geo::Ubc3dParameters p) {
  py::dict d;
  for (const auto& [name, field] : ubc3d_numbers(p)) d[name] = *field;
  return d;
}

grain::geo::Shansep shansep_of(const py::dict& d) {
  StrictDict h(d, "material shansep");
  grain::geo::Shansep s;
  s.S = h.get<double>("S");
  s.m = h.get<double>("m");
  s.s_u_min = h.get<double>("minimum_strength");
  h.done();
  return s;
}

grain::geo::CreepMechanism creep_mechanism_of(const py::dict& d) {
  StrictDict h(d, "material rock_creep mechanism");
  grain::geo::CreepMechanism m;
  m.A = h.get<double>("A");
  m.n = h.get<double>("n");
  m.sigma_ref = h.get<double>("sigma_ref");
  m.Q = h.get<double>("Q");
  m.threshold = h.get<double>("threshold");
  h.done();
  return m;
}
grain::geo::UserConvention user_convention_of(const std::string& name) {
  if (name == "grain") return grain::geo::UserConvention::Grain;
  if (name == "plaxis") return grain::geo::UserConvention::Plaxis;
  throw py::value_error("user_model: convention 'grain' or 'plaxis', got '" + name + "'");
}

grain::geo::UserModel user_model_of(const py::dict& d) {
  StrictDict h(d, "material user_model");
  grain::geo::UserModel u;
  u.library = h.get<std::string>("library");
  u.convention = user_convention_of(h.get<std::string>("convention"));
  u.number = h.get<int>("number");
  u.parameters = h.get<std::vector<double>>("parameters");
  h.done();
  return u;
}

grain::geo::RockCreep rock_creep_of(const py::dict& d) {
  StrictDict h(d, "material rock_creep");
  grain::geo::RockCreep c;
  c.first = creep_mechanism_of(h.get<py::dict>("first"));
  if (const py::object second = h.get<py::object>("second"); !second.is_none()) c.second = creep_mechanism_of(second.cast<py::dict>());
  c.temperature = h.get<double>("temperature");
  h.done();
  return c;
}

grain::geo::HoekBrownSoftening rock_softening_of(const py::dict& d) {
  StrictDict h(d, "material hoek_brown softening");
  grain::geo::HoekBrownSoftening q;
  q.eta_r = h.get<double>("eta_r");
  q.GSI = h.get<std::optional<double>>("GSI");
  if (const py::object strength = h.get<py::object>("strength"); !strength.is_none()) {
    StrictDict r(strength.cast<py::dict>(), "material hoek_brown softening strength");
    q.strength = {r.get<double>("m_b"), r.get<double>("s"), r.get<double>("a")};
    r.done();
  }
  q.psi_max = h.get<std::optional<double>>("psi_max");
  q.length = h.get<std::optional<double>>("length");
  h.done();
  return q;
}

grain::geo::Viscoelasticity viscoelasticity_of(const py::list& units) {
  grain::geo::Viscoelasticity v;
  for (const py::handle& unit : units) {
    StrictDict h(unit.cast<py::dict>(), "material viscoelasticity");
    v.units.push_back({h.get<double>("G"), h.get<double>("eta"), h.get<std::optional<double>>("K")});
    h.done();
  }
  return v;
}

grain::geo::Swelling swelling_of(const py::dict& d) {
  StrictDict h(d, "material swelling");
  grain::geo::Swelling s;
  s.k_q = h.get<double>("k_q");
  s.sigma_q0 = h.get<double>("sigma_q0");
  s.A_0 = h.get<double>("A_0");
  s.A_el = h.get<double>("A_el");
  s.A_pl = h.get<double>("A_pl");
  s.sigma_min = h.get<double>("sigma_min");
  h.done();
  return s;
}

grain::geo::SoilMaterial::JointedRock jointed_rock_of(const py::dict& d) {
  StrictDict h(d, "material jointed_rock");
  grain::geo::SoilMaterial::JointedRock r;
  StrictDict rock(h.get<py::dict>("rock"), "material jointed_rock rock");
  r.rock = transverse_isotropy_of(rock);
  rock.done();
  const auto read_strength = [](StrictDict& j, auto& out) {
    out.c = j.get<double>("c");
    out.phi = j.get<double>("phi");
    out.psi = j.get<double>("psi");
    out.tensile_strength = j.get<std::optional<double>>("tensile_strength");
  };
  for (const py::dict& joint : h.get<std::vector<py::dict>>("joints")) {
    StrictDict j(joint, "material jointed_rock joint");
    grain::geo::SoilMaterial::JointedRock::Joint out;
    out.dip = j.get<double>("dip");
    read_strength(j, out);
    j.done();
    r.joints.push_back(out);
  }
  if (const py::object matrix = h.get<py::object>("matrix"); !matrix.is_none()) {
    StrictDict m(matrix.cast<py::dict>(), "material jointed_rock matrix");
    read_strength(m, r.matrix.emplace());
    m.done();
  }
  h.done();
  return r;
}

grain::geo::ConcreteParameters concrete_of(const py::dict& d) {
  StrictDict h(d, "material concrete");
  grain::geo::ConcreteParameters p;
  const std::pair<const char*, double*> numbers[] = {
      {"E_28", &p.E_28}, {"nu", &p.nu}, {"f_c28", &p.f_c28}, {"f_t28", &p.f_t28}, {"f_c0n", &p.f_c0n}, {"f_cfn", &p.f_cfn},
      {"f_cun", &p.f_cun}, {"f_tun", &p.f_tun}, {"G_c28", &p.G_c28}, {"G_t28", &p.G_t28}, {"phi_max", &p.phi_max},
      {"psi", &p.psi}, {"a", &p.a}, {"eps_cp_1h", &p.eps_cp_1h}, {"eps_cp_8h", &p.eps_cp_8h}, {"eps_cp_24h", &p.eps_cp_24h},
      {"t_hydr", &p.t_hydr}, {"E_ratio", &p.E_ratio}, {"f_c_ratio", &p.f_c_ratio}, {"phi_cr", &p.phi_cr},
      {"t50_cr", &p.t50_cr}, {"eps_shr", &p.eps_shr}, {"t50_shr", &p.t50_shr}, {"gamma_fc", &p.gamma_fc},
      {"gamma_ft", &p.gamma_ft}, {"initial_age", &p.initial_age}};
  for (const auto& [name, field] : numbers) *field = h.get<double>(name);
  p.L_eq = optional_of(h.get<py::object>("L_eq"));
  using Strength = grain::geo::ConcreteParameters::Strength;
  const std::string strength = h.get<std::string>("strength");
  if (strength == "ceb_fip") p.strength = Strength::CebFip;
  else if (strength == "j1") p.strength = Strength::J1;
  else if (strength == "j2") p.strength = Strength::J2;
  else if (strength == "j3") p.strength = Strength::J3;
  else throw py::value_error("material concrete: strength 'ceb_fip', 'j1', 'j2' or 'j3', got '" + strength + "'");
  h.done();
  return p;
}

grain::geo::ThermalMaterial thermal_material_of(const py::dict& d);
grain::geo::WaterProperties pore_water_of(const py::object& o);
grain::geo::IceProperties pore_ice_of(const py::dict& d);
grain::geo::ThermalControl thermal_control_of(const py::dict& d);
py::object thermal_result_dict(const grain::geo::ThermalResult& r);

grain::geo::RayleighDamping rayleigh_of(const std::pair<double, double>& p) { return {p.first, p.second}; }

grain::geo::SoilMaterial material_of(const py::dict& d) {
  StrictDict s(d, "material");
  grain::geo::SoilMaterial m;
  m.name = s.get<std::string>("name");
  const std::string model = s.get<std::string>("model");
  if (model == "mohr_coulomb") m.model = grain::geo::SoilMaterial::Model::MohrCoulomb;
  else if (model == "linear_elastic") m.model = grain::geo::SoilMaterial::Model::LinearElastic;
  else if (model == "hardening_soil") m.model = grain::geo::SoilMaterial::Model::HardeningSoil;
  else if (model == "soft_soil") m.model = grain::geo::SoilMaterial::Model::SoftSoil;
  else if (model == "modified_cam_clay") m.model = grain::geo::SoilMaterial::Model::ModifiedCamClay;
  else if (model == "hoek_brown") m.model = grain::geo::SoilMaterial::Model::HoekBrown;
  else if (model == "jointed_rock") m.model = grain::geo::SoilMaterial::Model::JointedRock;
  else if (model == "ngi_adp") m.model = grain::geo::SoilMaterial::Model::NgiAdp;
  else if (model == "sekiguchi_ohta") m.model = grain::geo::SoilMaterial::Model::SekiguchiOhta;
  else if (model == "pm4sand") m.model = grain::geo::SoilMaterial::Model::Pm4Sand;
  else if (model == "pm4silt") m.model = grain::geo::SoilMaterial::Model::Pm4Silt;
  else if (model == "concrete") m.model = grain::geo::SoilMaterial::Model::Concrete;
  else if (model == "user_defined") m.model = grain::geo::SoilMaterial::Model::UserDefined;
  else if (model == "hypoplastic") m.model = grain::geo::SoilMaterial::Model::Hypoplastic;
  else if (model == "barcelona") m.model = grain::geo::SoilMaterial::Model::Barcelona;
  else if (model == "casm") m.model = grain::geo::SoilMaterial::Model::Casm;
  else if (model == "norsand") m.model = grain::geo::SoilMaterial::Model::NorSand;
  else if (model == "sanisand_ms") m.model = grain::geo::SoilMaterial::Model::SanisandMs;
  else if (model == "ubc3d_plm") m.model = grain::geo::SoilMaterial::Model::Ubc3dPlm;
  else
    throw py::value_error(
        "material: model 'mohr_coulomb', 'hardening_soil', 'soft_soil', 'modified_cam_clay', 'hoek_brown', "
        "'jointed_rock', 'ngi_adp', 'sekiguchi_ohta', 'pm4sand', 'pm4silt', 'norsand', 'ubc3d_plm', 'hypoplastic', 'barcelona', 'casm', 'sanisand_ms', 'concrete' or 'linear_elastic', got '" +
        model + "'");
  m.gamma_unsat = s.get<double>("gamma_unsat");
  m.gamma_sat = s.get<double>("gamma_sat");
  m.E = s.get<double>("E");
  m.nu = s.get<double>("nu");
  m.c = s.get<double>("c");
  m.phi = s.get<double>("phi");
  m.psi = s.get<double>("psi");
  m.tensile_strength = s.get<double>("tensile_strength");
  if (s.has("K0")) m.K0 = s.get<double>("K0");
  else s.skip("K0");
  m.drainage = drainage_of(s.get<std::string>("drainage"));
  m.nu_u = s.get<double>("nu_u");
  m.E_u = s.get<double>("E_u");
  m.c_inc = s.get<double>("c_inc");
  m.y_ref = s.get<double>("y_ref");
  m.OCR = s.get<double>("OCR");
  m.POP = s.get<double>("POP");
  if (s.has("K0_z")) m.K0_z = s.get<double>("K0_z");
  else s.skip("K0_z");
  m.E_inc = s.get<double>("E_inc");
  m.skempton_B = optional_of(s.get<py::object>("skempton_B"));
  m.k_x = s.get<double>("k_x");
  m.k_y = s.get<double>("k_y");
  m.hydraulic = hydraulic_of(s.get<py::dict>("hydraulic"));
  m.porosity = s.get<double>("porosity");
  m.c_k = optional_of(s.get<py::object>("c_k"));
  const py::object hardening = s.get<py::object>("hardening");
  if (!hardening.is_none()) {
    StrictDict h(hardening.cast<py::dict>(), "material hardening");
    grain::geo::SoilMaterial::HardeningSoil& hs = m.hardening;
    hs.E50_ref = h.get<double>("E50_ref");
    hs.Eoed_ref = h.get<double>("Eoed_ref");
    hs.Eur_ref = h.get<double>("Eur_ref");
    hs.m = h.get<double>("m");
    hs.nu_ur = h.get<double>("nu_ur");
    hs.p_ref = h.get<double>("p_ref");
    hs.K0_nc = optional_of(h.get<py::object>("K0_nc"));
    hs.R_f = h.get<double>("R_f");
    hs.e_init = h.get<double>("e_init");
    hs.e_max = h.get<double>("e_max");
    const py::object small = h.get<py::object>("small_strain");
    if (!small.is_none()) {
      StrictDict o(small.cast<py::dict>(), "material hardening small_strain");
      hs.small_strain = {o.get<double>("G0_ref"), o.get<double>("gamma_07")};
      o.done();
    }
    h.done();
  }
  const py::object soft = s.get<py::object>("soft_soil");
  if (!soft.is_none()) {
    StrictDict h(soft.cast<py::dict>(), "material soft_soil");
    grain::geo::SoilMaterial::SoftSoil& ss = m.soft_soil;
    ss.lambda_star = h.get<double>("lambda_star");
    ss.kappa_star = h.get<double>("kappa_star");
    ss.nu_ur = h.get<double>("nu_ur");
    ss.K0_nc = optional_of(h.get<py::object>("K0_nc"));
    const py::object creep = h.get<py::object>("creep");
    if (!creep.is_none()) {
      StrictDict o(creep.cast<py::dict>(), "material soft_soil creep");
      ss.creep = {o.get<double>("mu_star"), o.get<double>("tau")};
      o.done();
    }
    h.done();
  }
  const py::object cam = s.get<py::object>("modified_cam_clay");
  if (!cam.is_none()) {
    StrictDict h(cam.cast<py::dict>(), "material modified_cam_clay");
    grain::geo::SoilMaterial::ModifiedCamClay& cc = m.modified_cam_clay;
    cc.lambda = h.get<double>("lambda");
    cc.kappa = h.get<double>("kappa");
    cc.M = h.get<double>("M");
    cc.e0 = h.get<double>("e0");
    h.done();
  }
  const py::object hb = s.get<py::object>("hoek_brown");
  if (!hb.is_none()) {
    StrictDict h(hb.cast<py::dict>(), "material hoek_brown");
    grain::geo::SoilMaterial::HoekBrown& r = m.hoek_brown;
    r.sigma_ci = h.get<double>("sigma_ci");
    r.m_i = h.get<double>("m_i");
    r.GSI = h.get<double>("GSI");
    r.D = h.get<double>("D");
    r.psi_max = h.get<double>("psi_max");
    r.sigma_psi = h.get<double>("sigma_psi");
    if (const py::object q = h.get<py::object>("softening"); !q.is_none()) r.softening = rock_softening_of(q.cast<py::dict>());
    h.done();
  }
  const py::object an = s.get<py::object>("anisotropy");
  if (!an.is_none()) m.anisotropy = anisotropy_of(an.cast<py::dict>());
  const py::object jr = s.get<py::object>("jointed_rock");
  if (!jr.is_none()) m.jointed_rock = jointed_rock_of(jr.cast<py::dict>());
  const py::object adp = s.get<py::object>("ngi_adp");
  if (!adp.is_none()) m.ngi_adp = ngi_adp_of(adp.cast<py::dict>());
  const py::object so = s.get<py::object>("sekiguchi_ohta");
  if (!so.is_none()) m.sekiguchi_ohta = sekiguchi_ohta_of(so.cast<py::dict>());
  if (const py::object pm4 = s.get<py::object>("pm4sand"); !pm4.is_none()) m.pm4sand = pm4sand_of(pm4.cast<py::dict>());
  if (const py::object co = s.get<py::object>("concrete"); !co.is_none()) m.concrete = concrete_of(co.cast<py::dict>());
  if (const py::object ps = s.get<py::object>("pm4silt"); !ps.is_none()) m.pm4silt = pm4silt_of(ps.cast<py::dict>());
  if (const py::object ms = s.get<py::object>("sanisand_ms"); !ms.is_none()) m.sanisand_ms = sanisand_ms_of(ms.cast<py::dict>());
  if (const py::object ns = s.get<py::object>("norsand"); !ns.is_none()) m.norsand = norsand_of(ns.cast<py::dict>());
  if (const py::object hy = s.get<py::object>("hypoplastic"); !hy.is_none()) m.hypoplastic = hypoplastic_of(hy.cast<py::dict>());
  if (const py::object ba = s.get<py::object>("barcelona"); !ba.is_none()) m.barcelona = barcelona_of(ba.cast<py::dict>());
  if (const py::object ca = s.get<py::object>("casm"); !ca.is_none()) m.casm = casm_of(ca.cast<py::dict>());
  if (const py::object u = s.get<py::object>("ubc3d"); !u.is_none()) m.ubc3d = ubc3d_of(u.cast<py::dict>());
  if (const py::object v = s.get<py::object>("thermal"); !v.is_none()) m.thermal = thermal_material_of(v.cast<py::dict>());
  m.rayleigh = rayleigh_of(s.get<std::pair<double, double>>("rayleigh"));
  const py::object shansep = s.get<py::object>("shansep");
  if (!shansep.is_none()) m.shansep = shansep_of(shansep.cast<py::dict>());
  if (const py::object creep = s.get<py::object>("rock_creep"); !creep.is_none()) m.rock_creep = rock_creep_of(creep.cast<py::dict>());
  if (const py::object swelling = s.get<py::object>("swelling"); !swelling.is_none()) m.swelling = swelling_of(swelling.cast<py::dict>());
  if (const py::object v = s.get<py::object>("viscoelasticity"); !v.is_none()) m.viscoelasticity = viscoelasticity_of(v.cast<py::list>());
  if (const py::object user = s.get<py::object>("user_model"); !user.is_none()) m.user = user_model_of(user.cast<py::dict>());
  s.done();
  return m;
}

grain::geo::ElementType element_type_of(const std::string& name) {
  if (name == "T6") return grain::geo::ElementType::T6;
  if (name == "T15") return grain::geo::ElementType::T15;
  throw py::value_error("mesh: element_type 'T6' or 'T15', got '" + name + "'");
}

const char* element_type_name(grain::geo::ElementType t) { return t == grain::geo::ElementType::T6 ? "T6" : "T15"; }

struct Calculation {
  grain::geo::Project project;
  grain::geo::Results results;
  py::list phases;
  void list_phases();
};
grain::geo::ExportContent export_content_of(const std::string& name) {
  if (name == "soil") return grain::geo::ExportContent::Soil;
  if (name == "stress_points") return grain::geo::ExportContent::StressPoints;
  if (name == "structures") return grain::geo::ExportContent::Structures;
  throw py::value_error("content: 'soil', 'stress_points' or 'structures'");
}
grain::geo::Recovery recovery_of(const std::string& name) {
  if (name == "extrapolation") return grain::geo::Recovery::Extrapolation;
  if (name == "patch") return grain::geo::Recovery::Patch;
  throw py::value_error("recovery: 'extrapolation' or 'patch', got '" + name + "'");
}

grain::geo::Mesh mesh_of(const py::dict& d) {
  StrictDict s(d, "mesh");
  grain::geo::Mesh m;
  m.element_type = element_type_of(s.get<std::string>("element_type"));
  m.nodes = points_of(s.get<std::vector<std::pair<double, double>>>("nodes"));
  m.elements = s.get<std::vector<std::vector<int>>>("elements");
  m.element_cluster = s.get<std::vector<int>>("element_cluster");
  m.cluster_count = s.get<int>("cluster_count");
  for (const py::handle& h : s.get<py::list>("line_edges")) {
    StrictDict e(h.cast<py::dict>(), "line edge");
    m.line_edges.push_back({e.get<int>("line"), e.get<std::vector<int>>("nodes"), e.get<std::vector<int>>("left"),
                            e.get<std::vector<int>>("right"), e.get<bool>("curved")});
    e.done();
  }
  m.point_nodes = s.get<std::vector<int>>("point_nodes");
  s.done();
  return m;
}

std::optional<double> optional_of(const py::handle& h) {
  if (h.is_none()) return std::nullopt;
  return h.cast<double>();
}

grain::geo::LoadCategory load_category_of(const std::string& name) {
  using grain::geo::LoadCategory;
  if (name == "permanent_unfavourable") return LoadCategory::PermanentUnfavourable;
  if (name == "permanent_favourable") return LoadCategory::PermanentFavourable;
  if (name == "variable_unfavourable") return LoadCategory::VariableUnfavourable;
  if (name == "variable_favourable") return LoadCategory::VariableFavourable;
  if (name == "accidental") return LoadCategory::Accidental;
  throw py::value_error("load: category 'permanent_unfavourable', 'permanent_favourable', 'variable_unfavourable', "
                        "'variable_favourable' or 'accidental', got '" + name + "'");
}

void phase_structures_of(StrictDict& s, grain::geo::Phase& p) {
  p.plate_active = s.get<std::vector<bool>>("plate_active");
  p.geogrid_active = s.get<std::vector<bool>>("geogrid_active");
  p.interface_active = s.get<std::vector<bool>>("interface_active");
  p.interface_material = s.get<std::vector<int>>("interface_material");
  p.anchor_active = s.get<std::vector<bool>>("anchor_active");
  for (const py::handle& h : s.get<py::list>("anchor_prestress")) p.anchor_prestress.push_back(optional_of(h));
  p.embedded_active = s.get<std::vector<bool>>("embedded_active");
  for (const auto& [change, difference] : s.get<std::vector<std::pair<double, double>>>("plate_heating"))
    p.plate_heating.push_back({change, difference});
  p.anchor_heating = s.get<std::vector<double>>("anchor_heating");
  p.embedded_heating = s.get<std::vector<double>>("embedded_heating");
  p.cable_prestress = s.get<std::vector<double>>("cable_prestress");
  p.point_spring_active = s.get<std::vector<bool>>("point_spring_active");
  p.line_spring_active = s.get<std::vector<bool>>("line_spring_active");
  for (const py::handle& h : s.get<py::list>("point_loads")) {
    const auto t = h.cast<py::tuple>();
    p.point_loads.push_back({t[0].cast<int>(), t[1].cast<double>(), t[2].cast<double>(), load_category_of(t[3].cast<std::string>())});
  }
  for (const py::handle& h : s.get<py::list>("prescribed_displacements")) {
    const auto t = h.cast<py::tuple>();
    p.prescribed_displacements.push_back({t[0].cast<int>(), optional_of(t[1]), optional_of(t[2]), optional_of(t[3])});
  }
}

grain::geo::LineLoad line_load_of(const py::dict& d) {
  StrictDict s(d, "line load");
  grain::geo::LineLoad l;
  const auto a = s.get<std::pair<double, double>>("start"), b = s.get<std::pair<double, double>>("end");
  l.a = {a.first, a.second};
  l.b = {b.first, b.second};
  l.qx = s.get<double>("qx");
  l.qy = s.get<double>("qy");
  l.qx_b = optional_of(s.get<py::object>("qx_end"));
  l.qy_b = optional_of(s.get<py::object>("qy_end"));
  const std::string frame = s.get<std::string>("frame");
  if (frame == "global") l.frame = grain::geo::LineLoad::Frame::Global;
  else if (frame == "local") l.frame = grain::geo::LineLoad::Frame::Local;
  else throw py::value_error("line load: frame 'global' or 'local', got '" + frame + "'");
  l.qx_inc = s.get<double>("qx_inc");
  l.qy_inc = s.get<double>("qy_inc");
  l.y_ref = s.get<double>("y_ref");
  l.arc_angle = s.get<double>("arc_angle");
  l.category = load_category_of(s.get<std::string>("category"));
  s.done();
  return l;
}

grain::geo::PhaseControl phase_control_of(const py::dict& d) {
  StrictDict s(d, "phase control");
  grain::geo::PhaseControl c;
  if (const py::object v = s.get<py::object>("max_steps"); !v.is_none()) c.max_steps = v.cast<int>();
  if (const py::object v = s.get<py::object>("max_iterations"); !v.is_none()) c.max_iterations = v.cast<int>();
  c.tolerance = optional_of(s.get<py::object>("tolerance"));
  c.first_step = optional_of(s.get<py::object>("first_step"));
  if (const py::object v = s.get<py::object>("local_error"); !v.is_none()) c.local_error = v.cast<bool>();
  using Matrix = grain::geo::PhaseControl::Stiffness;
  const auto matrix = s.get<std::string>("matrix");
  if (matrix == "newton") c.stiffness = Matrix::Newton;
  else if (matrix == "modified_newton") c.stiffness = Matrix::ModifiedNewton;
  else if (matrix == "elastic") c.stiffness = Matrix::Elastic;
  else throw grain::Error("phase control : matrice d'itération « " + matrix + " » inconnue");
  c.subspace = s.get<int>("subspace");
  c.over_relaxation = s.get<double>("over_relaxation");
  c.graded_tolerance = s.get<bool>("graded_tolerance");
  s.done();
  return c;
}

grain::geo::ConsolidationControl consolidation_of(const py::dict& d) {
  using Until = grain::geo::ConsolidationControl::Until;
  StrictDict s(d, "consolidation");
  grain::geo::ConsolidationControl c;
  const std::string until = s.get<std::string>("until");
  if (until == "time_interval") c.until = Until::TimeInterval;
  else if (until == "minimum_excess_pressure") c.until = Until::MinimumExcessPressure;
  else if (until == "degree_of_consolidation") c.until = Until::DegreeOfConsolidation;
  else
    throw py::value_error("consolidation: until 'time_interval', 'minimum_excess_pressure' or "
                          "'degree_of_consolidation', got '" + until + "'");
  c.time_interval = s.get<double>("time_interval");
  c.minimum_excess_pressure = s.get<double>("minimum_excess_pressure");
  c.degree = s.get<double>("degree");
  c.theta = s.get<double>("theta");
  c.first_time_step = optional_of(s.get<py::object>("first_time_step"));
  c.max_time_step = optional_of(s.get<py::object>("max_time_step"));
  c.closed_x_min = s.get<bool>("closed_x_min");
  c.closed_x_max = s.get<bool>("closed_x_max");
  c.closed_y_min = s.get<bool>("closed_y_min");
  c.closed_y_max = s.get<bool>("closed_y_max");
  s.done();
  return c;
}

grain::geo::FlowDeformationControl flow_deformation_of(const py::dict& d) {
  StrictDict s(d, "flow_deformation");
  grain::geo::FlowDeformationControl c;
  c.time_interval = s.get<double>("time_interval");
  c.theta = s.get<double>("theta");
  c.first_time_step = optional_of(s.get<py::object>("first_time_step"));
  c.max_time_step = optional_of(s.get<py::object>("max_time_step"));
  c.reference_flow = s.get<bool>("reference_flow");
  flow_conditions_into(s, c.conditions.boundaries, c.conditions.wells, c.conditions.interfaces);
  s.done();
  return c;
}

Point2 point_of(const std::pair<double, double>& p) { return {p.first, p.second}; }

grain::geo::DynamicSignal signal_of(const py::dict& d) {
  StrictDict s(d, "signal");
  grain::geo::DynamicSignal out;
  const std::string kind = s.get<std::string>("kind");
  if (kind == "harmonic") out.kind = grain::geo::DynamicSignal::Kind::Harmonic;
  else if (kind == "table") out.kind = grain::geo::DynamicSignal::Kind::Table;
  else throw py::value_error("signal: kind 'harmonic' or 'table', got '" + kind + "'");
  out.amplitude = s.get<double>("amplitude");
  out.frequency = s.get<double>("frequency");
  out.phase = s.get<double>("phase");
  out.times = s.get<std::vector<double>>("times");
  out.values = s.get<std::vector<double>>("values");
  s.done();
  return out;
}

grain::geo::ImposedMotion::Quantity motion_quantity_of(const std::string& name) {
  using Quantity = grain::geo::ImposedMotion::Quantity;
  if (name == "displacement") return Quantity::Displacement;
  if (name == "velocity") return Quantity::Velocity;
  if (name == "acceleration") return Quantity::Acceleration;
  throw py::value_error("motion: quantity 'displacement', 'velocity' or 'acceleration', got '" + name + "'");
}
std::string name_of(grain::geo::ImposedMotion::Quantity q) {
  using Quantity = grain::geo::ImposedMotion::Quantity;
  return q == Quantity::Displacement ? "displacement" : q == Quantity::Velocity ? "velocity" : "acceleration";
}
grain::geo::ImposedMotion motion_of(const py::object& o) {
  const auto [quantity, signal] = o.cast<std::pair<std::string, py::dict>>();
  grain::geo::ImposedMotion m;
  m.quantity = motion_quantity_of(quantity);
  m.signal = signal_of(signal);
  return m;
}
std::optional<grain::geo::ImposedMotion> optional_motion_of(const py::object& o) {
  if (o.is_none()) return std::nullopt;
  return motion_of(o);
}

grain::geo::DynamicBoundaries::Side side_of(const std::string& name) {
  using Side = grain::geo::DynamicBoundaries::Side;
  if (name == "supported") return Side::Supported;
  if (name == "viscous") return Side::Viscous;
  if (name == "free_field") return Side::FreeField;
  if (name == "tied") return Side::Tied;
  throw py::value_error("dynamic boundaries: side 'supported', 'viscous', 'free_field' or 'tied', got '" + name + "'");
}

grain::geo::DynamicBoundaries dynamic_boundaries_of(const py::dict& d) {
  using Base = grain::geo::DynamicBoundaries::Base;
  StrictDict s(d, "dynamic boundaries");
  grain::geo::DynamicBoundaries b;
  b.x_min = side_of(s.get<std::string>("x_min"));
  b.x_max = side_of(s.get<std::string>("x_max"));
  const std::string base = s.get<std::string>("base");
  if (base == "rigid") b.base = Base::Rigid;
  else if (base == "viscous") b.base = Base::Viscous;
  else if (base == "compliant") b.base = Base::Compliant;
  else throw py::value_error("dynamic boundaries: base 'rigid', 'viscous' or 'compliant', got '" + base + "'");
  b.base_x = optional_motion_of(s.get<py::object>("base_x"));
  b.base_y = optional_motion_of(s.get<py::object>("base_y"));
  b.c1 = s.get<double>("c1");
  b.c2 = s.get<double>("c2");
  s.done();
  return b;
}

grain::geo::DynamicDrainage dynamic_drainage_of(const py::dict& d) {
  StrictDict s(d, "dynamics: consolidation");
  grain::geo::DynamicDrainage c;
  c.theta = s.get<double>("theta");
  c.closed_x_min = s.get<bool>("closed_x_min");
  c.closed_x_max = s.get<bool>("closed_x_max");
  c.closed_y_min = s.get<bool>("closed_y_min");
  c.closed_y_max = s.get<bool>("closed_y_max");
  s.done();
  return c;
}

grain::geo::DynamicControl dynamics_of(const py::dict& d) {
  using Pairs = std::vector<std::pair<double, double>>;
  StrictDict s(d, "dynamics");
  grain::geo::DynamicControl c;
  c.duration = s.get<double>("duration");
  c.time_step = optional_of(s.get<py::object>("time_step"));
  if (const py::object v = s.get<py::object>("substeps"); !v.is_none()) c.substeps = v.cast<int>();
  std::tie(c.integration.beta, c.integration.gamma, c.integration.alpha) =
      s.get<std::tuple<double, double, double>>("integration");
  c.boundaries = dynamic_boundaries_of(s.get<py::dict>("boundaries"));
  for (const auto& [load, signal] : s.get<std::vector<std::pair<py::dict, py::dict>>>("line_loads"))
    c.line_loads.push_back({line_load_of(load), signal_of(signal)});
  for (const auto& [load, signal] : s.get<std::vector<std::pair<std::tuple<int, double, double>, py::dict>>>("point_loads"))
    c.point_loads.push_back({{std::get<0>(load), std::get<1>(load), std::get<2>(load)}, signal_of(signal)});
  for (const auto& [line, direction, motion] :
       s.get<std::vector<std::tuple<int, std::pair<double, double>, py::object>>>("line_motions"))
    c.line_motions.push_back({line, point_of(direction), motion_of(motion)});
  c.initial_velocity = point_of(s.get<std::pair<double, double>>("initial_velocity"));
  c.output.points = points_of(s.get<Pairs>("output_points"));
  c.output.stress_points = points_of(s.get<Pairs>("output_stress_points"));
  c.output.snapshot_interval = s.get<double>("snapshot_interval");
  if (const py::object v = s.get<py::object>("consolidation"); !v.is_none())
    c.consolidation = dynamic_drainage_of(v.cast<py::dict>());
  s.done();
  return c;
}

std::vector<grain::geo::HydrodynamicMass> added_masses_of(const py::list& faces) {
  using Pair = std::pair<double, double>;
  std::vector<grain::geo::HydrodynamicMass> out;
  for (const py::handle& h : faces) {
    const auto [a, b, base, surface, formula] = h.cast<std::tuple<Pair, Pair, double, double, std::string>>();
    if (formula != "westergaard" && formula != "zangar")
      throw py::value_error("added_masses: 'westergaard' or 'zangar', got '" + formula + "'");
    grain::geo::HydrodynamicMass m;
    m.a = {a.first, a.second}, m.b = {b.first, b.second}, m.y_base = base, m.y_surface = surface;
    m.formula = formula == "zangar" ? grain::geo::HydrodynamicMass::Formula::Zangar : grain::geo::HydrodynamicMass::Formula::Westergaard;
    out.push_back(m);
  }
  return out;
}

grain::geo::Phase phase_of(const py::dict& d) {
  StrictDict s(d, "phase");
  grain::geo::Phase p;
  p.name = s.get<std::string>("name");
  p.parent = s.get<int>("parent");
  const std::string type = s.get<std::string>("type");
  if (type == "k0_procedure") p.type = grain::geo::Phase::Type::K0Procedure;
  else if (type == "gravity_loading") p.type = grain::geo::Phase::Type::GravityLoading;
  else if (type == "plastic") p.type = grain::geo::Phase::Type::Plastic;
  else if (type == "safety") p.type = grain::geo::Phase::Type::Safety;
  else if (type == "consolidation") p.type = grain::geo::Phase::Type::Consolidation;
  else if (type == "fully_coupled") p.type = grain::geo::Phase::Type::FullyCoupled;
  else if (type == "dynamic") p.type = grain::geo::Phase::Type::Dynamic;
  else if (type == "modal") p.type = grain::geo::Phase::Type::Modal;
  else if (type == "thermal") p.type = grain::geo::Phase::Type::Thermal;
  else
    throw py::value_error("phase: type 'k0_procedure', 'gravity_loading', 'plastic', 'safety', 'consolidation', "
                          "'fully_coupled', 'dynamic', 'modal' or 'thermal', got '" + type + "'");
  p.cluster_active = s.get<std::vector<bool>>("cluster_active");
  p.cluster_material = s.get<std::vector<int>>("cluster_material");
  p.phreatic.points = points_of(s.get<std::vector<std::pair<double, double>>>("phreatic"));
  for (const py::handle& h : s.get<py::list>("loads")) p.loads.push_back(line_load_of(h.cast<py::dict>()));
  p.reset_displacements = s.get<bool>("reset_displacements");
  p.reset_small_strain = s.get<bool>("reset_small_strain");
  p.time_interval = s.get<double>("time_interval");
  p.ignore_undrained = s.get<bool>("ignore_undrained");
  p.arc_length = s.get<bool>("arc_length");
  p.updated_mesh = s.get<bool>("updated_mesh");
  p.updated_water = s.get<bool>("updated_water");
  p.msf_increment = s.get<double>("msf_increment");
  p.control = phase_control_of(s.get<py::dict>("control"));
  p.cluster_unreduced = s.get<std::vector<bool>>("cluster_unreduced");
  p.cluster_volumetric_strain = s.get<std::vector<double>>("cluster_volumetric_strain");
  p.cluster_suction = s.get<std::vector<std::optional<double>>>("cluster_suction");
  p.plate_contraction = s.get<std::vector<double>>("plate_contraction");
  p.sum_m_stage = s.get<double>("sum_m_stage");
  p.steady_pore_pressure = s.get<std::vector<double>>("steady_pore_pressure");
  p.consolidation = consolidation_of(s.get<py::dict>("consolidation"));
  p.flow_deformation = flow_deformation_of(s.get<py::dict>("flow_deformation"));
  if (const py::object v = s.get<py::object>("dynamics"); !v.is_none()) p.dynamics = dynamics_of(v.cast<py::dict>());
  std::tie(p.modal.n_modes, p.modal.tied_sides) = s.get<std::pair<int, bool>>("modal");
  p.added_masses = added_masses_of(s.get<py::list>("added_masses"));
  if (const py::object v = s.get<py::object>("thermal"); !v.is_none()) p.thermal = thermal_control_of(v.cast<py::dict>());
  phase_structures_of(s, p);
  s.done();
  return p;
}

grain::geo::PlateMaterial plate_material_of(const py::dict& d) {
  StrictDict s(d, "plate material");
  grain::geo::PlateMaterial m;
  m.name = s.get<std::string>("name");
  m.EA = s.get<double>("EA");
  m.EI = s.get<double>("EI");
  m.nu = s.get<double>("nu");
  m.w = s.get<double>("w");
  m.elastoplastic = s.get<bool>("elastoplastic");
  m.Np_c = s.get<double>("Np_c");
  m.Np_t = s.get<double>("Np_t");
  m.Mp = s.get<double>("Mp");
  m.EA2 = optional_of(s.get<py::object>("EA2"));
  m.expansion = s.get<double>("expansion");
  m.thermal_thickness = optional_of(s.get<py::object>("thermal_thickness"));
  m.rayleigh = rayleigh_of(s.get<std::pair<double, double>>("rayleigh"));
  const std::string interaction = s.get<std::string>("interaction");
  if (interaction == "diamond") m.interaction = grain::geo::PlateInteraction::Diamond;
  else if (interaction == "ellipse") m.interaction = grain::geo::PlateInteraction::Ellipse;
  else throw py::value_error("plate material: interaction 'diamond' or 'ellipse', got '" + interaction + "'");
  s.done();
  return m;
}

grain::geo::GeogridMaterial geogrid_material_of(const py::dict& d) {
  StrictDict s(d, "geogrid material");
  grain::geo::GeogridMaterial m;
  m.name = s.get<std::string>("name");
  m.EA = s.get<double>("EA");
  m.Np = s.get<double>("Np");
  m.expansion = s.get<double>("expansion");
  s.done();
  return m;
}

grain::geo::AnchorMaterial anchor_material_of(const py::dict& d) {
  StrictDict s(d, "anchor material");
  grain::geo::AnchorMaterial m;
  m.name = s.get<std::string>("name");
  m.EA = s.get<double>("EA");
  m.spacing = s.get<double>("spacing");
  m.F_max_t = s.get<double>("F_max_t");
  m.F_max_c = s.get<double>("F_max_c");
  m.F_res_t = optional_of(s.get<py::object>("F_res_t"));
  m.F_res_c = optional_of(s.get<py::object>("F_res_c"));
  m.table = s.get<std::vector<std::pair<double, double>>>("table");
  m.expansion = s.get<double>("expansion");
  s.done();
  return m;
}

template <class T>
T line_object_of(const py::dict& d, const char* what) {
  StrictDict s(d, what);
  T o;
  o.name = s.get<std::string>("name");
  o.line = s.get<int>("line");
  o.material = s.get<int>("material");
  s.done();
  return o;
}

std::optional<grain::geo::PlateConnection> hinge_of(const py::object& o) {
  if (o.is_none()) return std::nullopt;
  const auto [k_phi, M_max] = o.cast<std::pair<double, double>>();
  return grain::geo::PlateConnection{k_phi, M_max};
}

grain::geo::Plate plate_of(const py::dict& d) {
  StrictDict s(d, "plate");
  grain::geo::Plate o;
  o.name = s.get<std::string>("name");
  o.line = s.get<int>("line");
  o.material = s.get<int>("material");
  o.hinge_a = hinge_of(s.get<py::object>("hinge_a"));
  o.hinge_b = hinge_of(s.get<py::object>("hinge_b"));
  o.prevent_punching = s.get<bool>("prevent_punching");
  s.done();
  return o;
}

grain::geo::Interface interface_of(const py::dict& d) {
  StrictDict s(d, "interface");
  grain::geo::Interface it;
  it.name = s.get<std::string>("name");
  it.line = s.get<int>("line");
  const std::string side = s.get<std::string>("side");
  if (side == "left") it.side = grain::geo::Interface::Side::Left;
  else if (side == "right") it.side = grain::geo::Interface::Side::Right;
  else throw py::value_error("interface: side 'left' or 'right', got '" + side + "'");
  it.R_inter = s.get<double>("R_inter");
  it.R_inter_res = optional_of(s.get<py::object>("R_inter_res"));
  it.delta_v = s.get<double>("delta_v");
  it.gap_closure = s.get<bool>("gap_closure");
  const py::object material = s.get<py::object>("material");
  if (!material.is_none()) it.material = material.cast<int>();
  s.done();
  return it;
}

grain::geo::Anchor anchor_of(const py::dict& d) {
  StrictDict s(d, "anchor");
  grain::geo::Anchor a;
  a.name = s.get<std::string>("name");
  a.point_a = s.get<int>("point_a");
  const py::object b = s.get<py::object>("point_b");
  if (!b.is_none()) a.point_b = b.cast<int>();
  const py::object grout = s.get<py::object>("embedded_b");
  if (!grout.is_none()) a.embedded_b = grout.cast<int>();
  const auto direction = s.get<std::pair<double, double>>("direction");
  a.direction = {direction.first, direction.second};
  a.L_eq = s.get<double>("L_eq");
  a.material = s.get<int>("material");
  s.done();
  return a;
}

grain::geo::EmbeddedBeamMaterial embedded_material_of(const py::dict& d) {
  StrictDict s(d, "embedded beam material");
  grain::geo::EmbeddedBeamMaterial m;
  m.name = s.get<std::string>("name");
  m.E = s.get<double>("E");
  m.A = s.get<double>("A");
  m.I = s.get<double>("I");
  m.nu = s.get<double>("nu");
  m.gamma = s.get<double>("gamma");
  m.D = s.get<double>("D");
  m.spacing = s.get<double>("spacing");
  m.T_max_head = s.get<double>("T_max_head");
  m.T_max_foot = s.get<double>("T_max_foot");
  m.F_max = s.get<double>("F_max");
  m.R_S = optional_of(s.get<py::object>("R_S"));
  m.R_N = optional_of(s.get<py::object>("R_N"));
  m.K_F = optional_of(s.get<py::object>("K_F"));
  m.expansion = s.get<double>("expansion");
  m.rayleigh = rayleigh_of(s.get<std::pair<double, double>>("rayleigh"));
  const std::string behaviour = s.get<std::string>("behaviour");
  if (behaviour == "pile") m.behaviour = grain::geo::EmbeddedBeamMaterial::Behaviour::Pile;
  else if (behaviour == "grout_body") m.behaviour = grain::geo::EmbeddedBeamMaterial::Behaviour::GroutBody;
  else if (behaviour == "cable") m.behaviour = grain::geo::EmbeddedBeamMaterial::Behaviour::Cable;
  else throw py::value_error("embedded beam material: behaviour 'pile', 'grout_body' or 'cable', got '" + behaviour + "'");
  using Skin = grain::geo::EmbeddedBeamMaterial::Skin;
  const std::string skin = s.get<std::string>("skin");
  if (skin == "head_to_foot") m.skin = Skin::HeadToFoot;
  else if (skin == "table") m.skin = Skin::Table;
  else if (skin == "soil_strength") m.skin = Skin::SoilStrength;
  else if (skin == "bond") m.skin = Skin::Bond;
  else throw py::value_error("embedded beam material: skin 'head_to_foot', 'table', 'soil_strength' or 'bond', got '" + skin + "'");
  m.T_max_table = s.get<std::vector<std::pair<double, double>>>("T_max_table");
  m.R_inter = s.get<double>("R_inter");
  m.c_bond = s.get<double>("c_bond"), m.phi_bond = s.get<double>("phi_bond");
  m.N_max_t = s.get<double>("N_max_t"), m.N_max_c = s.get<double>("N_max_c");
  s.done();
  return m;
}

grain::geo::EmbeddedBeam embedded_beam_of(const py::dict& d) {
  StrictDict s(d, "embedded beam");
  grain::geo::EmbeddedBeam b;
  b.name = s.get<std::string>("name");
  const auto head = s.get<std::pair<double, double>>("head"), foot = s.get<std::pair<double, double>>("foot");
  b.head = {head.first, head.second}, b.foot = {foot.first, foot.second};
  b.material = s.get<int>("material");
  const py::object point = s.get<py::object>("head_point");
  if (!point.is_none()) b.head_point = point.cast<int>();
  const std::string connection = s.get<std::string>("connection");
  if (connection == "rigid") b.connection = grain::geo::EmbeddedBeam::Connection::Rigid;
  else if (connection == "hinged") b.connection = grain::geo::EmbeddedBeam::Connection::Hinged;
  else throw py::value_error("embedded beam: connection 'rigid' or 'hinged', got '" + connection + "'");
  s.done();
  return b;
}

grain::geo::PointSpring point_spring_of(const py::dict& d) {
  StrictDict s(d, "point spring");
  grain::geo::PointSpring o;
  o.name = s.get<std::string>("name");
  o.point = s.get<int>("point");
  o.k_x = s.get<double>("k_x");
  o.k_y = s.get<double>("k_y");
  o.k_phi = s.get<double>("k_phi");
  s.done();
  return o;
}

grain::geo::LineSpring line_spring_of(const py::dict& d) {
  StrictDict s(d, "line spring");
  grain::geo::LineSpring o;
  o.name = s.get<std::string>("name");
  o.line = s.get<int>("line");
  o.k_s = s.get<double>("k_s");
  o.k_n = s.get<double>("k_n");
  s.done();
  return o;
}

template <class T, class F>
std::vector<T> list_of(StrictDict& s, const char* key, F convert) {
  std::vector<T> out;
  for (const py::handle& h : s.get<py::list>(key)) out.push_back(convert(h.cast<py::dict>()));
  return out;
}

grain::geo::Structures structures_of(const py::dict& d) {
  using namespace grain::geo;
  StrictDict s(d, "structures");
  Structures st;
  st.plate_materials = list_of<PlateMaterial>(s, "plate_materials", plate_material_of);
  st.geogrid_materials = list_of<GeogridMaterial>(s, "geogrid_materials", geogrid_material_of);
  st.anchor_materials = list_of<AnchorMaterial>(s, "anchor_materials", anchor_material_of);
  st.plates = list_of<Plate>(s, "plates", plate_of);
  st.geogrids = list_of<Geogrid>(s, "geogrids", [](const py::dict& o) { return line_object_of<Geogrid>(o, "geogrid"); });
  st.interfaces = list_of<Interface>(s, "interfaces", interface_of);
  st.anchors = list_of<Anchor>(s, "anchors", anchor_of);
  st.embedded_materials = list_of<EmbeddedBeamMaterial>(s, "embedded_materials", embedded_material_of);
  st.embedded_beams = list_of<EmbeddedBeam>(s, "embedded_beams", embedded_beam_of);
  st.point_springs = list_of<PointSpring>(s, "point_springs", point_spring_of);
  st.line_springs = list_of<LineSpring>(s, "line_springs", line_spring_of);
  s.done();
  return st;
}

grain::geo::BoundaryConditions::Fixity fixity_of(const std::string& v) {
  using Fixity = grain::geo::BoundaryConditions::Fixity;
  if (v == "free") return Fixity::Free;
  if (v == "normal") return Fixity::Normal;
  if (v == "full") return Fixity::Full;
  throw py::value_error("boundary: fixity 'free', 'normal' or 'full', got '" + v + "'");
}

grain::geo::BoundaryConditions boundary_of(const py::dict& d) {
  StrictDict s(d, "boundary");
  grain::geo::BoundaryConditions bc;
  bc.x_min = fixity_of(s.get<std::string>("x_min"));
  bc.x_max = fixity_of(s.get<std::string>("x_max"));
  bc.y_min = fixity_of(s.get<std::string>("y_min"));
  bc.y_max = fixity_of(s.get<std::string>("y_max"));
  s.done();
  return bc;
}

grain::geo::TrackedPoints tracked_of(const py::dict& d) {
  StrictDict s(d, "tracked");
  const auto points = [&](const char* key) {
    std::vector<Point2> out;
    for (const auto& [x, y] : s.get<std::vector<std::pair<double, double>>>(key)) out.push_back({x, y});
    return out;
  };
  grain::geo::TrackedPoints t{points("nodes"), points("stress_points")};
  s.done();
  return t;
}

grain::geo::Project project_of(const py::dict& d) {
  StrictDict s(d, "project");
  grain::geo::Project p;
  p.title = s.get<std::string>("title");
  p.gamma_w = s.get<double>("gamma_w");
  for (const py::handle& m : s.get<py::list>("materials")) p.materials.push_back(material_of(m.cast<py::dict>()));
  p.mesh = mesh_of(s.get<py::dict>("mesh"));
  for (const py::handle& ph : s.get<py::list>("phases")) p.phases.push_back(phase_of(ph.cast<py::dict>()));
  p.structures = structures_of(s.get<py::dict>("structures"));
  p.boundary = boundary_of(s.get<py::dict>("boundary"));
  p.axisymmetric = s.get<bool>("axisymmetric");
  p.tracked = tracked_of(s.get<py::dict>("tracked"));
  p.water = pore_water_of(s.get<py::object>("water")), p.ice = pore_ice_of(s.get<py::dict>("ice"));
  s.done();
  return p;
}

grain::geo::RunOptions options_of(const py::dict& d) {
  StrictDict s(d, "options");
  grain::geo::RunOptions o;
  o.max_steps = s.get<int>("max_steps");
  o.max_iterations = s.get<int>("max_iterations");
  o.tolerance = s.get<double>("tolerance");
  o.first_step = s.get<double>("first_step");
  o.safety_window = s.get<int>("safety_window");
  o.safety_tolerance = s.get<double>("safety_tolerance");
  o.local_error = s.get<bool>("local_error");
  o.threads = s.get<int>("threads");
  o.kept_steps = s.get<int>("kept_steps");
  s.done();
  return o;
}

py::dict mesh_dict(const grain::geo::Mesh& m) {
  py::list nodes;
  for (const Point2& p : m.nodes) nodes.append(py::make_tuple(p.x, p.y));
  py::dict d;
  d["nodes"] = nodes;
  d["elements"] = m.elements;
  d["element_cluster"] = m.element_cluster;
  d["cluster_count"] = m.cluster_count;
  d["element_type"] = element_type_name(m.element_type);
  py::list edges;
  for (const auto& e : m.line_edges) {
    py::dict ed;
    ed["line"] = e.line;
    ed["nodes"] = e.nodes;
    ed["left"] = e.left;
    ed["right"] = e.right;
    ed["curved"] = e.curved;
    edges.append(ed);
  }
  d["line_edges"] = edges;
  d["point_nodes"] = m.point_nodes;
  return d;
}

py::tuple tuple_of(const Point2& p) { return py::make_tuple(p.x, p.y); }

grain::geo::Geometry geometry_of(const py::dict& d) {
  StrictDict s(d, "geometry");
  grain::geo::Geometry g;
  for (const py::handle& h : s.get<py::list>("polygons")) {
    StrictDict p(h.cast<py::dict>(), "polygon");
    g.polygons.push_back({points_of(p.get<std::vector<std::pair<double, double>>>("vertices")), p.get<double>("refinement"),
                          p.get<std::vector<double>>("arc_angles")});
    p.done();
  }
  for (const py::handle& h : s.get<py::list>("lines")) {
    StrictDict l(h.cast<py::dict>(), "line");
    grain::geo::GeometryLine line{point_of(l.get<std::pair<double, double>>("start")),
                                  point_of(l.get<std::pair<double, double>>("end")), l.get<double>("refinement")};
    line.interface_left = l.get<bool>("interface_left");
    line.interface_right = l.get<bool>("interface_right");
    line.arc_angle = l.get<double>("arc_angle");
    g.lines.push_back(line);
    l.done();
  }
  for (const py::handle& h : s.get<py::list>("points")) {
    StrictDict p(h.cast<py::dict>(), "point");
    g.points.push_back({point_of(p.get<std::pair<double, double>>("position")), p.get<double>("refinement")});
    p.done();
  }
  s.done();
  return g;
}

py::dict geometry_dict(const grain::geo::Geometry& g) {
  py::list polygons, lines, points;
  for (const auto& p : g.polygons) {
    py::list vertices;
    for (const Point2& v : p.vertices) vertices.append(tuple_of(v));
    py::dict d;
    d["vertices"] = vertices;
    d["refinement"] = p.refinement;
    d["arc_angles"] = p.arc_angles;
    polygons.append(d);
  }
  for (const auto& l : g.lines) {
    py::dict d;
    d["start"] = tuple_of(l.a);
    d["end"] = tuple_of(l.b);
    d["refinement"] = l.refinement;
    d["interface_left"] = l.interface_left;
    d["interface_right"] = l.interface_right;
    d["arc_angle"] = l.arc_angle;
    lines.append(d);
  }
  for (const auto& p : g.points) {
    py::dict d;
    d["position"] = tuple_of(p.position);
    d["refinement"] = p.refinement;
    points.append(d);
  }
  py::dict d;
  d["polygons"] = polygons;
  d["lines"] = lines;
  d["points"] = points;
  return d;
}

grain::geo::HydraulicModel hydraulic_of(const py::dict& d) {
  StrictDict s(d, "hydraulic");
  using K = grain::geo::HydraulicModel::Kind;
  grain::geo::HydraulicModel m;
  const std::string kind = s.get<std::string>("kind");
  m.S_sat = s.get<double>("S_sat");
  m.S_res = s.get<double>("S_res");
  if (kind == "saturated") {
    m.kind = K::Saturated;
  } else if (kind == "van_genuchten") {
    m.kind = K::VanGenuchten;
    m.g_a = s.get<double>("g_a"), m.g_n = s.get<double>("g_n"), m.g_l = s.get<double>("g_l");
  } else if (kind == "linearised_van_genuchten") {
    m.kind = K::LinearisedVanGenuchten;
    m.h_ps = s.get<double>("h_ps"), m.h_pk = s.get<double>("h_pk");
  } else if (kind == "gardner") {
    m.kind = K::Gardner;
    m.alpha_G = s.get<double>("alpha_G");
  } else if (kind == "table") {
    m.kind = K::Table;
    m.table_psi = s.get<std::vector<double>>("table_psi");
    m.table_S = s.get<std::vector<double>>("table_S");
    m.table_k_rel = s.get<std::vector<double>>("table_k_rel");
  } else {
    throw py::value_error("hydraulic: unknown kind '" + kind + "'");
  }
  s.done();
  return m;
}

grain::geo::FlowTimeFunction time_function_of(const py::dict& d) {
  using TK = grain::geo::FlowTimeFunction::Kind;
  StrictDict t(d, "time function");
  grain::geo::FlowTimeFunction f;
  const std::string kind = t.get<std::string>("kind");
  if (kind != "constant" && kind != "linear" && kind != "harmonic" && kind != "table")
    throw py::value_error("time function: unknown kind '" + kind + "'");
  f.kind = kind == "constant" ? TK::Constant : kind == "linear" ? TK::Linear : kind == "harmonic" ? TK::Harmonic : TK::Table;
  f.rate = t.get<double>("rate");
  f.amplitude = t.get<double>("amplitude"), f.period = t.get<double>("period"), f.phase = t.get<double>("phase");
  f.times = t.get<std::vector<double>>("times"), f.values = t.get<std::vector<double>>("values");
  t.done();
  return f;
}

grain::geo::FlowBoundary flow_boundary_of(const py::dict& d) {
  using K = grain::geo::FlowBoundary::Kind;
  StrictDict b(d, "flow boundary");
  grain::geo::FlowBoundary c;
  const std::string kind = b.get<std::string>("kind");
  if (kind != "head" && kind != "flux" && kind != "infiltration" && kind != "seepage" && kind != "drain" &&
      kind != "climate")
    throw py::value_error("flow boundary: unknown kind '" + kind + "'");
  c.kind = kind == "head"           ? K::Head
           : kind == "flux"         ? K::Flux
           : kind == "infiltration" ? K::Infiltration
           : kind == "seepage"      ? K::Seepage
           : kind == "climate"      ? K::Climate
                                    : K::Drain;
  c.a = point_of(b.get<std::pair<double, double>>("a"));
  c.b = point_of(b.get<std::pair<double, double>>("b"));
  c.arc_angle = b.get<double>("arc_angle");
  c.head = b.get<double>("head");
  c.flux = b.get<double>("flux");
  c.variation = time_function_of(b.get<py::dict>("variation"));
  c.h_max = b.get<double>("h_max"), c.s_max = b.get<double>("s_max");
  c.drain_head = optional_of(b.get<py::object>("drain_head"));
  c.precipitation = b.get<double>("precipitation");
  c.potential_evaporation = b.get<double>("potential_evaporation");
  c.precipitation_variation = time_function_of(b.get<py::dict>("precipitation_variation"));
  c.evaporation_variation = time_function_of(b.get<py::dict>("evaporation_variation"));
  c.air_humidity = b.get<double>("air_humidity");
  c.temperature = b.get<double>("temperature");
  b.done();
  return c;
}

grain::geo::FlowWell flow_well_of(const py::dict& d) {
  StrictDict w(d, "well");
  grain::geo::FlowWell well;
  well.a = point_of(w.get<std::pair<double, double>>("a"));
  well.b = point_of(w.get<std::pair<double, double>>("b"));
  well.discharge = w.get<double>("discharge");
  well.variation = time_function_of(w.get<py::dict>("variation"));
  well.h_min = optional_of(w.get<py::object>("h_min"));
  w.done();
  return well;
}

grain::geo::FlowInterface flow_interface_of(const py::dict& d) {
  StrictDict f(d, "flow interface");
  grain::geo::FlowInterface fi;
  fi.line = f.get<int>("line");
  fi.leakance = f.get<double>("leakance");
  f.done();
  return fi;
}

void flow_conditions_into(StrictDict& s, std::vector<grain::geo::FlowBoundary>& boundaries,
                          std::vector<grain::geo::FlowWell>& wells,
                          std::vector<grain::geo::FlowInterface>& interfaces) {
  for (const py::handle& h : s.get<py::list>("boundaries")) boundaries.push_back(flow_boundary_of(h.cast<py::dict>()));
  for (const py::handle& h : s.get<py::list>("wells")) wells.push_back(flow_well_of(h.cast<py::dict>()));
  for (const py::handle& h : s.get<py::list>("interfaces")) interfaces.push_back(flow_interface_of(h.cast<py::dict>()));
}

grain::geo::FlowProblem flow_problem_of(const py::dict& d) {
  StrictDict s(d, "flow");
  grain::geo::FlowProblem p;
  p.mesh = mesh_of(s.get<py::dict>("mesh"));
  p.axisymmetric = s.get<bool>("axisymmetric");
  p.gamma_w = s.get<double>("gamma_w");
  p.cluster_material = s.get<std::vector<int>>("cluster_material");
  for (const py::handle& h : s.get<py::list>("materials")) {
    StrictDict m(h.cast<py::dict>(), "flow material");
    grain::geo::FlowMaterial fm;
    fm.k_x = m.get<double>("k_x"), fm.k_y = m.get<double>("k_y");
    fm.hydraulic = hydraulic_of(m.get<py::dict>("hydraulic"));
    fm.porosity = m.get<double>("porosity");
    fm.specific_storage = optional_of(m.get<py::object>("specific_storage"));
    m.done();
    p.materials.push_back(fm);
  }
  flow_conditions_into(s, p.boundaries, p.wells, p.interfaces);
  s.done();
  return p;
}

grain::geo::FlowOptions flow_options_of(const py::dict& d) {
  StrictDict s(d, "flow options");
  grain::geo::FlowOptions o;
  o.tolerance = s.get<double>("tolerance");
  o.mass_balance_tolerance = s.get<double>("mass_balance_tolerance");
  o.max_iterations = s.get<int>("max_iterations");
  o.relaxation = s.get<double>("relaxation");
  o.theta = s.get<double>("theta");
  o.startup_steps = s.get<int>("startup_steps");
  s.done();
  return o;
}

grain::geo::TransportProblem transport_problem_of(const py::dict& flow, const std::vector<double>& p_w,
                                                  const py::list& materials, const py::list& boundaries) {
  grain::geo::TransportProblem p;
  p.flow = flow_problem_of(flow);
  p.p_w = p_w;
  for (const auto& item : materials) {
    StrictDict m(item.cast<py::dict>(), "transport material");
    grain::geo::TransportMaterial tm;
    tm.longitudinal_dispersivity = m.get<double>("longitudinal_dispersivity");
    tm.transverse_dispersivity = m.get<double>("transverse_dispersivity");
    tm.diffusion = m.get<double>("diffusion");
    tm.retardation = m.get<double>("retardation");
    tm.decay = m.get<double>("decay");
    m.done();
    p.materials.push_back(tm);
  }
  for (const auto& item : boundaries) {
    StrictDict b(item.cast<py::dict>(), "transport boundary");
    grain::geo::TransportBoundary c;
    const std::string kind = b.get<std::string>("kind");
    if (kind != "concentration" && kind != "mass_flux")
      throw py::value_error("transport boundary: unknown kind '" + kind + "'");
    c.kind = kind == "concentration" ? grain::geo::TransportBoundary::Kind::Concentration
                                     : grain::geo::TransportBoundary::Kind::MassFlux;
    c.a = point_of(b.get<std::pair<double, double>>("a"));
    c.b = point_of(b.get<std::pair<double, double>>("b"));
    c.arc_angle = b.get<double>("arc_angle");
    c.value = b.get<double>("value");
    c.variation = time_function_of(b.get<py::dict>("variation"));
    b.done();
    p.boundaries.push_back(c);
  }
  return p;
}

py::dict flow_solution_dict(const grain::geo::FlowSolution& f) {
  py::dict d;
  d["time"] = f.time;
  d["p_w"] = f.p_w;
  d["outflow"] = f.outflow;
  d["iterations"] = f.iterations;
  d["mass_balance_error"] = f.mass_balance_error;
  return d;
}

grain::geo::MeshOptions mesh_options_of(const py::dict& d) {
  StrictDict s(d, "mesh options");
  grain::geo::MeshOptions o;
  o.element_type = element_type_of(s.get<std::string>("element_type"));
  const std::string c = s.get<std::string>("coarseness");
  using grain::geo::Coarseness;
  const std::pair<const char*, Coarseness> classes[] = {{"very_coarse", Coarseness::VeryCoarse},
                                                        {"coarse", Coarseness::Coarse},
                                                        {"medium", Coarseness::Medium},
                                                        {"fine", Coarseness::Fine},
                                                        {"very_fine", Coarseness::VeryFine}};
  bool found = false;
  for (const auto& [name, value] : classes)
    if (c == name) o.coarseness = value, found = true;
  if (!found) throw py::value_error("mesh options: coarseness 'very_coarse' .. 'very_fine', got '" + c + "'");
  o.min_angle = s.get<double>("min_angle");
  o.gradation = s.get<double>("gradation");
  o.max_elements = s.get<int>("max_elements");
  s.done();
  return o;
}

py::dict partition_dict(const grain::geo::Partition& p) {
  py::list clusters;
  for (const grain::geo::Cluster& c : p.clusters) {
    py::list loops;
    for (const auto& loop : c.boundary) {
      py::list pts;
      for (const Point2& q : loop) pts.append(tuple_of(q));
      loops.append(pts);
    }
    py::dict cd;
    cd["boundary"] = loops;
    cd["polygon"] = c.polygon;
    cd["area"] = c.area;
    cd["interior"] = tuple_of(c.interior);
    clusters.append(cd);
  }
  py::list segments;
  for (const auto& s : p.segments) segments.append(py::make_tuple(tuple_of(s[0]), tuple_of(s[1])));
  py::dict d;
  d["clusters"] = clusters;
  d["segments"] = segments;
  d["model_size"] = p.model_size;
  return d;
}

py::dict report_dict(const grain::geo::MeshReport& r) {
  py::dict d;
  d["quality"] = r.quality;
  d["min_angle"] = r.min_angle;
  d["small_angle_elements"] = r.small_angle_elements;
  d["quality_histogram"] = r.quality_histogram;
  return d;
}

py::dict line_forces_dict(const grain::geo::LineForces& f) {
  py::dict d;
  d["edges"] = f.edges;
  d["N"] = f.N;
  d["Q"] = f.Q;
  d["M"] = f.M;
  d["plastic"] = f.plastic;
  d["N_hoop"] = f.N_hoop;
  d["M_hoop"] = f.M_hoop;
  return d;
}

py::dict interface_stresses_dict(const grain::geo::InterfaceStresses& s) {
  py::dict d;
  d["edges"] = s.edges;
  d["sigma_n"] = s.sigma_n;
  d["tau"] = s.tau;
  d["slip"] = s.slip;
  d["opening"] = s.opening;
  d["status"] = s.status;
  return d;
}

py::dict structures_dict(const grain::geo::StructureResults& r) {
  py::list plates, geogrids, interfaces;
  for (const auto& f : r.plates) plates.append(line_forces_dict(f));
  for (const auto& f : r.geogrids) geogrids.append(line_forces_dict(f));
  for (const auto& s : r.interfaces) interfaces.append(interface_stresses_dict(s));
  py::dict d;
  d["plates"] = plates;
  d["geogrids"] = geogrids;
  d["interfaces"] = interfaces;
  d["anchor_forces"] = r.anchor_forces;
  d["rotation"] = r.rotation;
  py::list hinges;
  for (const auto& h : r.hinges) {
    py::dict e;
    e["plate"] = h.plate, e["end"] = h.end, e["rotation"] = h.rotation, e["M"] = h.M, e["plastic"] = h.plastic;
    hinges.append(e);
  }
  d["hinges"] = hinges;
  py::list embedded;
  auto points = [](const std::vector<std::vector<grain::geo::Point2>>& v) {
    py::list rows;
    for (const auto& row : v) {
      py::list r;
      for (const auto& q : row) r.append(py::make_tuple(q.x, q.y));
      rows.append(r);
    }
    return rows;
  };
  for (const auto& f : r.embedded_beams) {
    py::dict e;
    e["x"] = points(f.x), e["displacement"] = points(f.displacement);
    e["N"] = f.N, e["Q"] = f.Q, e["M"] = f.M, e["skin"] = f.skin, e["skin_limit"] = f.skin_limit, e["lateral"] = f.lateral;
    e["foot_force"] = f.foot_force;
    embedded.append(e);
  }
  d["embedded_beams"] = embedded;
  py::list point_springs, line_springs;
  for (const auto& f : r.point_springs) {
    py::dict e;
    e["Fx"] = f.Fx, e["Fy"] = f.Fy, e["M"] = f.M;
    point_springs.append(e);
  }
  for (const auto& t : r.line_springs) {
    py::dict e;
    e["edges"] = t.edges, e["t_s"] = t.t_s, e["t_n"] = t.t_n;
    line_springs.append(e);
  }
  d["point_springs"] = point_springs;
  d["line_springs"] = line_springs;
  return d;
}

py::list pairs_of(const std::vector<Point2>& v) {
  py::list out;
  for (const Point2& p : v) out.append(py::make_tuple(p.x, p.y));
  return out;
}

py::object dynamics_dict(const grain::geo::DynamicResult& r) {
  if (r.times.empty()) return py::none();
  py::dict d;
  d["times"] = r.times;
  py::list nodes, stresses, snapshots;
  for (const auto& h : r.nodes) {
    py::dict e;
    e["node"] = h.node, e["position"] = py::make_tuple(h.position.x, h.position.y);
    e["displacement"] = pairs_of(h.displacement), e["velocity"] = pairs_of(h.velocity);
    e["acceleration"] = pairs_of(h.acceleration);
    nodes.append(e);
  }
  for (const auto& h : r.stresses) {
    py::dict e;
    e["element"] = h.element, e["position"] = py::make_tuple(h.position.x, h.position.y);
    e["sxx"] = h.sxx, e["syy"] = h.syy, e["szz"] = h.szz, e["sxy"] = h.sxy, e["p_excess"] = h.p_excess;
    e["exx"] = h.exx, e["eyy"] = h.eyy, e["gxy"] = h.gxy;
    stresses.append(e);
  }
  for (const auto& s : r.snapshots) snapshots.append(py::make_tuple(s.time, pairs_of(s.displacement)));
  d["nodes"] = nodes, d["stresses"] = stresses, d["snapshots"] = snapshots;
  d["velocity"] = pairs_of(r.velocity), d["acceleration"] = pairs_of(r.acceleration);
  d["peak_displacement"] = pairs_of(r.peak_displacement), d["peak_velocity"] = pairs_of(r.peak_velocity);
  d["peak_acceleration"] = pairs_of(r.peak_acceleration);
  d["time_step"] = r.time_step, d["substeps"] = r.substeps;
  d["critical_time_step"] = r.critical_time_step, d["max_frequency"] = r.max_frequency;
  return d;
}

py::object modal_dict(const grain::geo::ModalResult& r, bool modal) {
  if (!modal) return py::none();
  py::dict d;
  std::vector<double> frequency;
  std::vector<Point2> participation, effective_mass;
  py::list shapes;
  for (const auto& m : r.modes) {
    frequency.push_back(m.frequency);
    participation.push_back(m.participation), effective_mass.push_back(m.effective_mass);
    shapes.append(pairs_of(m.shape));
  }
  d["frequency"] = frequency, d["shape"] = shapes;
  d["participation"] = pairs_of(participation), d["effective_mass"] = pairs_of(effective_mass);
  d["total_mass"] = py::make_tuple(r.total_mass.x, r.total_mass.y);
  return d;
}

py::tuple stress_point_row(int element, const grain::geo::PhaseResult::StressPoint& sp) {
  const double none = std::numeric_limits<double>::quiet_NaN();
  const auto c = sp.concrete.value_or(grain::geo::PhaseResult::StressPoint::ConcreteValues{none, none, none, none, none, none, none, none});
  return py::make_tuple(element, sp.position.x, sp.position.y, sp.sxx, sp.syy, sp.szz, sp.sxy, sp.p_w, sp.status, sp.p_excess,
                        sp.p_water, sp.saturation, sp.stiffness_ratio, sp.undrained_strength, sp.exx, sp.eyy, sp.ezz, sp.gxy,
                        sp.relative_shear, sp.gamma_p, sp.preconsolidation, sp.temperature, sp.ice, sp.permeability_ratio, sp.creep_strain,
                        sp.suction, sp.largest_suction, sp.void_ratio, sp.swelling_strain,
                        c.age, c.modulus, c.compressive_strength, c.tensile_strength, c.hardening, c.softening,
                        c.compressive_utilisation, c.tensile_utilisation);
}

py::dict tracked_dict(const grain::geo::PhaseResult& r) {
  py::list nodes, stress_points;
  for (const auto& t : r.tracked_nodes) {
    py::dict e;
    e["node"] = t.node, e["position"] = py::make_tuple(t.position.x, t.position.y), e["displacement"] = pairs_of(t.displacement);
    e["temperature"] = t.temperature;
    nodes.append(e);
  }
  for (const auto& t : r.tracked_stress_points) {
    py::list rows;
    py::list user;
    for (const auto& sp : t.states) rows.append(stress_point_row(t.element, sp)), user.append(sp.user_state);
    py::dict e;
    e["user_state"] = user;
    e["position"] = py::make_tuple(t.position.x, t.position.y), e["states"] = rows;
    stress_points.append(e);
  }
  py::dict d;
  d["nodes"] = nodes, d["stress_points"] = stress_points;
  return d;
}

const char* trial_outcome_key(grain::geo::StepTrial::Outcome o) {
  using O = grain::geo::StepTrial::Outcome;
  switch (o) {
    case O::Accepted: return "accepted";
    case O::NotConverged: return "not_converged";
    case O::TooLong: return "too_long";
    case O::TurnsBack: return "turns_back";
    default: return "recalculated";
  }
}

py::dict journal_dict(const grain::geo::PhaseJournal& j) {
  py::list trials;
  for (const grain::geo::StepTrial& t : j.trials)
    trials.append(py::make_tuple(t.start, t.increment, t.time_increment, t.arc_length, t.second_try, t.iterations, t.errors,
                                 trial_outcome_key(t.outcome), t.duration));
  py::dict d;
  d["calculated"] = j.calculated, d["started"] = j.started, d["duration"] = j.duration, d["unknowns"] = j.unknowns;
  d["tolerance"] = j.tolerance, d["first_step"] = j.first_step, d["local_error"] = j.local_error;
  d["max_steps"] = j.max_steps, d["max_iterations"] = j.max_iterations, d["threads"] = j.threads;
  d["trials"] = trials, d["warnings"] = j.warnings;
  return d;
}

py::dict phase_dict(const grain::geo::PhaseResult& r, bool modal) {
  py::dict d;
  d["completed"] = r.completed;
  d["sum_m_stage"] = r.sum_m_stage;
  d["steps"] = r.steps;
  d["iterations"] = r.iterations;
  d["message"] = r.message;
  py::list disp;
  for (const Point2& u : r.displacement) disp.append(py::make_tuple(u.x, u.y));
  d["displacement"] = disp;
  d["mesh_motion"] = pairs_of(r.mesh_motion);
  py::list unrestrained;
  for (const grain::geo::UnrestrainedPart& u : r.unrestrained) {
    py::dict part;
    part["nodes"] = u.nodes;
    part["clusters"] = u.clusters;
    part["centre"] = py::make_tuple(u.centre.x, u.centre.y);
    part["x"] = u.x, part["y"] = u.y, part["rotation"] = u.rotation, part["internal"] = u.internal;
    unrestrained.append(part);
  }
  d["unrestrained"] = unrestrained;
  py::list reaction;
  for (const Point2& f : r.reaction) reaction.append(py::make_tuple(f.x, f.y));
  d["reaction"] = reaction;
  py::list rows, user;
  for (std::size_t e = 0; e < r.stress.size(); ++e)
    for (const auto& sp : r.stress[e]) rows.append(stress_point_row(static_cast<int>(e), sp)), user.append(sp.user_state);
  d["stress_points"] = rows, d["user_state"] = user;
  d["element_active"] = r.element_active;
  d["sum_msf"] = r.sum_msf;
  py::list history;
  for (const auto& h : r.history)
    history.append(py::make_tuple(h.sum_m_stage, h.sum_msf, h.max_displacement, h.iterations, h.time));
  d["history"] = history;
  d["time"] = r.time;
  d["pore_pressure"] = r.pore_pressure;
  d["structures"] = structures_dict(r.structures);
  d["dynamics"] = dynamics_dict(r.dynamics);
  d["modal"] = modal_dict(r.modal, modal);
  d["tracked"] = tracked_dict(r);
  d["thermal"] = thermal_result_dict(r.thermal);
  py::list kept;
  for (const grain::geo::PhaseResult& k : r.kept_steps) kept.append(phase_dict(k, false));
  d["kept_steps"] = kept;
  d["journal"] = journal_dict(r.journal);
  return d;
}

void Calculation::list_phases() {
  for (std::size_t i = 0; i < results.phases.size(); ++i)
    phases.append(phase_dict(results.phases[i], project.phases[i].type == grain::geo::Phase::Type::Modal));
}

const char* batch_status_name(grain::geo::BatchResult::Status s) {
  switch (s) {
    case grain::geo::BatchResult::Status::Calculated: return "calculated";
    case grain::geo::BatchResult::Status::Refused: return "refused";
    default: return "stopped";
  }
}

class ProgressRelay {
 public:
  explicit ProgressRelay(py::object callback) : callback_(std::move(callback)) {}
  bool given() const { return !callback_.is_none(); }
  template <class... Args>
  bool operator()(Args&&... args) {
    py::gil_scoped_acquire gil;
    if (error_) return false;
    try {
      const py::object r = callback_(std::forward<Args>(args)...);
      return r.is_none() || r.cast<bool>();
    } catch (...) {
      error_ = std::current_exception();
      return false;
    }
  }
  void rethrow() const {
    if (error_) std::rethrow_exception(error_);
  }

 private:
  py::object callback_;
  std::exception_ptr error_;
};

}

void bind_geo(py::module_& mod) {
  mod.def(
      "geo_user_models",
      [](const std::string& library, const std::string& convention) {
        const auto pairs = [](const std::vector<grain::geo::UserModelDescription::Quantity>& all) {
          std::vector<std::pair<std::string, std::string>> out;
          for (const auto& q : all) out.emplace_back(q.name, q.unit);
          return out;
        };
        py::list out;
        for (const auto& m : grain::geo::user_models(library, geo_py::user_convention_of(convention))) {
          py::dict d;
          d["name"] = m.name, d["parameters"] = pairs(m.parameters), d["state"] = pairs(m.state);
          d["time_dependent"] = m.time_dependent, d["reduces_strength"] = m.reduces_strength;
          out.append(d);
        }
        return out;
      },
      py::arg("library"), py::arg("convention"), "The soil models of a shared library, as it describes them.");
  mod.def(
      "geo_normal_consolidation_ratio",
      [](const py::dict& hypoplastic, double K0) {
        const double vertical = grain::geo::kHypoplasticReferencePressure;
        grain::geo::HypoplasticParameters p = geo_py::hypoplastic_of(hypoplastic);
        p.p_t = 0;
        grain::geo::validate_hypoplastic(p);
        return grain::geo::hypoplastic_normal_consolidation_ratio(p, {-K0 * vertical, -vertical, -K0 * vertical, 0});
      },
      py::arg("hypoplastic"), py::arg("K0"),
      "p_e / p of a hypoplastic clay on its state surface under the stress ratio K0.");
  mod.def(
      "geo_final_swelling",
      [](const py::dict& swelling, double pressure) {
        const grain::geo::Swelling s = geo_py::swelling_of(swelling);
        grain::geo::validate_swelling(s);
        return grain::geo::final_swelling(s, pressure);
      },
      py::arg("swelling"), py::arg("pressure"), "The final swelling strain of a rock under a compression [Pa] (Grob).");
  mod.def(
      "geo_long_term_elasticity",
      [](const py::list& units, double E, double nu) {
        const grain::geo::Viscoelasticity v = geo_py::viscoelasticity_of(units);
        grain::geo::validate_viscoelasticity(v);
        const grain::geo::LongTermElasticity e = grain::geo::long_term_elasticity(v, E, nu);
        return std::pair(e.E, e.nu);
      },
      py::arg("units"), py::arg("E"), py::arg("nu"), "E [Pa] and nu of a rock once its Kelvin-Voigt units are relaxed.");
  mod.def(
      "geo_creep_rate",
      [](const py::dict& creep, double q, double celsius) {
        const grain::geo::RockCreep c = geo_py::rock_creep_of(creep);
        grain::geo::validate_rock_creep(c);
        return grain::geo::creep_rate(c, q, celsius).value;
      },
      py::arg("creep"), py::arg("q"), py::arg("celsius"), "The equivalent creep strain rate of a rock [1/s].");
  mod.def(
      "geo_mesh_layered_rectangle",
      [](double x0, double x1, double y_bottom, double y_top, const std::vector<double>& layer_boundaries,
         const std::vector<double>& vertical_cuts, double h) {
        return geo_py::mesh_dict(engine([&] {
          return grain::geo::mesh_layered_rectangle(x0, x1, y_bottom, y_top, layer_boundaries, vertical_cuts, h);
        }));
      },
      py::arg("x0"), py::arg("x1"), py::arg("y_bottom"), py::arg("y_top"), py::arg("layer_boundaries"),
      py::arg("vertical_cuts"), py::arg("h"),
      "Structured T6 mesh of a layered rectangle: dict(nodes, elements, element_cluster, cluster_count, element_type, "
      "line_edges, point_nodes).");
  mod.def(
      "geo_partition",
      [](const py::dict& geometry) {
        const grain::geo::Geometry g = geo_py::geometry_of(geometry);
        return geo_py::partition_dict(engine([&] { return grain::geo::partition(g); }));
      },
      py::arg("geometry"),
      "Conforming partition of a geometry dict(polygons, lines, points): dict(clusters, segments, model_size).");
  mod.def(
      "geo_stratigraphy",
      [](const py::list& boreholes, double x_min, double x_max, double y_base) {
        grain::geo::Stratigraphy s{{}, x_min, x_max, y_base};
        bool water = false;
        for (const py::handle& h : boreholes) {
          geo_py::StrictDict b(h.cast<py::dict>(), "borehole");
          grain::geo::Borehole bh{b.get<double>("x"), b.get<std::vector<double>>("tops"), std::nullopt};
          if (b.has("phreatic")) {
            bh.phreatic = b.get<double>("phreatic");
            water = true;
          } else {
            b.skip("phreatic");
          }
          b.done();
          s.boreholes.push_back(std::move(bh));
        }
        py::list layers;
        for (const auto& layer : engine([&] { return grain::geo::layer_polygons(s); })) {
          py::list polygons;
          for (const auto& p : layer) {
            py::list vertices;
            for (const auto& v : p.vertices) vertices.append(geo_py::tuple_of(v));
            polygons.append(vertices);
          }
          layers.append(polygons);
        }
        py::dict d;
        d["layers"] = layers;
        if (water) {
          py::list level;
          const auto phreatic = engine([&] { return grain::geo::borehole_phreatic_level(s); });
          for (const auto& v : phreatic.points)
            level.append(geo_py::tuple_of(v));
          d["phreatic"] = level;
        } else {
          d["phreatic"] = py::none();
        }
        return d;
      },
      py::arg("boreholes"), py::arg("x_min"), py::arg("x_max"), py::arg("y_base"),
      "Soil layers of a section from boreholes dict(x, tops, phreatic): dict(layers = per layer its polygons' "
      "vertices, phreatic = the level through the boreholes or None).");
  mod.def(
      "geo_hoek_brown_constants",
      [](double sigma_ci, double m_i, double GSI, double D, const py::object& softening, double eta) {
        grain::geo::HoekBrownParameters p;
        p.sigma_ci = sigma_ci, p.m_i = m_i, p.GSI = GSI, p.D = D;
        if (!softening.is_none()) p.softening = geo_py::rock_softening_of(softening.cast<py::dict>());
        const grain::geo::HoekBrownConstants k = grain::geo::hoek_brown_constants(p, eta);
        py::dict d;
        d["m_b"] = k.m_b;
        d["s"] = k.s;
        d["a"] = k.a;
        d["sigma_t"] = k.sigma_t;
        return d;
      },
      py::arg("sigma_ci"), py::arg("m_i"), py::arg("GSI"), py::arg("D"), py::arg("softening") = py::none(), py::arg("eta") = 0.0,
      "Rock mass constants of the generalised Hoek-Brown criterion, at the plastic shear strain eta of its softening: "
      "dict(m_b, s, a, sigma_t).");
  mod.def("geo_hoek_diederichs_modulus", &grain::geo::hoek_diederichs_modulus, py::arg("E_i"), py::arg("GSI"),
          py::arg("D"), "Rock mass modulus E_rm of Hoek & Diederichs (2006) from the intact modulus E_i [Pa].");
  mod.def(
      "geo_linearised_van_genuchten",
      [](const py::dict& model) {
        const auto lin = engine([&] { return grain::geo::linearised_from_van_genuchten(geo_py::hydraulic_of(model)); });
        py::dict d;
        d["h_ps"] = lin.h_ps;
        d["h_pk"] = lin.h_pk;
        return d;
      },
      py::arg("model"), "Linearised parameters of a Van Genuchten model dict: dict(h_ps, h_pk).");
  mod.def(
      "geo_hydraulic_sets",
      [](const std::string& series) {
        using Set = grain::geo::HydraulicSet;
        const Set::Series s = series == "usda"      ? Set::Series::Usda
                              : series == "hypres"  ? Set::Series::Hypres
                              : series == "staring" ? Set::Series::Staring
                                                    : throw py::value_error("unknown series '" + series + "'");
        py::list sets;
        for (const Set& c : grain::geo::hydraulic_sets(s)) {
          const auto m = grain::geo::hydraulic_model(c);
          py::dict d;
          d["key"] = std::string(c.key), d["name"] = std::string(c.name);
          d["horizon"] = c.horizon == Set::Horizon::Topsoil ? "topsoil" : c.horizon == Set::Horizon::Subsoil ? "subsoil" : "";
          d["permeability"] = grain::geo::saturated_permeability(c), d["porosity"] = c.theta_s;
          d["g_a"] = m.g_a, d["g_n"] = m.g_n, d["g_l"] = m.g_l, d["S_res"] = m.S_res, d["S_sat"] = m.S_sat;
          sets.append(d);
        }
        return sets;
      },
      py::arg("series"),
      "Hydraulic parameters by class of soil of the series 'usda', 'hypres' or 'staring': dicts(key, name, horizon, "
      "permeability, porosity, g_a, g_n, g_l, S_res, S_sat).");
  mod.def(
      "geo_flow_steady",
      [](const py::dict& flow, const py::dict& options, const std::vector<double>& start) {
        const auto p = geo_py::flow_problem_of(flow);
        const auto o = geo_py::flow_options_of(options);
        grain::geo::FlowSolution s;
        {
          py::gil_scoped_release release;
          s = engine([&] { return grain::geo::steady_flow(p, o, start); });
        }
        return geo_py::flow_solution_dict(s);
      },
      py::arg("flow"), py::arg("options"), py::arg("start"),
      "Steady groundwater flow: dict(time, p_w, outflow, iterations, mass_balance_error).");
  mod.def(
      "geo_flow_transient",
      [](const py::dict& flow, const std::vector<double>& initial, const std::vector<double>& times,
         const py::dict& options) {
        const auto p = geo_py::flow_problem_of(flow);
        const auto o = geo_py::flow_options_of(options);
        std::vector<grain::geo::FlowSolution> steps;
        {
          py::gil_scoped_release release;
          steps = engine([&] { return grain::geo::transient_flow(p, initial, times, o); });
        }
        py::list out;
        for (const auto& s : steps) out.append(geo_py::flow_solution_dict(s));
        return out;
      },
      py::arg("flow"), py::arg("initial"), py::arg("times"), py::arg("options"),
      "Transient groundwater flow: one solution dict per time after the first.");
  mod.def(
      "geo_flow_points",
      [](const py::dict& flow, const std::vector<double>& p_w) {
        const auto p = geo_py::flow_problem_of(flow);
        const auto pts = engine([&] { return grain::geo::flow_points(p, p_w); });
        std::vector<int> element;
        std::vector<double> x, y, pw, head, S, kr, qx, qy;
        for (const auto& f : pts) {
          element.push_back(f.element), x.push_back(f.x.x), y.push_back(f.x.y), pw.push_back(f.p_w);
          head.push_back(f.head), S.push_back(f.S), kr.push_back(f.k_rel), qx.push_back(f.q.x), qy.push_back(f.q.y);
        }
        py::dict d;
        d["element"] = element, d["x"] = x, d["y"] = y, d["p_w"] = pw, d["head"] = head;
        d["S"] = S, d["k_rel"] = kr, d["qx"] = qx, d["qy"] = qy;
        return d;
      },
      py::arg("flow"), py::arg("p_w"), "Flow state at the stress points: dict of columns.");
  mod.def(
      "geo_flow_free_surface",
      [](const py::dict& flow, const std::vector<double>& p_w) {
        const auto p = geo_py::flow_problem_of(flow);
        const auto segments = engine([&] { return grain::geo::free_surface(p, p_w); });
        std::vector<std::array<double, 4>> out;
        for (const auto& s : segments) out.push_back({s.a.x, s.a.y, s.b.x, s.b.y});
        return out;
      },
      py::arg("flow"), py::arg("p_w"), "Free surface p_w = 0: segments (x_a, y_a, x_b, y_b).");
  mod.def(
      "geo_transport",
      [](const py::dict& flow, const std::vector<double>& p_w, const py::list& materials, const py::list& boundaries,
         const std::vector<double>& initial, const std::vector<double>& times, const py::dict& options) {
        const auto p = geo_py::transport_problem_of(flow, p_w, materials, boundaries);
        geo_py::StrictDict s(options, "transport options");
        grain::geo::TransportOptions o;
        o.theta = s.get<double>("theta");
        o.stabilized = s.get<bool>("stabilized");
        o.startup_steps = s.get<int>("startup_steps");
        s.done();
        std::vector<grain::geo::TransportSolution> steps;
        {
          py::gil_scoped_release release;
          steps = engine([&] { return grain::geo::transient_transport(p, initial, times, o); });
        }
        py::list out;
        for (const auto& t : steps) {
          py::dict d;
          d["time"] = t.time, d["c"] = t.c, d["outflow"] = t.outflow, d["mass"] = t.mass;
          out.append(d);
        }
        return out;
      },
      py::arg("flow"), py::arg("p_w"), py::arg("materials"), py::arg("boundaries"), py::arg("initial"),
      py::arg("times"), py::arg("options"),
      "Solute transport on a flow state: one dict(time, c, outflow, mass) per time after the first.");
  mod.def(
      "geo_flow_boundary_outflow",
      [](const py::dict& flow, const std::vector<double>& outflow, const std::pair<double, double>& a,
         const std::pair<double, double>& b, double arc_angle) {
        const auto p = geo_py::flow_problem_of(flow);
        grain::geo::FlowSolution s;
        s.outflow = outflow;
        return engine([&] {
          return grain::geo::boundary_outflow(p, s, geo_py::point_of(a), geo_py::point_of(b), arc_angle);
        });
      },
      py::arg("flow"), py::arg("outflow"), py::arg("a"), py::arg("b"), py::arg("arc_angle"),
      "Water leaving the soil through the nodes on a segment or an arc.");
  mod.def(
      "geo_import_dxf",
      [](const std::string& path, double scale) {
        const grain::geo::DxfGeometry d =
            engine([&] { return grain::geo::geometry_from_dxf(grain::read_dxf_file(path), scale); });
        py::dict out;
        out["geometry"] = geo_py::geometry_dict(d.geometry);
        out["polygon_layers"] = d.polygon_layers;
        out["line_layers"] = d.line_layers;
        out["point_layers"] = d.point_layers;
        out["skipped"] = d.skipped;
        return out;
      },
      py::arg("path"), py::arg("scale"),
      "Geometry of an ASCII DXF drawing: dict(geometry, polygon_layers, line_layers, point_layers, skipped).");
  mod.def(
      "geo_mesh_geometry",
      [](const py::dict& geometry, const py::dict& options, const py::object& progress) {
        const grain::geo::Geometry g = geo_py::geometry_of(geometry);
        grain::geo::MeshOptions o = geo_py::mesh_options_of(options);
        geo_py::ProgressRelay relay(progress);
        if (relay.given()) o.on_progress = [&relay](double fraction) { return relay(fraction); };
        grain::geo::GeometryMesh m;
        try {
          py::gil_scoped_release release;
          m = engine([&] { return grain::geo::mesh_geometry(g, o); });
        } catch (...) {
          relay.rethrow();
          throw;
        }
        py::dict d;
        d["mesh"] = geo_py::mesh_dict(m.mesh);
        d["partition"] = geo_py::partition_dict(m.partition);
        d["report"] = geo_py::report_dict(m.report);
        return d;
      },
      py::arg("geometry"), py::arg("options"), py::arg("progress") = py::none(),
      "Constrained Delaunay mesh (Ruppert refinement) of a geometry dict: dict(mesh, partition, report); options "
      "dict(element_type, coarseness, min_angle [degrees], gradation, max_elements); progress(fraction) -> bool "
      "or None, False stops with 'maillage interrompu'.");
  mod.def(
      "geo_rayleigh_damping",
      [](double xi_1, double f_1, double xi_2, double f_2) {
        const auto r = engine([&] { return grain::geo::rayleigh_damping(xi_1, f_1, xi_2, f_2); });
        return std::make_pair(r.alpha, r.beta);
      },
      py::arg("xi_1"), py::arg("f_1"), py::arg("xi_2"), py::arg("f_2"),
      "The Rayleigh coefficients (alpha [1/s], beta [s]) giving the damping ratios xi_1 at f_1 and xi_2 at f_2 [Hz].");
  mod.def(
      "geo_motion_history",
      [](const std::string& quantity, const py::dict& signal, const std::vector<double>& times) {
        const grain::geo::ImposedMotion m = geo_py::motion_of(py::make_tuple(quantity, signal));
        std::vector<std::tuple<double, double, double>> out;
        engine([&] {
          const grain::geo::MotionHistory h(m);
          for (double t : times) {
            const grain::geo::Motion x = h.at(t);
            out.emplace_back(x.u, x.v, x.a);
          }
          return 0;
        });
        return out;
      },
      py::arg("quantity"), py::arg("signal"), py::arg("times"),
      "The displacement [m], velocity [m/s] and acceleration [m/s2] at `times` of an imposed motion given by one of the "
      "three: rows (u, v, a).");
  mod.def(
      "geo_motion_record",
      [](const std::string& content, const std::string& quantity, double unit, std::optional<double> time_step) {
        const auto r = engine([&] {
          return grain::geo::read_motion_record(content, {geo_py::motion_quantity_of(quantity), unit, time_step});
        });
        using Format = grain::geo::RecordFormat;
        py::dict d;
        d["format"] = r.format == Format::At2 ? "at2" : r.format == Format::Smc ? "smc" : "columns";
        d["title"] = r.title;
        d["quantity"] = geo_py::name_of(r.quantity);
        d["times"] = r.times, d["values"] = r.values, d["time_step"] = r.time_step;
        return d;
      },
      py::arg("content"), py::arg("quantity"), py::arg("unit"), py::arg("time_step"),
      "Reads the content of a strong-motion file (AT2, SMC, or one or two columns, for which `quantity`, `unit` and "
      "`time_step` are given): dict(format, title, quantity, times [s], values [SI], time_step (None: uneven)).");
  mod.def(
      "geo_motion_integrated",
      [](const std::vector<double>& acceleration, double dt) {
        const auto m = engine([&] { return grain::geo::integrate_motion(acceleration, dt); });
        return std::make_pair(m.velocity, m.displacement);
      },
      py::arg("acceleration"), py::arg("dt"), "The velocity [m/s] and the displacement [m] of an acceleration [m/s2], from rest.");
  mod.def(
      "geo_motion_baseline_corrected",
      [](const std::vector<double>& acceleration, double dt, int degree) {
        return engine([&] { return grain::geo::baseline_corrected(acceleration, dt, degree); });
      },
      py::arg("acceleration"), py::arg("dt"), py::arg("degree"),
      "The acceleration less the polynomial whose displacement fits that of the record best.");
  mod.def(
      "geo_motion_filtered",
      [](const std::vector<double>& values, double dt, int order, std::optional<double> low, std::optional<double> high,
         bool zero_phase) {
        return engine([&] { return grain::geo::filtered(values, dt, {order, low, high, zero_phase}); });
      },
      py::arg("values"), py::arg("dt"), py::arg("order"), py::arg("low"), py::arg("high"), py::arg("zero_phase"),
      "The values through a Butterworth filter of corners low and high [Hz] (None: no corner).");
  mod.def(
      "geo_motion_resampled",
      [](const std::vector<double>& times, const std::vector<double>& values, double new_dt) {
        return engine([&] { return grain::geo::resampled(times, values, new_dt); });
      },
      py::arg("times"), py::arg("values"), py::arg("new_dt"), "The values at a constant step, by linear interpolation.");
  mod.def(
      "geo_motion_fourier_spectrum",
      [](const std::vector<double>& values, double dt) {
        const auto s = engine([&] { return grain::geo::fourier_spectrum(values, dt); });
        return std::make_pair(s.frequencies, s.values);
      },
      py::arg("values"), py::arg("dt"), "The frequencies [Hz] and the complex Fourier spectrum [unit s] of a series.");
  mod.def(
      "geo_motion_transfer_function",
      [](const std::vector<double>& input, const std::vector<double>& output, double dt) {
        const auto h = engine([&] { return grain::geo::transfer_function(input, output, dt); });
        return std::make_pair(h.frequencies, h.amplification);
      },
      py::arg("input"), py::arg("output"), py::arg("dt"),
      "The frequencies [Hz] the input holds and the ratio of the amplitudes of the Fourier spectra, output / input.");
  mod.def(
      "geo_motion_measures",
      [](const std::vector<double>& acceleration, double dt) {
        const auto m = engine([&] { return grain::geo::motion_measures(acceleration, dt); });
        py::dict d;
        d["peak_acceleration"] = m.peak_acceleration, d["peak_velocity"] = m.peak_velocity;
        d["peak_displacement"] = m.peak_displacement, d["arias_intensity"] = m.arias_intensity;
        d["start"] = m.start, d["end"] = m.end, d["cumulated"] = m.cumulated;
        return d;
      },
      py::arg("acceleration"), py::arg("dt"),
      "dict(peak_acceleration, peak_velocity, peak_displacement, arias_intensity [m/s], start, end (5 and 95 % of it) [s], "
      "cumulated (the intensity at each sample)) of an acceleration [m/s2].");
  mod.def(
      "geo_recovered_values",
      [](const py::dict& mesh, const std::vector<std::vector<double>>& values, const std::string& recovery) {
        const grain::geo::Mesh m = geo_py::mesh_of(mesh);
        if (values.size() != m.elements.size()) throw py::value_error("values: one list per element of the mesh");
        return grain::geo::recovered_values(m, values, geo_py::recovery_of(recovery));
      },
      py::arg("mesh"), py::arg("values"), py::arg("recovery"),
      "The values at the nodes of each element recovered from those at its stress points (one list per element, empty "
      "without values), continuous inside a cluster; recovery: 'extrapolation' or 'patch'.");
  mod.def(
      "geo_nodal_means",
      [](const py::dict& mesh, const std::vector<std::vector<double>>& values) {
        return grain::geo::nodal_means(geo_py::mesh_of(mesh), values);
      },
      py::arg("mesh"), py::arg("values"),
      "One value per node of the mesh, the mean over the clusters around it of values given at the nodes of each "
      "element; NaN at a node without any.");
  mod.def(
      "geo_mesh_section",
      [](const py::dict& mesh, const std::array<double, 2>& a, const std::array<double, 2>& b, const std::vector<bool>& active) {
        const grain::geo::Mesh m = geo_py::mesh_of(mesh);
        const grain::geo::MeshSection section = grain::geo::mesh_section(m, {a[0], a[1]}, {b[0], b[1]}, active);
        std::vector<std::tuple<int, double, double>> pieces;
        for (const auto& p : section.pieces) pieces.emplace_back(p.element, p.start, p.end);
        std::vector<std::pair<double, int>> points;
        std::vector<std::vector<double>> weights;
        for (const auto& p : grain::geo::section_points(m, section)) {
          points.emplace_back(p.s, p.piece);
          const grain::geo::ShapeVector N = grain::geo::shape_at(m, p.at);
          weights.emplace_back(N.data(), N.data() + N.size());
        }
        py::dict d;
        d["pieces"] = pieces;
        d["points"] = points;
        d["weights"] = weights;
        return d;
      },
      py::arg("mesh"), py::arg("start"), py::arg("end"), py::arg("active"),
      "The section of a mesh along a straight line: dict(pieces: (element, start, end) abscissae from the start [m]; "
      "points: (s, piece); weights: per point, the shape functions of the nodes of the element of its piece).");
  mod.def(
      "geo_section_forces",
      [](const py::dict& mesh, const std::array<double, 2>& a, const std::array<double, 2>& b, const std::vector<bool>& active,
         const std::vector<std::vector<double>>& xx, const std::vector<std::vector<double>>& yy,
         const std::vector<std::vector<double>>& xy, bool axisymmetric) {
        const grain::geo::Mesh m = geo_py::mesh_of(mesh);
        const auto f = grain::geo::section_forces(m, grain::geo::mesh_section(m, {a[0], a[1]}, {b[0], b[1]}, active),
                                                  {xx, yy, xy}, axisymmetric);
        return std::array<double, 4>{f.normal, f.shear, f.moment, f.length};
      },
      py::arg("mesh"), py::arg("start"), py::arg("end"), py::arg("active"), py::arg("xx"), py::arg("yy"), py::arg("xy"),
      py::arg("axisymmetric"),
      "(N, V, M, length): the resultant across a section of the stresses given at the nodes of each element, tension "
      "positive, per metre (axisymmetric: per radian), M about the middle of the line.");
  mod.def(
      "geo_stress_measures",
      [](const std::vector<std::array<double, 4>>& stresses) {
        std::vector<std::array<double, 7>> rows;
        rows.reserve(stresses.size());
        for (const auto& s : stresses) {
          const auto m = grain::geo::stress_measures({s[0], s[1], s[2], s[3]});
          rows.push_back({m.s_1, m.s_2, m.s_3, m.direction, m.p, m.q, m.lode});
        }
        return rows;
      },
      py::arg("stresses"),
      "One row (s_1, s_2, s_3, direction, p, q, lode) per plane strain stress (xx, yy, zz, xy), tension positive: the "
      "principal stresses, the most compressive first, the direction of the most compressive one of the plane from x "
      "[rad], p and q, compression positive, and the Lode angle [rad]; NaN where undefined.");
  mod.def(
      "geo_strain_measures",
      [](const std::vector<std::array<double, 4>>& strains) {
        std::vector<std::array<double, 6>> rows;
        rows.reserve(strains.size());
        for (const auto& e : strains) {
          const auto m = grain::geo::strain_measures({e[0], e[1], e[2], e[3]});
          rows.push_back({m.e_1, m.e_2, m.e_3, m.volumetric, m.deviatoric, m.shear});
        }
        return rows;
      },
      py::arg("strains"),
      "One row (e_1, e_2, e_3, volumetric, deviatoric, shear) per strain (xx, yy, zz, gamma_xy), tension positive: "
      "eps_q = sqrt(2/3 e:e), gamma_s = sqrt(2 e:e).");
  py::class_<geo_py::Calculation>(mod, "GeoCalculation", "A geotechnical calculation: its phases and their exports.")
      .def_readonly("phases", &geo_py::Calculation::phases, "One dict per phase, in the order of the project.")
      .def(
          "journal", [](const geo_py::Calculation& c) { return grain::geo::journal_text(c.project, c.results); },
          "The journal of the calculation, a French text: settings, trials of the steps, warnings and durations of each phase.")
      .def(
          "csv",
          [](const geo_py::Calculation& c, int phase, const std::string& content, const std::string& recovery, char separator, char decimal) {
            return engine([&] {
              return grain::geo::csv_text(grain::geo::export_grid(c.project, c.results, phase, geo_py::export_content_of(content),
                                                                  geo_py::recovery_of(recovery)),
                                          {separator, decimal});
            });
          },
          py::arg("phase"), py::arg("content"), py::arg("recovery"), py::arg("separator"), py::arg("decimal"),
          "The table of a phase (from 0), a header, then a line per point; content: 'soil', 'stress_points' or 'structures'.")
      .def(
          "write_paraview",
          [](const geo_py::Calculation& c, const std::string& base, const std::string& recovery) {
            return engine([&] { return grain::geo::write_paraview(c.project, c.results, base, geo_py::recovery_of(recovery)); });
          },
          py::arg("base"), py::arg("recovery"),
          "Writes the VTU files of the phases and their PVD collections beside base (a path without extension); returns their paths.");
  mod.def(
      "geo_run_batch",
      [](const std::vector<py::dict>& projects, const py::dict& options, int workers, const py::object& progress) {
        std::vector<grain::geo::Project> all;
        for (const py::dict& p : projects) all.push_back(geo_py::project_of(p));
        grain::geo::BatchOptions o;
        o.run = geo_py::options_of(options);
        o.workers = workers;
        geo_py::ProgressRelay relay(progress);
        if (relay.given())
          o.on_step = [&relay](std::size_t i, const grain::geo::RunOptions::Progress& s) {
            return relay(i, s.phase, s.step, s.iterations, s.sum_m_stage, s.sum_msf, s.time);
          };
        std::vector<grain::geo::BatchResult> results;
        {
          py::gil_scoped_release release;
          results = engine([&] { return grain::geo::run_batch(all, o); });
        }
        relay.rethrow();
        std::vector<std::tuple<std::string, std::unique_ptr<geo_py::Calculation>, std::string, double>> out;
        for (std::size_t i = 0; i < all.size(); ++i) {
          grain::geo::BatchResult& r = results[i];
          std::unique_ptr<geo_py::Calculation> done;
          if (!r.results.phases.empty()) {
            done = std::make_unique<geo_py::Calculation>();
            done->project = std::move(all[i]), done->results = std::move(r.results);
            done->list_phases();
          }
          out.emplace_back(geo_py::batch_status_name(r.status), std::move(done), r.message, r.seconds);
        }
        return out;
      },
      py::arg("projects"), py::arg("options"), py::arg("workers"), py::arg("progress") = py::none(),
      "Runs independent geotechnical projects (raw dicts), `workers` at once (0: the threads of the machine); one tuple per project: "
      "status ('calculated', 'refused' or 'stopped'), its GeoCalculation or None, the reason of a refusal, the seconds it took. "
      "progress(project, phase, step, iterations, sum_m_stage, sum_msf, time): False stops the queue.");
  mod.def(
      "geo_run",
      [](const py::dict& project, const py::dict& options, const py::object& progress) {
        auto done = std::make_unique<geo_py::Calculation>();
        done->project = geo_py::project_of(project);
        const grain::geo::Project& p = done->project;
        grain::geo::RunOptions o = geo_py::options_of(options);
        geo_py::ProgressRelay relay(progress);
        if (relay.given())
          o.on_step = [&relay](const grain::geo::RunOptions::Progress& s) {
            return relay(s.phase, s.step, s.iterations, s.sum_m_stage, s.sum_msf, s.time);
          };
        grain::geo::Results& r = done->results;
        {
          py::gil_scoped_release release;
          r = engine([&] { return grain::geo::run(p, o); });
        }
        relay.rethrow();
        done->list_phases();
        return done;
      },
      py::arg("project"), py::arg("options"), py::arg("progress") = py::none(),
      "Runs the phases of a geotechnical project (raw dicts) and returns its GeoCalculation, whose phases are dicts: completed, sum_m_stage, steps, "
      "iterations, message, displacement, reaction, stress_points (element, x, y, sxx, syy, szz, sxy, p_w, status, p_excess, "
      "p_water, saturation, stiffness_ratio, undrained_strength, exx, eyy, ezz, gxy, relative_shear, gamma_p, "
      "preconsolidation, temperature, ice, and for a Concrete age, E, f_cy, f_ty, H_c, H_t and the two utilisations), "
      "element_active, sum_msf, history (sum_m_stage, sum_msf, max_displacement, iterations, time), time, structures "
      "(plates, geogrids, interfaces, anchor_forces, rotation, hinges, embedded_beams, point_springs, line_springs), "
      "dynamics (None, or the records of a dynamic phase: times, nodes, stresses, snapshots, velocity, acceleration, "
      "peaks, time_step, substeps, critical_time_step, max_frequency), "
      "modal (None, or the modes of a modal phase: frequency, shape, participation, effective_mass, total_mass), "
      "kept_steps (the states during the phase, dicts of the same keys); "
      "progress(phase, step, iterations, sum_m_stage, sum_msf, time) -> bool or None after every accepted step, False "
      "stops the calculation.");
}
