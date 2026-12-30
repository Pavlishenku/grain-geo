namespace lem_py {

using geo_py::StrictDict;
using grain::geo::Point2;
namespace lem = grain::lem;

template <class T, std::size_t N>
T choice(const std::string& name, const std::pair<const char*, T> (&table)[N], const char* what) {
  for (const auto& [n, value] : table)
    if (name == n) return value;
  throw py::value_error(std::string(what) + ": unknown value '" + name + "'");
}

constexpr std::pair<const char*, lem::Method> kMethods[] = {
    {"fellenius", lem::Method::Fellenius},
    {"bishop_simplified", lem::Method::BishopSimplified},
    {"janbu_simplified", lem::Method::JanbuSimplified},
    {"janbu_corrected", lem::Method::JanbuCorrected},
    {"janbu_generalised", lem::Method::JanbuGeneralised},
    {"spencer", lem::Method::Spencer},
    {"morgenstern_price", lem::Method::MorgensternPrice},
    {"corps_of_engineers_1", lem::Method::CorpsOfEngineers1},
    {"corps_of_engineers_2", lem::Method::CorpsOfEngineers2},
    {"lowe_karafiath", lem::Method::LoweKarafiath},
    {"sarma", lem::Method::Sarma}};
constexpr std::pair<const char*, lem::Direction> kDirections[] = {
    {"automatic", lem::Direction::Automatic}, {"left", lem::Direction::Left}, {"right", lem::Direction::Right}};
constexpr std::pair<const char*, lem::IntersliceFunction::Kind> kInterslice[] = {
    {"constant", lem::IntersliceFunction::Kind::Constant},
    {"half_sine", lem::IntersliceFunction::Kind::HalfSine},
    {"trapezoid", lem::IntersliceFunction::Kind::Trapezoid},
    {"table", lem::IntersliceFunction::Kind::Table}};
constexpr std::pair<const char*, lem::SlopeMaterial::Strength> kStrengths[] = {
    {"mohr_coulomb", lem::SlopeMaterial::Strength::MohrCoulomb},
    {"impenetrable", lem::SlopeMaterial::Strength::Impenetrable},
    {"envelope", lem::SlopeMaterial::Strength::Envelope},
    {"hoek_brown", lem::SlopeMaterial::Strength::HoekBrown},
    {"anisotropic", lem::SlopeMaterial::Strength::Anisotropic}};
constexpr std::pair<const char*, lem::SlopeMaterial::Suction> kSuctions[] = {
    {"ignored", lem::SlopeMaterial::Suction::Ignored},
    {"fredlund", lem::SlopeMaterial::Suction::Fredlund},
    {"vanapalli", lem::SlopeMaterial::Suction::Vanapalli}};
constexpr std::pair<const char*, lem::Reinforcement::Action> kActions[] = {
    {"active", lem::Reinforcement::Action::Active}, {"passive", lem::Reinforcement::Action::Passive}};
constexpr std::pair<const char*, lem::Reinforcement::Orientation> kOrientations[] = {
    {"axial", lem::Reinforcement::Orientation::Axial}, {"tangent", lem::Reinforcement::Orientation::Tangent}};
constexpr std::pair<const char*, lem::ReinforcementForce::Limit> kLimits[] = {
    {"tension", lem::ReinforcementForce::Limit::Tension},
    {"pull_out", lem::ReinforcementForce::Limit::PullOut},
    {"head", lem::ReinforcementForce::Limit::Head}};
constexpr std::pair<const char*, lem::SlopeMaterial::PoreWater> kPoreWater[] = {
    {"model", lem::SlopeMaterial::PoreWater::Model},
    {"ratio", lem::SlopeMaterial::PoreWater::Ratio},
    {"none", lem::SlopeMaterial::PoreWater::None}};
constexpr std::pair<const char*, lem::SlopeWarning::Kind> kWarnings[] = {
    {"negative_normal", lem::SlopeWarning::Kind::NegativeNormal},
    {"negative_interslice", lem::SlopeWarning::Kind::NegativeInterslice},
    {"thrust_outside", lem::SlopeWarning::Kind::ThrustOutside}};

Point2 point_of(const std::pair<double, double>& p) { return {p.first, p.second}; }

void strength_into(StrictDict& s, lem::SlopeMaterial& m) {
  using Strength = lem::SlopeMaterial::Strength;
  m.strength = choice(s.get<std::string>("strength"), kStrengths, "slope material strength");
  if (m.strength == Strength::Envelope) {
    m.envelope = geo_py::points_of(s.get<std::vector<std::pair<double, double>>>("envelope"));
  } else if (m.strength == Strength::HoekBrown) {
    m.rock = {s.get<double>("sigma_ci"), s.get<double>("m_i"), s.get<double>("GSI"), s.get<double>("D")};
  } else if (m.strength == Strength::Anisotropic) {
    for (const auto& [angle, c, phi] : s.get<std::vector<std::tuple<double, double, double>>>("anisotropy"))
      m.anisotropy.push_back({angle, c, phi});
  } else if (m.strength == Strength::MohrCoulomb) {
    m.c = s.get<double>("c");
    m.phi = s.get<double>("phi");
    m.c_inc = s.get<double>("c_inc");
    m.y_ref = s.get<double>("y_ref");
    m.suction = choice(s.get<std::string>("suction"), kSuctions, "slope material suction");
    m.max_suction = s.get<double>("max_suction");
    m.phi_b = s.get<double>("phi_b");
    if (s.has("retention")) m.retention = geo_py::hydraulic_of(s.get<py::dict>("retention"));
    else s.skip("retention");
  }
}

lem::SlopeMaterial material_of(const py::dict& d) {
  StrictDict s(d, "slope material");
  lem::SlopeMaterial m;
  m.name = s.get<std::string>("name");
  m.gamma_unsat = s.get<double>("gamma_unsat");
  m.gamma_sat = s.get<double>("gamma_sat");
  strength_into(s, m);
  if (s.has("undrained_envelope")) {
    const auto [c_R, phi_R] = s.get<std::pair<double, double>>("undrained_envelope");
    m.consolidated_undrained = lem::SlopeMaterial::ConsolidatedUndrained{c_R, phi_R};
  } else {
    s.skip("undrained_envelope");
  }
  m.pore_water = choice(s.get<std::string>("pore_water"), kPoreWater, "slope material pore_water");
  m.r_u = s.get<double>("r_u");
  s.done();
  return m;
}

lem::Reinforcement reinforcement_of(const py::dict& d) {
  StrictDict s(d, "reinforcement");
  lem::Reinforcement r;
  r.name = s.get<std::string>("name");
  r.head = point_of(s.get<std::pair<double, double>>("head"));
  r.tip = point_of(s.get<std::pair<double, double>>("tip"));
  r.tensile_strength = s.get<double>("tensile_strength");
  r.bond_strength = s.get<double>("bond_strength");
  r.bonded_length = s.get<double>("bonded_length");
  r.head_strength = s.get<double>("head_strength");
  r.spacing = s.get<double>("spacing");
  r.action = choice(s.get<std::string>("action"), kActions, "reinforcement action");
  r.orientation = choice(s.get<std::string>("orientation"), kOrientations, "reinforcement orientation");
  s.done();
  return r;
}

void loads_into(StrictDict& s, lem::SlopeModel& m) {
  for (const py::dict& load : s.get<std::vector<py::dict>>("line_loads")) m.line_loads.push_back(geo_py::line_load_of(load));
  for (const auto& [x, y, fx, fy] : s.get<std::vector<std::tuple<double, double, double, double>>>("concentrated_loads"))
    m.concentrated_loads.push_back({{x, y}, fx, fy});
  for (const py::dict& bar : s.get<std::vector<py::dict>>("reinforcements"))
    m.reinforcements.push_back(reinforcement_of(bar));
  if (s.has("tension_crack")) {
    const auto [depth, water] = s.get<std::pair<double, double>>("tension_crack");
    m.tension_crack = lem::TensionCrack{depth, water};
  } else {
    s.skip("tension_crack");
  }
  if (s.has("pore_field")) {
    StrictDict f(s.get<py::dict>("pore_field"), "pore pressure field");
    m.pore_field = lem::PorePressureField{geo_py::mesh_of(f.get<py::dict>("mesh")), f.get<std::vector<double>>("p_w")};
    f.done();
  } else {
    s.skip("pore_field");
  }
}

lem::SlopeModel slope_of(const py::dict& d) {
  StrictDict s(d, "slope");
  lem::SlopeModel m;
  m.geometry = geo_py::geometry_of(s.get<py::dict>("geometry"));
  m.polygon_material = s.get<std::vector<int>>("polygon_material");
  for (const py::dict& material : s.get<std::vector<py::dict>>("materials")) m.materials.push_back(material_of(material));
  m.phreatic.points = geo_py::points_of(s.get<std::vector<std::pair<double, double>>>("phreatic"));
  m.gamma_w = s.get<double>("gamma_w");
  m.k_h = s.get<double>("k_h");
  m.k_v = s.get<double>("k_v");
  loads_into(s, m);
  s.done();
  return m;
}

lem::SlipSurface surface_of(const py::dict& d) {
  StrictDict s(d, "slip surface");
  const std::string kind = s.get<std::string>("kind");
  lem::SlipSurface out;
  if (kind == "circle") {
    out = lem::circle(point_of(s.get<std::pair<double, double>>("centre")), s.get<double>("radius"));
  } else if (kind == "polyline") {
    out = lem::polyline(geo_py::points_of(s.get<std::vector<std::pair<double, double>>>("points")));
    if (s.has("moment_axis")) out.moment_axis = point_of(s.get<std::pair<double, double>>("moment_axis"));
    else s.skip("moment_axis");
    out.side_angles = s.get<std::vector<double>>("side_angles");
  } else {
    throw py::value_error("slip surface: kind 'circle' or 'polyline', got '" + kind + "'");
  }
  s.done();
  return out;
}

lem::AnalysisOptions options_of(const py::dict& d) {
  StrictDict s(d, "slope analysis options");
  lem::AnalysisOptions o;
  o.method = choice(s.get<std::string>("method"), kMethods, "method");
  StrictDict f(s.get<py::dict>("interslice"), "interslice function");
  o.interslice.kind = choice(f.get<std::string>("kind"), kInterslice, "interslice function");
  o.interslice.start = f.get<double>("start");
  o.interslice.end = f.get<double>("end");
  o.interslice.s = f.get<std::vector<double>>("s");
  o.interslice.f = f.get<std::vector<double>>("f");
  f.done();
  o.thrust_ratio = s.get<double>("thrust_ratio");
  o.slices = s.get<int>("slices");
  o.tolerance = s.get<double>("tolerance");
  o.max_iterations = s.get<int>("max_iterations");
  o.direction = choice(s.get<std::string>("direction"), kDirections, "direction");
  s.done();
  return o;
}

template <class T, std::size_t N>
const char* name_of(T value, const std::pair<const char*, T> (&table)[N]) {
  for (const auto& [n, v] : table)
    if (v == value) return n;
  return "";
}

template <class R, class T>
std::vector<T> column(const std::vector<R>& rows, T R::* field) {
  std::vector<T> out;
  out.reserve(rows.size());
  for (const R& r : rows) out.push_back(r.*field);
  return out;
}

py::dict result_dict(const lem::SlopeResult& r) {
  using S = lem::SliceResult;
  using I = lem::InterfaceResult;
  py::dict d, slices, interfaces;
  d["factor"] = r.factor;
  d["F_moment"] = r.F_moment;
  d["F_force"] = r.F_force;
  d["lambda"] = r.lambda;
  d["janbu_f0"] = r.janbu_f0;
  d["critical_acceleration"] = r.critical_acceleration;
  d["method"] = name_of(r.method, kMethods);
  d["direction"] = name_of(r.direction, kDirections);
  std::vector<std::pair<double, double>> surface;
  for (const Point2& p : r.surface) surface.emplace_back(p.x, p.y);
  d["surface"] = surface;
  d["weight"] = r.weight;
  d["depth"] = r.depth;
  d["iterations"] = r.iterations;
  const std::pair<const char*, double S::*> slice_fields[] = {
      {"x_left", &S::x_left},   {"x_right", &S::x_right},     {"base_left", &S::base_left}, {"base_right", &S::base_right},
      {"top_left", &S::top_left}, {"top_right", &S::top_right}, {"alpha", &S::alpha},       {"length", &S::length},
      {"weight", &S::weight},   {"u", &S::u},                 {"N", &S::N},                 {"S", &S::S},
      {"c", &S::c},             {"phi", &S::phi}};
  for (const auto& [name, field] : slice_fields) slices[name] = column(r.slices, field);
  slices["material"] = column(r.slices, &S::material);
  d["slices"] = slices;
  const std::pair<const char*, double I::*> interface_fields[] = {
      {"x", &I::x}, {"base", &I::base}, {"top", &I::top}, {"E", &I::E},
      {"X", &I::X}, {"thrust", &I::thrust}, {"side_angle", &I::side_angle}};
  for (const auto& [name, field] : interface_fields) interfaces[name] = column(r.interfaces, field);
  d["interfaces"] = interfaces;
  py::list bars;
  for (const lem::ReinforcementForce& f : r.reinforcements)
    bars.append(py::make_tuple(f.reinforcement, std::make_pair(f.at.x, f.at.y), f.available, name_of(f.limit, kLimits)));
  d["reinforcements"] = bars;
  py::list warnings;
  for (const lem::SlopeWarning& w : r.warnings)
    warnings.append(py::make_tuple(name_of(w.kind, kWarnings), w.where, w.message));
  d["warnings"] = warnings;
  return d;
}

using RangeTuple = std::tuple<double, double, int>;
lem::Range range_of(const RangeTuple& r) { return {std::get<0>(r), std::get<1>(r), std::get<2>(r)}; }

lem::CircleGrid circle_grid_of(StrictDict& s) {
  lem::CircleGrid g;
  g.x = range_of(s.get<RangeTuple>("x"));
  g.y = range_of(s.get<RangeTuple>("y"));
  g.radius = range_of(s.get<RangeTuple>("radius"));
  using Pair = std::pair<double, double>;
  for (const auto& [a, b] : s.get<std::vector<std::pair<Pair, Pair>>>("tangents"))
    g.tangents.push_back({point_of(a), point_of(b)});
  g.refinements = s.get<int>("refinements");
  return g;
}

lem::EntryExit entry_exit_of(StrictDict& s) {
  lem::EntryExit e;
  e.left = range_of(s.get<RangeTuple>("left"));
  e.right = range_of(s.get<RangeTuple>("right"));
  e.radii = s.get<int>("radii");
  e.refinements = s.get<int>("refinements");
  return e;
}

lem::BlockSearch block_search_of(StrictDict& s) {
  lem::BlockSearch b;
  for (const auto& [x, y] : s.get<std::vector<std::pair<RangeTuple, RangeTuple>>>("windows"))
    b.windows.push_back({range_of(x), range_of(y)});
  b.left_angle = range_of(s.get<RangeTuple>("left_angle"));
  b.right_angle = range_of(s.get<RangeTuple>("right_angle"));
  return b;
}

lem::VertexSearch vertex_search_of(StrictDict& s) {
  lem::VertexSearch v;
  v.start = surface_of(s.get<py::dict>("start"));
  v.vertices = s.get<int>("vertices");
  v.passes = s.get<int>("passes");
  v.tolerance = s.get<double>("tolerance");
  v.seed = s.get<std::uint64_t>("seed");
  return v;
}

lem::SwarmSearch swarm_search_of(StrictDict& s) {
  lem::SwarmSearch w;
  w.left = range_of(s.get<RangeTuple>("left"));
  w.right = range_of(s.get<RangeTuple>("right"));
  w.depth = s.get<double>("depth");
  w.vertices = s.get<int>("vertices");
  w.particles = s.get<int>("particles");
  w.generations = s.get<int>("generations");
  w.seed = s.get<std::uint64_t>("seed");
  return w;
}

lem::SurfaceConstraints constraints_of(const py::dict& d) {
  StrictDict s(d, "surface constraints");
  lem::SurfaceConstraints c;
  c.minimum_depth = s.get<double>("minimum_depth");
  c.minimum_weight = s.get<double>("minimum_weight");
  for (const auto& zone : s.get<std::vector<std::vector<std::pair<double, double>>>>("excluded_zones"))
    c.excluded_zones.push_back(geo_py::points_of(zone));
  s.done();
  return c;
}

std::function<lem::SearchResult()> search_of(const lem::SlopeModel& model, const py::dict& d,
                                             const lem::SearchOptions& options) {
  StrictDict s(d, "search");
  const std::string kind = s.get<std::string>("kind");
  const auto run = [&](const auto& family) -> std::function<lem::SearchResult()> {
    s.done();
    return [&model, &options, family] { return lem::search(model, family, options); };
  };
  if (kind == "circle_grid") return run(circle_grid_of(s));
  if (kind == "entry_exit") return run(entry_exit_of(s));
  if (kind == "blocks") return run(block_search_of(s));
  if (kind == "vertices") return run(vertex_search_of(s));
  if (kind == "swarm") return run(swarm_search_of(s));
  throw py::value_error("search: unknown kind '" + kind + "'");
}

py::object surface_tuple(const lem::SlipSurface& s) {
  if (s.kind == lem::SlipSurface::Kind::Circle) return py::make_tuple("circle", std::make_pair(s.centre.x, s.centre.y), s.radius);
  std::vector<std::pair<double, double>> points;
  for (const Point2& p : s.points) points.emplace_back(p.x, p.y);
  py::object axis = py::none();
  if (s.moment_axis) axis = py::cast(std::make_pair(s.moment_axis->x, s.moment_axis->y));
  return py::make_tuple("polyline", points, axis);
}

py::dict search_dict(const lem::SearchResult& r) {
  py::dict d;
  d["surface"] = surface_tuple(r.surface);
  d["result"] = result_dict(r.result);
  py::list surfaces, factors;
  for (const lem::SearchResult::Candidate& c : r.candidates) surfaces.append(surface_tuple(c.surface)), factors.append(c.factor);
  d["candidates"] = surfaces;
  d["factors"] = factors;
  d["evaluated"] = r.evaluated;
  d["without_mass"] = r.without_mass;
  d["constrained"] = r.constrained;
  d["not_converged"] = r.not_converged;
  d["unsound"] = r.unsound;
  d["interrupted"] = r.interrupted;
  return d;
}

constexpr std::pair<const char*, lem::RandomParameter::Quantity> kQuantities[] = {
    {"cohesion", lem::RandomParameter::Quantity::Cohesion},
    {"friction", lem::RandomParameter::Quantity::Friction},
    {"unit_weight", lem::RandomParameter::Quantity::UnitWeight},
    {"pore_ratio", lem::RandomParameter::Quantity::PoreRatio},
    {"phreatic_shift", lem::RandomParameter::Quantity::PhreaticShift},
    {"seismic_coefficient", lem::RandomParameter::Quantity::SeismicCoefficient}};
constexpr std::pair<const char*, lem::Distribution::Law> kLaws[] = {{"normal", lem::Distribution::Law::Normal},
                                                                    {"lognormal", lem::Distribution::Law::Lognormal},
                                                                    {"uniform", lem::Distribution::Law::Uniform},
                                                                    {"beta", lem::Distribution::Law::Beta}};
constexpr std::pair<const char*, lem::ReliabilityOptions::Sampling> kSamplings[] = {
    {"monte_carlo", lem::ReliabilityOptions::Sampling::MonteCarlo},
    {"latin_hypercube", lem::ReliabilityOptions::Sampling::LatinHypercube}};

lem::RandomParameter random_parameter_of(const py::dict& d) {
  StrictDict s(d, "random parameter");
  lem::RandomParameter p;
  p.quantity = choice(s.get<std::string>("quantity"), kQuantities, "random quantity");
  p.material = s.get<int>("material");
  p.distribution.law = choice(s.get<std::string>("law"), kLaws, "distribution");
  p.distribution.mean = s.get<double>("mean");
  p.distribution.standard_deviation = s.get<double>("standard_deviation");
  p.distribution.minimum = s.get<double>("minimum");
  p.distribution.maximum = s.get<double>("maximum");
  s.done();
  return p;
}

lem::StressField stress_field_of(const py::dict& d) {
  StrictDict s(d, "stress field");
  lem::StressField f;
  f.mesh = geo_py::mesh_of(s.get<py::dict>("mesh"));
  const auto element = s.get<std::vector<int>>("element");
  const auto x = s.get<std::vector<double>>("x"), y = s.get<std::vector<double>>("y"), sxx = s.get<std::vector<double>>("sxx"),
             syy = s.get<std::vector<double>>("syy"), sxy = s.get<std::vector<double>>("sxy"),
             p_w = s.get<std::vector<double>>("p_w");
  for (const auto* column : {&x, &y, &sxx, &syy, &sxy, &p_w})
    if (column->size() != element.size()) throw py::value_error("stress field: columns of one length expected");
  for (std::size_t i = 0; i < element.size(); ++i)
    f.samples.push_back({element[i], {x[i], y[i]}, sxx[i], syy[i], sxy[i], p_w[i]});
  s.done();
  return f;
}

}

void bind_lem(py::module_& mod) {
  mod.def(
      "lem_analyse",
      [](const py::dict& slope, const py::dict& surface, const py::dict& options) {
        const grain::lem::SlopeModel m = lem_py::slope_of(slope);
        const grain::lem::SlipSurface s = lem_py::surface_of(surface);
        const grain::lem::AnalysisOptions o = lem_py::options_of(options);
        return lem_py::result_dict(engine([&] { return grain::lem::analyse(m, s, o); }));
      },
      py::arg("slope"), py::arg("surface"), py::arg("options"),
      "Factor of safety of a slip surface by a method of slices: dict(factor, F_moment, F_force, lambda, janbu_f0, "
      "critical_acceleration, method, direction, surface, weight, depth, iterations, slices, interfaces, warnings).");
  mod.def(
      "lem_lambda_curve",
      [](const py::dict& slope, const py::dict& surface, const py::dict& options, const std::vector<double>& lambdas) {
        const grain::lem::SlopeModel m = lem_py::slope_of(slope);
        const grain::lem::SlipSurface s = lem_py::surface_of(surface);
        const grain::lem::AnalysisOptions o = lem_py::options_of(options);
        std::vector<std::pair<double, double>> out;
        for (const auto& p : engine([&] { return grain::lem::lambda_curve(m, s, o, lambdas); }))
          out.emplace_back(p.F_moment, p.F_force);
        return out;
      },
      py::arg("slope"), py::arg("surface"), py::arg("options"), py::arg("lambdas"),
      "(F_moment, F_force) at each lambda, for Spencer's and Morgenstern-Price's methods.");
  mod.def(
      "lem_rapid_drawdown",
      [](const py::dict& slope, const std::vector<std::pair<double, double>>& after, const py::dict& surface,
         const py::dict& options) {
        const grain::lem::SlopeModel m = lem_py::slope_of(slope);
        const grain::lem::SlipSurface s = lem_py::surface_of(surface);
        const grain::lem::AnalysisOptions o = lem_py::options_of(options);
        const grain::geo::PhreaticLevel level{geo_py::points_of(after)};
        const grain::lem::DrawdownResult r = engine([&] { return grain::lem::rapid_drawdown(m, level, s, o); });
        py::dict d;
        d["factor"] = r.factor;
        d["before"] = lem_py::result_dict(r.before);
        d["undrained"] = lem_py::result_dict(r.undrained);
        d["after"] = lem_py::result_dict(r.after);
        d["undrained_strength"] = r.undrained_strength;
        d["drained"] = r.drained;
        return d;
      },
      py::arg("slope"), py::arg("after"), py::arg("surface"), py::arg("options"),
      "Rapid drawdown to the phreatic level `after` by the three stage method of Duncan, Wright and Wong: "
      "dict(factor, before, undrained, after, undrained_strength, drained).");
  mod.def(
      "lem_critical_acceleration",
      [](const py::dict& slope, const py::dict& surface, const py::dict& options) {
        const grain::lem::SlopeModel m = lem_py::slope_of(slope);
        const grain::lem::SlipSurface s = lem_py::surface_of(surface);
        const grain::lem::AnalysisOptions o = lem_py::options_of(options);
        return engine([&] { return grain::lem::critical_acceleration(m, s, o); });
      },
      py::arg("slope"), py::arg("surface"), py::arg("options"),
      "Horizontal seismic coefficient k_c for which the factor of safety of a surface is 1.");
  mod.def(
      "lem_newmark",
      [](const std::vector<double>& t, const std::vector<double>& a, double k_c, double g) {
        const grain::lem::SlidingHistory h = engine([&] { return grain::lem::newmark_displacement({t, a}, k_c, g); });
        return py::make_tuple(h.displacement, h.velocity, h.displacement_history);
      },
      py::arg("t"), py::arg("a"), py::arg("k_c"), py::arg("g"),
      "Displacement of a sliding block (Newmark): (displacement, largest velocity, displacement at each time).");
  mod.def(
      "lem_search",
      [](const py::dict& slope, const py::dict& family, const py::dict& constraints, const py::dict& options,
         const py::object& progress) {
        const grain::lem::SlopeModel m = lem_py::slope_of(slope);
        grain::lem::SearchOptions o;
        o.analysis = lem_py::options_of(options);
        o.constraints = lem_py::constraints_of(constraints);
        geo_py::ProgressRelay relay(progress);
        if (relay.given())
          o.on_progress = [&relay](const grain::lem::SearchProgress& p) { return relay(p.evaluated, p.total, p.factor); };
        const auto run = lem_py::search_of(m, family, o);
        const grain::lem::SearchResult r = engine(run);
        relay.rethrow();
        return lem_py::search_dict(r);
      },
      py::arg("slope"), py::arg("family"), py::arg("constraints"), py::arg("options"), py::arg("progress") = py::none(),
      "Critical slip surface of a family (kind circle_grid, entry_exit, blocks, vertices or swarm): dict(surface, "
      "result, candidates, factors, evaluated, without_mass, constrained, not_converged, unsound, interrupted); "
      "progress(evaluated, total, factor) returning false stops the search.");
  mod.def(
      "lem_stress_field_factor",
      [](const py::dict& slope, const py::dict& surface, const py::dict& field, int intervals, const std::string& direction) {
        const grain::lem::SlopeModel m = lem_py::slope_of(slope);
        const grain::lem::SlipSurface s = lem_py::surface_of(surface);
        const grain::lem::StressField f = lem_py::stress_field_of(field);
        const grain::lem::StressFieldOptions o{intervals, lem_py::choice(direction, lem_py::kDirections, "direction")};
        const grain::lem::StressFieldResult r = engine([&] { return grain::lem::stress_field_factor(m, s, f, o); });
        using P = grain::lem::StressFieldResult::Point;
        py::dict d, points;
        d["factor"] = r.factor;
        d["direction"] = lem_py::name_of(r.direction, lem_py::kDirections);
        d["resisting"] = r.resisting;
        d["mobilised"] = r.mobilised;
        std::vector<double> x, y;
        for (const P& p : r.points) x.push_back(p.at.x), y.push_back(p.at.y);
        points["x"] = x;
        points["y"] = y;
        const std::pair<const char*, double P::*> fields[] = {{"length", &P::length}, {"alpha", &P::alpha}, {"sigma_n", &P::sigma_n},
                                                              {"u", &P::u}, {"tau_m", &P::tau_m}, {"tau_f", &P::tau_f}};
        for (const auto& [name, column] : fields) points[name] = lem_py::column(r.points, column);
        points["material"] = lem_py::column(r.points, &P::material);
        d["points"] = points;
        return d;
      },
      py::arg("slope"), py::arg("surface"), py::arg("field"), py::arg("intervals"), py::arg("direction"),
      "Factor of safety of a slip surface on the stresses of a finite element calculation: dict(factor, direction, "
      "resisting, mobilised, points).");
  mod.def(
      "lem_reliability",
      [](const py::dict& slope, const py::dict& surface, const std::vector<py::dict>& parameters, const py::dict& sampling,
         const py::dict& options, const py::object& progress) {
        const grain::lem::SlopeModel m = lem_py::slope_of(slope);
        const grain::lem::SlipSurface s = lem_py::surface_of(surface);
        std::vector<grain::lem::RandomParameter> p;
        for (const py::dict& d : parameters) p.push_back(lem_py::random_parameter_of(d));
        grain::lem::ReliabilityOptions o;
        o.analysis = lem_py::options_of(options);
        lem_py::StrictDict q(sampling, "sampling");
        o.sampling = lem_py::choice(q.get<std::string>("sampling"), lem_py::kSamplings, "sampling");
        o.samples = q.get<int>("samples");
        o.seed = q.get<std::uint64_t>("seed");
        o.correlation = q.get<std::vector<std::vector<double>>>("correlation");
        q.done();
        geo_py::ProgressRelay relay(progress);
        if (relay.given()) o.on_progress = [&relay](int done, int total) { return relay(done, total); };
        const grain::lem::ReliabilityResult r = engine([&] { return grain::lem::reliability(m, s, p, o); });
        relay.rethrow();
        py::dict d;
        d["samples"] = r.samples;
        d["factors"] = r.factors;
        d["mean"] = r.mean;
        d["standard_deviation"] = r.standard_deviation;
        d["failure_probability"] = r.failure_probability;
        d["coefficient_of_variation"] = r.coefficient_of_variation;
        d["beta"] = r.beta;
        d["failed"] = r.failed;
        d["bounded"] = r.bounded;
        d["interrupted"] = r.interrupted;
        return d;
      },
      py::arg("slope"), py::arg("surface"), py::arg("parameters"), py::arg("sampling"), py::arg("options"),
      py::arg("progress") = py::none(),
      "Factor of safety of a slip surface for random parameters: dict(samples, factors, mean, standard_deviation, "
      "failure_probability, coefficient_of_variation, beta, failed, bounded, interrupted); progress(done, total) "
      "returning false stops the analysis.");
}
