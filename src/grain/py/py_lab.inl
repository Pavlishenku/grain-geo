namespace lab_py {

using geo_py::StrictDict;
using Control = grain::geo::LabStage::Control;
using Builder = std::function<grain::geo::LabTest(const grain::geo::SoilMaterial&)>;

Control control_of(const std::string& name) {
  if (name == "strain") return Control::Strain;
  if (name == "stress") return Control::Stress;
  throw py::value_error("laboratory test: control 'strain' or 'stress', got '" + name + "'");
}

std::optional<grain::geo::LabCycles> cycles_of(const py::object& o) {
  if (o.is_none()) return std::nullopt;
  StrictDict s(o.cast<py::dict>(), "cycles");
  grain::geo::LabCycles c;
  c.control = control_of(s.get<std::string>("control"));
  c.amplitude = s.get<double>("amplitude");
  c.count = s.get<int>("count");
  s.done();
  return c;
}

Builder triaxial_of(StrictDict& s) {
  grain::geo::TriaxialTest t;
  t.cell_pressure = s.get<double>("cell_pressure");
  t.axial_pressure = geo_py::optional_of(s.get<py::object>("axial_pressure"));
  t.preconsolidation = s.get<double>("preconsolidation");
  t.undrained = s.get<bool>("undrained");
  t.axial_strain = s.get<double>("axial_strain");
  t.cycles = cycles_of(s.get<py::object>("cycles"));
  t.duration = s.get<double>("duration");
  t.steps = s.get<int>("steps");
  s.done();
  return [t](const grain::geo::SoilMaterial& m) { return grain::geo::triaxial_test(m, t); };
}

Builder oedometer_of(StrictDict& s) {
  grain::geo::OedometerTest t;
  t.initial_pressure = s.get<double>("initial_pressure");
  t.K0 = geo_py::optional_of(s.get<py::object>("K0"));
  t.preconsolidation = s.get<double>("preconsolidation");
  t.pressures = s.get<std::vector<double>>("pressures");
  t.loading_time = s.get<double>("loading_time");
  t.load_duration = s.get<double>("load_duration");
  t.rate = geo_py::optional_of(s.get<py::object>("rate"));
  t.axial_strain = s.get<double>("axial_strain");
  t.steps = s.get<int>("steps");
  s.done();
  return [t](const grain::geo::SoilMaterial& m) { return grain::geo::oedometer_test(m, t); };
}

Builder simple_shear_of(StrictDict& s) {
  grain::geo::SimpleShearTest t;
  t.vertical_pressure = s.get<double>("vertical_pressure");
  t.K0 = geo_py::optional_of(s.get<py::object>("K0"));
  t.preconsolidation = s.get<double>("preconsolidation");
  t.undrained = s.get<bool>("undrained");
  t.shear_strain = s.get<double>("shear_strain");
  t.cycles = cycles_of(s.get<py::object>("cycles"));
  t.duration = s.get<double>("duration");
  t.steps = s.get<int>("steps");
  s.done();
  return [t](const grain::geo::SoilMaterial& m) { return grain::geo::simple_shear_test(m, t); };
}

Builder path_of(StrictDict& s) {
  grain::geo::LabTest t;
  t.initial_stress = s.get<std::array<double, 4>>("initial_stress");
  t.history = s.get<bool>("isotropic_history") ? grain::geo::LabTest::History::Isotropic : grain::geo::LabTest::History::K0;
  t.preconsolidation = s.get<double>("preconsolidation");
  t.initial_suction = s.get<double>("initial_suction");
  for (const py::dict& d : s.get<std::vector<py::dict>>("stages")) {
    StrictDict g(d, "stage");
    grain::geo::LabStage stage;
    stage.name = g.get<std::string>("name");
    const auto control = g.get<std::array<std::string, 4>>("control");
    for (std::size_t i = 0; i < 4; ++i) stage.control[i] = control_of(control[i]);
    stage.increment = g.get<std::array<double, 4>>("increment");
    stage.undrained = g.get<bool>("undrained");
    stage.duration = g.get<double>("duration");
    stage.steps = g.get<int>("steps");
    stage.growth = g.get<double>("growth");
    stage.suction = geo_py::optional_of(g.get<py::object>("suction"));
    g.done();
    t.stages.push_back(stage);
  }
  s.done();
  return [t](const grain::geo::SoilMaterial& m) {
    grain::geo::LabTest out = t;
    out.material = m;
    return out;
  };
}

Builder builder_of(const py::dict& d) {
  StrictDict s(d, "laboratory test");
  const std::string kind = s.get<std::string>("kind");
  if (kind == "triaxial") return triaxial_of(s);
  if (kind == "oedometer") return oedometer_of(s);
  if (kind == "simple_shear") return simple_shear_of(s);
  if (kind == "path") return path_of(s);
  throw py::value_error("laboratory test: kind 'triaxial', 'oedometer', 'simple_shear' or 'path', got '" + kind + "'");
}

py::dict result_dict(const grain::geo::LabResult& r) {
  std::vector<int> stage, status;
  std::map<std::string, std::vector<double>> columns;
  const char* const kStrain[] = {"exx", "eyy", "ezz", "gxy"};
  const char* const kStress[] = {"sxx", "syy", "szz", "sxy"};
  for (const grain::geo::LabPoint& p : r.points) {
    stage.push_back(p.stage);
    status.push_back(static_cast<int>(p.status));
    columns["time"].push_back(p.time);
    for (std::size_t i = 0; i < 4; ++i) {
      columns[kStrain[i]].push_back(p.strain[i]);
      columns[kStress[i]].push_back(p.stress[i]);
    }
    columns["p_excess"].push_back(p.p_excess);
    columns["preconsolidation"].push_back(p.preconsolidation);
    columns["p"].push_back(p.p);
    columns["q"].push_back(p.q);
    columns["suction"].push_back(p.suction);
    columns["largest_suction"].push_back(p.largest_suction);
    columns["void_ratio"].push_back(p.void_ratio);
    columns["volumetric_strain"].push_back(p.volumetric_strain);
    columns["deviatoric_strain"].push_back(p.deviatoric_strain);
  }
  py::dict d;
  d["stage"] = stage;
  d["status"] = status;
  for (const auto& [name, values] : columns) d[name.c_str()] = values;
  d["completed"] = r.completed;
  d["message"] = r.message;
  return d;
}

grain::geo::LabReading reading_of(const std::string& name) {
  using R = grain::geo::LabReading;
  static const std::map<std::string, R> kReadings{
      {"axial_strain", R::AxialStrain}, {"volumetric_strain", R::VolumetricStrain}, {"deviatoric_strain", R::DeviatoricStrain},
      {"shear_strain", R::ShearStrain}, {"deviator", R::Deviator}, {"mean_stress", R::MeanStress},
      {"shear_stress", R::ShearStress}, {"vertical_stress", R::VerticalStress}, {"horizontal_stress", R::HorizontalStress},
      {"excess_pressure", R::ExcessPressure}, {"time", R::Time}, {"stage", R::Stage}};
  const auto at = kReadings.find(name);
  if (at == kReadings.end()) throw py::value_error("laboratory reading: unknown '" + name + "'");
  return at->second;
}

grain::geo::LabCurve curve_of(const py::dict& d) {
  StrictDict s(d, "measured curve");
  grain::geo::LabCurve c;
  c.name = s.get<std::string>("name");
  c.x = reading_of(s.get<std::string>("x"));
  c.y = reading_of(s.get<std::string>("y"));
  c.points = s.get<std::vector<std::pair<double, double>>>("points");
  c.weight = s.get<double>("weight");
  c.scale = geo_py::optional_of(s.get<py::object>("scale"));
  if (const py::object stage = s.get<py::object>("stage"); !stage.is_none()) c.stage = stage.cast<int>();
  s.done();
  return c;
}

grain::geo::LabExperiment experiment_of(const py::dict& d) {
  StrictDict s(d, "experiment");
  grain::geo::LabExperiment e;
  e.name = s.get<std::string>("name");
  e.test = builder_of(s.get<py::dict>("test"));
  for (const py::dict& c : s.get<std::vector<py::dict>>("curves")) e.curves.push_back(curve_of(c));
  s.done();
  return e;
}

grain::geo::SoilParameter parameter_of(const py::dict& d) {
  StrictDict s(d, "calibrated parameter");
  grain::geo::SoilParameter p;
  p.name = s.get<std::string>("name");
  p.range = {s.get<double>("start"), s.get<double>("lower"), s.get<double>("upper")};
  p.tied = s.get<std::vector<std::pair<std::string, double>>>("tied");
  s.done();
  return p;
}

grain::GlobalSearch search_of(const py::dict& d) {
  StrictDict s(d, "global search");
  grain::GlobalSearch g;
  g.generations = s.get<int>("generations");
  g.population = s.get<int>("population");
  g.seed = s.get<std::uint64_t>("seed");
  s.done();
  return g;
}

py::dict calibration_dict(const grain::geo::LabCalibration& c) {
  const grain::LeastSquaresFit& f = c.fit;
  const auto rows = [](const Eigen::MatrixXd& m) {
    std::vector<std::vector<double>> out(static_cast<std::size_t>(m.rows()));
    for (Eigen::Index i = 0; i < m.rows(); ++i)
      for (Eigen::Index j = 0; j < m.cols(); ++j) out[static_cast<std::size_t>(i)].push_back(m(i, j));
    return out;
  };
  py::dict d;
  d["x"] = std::vector<double>(f.x.begin(), f.x.end());
  d["deviation"] = std::vector<double>(f.deviation.begin(), f.deviation.end());
  d["at_bound"] = f.at_bound;
  d["identifiable"] = f.identifiable;
  d["correlation"] = rows(f.correlation);
  d["cost"] = f.cost;
  d["variance"] = f.variance;
  d["converged"] = f.converged;
  d["evaluations"] = f.evaluations;
  d["message"] = f.message;
  d["model"] = c.model;
  return d;
}

}

void bind_lab(py::module_& mod) {
  mod.def(
      "lab_run",
      [](const py::dict& material, const py::dict& test, const py::object& progress) {
        const grain::geo::SoilMaterial m = geo_py::material_of(material);
        const lab_py::Builder build = lab_py::builder_of(test);
        geo_py::ProgressRelay relay(progress);
        std::function<bool(double)> on_progress;
        if (relay.given()) on_progress = [&relay](double share) { return relay(share); };
        const grain::geo::LabResult r = engine([&] { return grain::geo::run_lab_test(build(m), on_progress); });
        relay.rethrow();
        return lab_py::result_dict(r);
      },
      py::arg("material"), py::arg("test"), py::arg("progress") = py::none(),
      "Laboratory test at a material point (raw dicts; kind 'triaxial', 'oedometer', 'simple_shear' or 'path'): "
      "dict(stage, status, time, exx, eyy, ezz, gxy, sxx, syy, szz, sxy, p_excess, preconsolidation, p, q, "
      "volumetric_strain, deviatoric_strain, completed, message); progress(share) after every increment, returning "
      "false stops the test.");
  mod.def(
      "lab_calibrate",
      [](const py::dict& material, const std::vector<py::dict>& experiments, const std::vector<py::dict>& parameters,
         const py::object& search, const py::object& progress) {
        const grain::geo::SoilMaterial m = geo_py::material_of(material);
        std::vector<grain::geo::LabExperiment> tests;
        for (const py::dict& e : experiments) tests.push_back(lab_py::experiment_of(e));
        std::vector<grain::geo::SoilParameter> sought;
        std::vector<grain::BoundedParameter> ranges;
        for (const py::dict& p : parameters) {
          sought.push_back(lab_py::parameter_of(p));
          ranges.push_back(sought.back().range);
        }
        grain::LeastSquaresOptions options;
        if (!search.is_none()) options.global = lab_py::search_of(search.cast<py::dict>());
        geo_py::ProgressRelay relay(progress);
        if (relay.given()) options.progress = [&relay](double share, double) { return relay(share); };
        const auto trial = [&](const Eigen::VectorXd& x) { return grain::geo::with_parameters(m, sought, x); };
        const grain::geo::LabCalibration r = engine([&] { return grain::geo::calibrate_soil(trial, tests, ranges, options); });
        relay.rethrow();
        return lab_py::calibration_dict(r);
      },
      py::arg("material"), py::arg("experiments"), py::arg("parameters"), py::arg("search") = py::none(),
      py::arg("progress") = py::none(),
      "Calibration of the parameters of a material on laboratory curves (raw dicts): dict(x, deviation, at_bound, "
      "identifiable, correlation, cost, variance, converged, evaluations, message, model).");
}
