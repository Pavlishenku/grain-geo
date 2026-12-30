namespace study_py {

using geo_py::StrictDict;
using lem_py::choice;
namespace geo = grain::geo;
using Target = geo::StudyParameter::Target;
using Quantity = geo::StudyCriterion::Quantity;
using Kind = geo::StructureCheck::Kind;

constexpr std::pair<const char*, Target> kTargets[] = {
    {"soil", Target::Soil},           {"plate", Target::Plate},
    {"geogrid", Target::Geogrid},     {"anchor", Target::Anchor},
    {"embedded_beam", Target::EmbeddedBeam}, {"interface", Target::Interface},
    {"loads", Target::Loads},         {"water_level", Target::WaterLevel}};
constexpr std::pair<const char*, Quantity> kQuantities[] = {
    {"horizontal_displacement", Quantity::HorizontalDisplacement},
    {"vertical_displacement", Quantity::VerticalDisplacement},
    {"displacement", Quantity::Displacement},
    {"largest_displacement", Quantity::LargestDisplacement},
    {"safety_factor", Quantity::SafetyFactor},
    {"stage_multiplier", Quantity::StageMultiplier},
    {"axial_force", Quantity::AxialForce},
    {"shear_force", Quantity::ShearForce},
    {"bending_moment", Quantity::BendingMoment}};
constexpr std::pair<const char*, Kind> kStructures[] = {
    {"plate", Kind::Plate}, {"geogrid", Kind::Geogrid}, {"anchor", Kind::Anchor}, {"embedded_beam", Kind::EmbeddedBeam}};
constexpr std::pair<const char*, geo::FailureLimit::Side> kSides[] = {{"below", geo::FailureLimit::Side::Below},
                                                                     {"above", geo::FailureLimit::Side::Above}};

geo::StudyParameter parameter_of(const py::dict& d) {
  StrictDict s(d, "study parameter");
  geo::StudyParameter p;
  p.name = s.get<std::string>("name");
  p.target = choice(s.get<std::string>("target"), kTargets, "target");
  p.index = s.get<int>("index");
  p.quantity = s.get<std::string>("quantity");
  p.category = geo_py::load_category_of(s.get<std::string>("category"));
  p.tied = s.get<std::vector<std::pair<std::string, double>>>("tied");
  s.done();
  return p;
}

geo::StudyCriterion criterion_of(const py::dict& d) {
  StrictDict s(d, "study criterion");
  geo::StudyCriterion c;
  c.name = s.get<std::string>("name");
  c.quantity = choice(s.get<std::string>("quantity"), kQuantities, "criterion quantity");
  c.phase = s.get<int>("phase");
  const auto at = s.get<std::array<double, 2>>("point");
  c.point = {at[0], at[1]};
  c.structure = choice(s.get<std::string>("structure"), kStructures, "structure");
  c.index = s.get<int>("index");
  s.done();
  return c;
}

std::vector<geo::StudyCriterion> criteria_of(const std::vector<py::dict>& list) {
  std::vector<geo::StudyCriterion> out;
  for (const py::dict& d : list) out.push_back(criterion_of(d));
  return out;
}

std::vector<geo::ParameterRange> ranges_of(const std::vector<py::dict>& list) {
  std::vector<geo::ParameterRange> out;
  for (const py::dict& d : list) {
    StrictDict s(d, "parameter range");
    out.push_back({parameter_of(s.get<py::dict>("parameter")), s.get<double>("lower"), s.get<double>("upper")});
    s.done();
  }
  return out;
}

geo::RandomModel random_model_of(const py::dict& d) {
  StrictDict s(d, "random model");
  geo::RandomModel out;
  for (const py::dict& v : s.get<std::vector<py::dict>>("variables")) {
    StrictDict q(v, "random variable");
    geo::RandomVariable x;
    x.parameter = parameter_of(q.get<py::dict>("parameter"));
    x.distribution.law = choice(q.get<std::string>("law"), lem_py::kLaws, "distribution");
    x.distribution.mean = q.get<double>("mean");
    x.distribution.standard_deviation = q.get<double>("standard_deviation");
    x.distribution.minimum = q.get<double>("minimum");
    x.distribution.maximum = q.get<double>("maximum");
    q.done();
    out.variables.push_back(x);
  }
  out.correlation = s.get<std::vector<std::vector<double>>>("correlation");
  s.done();
  return out;
}

geo::FailureLimit limit_of(const py::dict& d) {
  StrictDict s(d, "failure limit");
  geo::FailureLimit l;
  l.criterion = criterion_of(s.get<py::dict>("criterion"));
  l.side = choice(s.get<std::string>("side"), kSides, "side");
  l.limit = s.get<double>("limit");
  s.done();
  return l;
}

grain::DesignPointOptions search_of(const py::dict& d) {
  StrictDict s(d, "design point search");
  grain::DesignPointOptions o;
  o.iterations = s.get<int>("iterations"), o.tolerance = s.get<double>("tolerance"), o.difference = s.get<double>("difference");
  s.done();
  return o;
}

template <class Study>
auto calculate(const py::dict& options, const py::object& progress, Study&& study) {
  StrictDict s(options, "study options");
  geo::StudyOptions o;
  o.run = geo_py::options_of(s.get<py::dict>("run"));
  o.threads = s.get<int>("threads");
  s.done();
  geo_py::ProgressRelay relay(progress);
  if (relay.given()) o.on_progress = [&relay](int done, int total) { return relay(done, total); };
  auto r = [&] {
    py::gil_scoped_release release;
    return engine([&] { return study(o); });
  }();
  relay.rethrow();
  return r;
}

py::dict run_dict(const geo::StudyRun& r) {
  py::dict d;
  d["parameters"] = r.parameters, d["values"] = r.values, d["collapsed"] = r.collapsed, d["message"] = r.message;
  return d;
}
py::list runs_list(const std::vector<geo::StudyRun>& runs) {
  py::list out;
  for (const auto& r : runs) out.append(run_dict(r));
  return out;
}

py::list points_list(const std::vector<geo::Point2>& points) {
  py::list out;
  for (const auto& p : points) out.append(py::make_tuple(p.x, p.y));
  return out;
}

py::dict phase_envelope_dict(const geo::VariationResult::PhaseEnvelope& e) {
  py::dict d;
  d["phase"] = e.phase, d["runs"] = e.runs;
  d["lowest_displacement"] = points_list(e.lowest_displacement), d["highest_displacement"] = points_list(e.highest_displacement);
  d["lowest"] = geo_py::structures_dict(e.lowest), d["highest"] = geo_py::structures_dict(e.highest);
  py::list curves;
  for (const auto& curve : e.curves) {
    py::list steps;
    for (const auto& h : curve) steps.append(py::make_tuple(h.sum_m_stage, h.sum_msf, h.max_displacement, h.iterations, h.time));
    curves.append(steps);
  }
  d["curves"] = curves;
  return d;
}

void add_failure(py::dict& d, const grain::FailureEstimate& f, int collapsed, int excluded) {
  d["failure_probability"] = f.probability, d["coefficient_of_variation"] = f.coefficient_of_variation, d["beta"] = f.beta;
  d["collapsed"] = collapsed, d["excluded"] = excluded;
}

py::dict form_dict(const geo::FormResult& r) {
  py::dict d;
  const auto components = [](const grain::VecX& v) { return std::vector<double>(v.data(), v.data() + v.size()); };
  d["u"] = components(r.point.u), d["alpha"] = components(r.point.alpha), d["beta"] = r.point.beta;
  d["failure_probability"] = r.point.failure_probability, d["iterations"] = r.point.iterations;
  d["evaluations"] = r.point.evaluations, d["converged"] = r.point.converged, d["message"] = r.point.message;
  d["parameters"] = r.parameters, d["interrupted"] = r.interrupted;
  return d;
}

}

void bind_geo_study(py::module_& mod) {
  mod.def(
      "geo_sensitivity",
      [](const py::dict& project, const std::vector<py::dict>& ranges, const std::vector<py::dict>& criteria, double threshold,
         const py::dict& options, const py::object& progress) {
        const auto p = geo_py::project_of(project);
        const auto x = study_py::ranges_of(ranges);
        const auto y = study_py::criteria_of(criteria);
        const auto r = study_py::calculate(options, progress, [&](const auto& o) { return grain::geo::sensitivity(p, x, y, threshold, o); });
        py::dict d;
        d["reference"] = study_py::run_dict(r.reference);
        d["lower"] = study_py::runs_list(r.lower), d["upper"] = study_py::runs_list(r.upper);
        d["change"] = r.change, d["score"] = r.score, d["retained"] = r.retained;
        d["retained_for_any"] = r.retained_for_any, d["interrupted"] = r.interrupted;
        return d;
      },
      py::arg("project"), py::arg("ranges"), py::arg("criteria"), py::arg("threshold"), py::arg("options"),
      py::arg("progress") = py::none(),
      "Sensitivity of criteria to parameters, one at a time at its bounds: dict(reference, lower, upper, change, score, "
      "retained, retained_for_any, interrupted); progress(done, total) -> bool or None.");
  mod.def(
      "geo_variation",
      [](const py::dict& project, const std::vector<py::dict>& ranges, const std::vector<py::dict>& criteria, const py::dict& options,
         const py::object& progress) {
        const auto p = geo_py::project_of(project);
        const auto x = study_py::ranges_of(ranges);
        const auto y = study_py::criteria_of(criteria);
        const auto r = study_py::calculate(options, progress, [&](const auto& o) { return grain::geo::variation(p, x, y, o); });
        py::dict d;
        d["runs"] = study_py::runs_list(r.runs);
        py::list envelopes, phases;
        for (const auto& e : r.criteria) envelopes.append(py::make_tuple(e.lowest, e.highest, e.lowest_run, e.highest_run));
        for (const auto& e : r.phases) phases.append(study_py::phase_envelope_dict(e));
        d["criteria"] = envelopes, d["phases"] = phases, d["interrupted"] = r.interrupted;
        return d;
      },
      py::arg("project"), py::arg("ranges"), py::arg("criteria"), py::arg("options"), py::arg("progress") = py::none(),
      "The combinations of the bounds of parameters: dict(runs, criteria (lowest, highest, lowest run, highest run), phases "
      "(envelopes of the displacements and of the forces, curves), interrupted).");
  mod.def(
      "geo_sample_reliability",
      [](const py::dict& project, const py::dict& random, const std::vector<py::dict>& limits, const std::string& sampling, int samples,
         std::uint64_t seed, const py::dict& options, const py::object& progress) {
        const auto p = geo_py::project_of(project);
        const auto x = study_py::random_model_of(random);
        std::vector<grain::geo::FailureLimit> l;
        for (const py::dict& d : limits) l.push_back(study_py::limit_of(d));
        const grain::geo::SamplingOptions s{lem_py::choice(sampling, lem_py::kSamplings, "sampling"), samples, seed};
        const auto r = study_py::calculate(options, progress, [&](const auto& o) { return grain::geo::sample_reliability(p, x, l, s, o); });
        py::list estimates;
        for (const auto& e : r.estimates) {
          py::dict d;
          study_py::add_failure(d, e.failure, e.collapsed, e.excluded);
          d["mean"] = e.moments.mean, d["standard_deviation"] = e.moments.standard_deviation;
          estimates.append(d);
        }
        py::dict d;
        d["runs"] = study_py::runs_list(r.runs), d["estimates"] = estimates, d["interrupted"] = r.interrupted;
        return d;
      },
      py::arg("project"), py::arg("random"), py::arg("limits"), py::arg("sampling"), py::arg("samples"), py::arg("seed"),
      py::arg("options"), py::arg("progress") = py::none(),
      "Probability of failure by random draws: dict(runs, estimates (failure_probability, coefficient_of_variation, beta, "
      "collapsed, excluded, mean, standard_deviation), interrupted).");
  mod.def(
      "geo_first_order_reliability",
      [](const py::dict& project, const py::dict& random, const py::dict& limit, const py::dict& search, const py::dict& options,
         const py::object& progress) {
        const auto p = geo_py::project_of(project);
        const auto x = study_py::random_model_of(random);
        const auto l = study_py::limit_of(limit);
        const auto s = study_py::search_of(search);
        return study_py::form_dict(
            study_py::calculate(options, progress, [&](const auto& o) { return grain::geo::first_order_reliability(p, x, l, s, o); }));
      },
      py::arg("project"), py::arg("random"), py::arg("limit"), py::arg("search"), py::arg("options"), py::arg("progress") = py::none(),
      "FORM: dict(u, alpha, beta, failure_probability, iterations, evaluations, converged, message, parameters, interrupted).");
  mod.def(
      "geo_importance_sampling",
      [](const py::dict& project, const py::dict& random, const py::dict& limit, int samples, std::uint64_t seed, const py::dict& search,
         const py::dict& options, const py::object& progress) {
        const auto p = geo_py::project_of(project);
        const auto x = study_py::random_model_of(random);
        const auto l = study_py::limit_of(limit);
        const auto s = study_py::search_of(search);
        const auto r = study_py::calculate(
            options, progress, [&](const auto& o) { return grain::geo::importance_sampling(p, x, l, samples, seed, s, o); });
        py::dict d;
        study_py::add_failure(d, r.failure, r.collapsed, r.excluded);
        d["form"] = study_py::form_dict(r.form), d["runs"] = study_py::runs_list(r.runs), d["interrupted"] = r.interrupted;
        return d;
      },
      py::arg("project"), py::arg("random"), py::arg("limit"), py::arg("samples"), py::arg("seed"), py::arg("search"),
      py::arg("options"), py::arg("progress") = py::none(),
      "Draws around the design point of FORM: dict(form, failure_probability, coefficient_of_variation, beta, runs, collapsed, "
      "excluded, interrupted).");
}
