namespace monopile_py {

using geo_py::StrictDict;

grain::geo::DepthFunction depth_function_of(const py::dict& d) {
  StrictDict s(d, "depth function");
  grain::geo::DepthFunction f;
  f.constant = s.get<double>("constant"), f.slope = s.get<double>("slope");
  f.amplitude = s.get<double>("amplitude"), f.rate = s.get<double>("rate");
  f.over = s.get<bool>("over_length") ? grain::geo::DepthFunction::Over::Length : grain::geo::DepthFunction::Over::Diameter;
  s.done();
  return f;
}
py::dict depth_function_dict(const grain::geo::DepthFunction& f) {
  py::dict d;
  d["constant"] = f.constant, d["slope"] = f.slope, d["amplitude"] = f.amplitude, d["rate"] = f.rate;
  d["over_length"] = f.over == grain::geo::DepthFunction::Over::Length;
  return d;
}

grain::geo::ConicFunctions conic_functions_of(const py::dict& d) {
  StrictDict s(d, "conic functions");
  grain::geo::ConicFunctions f;
  f.k = depth_function_of(s.get<py::dict>("k")), f.n = depth_function_of(s.get<py::dict>("n"));
  f.y_u = depth_function_of(s.get<py::dict>("y_u"));
  if (const auto x_u = s.get<py::object>("x_u"); !x_u.is_none()) f.x_u = depth_function_of(x_u.cast<py::dict>());
  s.done();
  return f;
}
py::dict conic_functions_dict(const grain::geo::ConicFunctions& f) {
  py::dict d;
  d["k"] = depth_function_dict(f.k), d["n"] = depth_function_dict(f.n), d["y_u"] = depth_function_dict(f.y_u);
  d["x_u"] = f.x_u ? py::object(depth_function_dict(*f.x_u)) : py::none();
  return d;
}

py::dict pisa_dict(const grain::geo::PisaCurves& c) {
  py::dict d;
  d["kind"] = "pisa";
  d["by_vertical_stress"] = c.by == grain::geo::PisaCurves::Normalisation::VerticalStress;
  d["p"] = conic_functions_dict(c.p), d["m"] = conic_functions_dict(c.m);
  d["H_B"] = conic_functions_dict(c.H_B), d["M_B"] = conic_functions_dict(c.M_B);
  return d;
}

grain::geo::MonopileCurves curves_of(const py::dict& d) {
  using namespace grain::geo;
  StrictDict s(d, "monopile curves");
  const auto kind = s.get<std::string>("kind");
  MonopileCurves out;
  if (kind == "pisa") {
    PisaCurves c;
    c.by = s.get<bool>("by_vertical_stress") ? PisaCurves::Normalisation::VerticalStress : PisaCurves::Normalisation::UndrainedStrength;
    c.p = conic_functions_of(s.get<py::dict>("p")), c.m = conic_functions_of(s.get<py::dict>("m"));
    c.H_B = conic_functions_of(s.get<py::dict>("H_B")), c.M_B = conic_functions_of(s.get<py::dict>("M_B"));
    out = c;
  } else if (kind == "api_sand") {
    ApiSandCurves c;
    c.phi = s.get<double>("phi"), c.k = geo_py::optional_of(s.get<py::object>("k")), c.cyclic = s.get<bool>("cyclic");
    out = c;
  } else if (kind == "matlock") {
    out = MatlockCurves{s.get<double>("eps_50"), s.get<double>("J")};
  } else {
    throw py::value_error("monopile curves: unknown kind '" + kind + "'");
  }
  s.done();
  return out;
}

grain::geo::MonopileModel model_of(const py::dict& d) {
  using namespace grain::geo;
  StrictDict s(d, "monopile");
  MonopileModel m;
  m.pile.D = s.get<double>("D"), m.pile.L = s.get<double>("L"), m.pile.h = s.get<double>("h");
  m.pile.E = s.get<double>("E"), m.pile.nu = s.get<double>("nu"), m.pile.shear_factor = s.get<double>("shear_factor");
  for (const auto& [top, t] : s.get<std::vector<std::pair<double, double>>>("wall")) m.pile.wall.push_back({top, t});
  m.elements = s.get<int>("elements");
  for (const py::handle& h : s.get<py::list>("layers")) {
    StrictDict l(h.cast<py::dict>(), "monopile layer");
    MonopileLayer layer;
    layer.name = l.get<std::string>("name"), layer.top = l.get<double>("top");
    layer.submerged_weight = l.get<double>("submerged_weight");
    layer.curves = curves_of(l.get<py::dict>("curves"));
    layer.s_u.points = l.get<std::vector<std::pair<double, double>>>("s_u");
    layer.G_0.points = l.get<std::vector<std::pair<double, double>>>("G_0");
    l.done();
    m.layers.push_back(std::move(layer));
  }
  s.done();
  return m;
}

std::vector<py::dict> states_list(const std::vector<grain::geo::MonopileState>& states) {
  std::vector<py::dict> out;
  for (const auto& s : states) {
    py::dict d;
    d["H"] = s.load.H, d["M"] = s.load.M;
    d["v_head"] = s.v_head, d["psi_head"] = s.psi_head, d["v_ground"] = s.v_ground, d["psi_ground"] = s.psi_ground;
    d["H_B"] = s.H_B, d["M_B"] = s.M_B, d["iterations"] = s.iterations;
    std::vector<std::array<double, 7>> sections;
    for (const auto& c : s.sections) sections.push_back({c.z, c.v, c.psi, c.T, c.M, c.p, c.m});
    d["sections"] = sections;
    out.push_back(d);
  }
  return out;
}

grain::geo::WindTurbine turbine_of(const py::dict& d) {
  StrictDict s(d, "wind turbine");
  grain::geo::WindTurbine w;
  for (const auto& [height, bottom, top, t] : s.get<std::vector<std::array<double, 4>>>("tower")) w.tower.push_back({height, bottom, top, t});
  w.E = s.get<double>("E"), w.nu = s.get<double>("nu"), w.density = s.get<double>("density");
  w.nacelle_mass = s.get<double>("nacelle_mass"), w.nacelle_inertia = s.get<double>("nacelle_inertia");
  w.nacelle_height = s.get<double>("nacelle_height");
  s.done();
  return w;
}

grain::geo::MonopileComponent component_of(const std::string& name) {
  using C = grain::geo::MonopileComponent;
  if (name == "p") return C::p;
  if (name == "m") return C::m;
  if (name == "H_B") return C::H_B;
  if (name == "M_B") return C::M_B;
  throw py::value_error("monopile: unknown component '" + name + "'");
}

}

void bind_monopile(py::module_& mod) {
  using namespace monopile_py;
  mod.def("monopile_cowden_till_curves", [] { return pisa_dict(grain::geo::cowden_till_curves()); },
          "PISA curves of the glacial till of Cowden (raw dict).");
  mod.def("monopile_bothkennar_clay_curves", [] { return pisa_dict(grain::geo::bothkennar_clay_curves()); },
          "PISA curves of the soft clay of Bothkennar (raw dict).");
  mod.def("monopile_dunkirk_sand_curves", [](double D_R) { return pisa_dict(engine([&] { return grain::geo::dunkirk_sand_curves(D_R); })); },
          py::arg("relative_density"), "PISA curves of the sand of Dunkirk at a relative density from 0.45 to 0.9 (raw dict).");
  mod.def("monopile_validate",
          [](const py::dict& model) {
            const auto m = model_of(model);
            return engine([&] {
              grain::geo::validate(m);
              return grain::geo::monopile_warnings(m);
            });
          },
          py::arg("model"), "Refuses a model that does not hold together; the warnings otherwise.");
  mod.def("monopile_soil",
          [](const py::dict& model, double z) {
            const auto m = model_of(model);
            const auto s = engine([&] {
              grain::geo::validate(m);
              return grain::geo::monopile_soil(m, z);
            });
            return py::make_tuple(s.sigma_v, s.s_u, s.G_0);
          },
          py::arg("model"), py::arg("z"), "(sigma'_v0, s_u, G_0) at a depth [Pa].");
  mod.def("monopile_under_load",
          [](const py::dict& model, double H, double M, const std::vector<double>& shares) {
            const auto m = model_of(model);
            return states_list(engine([&] { return grain::geo::monopile_under_load(m, {H, M}, shares); }));
          },
          py::arg("model"), py::arg("H"), py::arg("M"), py::arg("shares"),
          "The states under shares of a load at the head: list of dict(H, M, v_head, psi_head, v_ground, psi_ground, H_B, M_B, "
          "iterations, sections), a section being (z, v, psi, T, M, p, m).");
  mod.def("monopile_pushover",
          [](const py::dict& model, double H, double M, const std::vector<double>& v_ground) {
            const auto m = model_of(model);
            return states_list(engine([&] { return grain::geo::monopile_pushover(m, {H, M}, v_ground); }));
          },
          py::arg("model"), py::arg("H"), py::arg("M"), py::arg("v_ground"),
          "The states at given displacements of the ground level, H and M kept in proportion.");
  mod.def("monopile_reaction_curve",
          [](const py::dict& model, const std::string& component, double z, double x_max, int points) {
            const auto m = model_of(model);
            const auto c = component_of(component);
            return engine([&] { return grain::geo::monopile_reaction_curve(m, c, z, x_max, points); });
          },
          py::arg("model"), py::arg("component"), py::arg("z"), py::arg("x_max"), py::arg("points"),
          "The points (x, reaction) of the curve p, m, H_B or M_B at a depth.");
  mod.def("monopile_curves_csv",
          [](const py::dict& model, const std::vector<double>& depths, double v_max, double psi_max, int points) {
            const auto m = model_of(model);
            return engine([&] { return grain::geo::monopile_curves_csv(m, depths, v_max, psi_max, points); });
          },
          py::arg("model"), py::arg("depths"), py::arg("v_max"), py::arg("psi_max"), py::arg("points"),
          "The curves at the depths given and at the base, as a CSV table.");
  mod.def("monopile_modes",
          [](const py::dict& model, const py::dict& turbine, bool clamped, int count) {
            const auto m = model_of(model);
            const auto w = turbine_of(turbine);
            const auto modes = engine([&] {
              return grain::geo::monopile_modes(
                  m, w, clamped ? grain::geo::MonopileSupport::ClampedAtGround : grain::geo::MonopileSupport::SoilStiffness, count);
            });
            std::vector<py::dict> out;
            for (const auto& mode : modes) {
              py::dict d;
              d["frequency"] = mode.frequency, d["modal_mass"] = mode.modal_mass;
              std::vector<std::array<double, 3>> shape;
              for (const auto& p : mode.shape) shape.push_back({p.z, p.v, p.psi});
              d["shape"] = shape;
              out.push_back(d);
            }
            return out;
          },
          py::arg("model"), py::arg("turbine"), py::arg("clamped"), py::arg("count"),
          "The first modes: list of dict(frequency, modal_mass, shape), a point of the shape being (z, v, psi).");
}
