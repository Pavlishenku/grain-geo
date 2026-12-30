namespace geo_py {

using Pair = std::pair<double, double>;

grain::geo::FreezingCurve freezing_of(const py::dict& d) {
  StrictDict s(d, "freezing");
  grain::geo::FreezingCurve c;
  const std::string kind = s.get<std::string>("kind");
  if (kind != "exponential" && kind != "table") throw py::value_error("freezing: unknown kind '" + kind + "'");
  if (kind == "table") {
    c.kind = grain::geo::FreezingCurve::Kind::Table;
    c.temperatures = s.get<std::vector<double>>("temperatures"), c.fractions = s.get<std::vector<double>>("fractions");
  } else {
    c.freezing_temperature = s.get<double>("freezing_temperature");
    c.residual = s.get<double>("residual"), c.width = s.get<double>("width");
  }
  c.impedance = s.get<double>("impedance");
  s.done();
  return c;
}

grain::geo::ThermalMaterial thermal_material_of(const py::dict& d) {
  StrictDict s(d, "thermal material");
  grain::geo::ThermalMaterial m;
  m.density = s.get<double>("density"), m.specific_heat = s.get<double>("specific_heat");
  m.conductivity_x = s.get<double>("conductivity_x"), m.conductivity_y = s.get<double>("conductivity_y");
  m.expansion_x = s.get<double>("expansion_x"), m.expansion_y = s.get<double>("expansion_y");
  m.expansion_z = s.get<double>("expansion_z");
  const py::object freezing = s.get<py::object>("freezing");
  if (!freezing.is_none()) m.freezing = freezing_of(freezing.cast<py::dict>());
  s.done();
  return m;
}

grain::geo::WaterProperties pore_water_of(const py::object& o) {
  grain::geo::WaterProperties w;
  if (o.is_none()) return w;
  StrictDict s(o.cast<py::dict>(), "water");
  w.model = grain::geo::WaterProperties::Model::Constant;
  w.density = s.get<double>("density"), w.specific_heat = s.get<double>("specific_heat");
  w.conductivity = s.get<double>("conductivity"), w.expansion = s.get<double>("expansion");
  s.done();
  return w;
}

grain::geo::IceProperties pore_ice_of(const py::dict& d) {
  StrictDict s(d, "ice");
  const grain::geo::IceProperties i{s.get<double>("density"), s.get<double>("specific_heat"), s.get<double>("conductivity"),
                              s.get<double>("latent_heat")};
  s.done();
  return i;
}

grain::geo::HeatBoundary heat_boundary_of(const py::dict& d) {
  using Kind = grain::geo::HeatBoundary::Kind;
  StrictDict s(d, "heat boundary");
  grain::geo::HeatBoundary b;
  const std::string kind = s.get<std::string>("kind");
  if (kind == "temperature") b.kind = Kind::Temperature;
  else if (kind == "flux") b.kind = Kind::Flux;
  else if (kind == "convection") b.kind = Kind::Convection;
  else throw py::value_error("heat boundary: unknown kind '" + kind + "'");
  b.a = point_of(s.get<Pair>("a")), b.b = point_of(s.get<Pair>("b"));
  b.arc_angle = s.get<double>("arc_angle"), b.value = s.get<double>("value");
  b.exchange = s.get<double>("exchange"), b.emissivity = s.get<double>("emissivity");
  b.variation = time_function_of(s.get<py::dict>("variation"));
  s.done();
  return b;
}

grain::geo::HeatSource heat_source_of(const py::dict& d) {
  using Kind = grain::geo::HeatSource::Kind;
  StrictDict s(d, "heat source");
  grain::geo::HeatSource q;
  const std::string kind = s.get<std::string>("kind");
  if (kind == "volume") {
    q.kind = Kind::Volume, q.cluster = s.get<int>("cluster");
  } else if (kind == "line") {
    q.kind = Kind::Line, q.a = point_of(s.get<Pair>("a")), q.b = point_of(s.get<Pair>("b"));
  } else if (kind == "point") {
    q.kind = Kind::Point, q.a = point_of(s.get<Pair>("a"));
  } else {
    throw py::value_error("heat source: unknown kind '" + kind + "'");
  }
  q.power = s.get<double>("power"), q.variation = time_function_of(s.get<py::dict>("variation"));
  s.done();
  return q;
}

grain::geo::HeatExchanger heat_exchanger_of(const py::dict& d) {
  StrictDict s(d, "heat exchanger");
  grain::geo::HeatExchanger e;
  for (const Pair& p : s.get<std::vector<Pair>>("path")) e.path.push_back(point_of(p));
  e.heat_flow = s.get<double>("heat_flow"), e.conductance = s.get<double>("conductance");
  e.heat_content = s.get<double>("heat_content"), e.spacing = s.get<double>("spacing");
  e.inlet = s.get<double>("inlet"), e.variation = time_function_of(s.get<py::dict>("variation"));
  s.done();
  return e;
}

template <class Conditions>
void read_conditions(StrictDict& s, Conditions& p) {
  for (const py::handle& h : s.get<py::list>("boundaries")) p.boundaries.push_back(heat_boundary_of(h.cast<py::dict>()));
  for (const py::handle& h : s.get<py::list>("sources")) p.sources.push_back(heat_source_of(h.cast<py::dict>()));
  for (const auto& [line, conductance] : s.get<std::vector<std::pair<int, double>>>("interfaces"))
    p.interfaces.push_back({line, conductance});
  for (const py::handle& h : s.get<py::list>("exchangers")) p.exchangers.push_back(heat_exchanger_of(h.cast<py::dict>()));
}

grain::geo::HeatProblem heat_problem_of(const py::dict& d) {
  StrictDict s(d, "heat problem");
  grain::geo::HeatProblem p;
  p.flow = flow_problem_of(s.get<py::dict>("flow"));
  p.p_w = s.get<std::vector<double>>("p_w");
  for (const py::handle& h : s.get<py::list>("materials")) p.materials.push_back(thermal_material_of(h.cast<py::dict>()));
  p.water = pore_water_of(s.get<py::object>("water"));
  p.ice = pore_ice_of(s.get<py::dict>("ice"));
  read_conditions(s, p);
  s.done();
  return p;
}

grain::geo::HeatOptions heat_options_of(const py::dict& d) {
  StrictDict s(d, "heat options");
  grain::geo::HeatOptions o;
  o.theta = s.get<double>("theta"), o.stabilized = s.get<bool>("stabilized");
  o.tolerance = s.get<double>("tolerance"), o.max_iterations = s.get<int>("max_iterations");
  o.startup_steps = s.get<int>("startup_steps");
  s.done();
  return o;
}

grain::geo::ThermalControl thermal_control_of(const py::dict& d) {
  using T = grain::geo::ThermalControl::Temperature;
  StrictDict s(d, "thermal control");
  grain::geo::ThermalControl c;
  const std::string kind = s.get<std::string>("kind");
  if (kind != "gradient" && kind != "steady" && kind != "transient")
    throw py::value_error("thermal control: unknown kind '" + kind + "'");
  c.temperature = kind == "gradient" ? T::Gradient : kind == "steady" ? T::Steady : T::Transient;
  if (c.temperature != T::Transient) {
    c.surface_temperature = s.get<double>("surface_temperature");
    c.surface_level = s.get<double>("surface"), c.gradient = s.get<double>("gradient");
  }
  if (c.temperature != T::Gradient) {
    read_conditions(s, c.conditions);
    c.options = heat_options_of(s.get<py::dict>("options"));
  }
  if (c.temperature == T::Transient) {
    c.time_interval = s.get<double>("time_interval"), c.time_steps = s.get<int>("time_steps");
    c.coupling_tolerance = s.get<double>("coupling_tolerance");
  }
  s.done();
  return c;
}

py::list exchangers_list(const std::vector<grain::geo::HeatExchangerState>& states) {
  py::list exchangers;
  for (const grain::geo::HeatExchangerState& e : states) {
    std::vector<Pair> x;
    for (const grain::geo::Point2& p : e.x) x.emplace_back(p.x, p.y);
    py::dict one;
    one["x"] = x, one["T"] = e.T, one["outlet"] = e.outlet, one["extracted"] = e.extracted;
    exchangers.append(one);
  }
  return exchangers;
}

py::dict heat_solution_dict(const grain::geo::HeatSolution& h) {
  py::dict d;
  d["time"] = h.time, d["T"] = h.T, d["outflow"] = h.outflow, d["stored"] = h.stored, d["iterations"] = h.iterations;
  d["exchangers"] = exchangers_list(h.exchangers);
  return d;
}

py::object thermal_result_dict(const grain::geo::ThermalResult& r) {
  if (r.temperature.empty()) return py::none();
  py::dict d;
  d["T"] = r.temperature, d["outflow"] = r.outflow, d["exchangers"] = exchangers_list(r.exchangers);
  py::list history;
  for (const auto& h : r.history) history.append(py::make_tuple(h.time, h.stored, h.outlet, h.extracted));
  d["history"] = history;
  return d;
}

}

void bind_geo_heat(py::module_& mod) {
  mod.def(
      "geo_heat_steady",
      [](const py::dict& problem, const py::dict& options, const std::vector<double>& start) {
        const auto p = geo_py::heat_problem_of(problem);
        const auto o = geo_py::heat_options_of(options);
        grain::geo::HeatSolution s;
        {
          py::gil_scoped_release release;
          s = engine([&] { return grain::geo::steady_heat(p, o, start); });
        }
        return geo_py::heat_solution_dict(s);
      },
      py::arg("problem"), py::arg("options"), py::arg("start"), "Steady temperatures: dict(time, T, outflow, stored, iterations, exchangers).");
  mod.def(
      "geo_heat_transient",
      [](const py::dict& problem, const std::vector<double>& initial, const std::vector<double>& times, const py::dict& options) {
        const auto p = geo_py::heat_problem_of(problem);
        const auto o = geo_py::heat_options_of(options);
        std::vector<grain::geo::HeatSolution> steps;
        {
          py::gil_scoped_release release;
          steps = engine([&] { return grain::geo::transient_heat(p, initial, times, o); });
        }
        py::list out;
        for (const auto& s : steps) out.append(geo_py::heat_solution_dict(s));
        return out;
      },
      py::arg("problem"), py::arg("initial"), py::arg("times"), py::arg("options"),
      "Transient temperatures: one solution dict per time after the first.");
  mod.def(
      "geo_heat_points",
      [](const py::dict& problem, const std::vector<double>& T) {
        const auto p = geo_py::heat_problem_of(problem);
        const auto pts = engine([&] { return grain::geo::heat_points(p, T); });
        std::vector<int> element;
        std::vector<double> x, y, t, ice, qx, qy, peclet;
        for (const auto& h : pts) {
          element.push_back(h.element), x.push_back(h.x.x), y.push_back(h.x.y), t.push_back(h.T), ice.push_back(h.ice);
          qx.push_back(h.flux.x), qy.push_back(h.flux.y), peclet.push_back(h.peclet);
        }
        py::dict d;
        d["element"] = element, d["x"] = x, d["y"] = y, d["T"] = t, d["ice"] = ice, d["qx"] = qx, d["qy"] = qy;
        d["peclet"] = peclet;
        return d;
      },
      py::arg("problem"), py::arg("T"), "Temperatures, ice and conductive flux at the stress points: dict of columns.");
  mod.def(
      "geo_thermal_state",
      [](const py::dict& material, const py::object& water, const py::dict& ice, double porosity, double saturation, double T) {
        const auto m = geo_py::thermal_material_of(material);
        const auto s = engine([&] {
          grain::geo::validate(m, "matériau thermique");
          return grain::geo::thermal_state(m, geo_py::pore_water_of(water), geo_py::pore_ice_of(ice), porosity, saturation, T);
        });
        return std::make_tuple(s.capacity, s.conductivity(0), s.conductivity(1), s.ice);
      },
      py::arg("material"), py::arg("water"), py::arg("ice"), py::arg("porosity"), py::arg("saturation"), py::arg("T"),
      "Of the soil at a temperature: ((rho c)_eff, lambda_eff along x and y, ice saturation).");
  mod.def(
      "geo_water_properties",
      [](double T) {
        return std::make_tuple(grain::geo::water_density(T), grain::geo::water_expansion(T), grain::geo::water_specific_heat(T),
                               grain::geo::water_viscosity(T), grain::geo::water_conductivity(T));
      },
      py::arg("T"), "Liquid water at 0.1 MPa (IAPWS): (density, expansion, specific heat, viscosity, conductivity).");
}
