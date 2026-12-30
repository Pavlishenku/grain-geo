namespace cpt_py {

using geo_py::StrictDict;

py::dict test_dict(const grain::geo::ConePenetrationTest& t) {
  py::dict d;
  d["name"] = t.name, d["x"] = t.x, d["y"] = t.y;
  d["ground_level"] = t.ground_level, d["water_level"] = t.water_level, d["area_ratio"] = t.area_ratio;
  d["depth"] = t.depth, d["q_c"] = t.q_c, d["q_t"] = t.q_t, d["f_s"] = t.f_s, d["u_2"] = t.u_2;
  d["notes"] = t.notes;
  return d;
}

grain::geo::ConePenetrationTest readings_of(const py::dict& d) {
  StrictDict s(d, "cone penetration test");
  grain::geo::ConePenetrationTest t;
  t.area_ratio = s.get<std::optional<double>>("area_ratio");
  t.depth = s.get<std::vector<double>>("depth");
  t.q_c = s.get<std::vector<double>>("q_c"), t.q_t = s.get<std::vector<double>>("q_t");
  t.f_s = s.get<std::vector<double>>("f_s"), t.u_2 = s.get<std::vector<double>>("u_2");
  s.done();
  return t;
}

grain::geo::CptSettings settings_of(const py::dict& d) {
  StrictDict s(d, "settings");
  grain::geo::CptSettings o;
  o.water_depth = s.get<double>("water_depth"), o.unit_weight = s.get<std::optional<double>>("unit_weight");
  o.specific_gravity = s.get<double>("specific_gravity"), o.gamma_w = s.get<double>("gamma_w");
  o.N_kt = s.get<double>("N_kt"), o.k_OCR = s.get<double>("k_OCR"), o.min_thickness = s.get<double>("min_thickness");
  s.done();
  return o;
}

py::object estimate(const std::optional<grain::geo::CptEstimate>& e) {
  return e ? py::object(py::make_tuple(e->mean, e->deviation)) : py::none();
}

py::dict layer_dict(const grain::geo::CptLayer& l) {
  py::dict d;
  d["top"] = l.top, d["base"] = l.base, d["zone"] = l.zone, d["I_c"] = l.I_c;
  d["zone_share"] = l.zone_share, d["drained"] = l.drained;
  d["q_t"] = estimate(l.q_t), d["gamma"] = estimate(l.gamma), d["M"] = estimate(l.M), d["k"] = estimate(l.k);
  d["G_0"] = estimate(l.G_0), d["phi"] = estimate(l.phi), d["D_r"] = estimate(l.D_r);
  d["s_u"] = estimate(l.s_u), d["OCR"] = estimate(l.OCR), d["K_0"] = estimate(l.K_0);
  return d;
}

grain::geo::CptLayer layer_of(const py::dict& d) {
  StrictDict s(d, "layer");
  using Estimate = std::optional<grain::geo::CptEstimate>;
  const auto get = [&s](const char* key) -> Estimate {
    const auto v = s.get<std::optional<std::pair<double, double>>>(key);
    return v ? Estimate({v->first, v->second}) : std::nullopt;
  };
  grain::geo::CptLayer l;
  l.drained = s.get<bool>("drained");
  l.gamma = get("gamma"), l.M = get("M"), l.k = get("k"), l.phi = get("phi"), l.s_u = get("s_u"), l.K_0 = get("K_0");
  s.done();
  return l;
}

py::dict profile_dict(const std::vector<grain::geo::CptPoint>& points) {
  using Point = grain::geo::CptPoint;
  const auto column = [&points](auto Point::* field) {
    py::list values;
    for (const Point& p : points) values.append(p.*field);
    return values;
  };
  py::dict d;
  d["depth"] = column(&Point::depth), d["gamma"] = column(&Point::gamma);
  d["sigma_v"] = column(&Point::sigma_v), d["u_0"] = column(&Point::u_0), d["sigma_v_eff"] = column(&Point::sigma_v_eff);
  d["q_n"] = column(&Point::q_n), d["Q_t"] = column(&Point::Q_t), d["Q_tn"] = column(&Point::Q_tn);
  d["F_r"] = column(&Point::F_r), d["B_q"] = column(&Point::B_q), d["n"] = column(&Point::n);
  d["I_c"] = column(&Point::I_c), d["zone"] = column(&Point::zone);
  return d;
}

}

void bind_cpt(py::module_& mod) {
  mod.def(
      "cpt_read",
      [](const std::string& content) {
        py::list tests;
        for (const auto& t : engine([&] { return grain::geo::read_cone_penetration_tests(content); })) tests.append(cpt_py::test_dict(t));
        return tests;
      },
      py::arg("content"),
      "Reads the cone penetration tests of a file, GEF or AGS 4: dicts(name, x, y, ground_level, water_level, area_ratio, "
      "depth, q_c, q_t, f_s, u_2, notes), SI units, NaN where a reading has no value.");
  mod.def(
      "cpt_corrected_resistance",
      [](const std::vector<double>& q_c, const std::vector<double>& u_2, std::optional<double> area_ratio) {
        return engine([&] {
          grain::geo::ConePenetrationTest t;
          t.area_ratio = area_ratio, t.depth.assign(q_c.size(), 0.0), t.q_c = q_c, t.u_2 = u_2;
          if (u_2.size() != q_c.size()) throw grain::Error("essai CPT : autant de pressions u2 que de résistances sont attendues");
          grain::geo::correct_cone_resistance(t, std::vector<double>(q_c.size(), std::numeric_limits<double>::quiet_NaN()));
          return t.q_t;
        });
      },
      py::arg("q_c"), py::arg("u_2"), py::arg("area_ratio"),
      "q_t = q_c + (1 - a) u_2 where u_2 (NaN: none) and the area ratio are known, else q_c.");
  mod.def(
      "cpt_interpret",
      [](const py::dict& test, const py::dict& settings) {
        const auto t = cpt_py::readings_of(test);
        const auto o = cpt_py::settings_of(settings);
        const auto r = engine([&] { return grain::geo::interpret_cpt(t, o); });
        py::list layers;
        for (const auto& l : r.layers) layers.append(cpt_py::layer_dict(l));
        py::dict d;
        d["profile"] = cpt_py::profile_dict(r.points), d["layers"] = layers;
        return d;
      },
      py::arg("test"), py::arg("settings"),
      "Robertson's classification of a test, the layers proposed and their parameters: dict(profile: columns by reading, "
      "layers: dicts with (mean, deviation) pairs, phi in degrees).");
  mod.def(
      "cpt_material",
      [](const py::dict& layer) {
        const auto l = cpt_py::layer_of(layer);
        const auto m = engine([&] { return grain::geo::cpt_material(l, ""); });
        py::dict d;
        d["gamma"] = m.gamma_sat, d["E"] = m.E, d["nu"] = m.nu, d["c"] = m.c, d["phi"] = m.phi, d["K0"] = m.K0, d["k"] = m.k_x;
        return d;
      },
      py::arg("layer"), "The Mohr-Coulomb values proposed for a layer (raw dict): dict(gamma, E, nu, c, phi [degrees], K0, k).");
  mod.def(
      "cpt_zone_name", [](int zone) { return engine([&] { return std::string(grain::geo::cpt_zone_name(zone)); }); }, py::arg("zone"),
      "The French name of a zone of Robertson's chart (1 to 9; 0: not classified).");
}
