namespace slurry_py {

using geo_py::StrictDict;
using Table = std::vector<std::pair<double, double>>;

grain::geo::SlurryMaterial material_of(const py::dict& d) {
  StrictDict s(d, "slurry");
  grain::geo::SlurryMaterial m;
  m.name = s.get<std::string>("name"), m.G_s = s.get<double>("G_s");
  StrictDict c(s.get<py::dict>("compressibility"), "compressibility");
  m.compressibility = {c.get<double>("A"), c.get<double>("B"), c.get<double>("Z"), c.get<Table>("table")};
  c.done();
  StrictDict k(s.get<py::dict>("permeability"), "permeability");
  m.permeability = {k.get<double>("C"), k.get<double>("D"), k.get<Table>("table")};
  k.done();
  s.done();
  return m;
}

grain::geo::SlurryDeposit deposit_of(const py::dict& d) {
  StrictDict s(d, "slurry deposit");
  grain::geo::SlurryDeposit out;
  for (const py::handle& h : s.get<py::list>("materials")) out.materials.push_back(material_of(h.cast<py::dict>()));
  for (const py::handle& h : s.get<py::list>("lifts")) {
    StrictDict l(h.cast<py::dict>(), "slurry lift");
    out.lifts.push_back({l.get<int>("material"), l.get<double>("e_0"), l.get<double>("height"), l.get<double>("start"), l.get<double>("duration")});
    l.done();
  }
  for (const auto& [time, q] : s.get<Table>("surcharge")) out.surcharge.push_back({time, q});
  out.drained_base = s.get<bool>("drained_base"), out.gamma_w = s.get<double>("gamma_w");
  out.duration = s.get<double>("duration"), out.output_times = s.get<std::vector<double>>("output_times");
  s.done();
  return out;
}

py::dict profile_dict(const grain::geo::SlurryProfile& p) {
  std::vector<py::tuple> points;
  for (const auto& q : p.points)
    points.push_back(py::make_tuple(q.lift, q.solids, q.elevation, q.e, q.effective_stress, q.excess_pressure, q.k));
  py::dict d;
  d["time"] = p.time, d["points"] = points;
  return d;
}

}

void bind_slurry(py::module_& mod) {
  using namespace slurry_py;
  mod.def("slurry_void_ratio",
          [](const py::dict& material, double sigma) { return material_of(material).compressibility.void_ratio(sigma); },
          py::arg("material"), py::arg("sigma"), "e under an effective stress [Pa].");
  mod.def("slurry_stress", [](const py::dict& material, double e) { return material_of(material).compressibility.stress(e); },
          py::arg("material"), py::arg("e"), "The effective stress [Pa] at a void ratio.");
  mod.def("slurry_permeability", [](const py::dict& material, double e) { return material_of(material).permeability.at(e); },
          py::arg("material"), py::arg("e"), "k [m/s] at a void ratio.");
  mod.def("slurry_consolidated",
          [](const py::dict& deposit, int cells) {
            const auto d = deposit_of(deposit);
            return engine([&] {
              return py::make_tuple(grain::geo::consolidated_height(d), profile_dict(grain::geo::consolidated_profile(d, cells)));
            });
          },
          py::arg("deposit"), py::arg("cells"),
          "(height, profile) at the end of the consolidation; a profile is dict(time, points), a point (lift, z, elevation, e, "
          "effective stress, excess pressure, k).");
  mod.def("slurry_consolidate",
          [](const py::dict& deposit, int cells, double tolerance, int max_steps) {
            const auto d = deposit_of(deposit);
            const auto r = engine([&] { return grain::geo::consolidate(d, {cells, tolerance, max_steps}); });
            std::vector<std::array<double, 5>> steps;
            for (const auto& s : r.steps) steps.push_back({s.time, s.height, s.deposited_height, s.base_excess_pressure, s.base_void_ratio});
            std::vector<py::dict> profiles;
            for (const auto& p : r.profiles) profiles.push_back(profile_dict(p));
            py::dict out;
            out["steps"] = steps, out["profiles"] = profiles, out["final_height"] = r.final_height;
            out["final_profile"] = profile_dict(r.final_profile);
            return out;
          },
          py::arg("deposit"), py::arg("cells"), py::arg("tolerance"), py::arg("max_steps"),
          "dict(steps, profiles, final_height, final_profile), a step being (time, height, deposited height, excess pressure and "
          "void ratio at the base).");
}
