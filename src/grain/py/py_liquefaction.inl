namespace liquefaction_py {

grain::geo::LiquefactionTest test_of(const py::dict& d) {
  geo_py::StrictDict s(d, "liquefaction test");
  grain::geo::LiquefactionTest t;
  t.vertical_pressure = s.get<double>("vertical_pressure");
  t.K0 = geo_py::optional_of(s.get<py::object>("K0"));
  t.static_shear = s.get<double>("static_shear");
  t.pressure_ratio = s.get<double>("pressure_ratio");
  t.shear_strain = s.get<double>("shear_strain");
  t.most_cycles = s.get<int>("most_cycles");
  s.done();
  return t;
}

}

void bind_liquefaction(py::module_& mod) {
  mod.def(
      "liquefaction_curve",
      [](const py::dict& material, const py::dict& test, const std::vector<double>& stress_ratios, const py::object& progress) {
        const grain::geo::SoilMaterial m = geo_py::material_of(material);
        const grain::geo::LiquefactionTest t = liquefaction_py::test_of(test);
        geo_py::ProgressRelay relay(progress);
        std::function<bool(double)> on_progress;
        if (relay.given()) on_progress = [&relay](double share) { return relay(share); };
        const auto curve = engine([&] { return grain::geo::liquefaction_curve(m, t, stress_ratios, on_progress); });
        relay.rethrow();
        std::vector<py::dict> out;
        for (const grain::geo::LiquefactionPoint& q : curve) {
          py::dict d;
          d["stress_ratio"] = q.stress_ratio;
          d["cycles_to_pressure"] = q.cycles_to_pressure;
          d["cycles_to_strain"] = q.cycles_to_strain;
          out.push_back(d);
        }
        return out;
      },
      py::arg("material"), py::arg("test"), py::arg("stress_ratios"), py::arg("progress") = py::none(),
      "Undrained cyclic simple shear at each stress ratio (raw dicts): list of dict(stress_ratio, cycles_to_pressure, "
      "cycles_to_strain), None where the criterion is not met; progress(share) after each test, returning false interrupts.");
  mod.def(
      "cyclic_resistance",
      [](const py::dict& material, const py::dict& test, double cycles) {
        const grain::geo::SoilMaterial m = geo_py::material_of(material);
        const grain::geo::LiquefactionTest t = liquefaction_py::test_of(test);
        return engine([&] { return grain::geo::cyclic_resistance(m, t, cycles); });
      },
      py::arg("material"), py::arg("test"), py::arg("cycles"),
      "Cyclic stress ratio that brings the sample to the shear strain of the test in the number of cycles given.");
  mod.def(
      "cyclic_resistance_of_blow_count", [](double n) { return engine([&] { return grain::geo::cyclic_resistance_of_blow_count(n); }); },
      py::arg("blow_count"), "CRR for M = 7.5 and 1 atm of (N1)60cs (Idriss & Boulanger 2008).");
  mod.def(
      "relative_density_of_blow_count", [](double n) { return engine([&] { return grain::geo::relative_density_of_blow_count(n); }); },
      py::arg("blow_count"), "D_R = sqrt((N1)60cs / 46) (Idriss & Boulanger 2008).");
  mod.def(
      "pm4sand_of_blow_count",
      [](double n, const py::dict& test, const py::dict& others) {
        const grain::geo::LiquefactionTest t = liquefaction_py::test_of(test);
        const grain::geo::Pm4SandParameters p = geo_py::pm4sand_of(others);
        return geo_py::pm4sand_dict(engine([&] { return grain::geo::pm4sand_of_blow_count(n, t, p); }));
      },
      py::arg("blow_count"), py::arg("test"), py::arg("others"),
      "D_R, G_0 of (N1)60cs and h_p0 set on the cyclic resistance, the other parameters of PM4Sand from `others` (raw dicts).");
  mod.def(
      "pm4sand_contraction_rate",
      [](const py::dict& parameters, const py::dict& test, double stress_ratio, double cycles) {
        const grain::geo::Pm4SandParameters p = geo_py::pm4sand_of(parameters);
        const grain::geo::LiquefactionTest t = liquefaction_py::test_of(test);
        return engine([&] { return grain::geo::contraction_rate(p, t, stress_ratio, cycles); });
      },
      py::arg("parameters"), py::arg("test"), py::arg("stress_ratio"), py::arg("cycles"),
      "h_p0 of PM4Sand that brings the sample to the shear strain of the test in the number of cycles given.");
  mod.def(
      "pm4silt_contraction_rate",
      [](const py::dict& parameters, const py::dict& test, double stress_ratio, double cycles) {
        const grain::geo::Pm4SiltParameters p = geo_py::pm4silt_of(parameters);
        const grain::geo::LiquefactionTest t = liquefaction_py::test_of(test);
        return engine([&] { return grain::geo::contraction_rate(p, t, stress_ratio, cycles); });
      },
      py::arg("parameters"), py::arg("test"), py::arg("stress_ratio"), py::arg("cycles"),
      "h_p0 of PM4Silt that brings the sample to the shear strain of the test in the number of cycles given.");
  mod.def(
      "ubc3d_densification_factor",
      [](const py::dict& parameters, const py::dict& test, double stress_ratio, double cycles) {
        const grain::geo::Ubc3dParameters p = geo_py::ubc3d_of(parameters);
        const grain::geo::LiquefactionTest t = liquefaction_py::test_of(test);
        return engine([&] { return grain::geo::densification_factor(p, t, stress_ratio, cycles); });
      },
      py::arg("parameters"), py::arg("test"), py::arg("stress_ratio"), py::arg("cycles"),
      "f_dens of UBC3D-PLM that brings the sample to the first criterion of the test in the number of cycles given.");
  mod.def(
      "ubc3d_of_blow_count",
      [](double n, double phi_cv) {
        return geo_py::ubc3d_dict(engine([&] { return grain::geo::ubc3d_from_blow_count(n, phi_cv); }));
      },
      py::arg("blow_count"), py::arg("phi_cv"),
      "The parameters of UBC3D-PLM of a clean sand from (N1)60 (Beaty & Byrne 2011), f_dens = f_Epost = 1 (raw dict).");
}
