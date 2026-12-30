namespace cyclic_clay_py {

using geo_py::StrictDict;
using Contours = std::vector<std::tuple<double, std::vector<double>, std::vector<double>>>;
using Pairs = std::vector<std::pair<double, double>>;

grain::geo::CyclicContours contours_of(const Contours& raw) {
  grain::geo::CyclicContours c;
  for (const auto& [strain, cycles, stress] : raw) c.contours.push_back({strain, cycles, stress});
  return c;
}

std::vector<grain::geo::LoadParcel> storm_of(const Pairs& raw) {
  std::vector<grain::geo::LoadParcel> storm;
  for (const auto& [ratio, cycles] : raw) storm.push_back({ratio, cycles});
  return storm;
}

py::dict accumulation_dict(const grain::geo::StrainAccumulation& a) {
  py::dict d;
  d["scale"] = a.scale, d["failed"] = a.failed, d["equivalent_cycles"] = a.equivalent_cycles();
  py::list parcels;
  for (const auto& p : a.parcels) {
    py::dict q;
    q["stress_ratio"] = p.stress_ratio, q["start_strain"] = p.start_strain, q["start_cycles"] = p.start_cycles;
    q["end_strain"] = p.end_strain, q["end_cycles"] = p.end_cycles;
    parcels.append(q);
  }
  d["parcels"] = parcels;
  return d;
}

grain::geo::ContourDiagram diagram_of(const py::dict& raw) {
  StrictDict s(raw, "contour diagram");
  grain::geo::ContourDiagram d;
  d.cycles = s.get<double>("cycles");
  d.average_strain = s.get<std::vector<double>>("average_strain");
  d.cyclic_strain = s.get<std::vector<double>>("cyclic_strain");
  d.nodes = s.get<std::vector<std::vector<std::array<double, 2>>>>("nodes");
  s.done();
  return d;
}

std::vector<grain::geo::ContourDiagram> diagrams_of(const std::vector<py::dict>& raw) {
  std::vector<grain::geo::ContourDiagram> out;
  for (const py::dict& d : raw) out.push_back(diagram_of(d));
  return out;
}

py::dict diagram_dict(const grain::geo::ContourDiagram& d) {
  py::dict out;
  out["cycles"] = d.cycles, out["average_strain"] = d.average_strain, out["cyclic_strain"] = d.cyclic_strain, out["nodes"] = d.nodes;
  return out;
}

grain::geo::CyclicTest test_of(const Pairs& raw) {
  grain::geo::CyclicTest t;
  for (const auto& [strain, stress] : raw) t.curve.push_back({strain, stress});
  return t;
}

const std::array<const char*, 7> kFitKeys{"shear_modulus", "strength_compression", "strength_simple_shear", "strength_extension",
                                          "gamma_f_compression", "gamma_f_simple_shear", "gamma_f_extension"};

}

void bind_cyclic_clay(py::module_& mod) {
  mod.def(
      "cyclic_contours_check", [](const cyclic_clay_py::Contours& contours) { engine([&] { grain::geo::validate_cyclic_contours(cyclic_clay_py::contours_of(contours)); return 0; }); },
      py::arg("contours"), "Refuses contours (strain, cycles, stress ratios) that are not in order or cross.");
  mod.def(
      "cyclic_contours_read",
      [](const std::string& text) {
        cyclic_clay_py::Contours out;
        const auto diagram = engine([&] { return grain::geo::read_cyclic_contours(text); });
        for (const auto& c : diagram.contours) out.emplace_back(c.strain, c.cycles, c.stress_ratio);
        return out;
      },
      py::arg("text"), "Contours of the text file of the PLAXIS cyclic accumulation tool: (strain, cycles, stress ratios).");
  mod.def(
      "cyclic_strain",
      [](const cyclic_clay_py::Contours& contours, double stress_ratio, double cycles) {
        return grain::geo::cyclic_strain(cyclic_clay_py::contours_of(contours), stress_ratio, cycles);
      },
      py::arg("contours"), py::arg("stress_ratio"), py::arg("cycles"), "Cyclic strain after a number of cycles; None beyond the failure contour.");
  mod.def(
      "cyclic_cycles_to_strain",
      [](const cyclic_clay_py::Contours& contours, double stress_ratio, double strain) {
        return grain::geo::cycles_to_strain(cyclic_clay_py::contours_of(contours), stress_ratio, strain);
      },
      py::arg("contours"), py::arg("stress_ratio"), py::arg("strain"), "First number of cycles that gives a cyclic strain; None when it is never reached.");
  mod.def(
      "cyclic_accumulation",
      [](const cyclic_clay_py::Contours& contours, const cyclic_clay_py::Pairs& storm, std::optional<double> scale) {
        const auto c = cyclic_clay_py::contours_of(contours);
        const auto s = cyclic_clay_py::storm_of(storm);
        return cyclic_clay_py::accumulation_dict(engine([&] { return scale ? grain::geo::accumulate_strain(c, s, *scale) : grain::geo::storm_at_failure(c, s); }));
      },
      py::arg("contours"), py::arg("storm"), py::arg("scale") = py::none(),
      "Strain accumulated by a storm (load ratio, cycles): dict(scale, failed, equivalent_cycles, parcels); without a scale, that of the failure.");
  mod.def(
      "cyclic_diagram_check", [](const py::dict& diagram) { const auto d = cyclic_clay_py::diagram_of(diagram); return engine([&] { return grain::geo::mobilisation_in_place(d); }); },
      py::arg("diagram"), "Checks a contour diagram (raw dict); tau_0 / s_u, the average stress at its node of zero strains.");
  mod.def(
      "cyclic_diagrams_read",
      [](const std::string& text) {
        const auto d = engine([&] { return grain::geo::read_contour_diagrams(text); });
        py::dict out;
        py::list triaxial, simple_shear;
        for (const auto& t : d.triaxial) triaxial.append(cyclic_clay_py::diagram_dict(t));
        for (const auto& t : d.simple_shear) simple_shear.append(cyclic_clay_py::diagram_dict(t));
        out["triaxial"] = triaxial, out["simple_shear"] = simple_shear;
        return out;
      },
      py::arg("text"), "Diagrams of the text file of the PLAXIS tool: dict(triaxial, simple_shear) of raw diagrams.");
  mod.def(
      "cyclic_diagram_at",
      [](const std::vector<py::dict>& diagrams, double cycles) {
        const auto d = cyclic_clay_py::diagrams_of(diagrams);
        return cyclic_clay_py::diagram_dict(engine([&] { return grain::geo::diagram_at(d, cycles); }));
      },
      py::arg("diagrams"), py::arg("cycles"), "Diagram at a number of cycles, interpolated node by node in log N.");
  mod.def(
      "cyclic_curve",
      [](const std::vector<py::dict>& diagrams, double cycles, double slope, const std::string& kind, int steps) {
        const auto d = cyclic_clay_py::diagrams_of(diagrams);
        const std::map<std::string, grain::geo::CyclicCurve> kinds{
            {"cyclic", grain::geo::CyclicCurve::Cyclic}, {"average", grain::geo::CyclicCurve::Average}, {"total", grain::geo::CyclicCurve::Total}};
        const auto type = kinds.find(kind);
        if (type == kinds.end()) throw py::value_error("cyclic curve: unknown kind '" + kind + "'");
        return engine([&] {
          const auto path = grain::geo::contour_path(grain::geo::diagram_at(d, cycles), slope, steps);
          cyclic_clay_py::Pairs out;
          for (const auto& p : grain::geo::stress_strain_curve(path, type->second, slope < 0)) out.emplace_back(p.strain, p.stress);
          return out;
        });
      },
      py::arg("diagrams"), py::arg("cycles"), py::arg("slope"), py::arg("kind"), py::arg("steps"),
      "Stress-strain curve (strain, stress / s_u) of the path d tau_cy / d tau_a = slope, from the state in place to the failure.");
  mod.def(
      "cyclic_fit",
      [](const cyclic_clay_py::Pairs& compression, const cyclic_clay_py::Pairs& simple_shear, const cyclic_clay_py::Pairs& extension, std::optional<double> shear_modulus) {
        const auto f = engine([&] {
          return grain::geo::fit_cyclic_clay(cyclic_clay_py::test_of(compression), cyclic_clay_py::test_of(simple_shear), cyclic_clay_py::test_of(extension), shear_modulus);
        });
        py::dict d;
        const std::array<double, 7> values{f.shear_modulus, f.strength_compression, f.strength_simple_shear, f.strength_extension,
                                           f.gamma_f_compression, f.gamma_f_simple_shear, f.gamma_f_extension};
        for (std::size_t i = 0; i < values.size(); ++i) d[cyclic_clay_py::kFitKeys[i]] = values[i];
        d["tau_0"] = f.tau_0, d["gap"] = f.gap;
        return d;
      },
      py::arg("compression"), py::arg("simple_shear"), py::arg("extension"), py::arg("shear_modulus") = py::none(),
      "NGI-ADP parameters of three curves (strain, stress / s_u): moduli and strengths over s_u, strains at failure, root mean square gap.");
  mod.def(
      "cyclic_model_stress",
      [](double strain, double shear_modulus, double strength, double gamma_f, double tau_0) { return grain::geo::cyclic_clay_stress(strain, shear_modulus, strength, gamma_f, tau_0); },
      py::arg("strain"), py::arg("shear_modulus"), py::arg("strength"), py::arg("gamma_f"), py::arg("tau_0"),
      "Stress / s_u of the NGI-ADP model at a strain of one of the three tests.");
  mod.def(
      "cyclic_ngi_adp",
      [](const py::dict& fit, double compression_ratio) {
        geo_py::StrictDict s(fit, "cyclic clay fit");
        grain::geo::CyclicClayFit f;
        const std::array<double*, 7> values{&f.shear_modulus, &f.strength_compression, &f.strength_simple_shear, &f.strength_extension,
                                            &f.gamma_f_compression, &f.gamma_f_simple_shear, &f.gamma_f_extension};
        for (std::size_t i = 0; i < values.size(); ++i) *values[i] = s.get<double>(cyclic_clay_py::kFitKeys[i]);
        f.tau_0 = s.get<double>("tau_0"), f.gap = s.get<double>("gap");
        s.done();
        const auto m = engine([&] { return grain::geo::ngi_adp_of(f, compression_ratio); });
        py::dict d;
        d["active_strength"] = m.active_strength;
        d["shear_modulus_ratio"] = m.ngi_adp.shear_modulus_ratio;
        d["failure_strain_compression"] = m.ngi_adp.gamma_f_compression, d["failure_strain_extension"] = m.ngi_adp.gamma_f_extension;
        d["failure_strain_simple_shear"] = m.ngi_adp.gamma_f_simple_shear;
        d["passive_ratio"] = m.ngi_adp.passive_ratio, d["simple_shear_ratio"] = m.ngi_adp.simple_shear_ratio;
        d["compression_ratio"] = m.ngi_adp.compression_ratio, d["mobilisation"] = m.ngi_adp.mobilisation;
        return d;
      },
      py::arg("fit"), py::arg("compression_ratio"), "Parameters of the NGI-ADP material of a fit (raw dict), and s_u^A / s_u as active_strength.");
}
