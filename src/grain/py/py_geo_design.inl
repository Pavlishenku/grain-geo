namespace geo_py {

using grain::geo::DesignApproach;

DesignApproach design_approach_of(const py::dict& d) {
  StrictDict s(d, "design approach");
  DesignApproach a;
  a.name = s.get<std::string>("name");
  StrictDict f(s.get<py::dict>("actions"), "design approach actions");
  a.actions = {f.get<double>("permanent_unfavourable"), f.get<double>("permanent_favourable"), f.get<double>("variable_unfavourable"),
               f.get<double>("variable_favourable"), f.get<double>("accidental")};
  f.done();
  StrictDict m(s.get<py::dict>("materials"), "design approach materials");
  a.materials = {m.get<double>("tan_phi"), m.get<double>("cohesion"), m.get<double>("undrained_strength"),
                 m.get<double>("unit_weight"), m.get<double>("intact_rock_strength")};
  m.done();
  StrictDict r(s.get<py::dict>("resistances"), "design approach resistances");
  a.resistances = {r.get<double>("plate"), r.get<double>("geogrid"), r.get<double>("anchor"), r.get<double>("pile_skin"),
                   r.get<double>("pile_base")};
  r.done();
  a.effects = s.get<double>("effects");
  s.done();
  return a;
}

py::dict design_approach_dict(const DesignApproach& a) {
  py::dict actions, materials, resistances, d;
  actions["permanent_unfavourable"] = a.actions.permanent_unfavourable, actions["permanent_favourable"] = a.actions.permanent_favourable;
  actions["variable_unfavourable"] = a.actions.variable_unfavourable, actions["variable_favourable"] = a.actions.variable_favourable;
  actions["accidental"] = a.actions.accidental;
  materials["tan_phi"] = a.materials.tan_phi, materials["cohesion"] = a.materials.cohesion;
  materials["undrained_strength"] = a.materials.undrained_strength, materials["unit_weight"] = a.materials.unit_weight;
  materials["intact_rock_strength"] = a.materials.intact_rock_strength;
  resistances["plate"] = a.resistances.plate, resistances["geogrid"] = a.resistances.geogrid;
  resistances["anchor"] = a.resistances.anchor, resistances["pile_skin"] = a.resistances.pile_skin;
  resistances["pile_base"] = a.resistances.pile_base;
  d["name"] = a.name, d["actions"] = actions, d["materials"] = materials, d["resistances"] = resistances, d["effects"] = a.effects;
  return d;
}

grain::geo::Eurocode7 eurocode_7_of(const std::string& name) {
  using grain::geo::Eurocode7;
  if (name == "da1_1") return Eurocode7::DA1_1;
  if (name == "da1_2") return Eurocode7::DA1_2;
  if (name == "da2") return Eurocode7::DA2;
  if (name == "da3") return Eurocode7::DA3;
  throw py::value_error("Eurocode 7 approach 'da1_1', 'da1_2', 'da2' or 'da3', got '" + name + "'");
}

py::dict factored_values_dict(const grain::geo::SoilMaterial& m) {
  py::dict d;
  d["name"] = m.name, d["gamma_unsat"] = m.gamma_unsat, d["gamma_sat"] = m.gamma_sat;
  d["c"] = m.c, d["c_inc"] = m.c_inc, d["phi"] = m.phi, d["psi"] = m.psi, d["tensile_strength"] = m.tensile_strength;
  d["hardening_K0_nc"] = m.hardening.K0_nc, d["soft_soil_K0_nc"] = m.soft_soil.K0_nc;
  d["sigma_ci"] = m.hoek_brown.sigma_ci;
  using Strength = std::tuple<double, double, double, std::optional<double>>;
  const auto strength = [](const auto& j) { return Strength{j.c, j.phi, j.psi, j.tensile_strength}; };
  std::vector<Strength> joints;
  for (const auto& j : m.jointed_rock.joints) joints.push_back(strength(j));
  d["joints"] = joints;
  d["rock_matrix"] = m.jointed_rock.matrix ? std::make_optional(strength(*m.jointed_rock.matrix)) : std::nullopt;
  if (m.shansep) d["shansep"] = std::make_pair(m.shansep->S, m.shansep->s_u_min);
  else d["shansep"] = py::none();
  return d;
}

py::dict structure_check_dict(const grain::geo::StructureCheck& c) {
  using Kind = grain::geo::StructureCheck::Kind;
  py::dict d;
  d["kind"] = c.kind == Kind::Plate ? "plate" : c.kind == Kind::Geogrid ? "geogrid" : c.kind == Kind::Anchor ? "anchor" : "embedded_beam";
  d["index"] = c.index, d["N"] = c.N, d["Q"] = c.Q, d["M"] = c.M, d["utilisation"] = c.utilisation;
  d["at"] = std::make_pair(c.at.x, c.at.y), d["skin"] = c.skin, d["base"] = c.base;
  return d;
}

}

void bind_geo_design(py::module_& mod) {
  mod.def(
      "geo_eurocode_7_approach",
      [](const std::string& approach) { return geo_py::design_approach_dict(grain::geo::eurocode_7(geo_py::eurocode_7_of(approach))); },
      py::arg("approach"), "The design approach 'da1_1', 'da1_2', 'da2' (2*) or 'da3' of Eurocode 7: a dict of partial factors.");
  mod.def(
      "geo_check_design_approach",
      [](const py::dict& approach) {
        const auto a = geo_py::design_approach_of(approach);
        engine([&] { return grain::geo::validate(a), 0; });
      },
      py::arg("approach"), "Raises unless the partial factors of the approach are valid.");
  mod.def(
      "geo_design_material",
      [](const py::dict& material, const py::dict& approach) {
        const auto m = geo_py::material_of(material);
        const auto a = geo_py::design_approach_of(approach);
        return geo_py::factored_values_dict(engine([&] { return grain::geo::design_material(m, a); }));
      },
      py::arg("material"), py::arg("approach"),
      "The design values of a soil material: dict of the values the partial factors change (angles in degrees).");
  mod.def(
      "geo_check_structures",
      [](const geo_py::Calculation& c, int phase, const py::dict& approach) {
        const auto a = geo_py::design_approach_of(approach);
        const auto checks = engine([&] {
          if (phase < 0 || static_cast<std::size_t>(phase) >= c.results.phases.size()) throw grain::Error("la phase n'existe pas");
          return grain::geo::check_structures(c.project, phase, c.results.phases[static_cast<std::size_t>(phase)].structures, a);
        });
        py::list out;
        for (const auto& check : checks) out.append(geo_py::structure_check_dict(check));
        return out;
      },
      py::arg("calculation"), py::arg("phase"), py::arg("approach"),
      "The structures active in a phase (from 0) with their design forces: dicts(kind, index, N, Q, M, utilisation, at, skin, "
      "base), None without resistance.");
}
