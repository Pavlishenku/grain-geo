namespace geo_py {

grain::geo::NameConflict name_conflict_of(const std::string& name) {
  if (name == "keep") return grain::geo::NameConflict::Keep;
  if (name == "replace") return grain::geo::NameConflict::Replace;
  if (name == "rename") return grain::geo::NameConflict::Rename;
  throw py::value_error("material library: conflict 'keep', 'replace' or 'rename', got '" + name + "'");
}

std::string material_text(const std::string& kind, const py::dict& material) {
  const auto text = [](const auto& m) { return engine([&] { return grain::geo::material_json(m).dump(); }); };
  if (kind == "materials") return text(material_of(material));
  if (kind == "plate_materials") return text(plate_material_of(material));
  if (kind == "geogrid_materials") return text(geogrid_material_of(material));
  if (kind == "anchor_materials") return text(anchor_material_of(material));
  if (kind == "embedded_materials") return text(embedded_material_of(material));
  throw py::value_error("material library: kind of material '" + kind + "'");
}

}

void bind_geo_library(py::module_& mod) {
  mod.def("geo_material_text", &geo_py::material_text, py::arg("kind"), py::arg("material"),
          "The JSON object of a material (raw dict) in the file of a library; kind: the key of its list, 'materials', "
          "'plate_materials', 'geogrid_materials', 'anchor_materials' or 'embedded_materials'.");
  mod.def(
      "geo_material_library_read",
      [](const std::string& text) { return engine([&] { return grain::geo::write_library(grain::geo::read_library(text)); }); },
      py::arg("text"),
      "Reads and checks the text of a library of materials; returns the text of the same library with every field written.");
  mod.def(
      "geo_material_library_merge",
      [](const std::string& into, const std::string& from, const std::string& conflict) {
        const auto rule = geo_py::name_conflict_of(conflict);
        return engine([&] {
          grain::geo::MaterialLibrary library = grain::geo::read_library(into);
          const auto n = grain::geo::import_library(library, grain::geo::read_library(from), rule);
          return std::make_pair(grain::geo::write_library(library),
                                std::map<std::string, int>{{"added", n.added},
                                                           {"identical", n.identical},
                                                           {"kept", n.kept},
                                                           {"replaced", n.replaced},
                                                           {"renamed", n.renamed}});
        });
      },
      py::arg("into"), py::arg("from_"), py::arg("conflict"),
      "The text of the library `into` with the materials of `from_`, and how many of each fate; conflict 'keep', 'replace' "
      "or 'rename': what becomes of a material whose name is taken by a different one.");
}
