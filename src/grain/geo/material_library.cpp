#include "grain/geo/material_library.h"

#include <algorithm>
#include <set>
#include <utility>

#include "grain/core.h"
#include "grain/geo/material_file.h"
#include "grain/geo/soil_validation.h"
#include "grain/geo/structure_validation.h"

namespace grain::geo {
namespace {

using json::Value;

constexpr const char* kFormat = "grain_materiaux";
constexpr const char* kCommentKey = "commentaire";
constexpr const char* kComplementsKey = "complements";
constexpr const char* kLibrary = "bibliothèque de matériaux";

template <class Library, class F>
void for_each_kind(Library& library, F&& f) {
  f(library.soils, "materials", "le sol");
  f(library.plates, "plate_materials", "le matériau de plaque");
  f(library.geogrids, "geogrid_materials", "le matériau de géogrille");
  f(library.anchors, "anchor_materials", "le matériau d'ancrage");
  f(library.embedded_beams, "embedded_materials", "le matériau de pieu ancré");
}

std::string who(const char* kind, const std::string& name) {
  return std::string(kLibrary) + ", " + kind + " « " + name + " »";
}

void validate_material(const SoilMaterial& m, const std::string& at) {
  validate_soil_material(m, at);
  try {
    validate(m.hydraulic);
  } catch (const Error& e) {
    fail(at + " : " + e.what());
  }
  if (m.thermal) validate(*m.thermal, at);
}
template <class Material>
void validate_material(const Material& m, const std::string& at) {
  validate_structure_material(m, at);
}

template <class Material>
Value entry_json(const LibraryEntry<Material>& entry) {
  Value o = material_json(entry.material);
  if (!entry.comment.empty()) o.set(kCommentKey, entry.comment);
  if (!entry.complements.members().empty()) o.set(kComplementsKey, entry.complements);
  return o;
}

template <class Material>
bool identical(const LibraryEntry<Material>& a, const LibraryEntry<Material>& b) {
  return entry_json(a).dump() == entry_json(b).dump();
}

template <class Material>
LibraryEntry<Material> read_entry(const Value& o, const char* kind, std::size_t rank) {
  LibraryEntry<Material> entry;
  const bool named = o.is_object() && !o.str_or("name", "").empty();
  const std::string at = named ? who(kind, o.str_or("name", "")) : std::string(kLibrary) + ", " + kind + " n° " + std::to_string(rank + 1);
  try {
    for (const std::string& key : read_material(o, entry.material)) {
      const bool own = key == kCommentKey || key == kComplementsKey;
      if (!own) fail("le champ « " + key + " » n'est pas connu");
    }
    if (const Value* c = o.get(kCommentKey)) {
      if (!c->is_string()) fail("le commentaire doit être un texte");
      entry.comment = c->as_string();
    }
    if (const Value* c = o.get(kComplementsKey)) {
      if (!c->is_object()) fail("les compléments doivent être un objet");
      entry.complements = *c;
    }
  } catch (const Error& e) {
    fail(at + " : " + e.what());
  }
  return entry;
}

template <class Material>
LibraryEntry<Material>* entry_named(std::vector<LibraryEntry<Material>>& entries, const std::string& name) {
  const auto at = std::find_if(entries.begin(), entries.end(), [&](const auto& e) { return e.material.name == name; });
  return at == entries.end() ? nullptr : &*at;
}

template <class Material>
void import_entry(std::vector<LibraryEntry<Material>>& into, LibraryEntry<Material> entry, NameConflict conflict, LibraryImport& count) {
  LibraryEntry<Material>* const in_place = entry_named(into, entry.material.name);
  if (!in_place) {
    into.push_back(std::move(entry)), ++count.added;
    return;
  }
  if (identical(*in_place, entry)) {
    ++count.identical;
    return;
  }
  switch (conflict) {
    case NameConflict::Keep: ++count.kept; return;
    case NameConflict::Replace: *in_place = std::move(entry), ++count.replaced; return;
    case NameConflict::Rename: break;
  }
  const std::string name = entry.material.name;
  for (int rank = 2;; ++rank) {
    entry.material.name = name + " (" + std::to_string(rank) + ")";
    const LibraryEntry<Material>* const taken = entry_named(into, entry.material.name);
    if (taken && !identical(*taken, entry)) continue;
    if (taken) ++count.identical;
    else into.push_back(std::move(entry)), ++count.renamed;
    return;
  }
}

}

void validate(const MaterialLibrary& library) {
  for_each_kind(library, [](const auto& entries, const char*, const char* kind) {
    std::set<std::string> names;
    for (std::size_t i = 0; i < entries.size(); ++i) {
      const std::string& name = entries[i].material.name;
      if (name.empty()) fail(std::string(kLibrary) + ", " + kind + " n° " + std::to_string(i + 1) + " : le nom est vide");
      if (!names.insert(name).second) fail(who(kind, name) + " : ce nom est donné deux fois");
      validate_material(entries[i].material, who(kind, name));
    }
  });
}

std::string write_library(const MaterialLibrary& library) {
  validate(library);
  Value root = Value::object();
  root.set("format", kFormat);
  root.set("version", kMaterialLibraryVersion);
  root.set("name", library.name);
  for_each_kind(library, [&](const auto& entries, const char* key, const char*) {
    Value list = Value::array();
    for (const auto& entry : entries) list.push_back(entry_json(entry));
    root.set(key, list);
  });
  return root.dump(1) + "\n";
}

MaterialLibrary read_library(const std::string& text) {
  Value root;
  try {
    root = Value::parse(text);
  } catch (const Error&) {
    fail(std::string(kLibrary) + " : le fichier n'est pas un document JSON lisible");
  }
  if (!root.is_object() || root.str_or("format", "") != kFormat)
    fail(std::string(kLibrary) + " : le fichier n'est pas une bibliothèque de matériaux de Grain (« format » : « " + kFormat + " »)");
  const Value* version = root.get("version");
  if (!version || !version->is_number()) fail(std::string(kLibrary) + " : la version du fichier est absente");
  if (version->as_number() > kMaterialLibraryVersion)
    fail(std::string(kLibrary) + " : le fichier est d'une version plus récente que ce programme (" + version->dump() + ")");

  MaterialLibrary library;
  library.name = root.str_or("name", "");
  std::set<std::string> known{"format", "version", "name"};
  for_each_kind(library, [&]<class Material>(std::vector<LibraryEntry<Material>>& entries, const char* key, const char* kind) {
    known.insert(key);
    const Value* list = root.get(key);
    if (!list) return;
    if (!list->is_array()) fail(std::string(kLibrary) + " : le champ « " + key + " » doit être une liste");
    for (std::size_t i = 0; i < list->as_array().size(); ++i)
      entries.push_back(read_entry<Material>(list->as_array()[i], kind, i));
  });
  for (const auto& [key, value] : root.members())
    if (!known.count(key)) fail(std::string(kLibrary) + " : le champ « " + key + " » n'est pas connu");
  validate(library);
  return library;
}

LibraryImport import_library(MaterialLibrary& into, const MaterialLibrary& from, NameConflict conflict) {
  LibraryImport count;
  const auto kind = [&](auto& target, const auto& entries) {
    for (const auto& entry : entries) import_entry(target, entry, conflict, count);
  };
  kind(into.soils, from.soils);
  kind(into.plates, from.plates);
  kind(into.geogrids, from.geogrids);
  kind(into.anchors, from.anchors);
  kind(into.embedded_beams, from.embedded_beams);
  return count;
}

}
