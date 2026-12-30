#pragma once
#include <string>
#include <vector>

#include "grain/geo/project.h"
#include "grain/geo/structures.h"
#include "grain/json.h"

namespace grain::geo {

inline constexpr int kMaterialLibraryVersion = 1;

template <class Material>
struct LibraryEntry {
  Material material;
  std::string comment;
  json::Value complements = json::Value::object();
};

struct MaterialLibrary {
  std::string name;
  std::vector<LibraryEntry<SoilMaterial>> soils;
  std::vector<LibraryEntry<PlateMaterial>> plates;
  std::vector<LibraryEntry<GeogridMaterial>> geogrids;
  std::vector<LibraryEntry<AnchorMaterial>> anchors;
  std::vector<LibraryEntry<EmbeddedBeamMaterial>> embedded_beams;
};

void validate(const MaterialLibrary& library);

std::string write_library(const MaterialLibrary& library);
MaterialLibrary read_library(const std::string& text);

enum class NameConflict {
  Keep,
  Replace,
  Rename,
};

struct LibraryImport {
  int added = 0, identical = 0, kept = 0, replaced = 0, renamed = 0;
};

LibraryImport import_library(MaterialLibrary& into, const MaterialLibrary& from, NameConflict conflict);

}
