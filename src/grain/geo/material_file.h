#pragma once
#include <string>
#include <vector>

#include "grain/geo/project.h"
#include "grain/geo/structures.h"
#include "grain/json.h"

namespace grain::geo {

json::Value material_json(const SoilMaterial& m);
json::Value material_json(const PlateMaterial& m);
json::Value material_json(const GeogridMaterial& m);
json::Value material_json(const AnchorMaterial& m);
json::Value material_json(const EmbeddedBeamMaterial& m);

std::vector<std::string> read_material(const json::Value& o, SoilMaterial& m);
std::vector<std::string> read_material(const json::Value& o, PlateMaterial& m);
std::vector<std::string> read_material(const json::Value& o, GeogridMaterial& m);
std::vector<std::string> read_material(const json::Value& o, AnchorMaterial& m);
std::vector<std::string> read_material(const json::Value& o, EmbeddedBeamMaterial& m);

}
