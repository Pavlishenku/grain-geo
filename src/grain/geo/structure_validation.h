#pragma once
#include <string>

#include "grain/geo/structures.h"

namespace grain::geo {

void validate_structure_material(const PlateMaterial& m, const std::string& who);
void validate_structure_material(const GeogridMaterial& m, const std::string& who);
void validate_structure_material(const AnchorMaterial& m, const std::string& who);
void validate_structure_material(const EmbeddedBeamMaterial& m, const std::string& who);

}
