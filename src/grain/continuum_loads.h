#pragma once
#include "grain/continuum.h"

namespace grain {

std::vector<Load> continuum_edge_load_linear(const Model& model, Id element, int edge, const Vec3& ta, const Vec3& tb);

}
