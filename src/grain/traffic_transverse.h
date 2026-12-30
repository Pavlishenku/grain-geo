#pragma once
#include <vector>

#include "grain/influence_surface.h"

namespace grain {

std::vector<double> courbon_coefficients(const std::vector<double>& girder_y, const std::vector<double>& weights,
                                         double y);

InfluenceSurface separable_surface(const InfluenceLine& il, const std::vector<double>& ky,
                                   const std::vector<double>& k);

}
