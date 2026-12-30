#pragma once
#include <vector>

#include "grain/geo/project.h"

namespace grain::geo {

enum class Recovery { Extrapolation, Patch };

using PointValues = std::vector<std::vector<double>>;
using ElementNodeValues = std::vector<std::vector<double>>;

ElementNodeValues recovered_values(const Mesh& mesh, const PointValues& values, Recovery recovery);

std::vector<double> nodal_means(const Mesh& mesh, const ElementNodeValues& values);

}
