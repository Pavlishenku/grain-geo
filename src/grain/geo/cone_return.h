#pragma once
#include <optional>
#include <vector>

#include "grain/geo/principal_space.h"

namespace grain::geo {

struct ConeSurface {
  Stress4 a = Stress4::Zero();
  double k = 0;
  double b = 0;
  Stress4 g = Stress4::Zero();
  double k_g = 0;
};

double plane_radius(const Stress4& sigma);
double cone_value(const ConeSurface& s, const Stress4& sigma);

struct ConeReturn {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  std::vector<int> active;
};

std::optional<ConeReturn> cone_return(const std::vector<ConeSurface>& surfaces, const Stress4& trial, const Tangent4& De,
                                      double scale);

}
