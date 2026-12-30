#pragma once
#include <Eigen/Dense>
#include <utility>
#include <vector>

#include "grain/geo/project.h"

namespace grain::geo {

double skin_table_value(const std::vector<std::pair<double, double>>& table, double s);

struct SkinResistance {
  double cap = kUnbounded;
  bool frictional = false;
  double adhesion = 0;
  double friction = 0;
  bool reduced = false;
};
struct SkinLimit {
  double value = kUnbounded, slope = 0;
};
SkinLimit skin_limit(const SkinResistance& r, double pressure, double msf);

Eigen::RowVector4d shaft_pressure_vector(const Point2& n);

Eigen::VectorXd linear_fit_weights(const std::vector<Point2>& at, const Point2& x);

}
