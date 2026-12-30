#include "grain/geo/skin_friction.h"

#include <algorithm>

namespace grain::geo {

double skin_table_value(const std::vector<std::pair<double, double>>& table, double s) {
  if (s <= table.front().first) return table.front().second;
  for (std::size_t k = 1; k < table.size(); ++k) {
    const auto& [s0, T0] = table[k - 1];
    const auto& [s1, T1] = table[k];
    if (s <= s1) return T0 + (T1 - T0) * (s - s0) / (s1 - s0);
  }
  return table.back().second;
}

SkinLimit skin_limit(const SkinResistance& r, double pressure, double msf) {
  if (!r.frictional) return {r.cap, 0};
  const double m = r.reduced ? msf : 1.0;
  const double strength = (r.adhesion + r.friction * std::max(pressure, 0.0)) / m;
  if (strength >= r.cap) return {r.cap, 0};
  return {strength, pressure > 0 ? r.friction / m : 0.0};
}

Eigen::RowVector4d shaft_pressure_vector(const Point2& n) {
  return -0.5 * Eigen::RowVector4d(n.x * n.x, n.y * n.y, 1, 2 * n.x * n.y);
}

Eigen::VectorXd linear_fit_weights(const std::vector<Point2>& at, const Point2& x) {
  const auto count = static_cast<Eigen::Index>(at.size());
  Eigen::MatrixXd A(count, 3);
  for (Eigen::Index i = 0; i < count; ++i) {
    const Point2& p = at[static_cast<std::size_t>(i)];
    A.row(i) << 1, p.x - x.x, p.y - x.y;
  }
  return A.colPivHouseholderQr().solve(Eigen::MatrixXd::Identity(count, count)).row(0).transpose();
}

}
