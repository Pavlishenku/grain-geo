#include "grain/geo/pore_water.h"

#include <algorithm>
#include <cmath>

#include "grain/geo/initial_stress.h"

namespace grain::geo {

namespace {

constexpr int kBisections = 60;

}

PoreWater::PoreWater(const Project& project, const Phase& water)
    : level_(water.phreatic), gamma_w_(project.gamma_w) {
  if (water.steady_pore_pressure.empty()) return;
  mesh_ = &project.mesh;
  field_ = &water.steady_pore_pressure;
  locator_.emplace(project.mesh);
}

double PoreWater::raw(const Point2& x, int hint) const { return locator_->interpolate(*field_, x, hint); }

double PoreWater::pressure(const Point2& x, int hint) const {
  if (!field_) return pore_pressure(level_, gamma_w_, x);
  return std::max(0.0, raw(x, hint));
}

double PoreWater::pressure_at(int element, const ShapeVector& N, const Point2& x) const {
  return field_ ? std::max(0.0, raw_at(element, N)) : pore_pressure(level_, gamma_w_, x);
}

double PoreWater::suction_at(int element, const ShapeVector& N, const Point2& x) const {
  if (field_) return std::max(0.0, -raw_at(element, N));
  const std::optional<double> y = phreatic_level_at(level_, x.x);
  return y ? gamma_w_ * std::max(0.0, x.y - *y) : 0.0;
}

double PoreWater::raw_at(int element, const ShapeVector& N) const {
  const auto& nodes = mesh_->elements[static_cast<std::size_t>(element)];
  double v = 0;
  for (std::size_t k = 0; k < nodes.size(); ++k)
    v += N(static_cast<Eigen::Index>(k)) * (*field_)[static_cast<std::size_t>(nodes[k])];
  return v;
}

bool PoreWater::saturated(const Point2& x, int hint) const {
  if (!field_) {
    const std::optional<double> y = phreatic_level_at(level_, x.x);
    return y && x.y < *y;
  }
  return raw(x, hint) > 0;
}

std::optional<double> PoreWater::saturation_change(double x, double y0, double y1, int hint) const {
  if (!field_) {
    const std::optional<double> y = phreatic_level_at(level_, x);
    if (y && *y > y0 && *y < y1) return y;
    return std::nullopt;
  }
  bool low = saturated({x, y0}, hint);
  if (low == saturated({x, y1}, hint)) return std::nullopt;
  double a = y0, b = y1;
  for (int k = 0; k < kBisections; ++k) {
    const double m = 0.5 * (a + b);
    (saturated({x, m}, hint) == low ? a : b) = m;
  }
  return 0.5 * (a + b);
}

}
