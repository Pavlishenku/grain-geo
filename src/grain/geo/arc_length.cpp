#include "grain/geo/arc_length.h"

#include <cmath>

namespace grain::geo {

ArcLengthRoot arc_length_root(const Eigen::VectorXd& step_increment, const Eigen::VectorXd& du_r,
                              const Eigen::VectorXd& du_f, double arc_length, const Eigen::VectorXd& previous_step) {
  ArcLengthRoot out;
  const double a = du_f.squaredNorm();
  if (!(a > 0)) return out;
  if (step_increment.squaredNorm() == 0) {
    const double sign = previous_step.size() == du_f.size() ? previous_step.dot(du_f) : 1.0;
    out.accepted = true;
    out.dlambda = std::copysign(arc_length / std::sqrt(a), sign >= 0 ? 1.0 : -1.0);
    return out;
  }
  const Eigen::VectorXd base = step_increment + du_r;
  const double nearest = -du_f.dot(base) / a;
  const double distance = (base + nearest * du_f).norm();
  if (distance > arc_length) return out;
  const double half = std::sqrt((arc_length - distance) * (arc_length + distance));
  out.accepted = true;
  out.dlambda = nearest + std::copysign(half / std::sqrt(a), step_increment.dot(du_f) >= 0 ? 1.0 : -1.0);
  return out;
}

}
