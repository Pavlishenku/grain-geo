#pragma once
#include <Eigen/Dense>

namespace grain::geo {

struct ArcLengthRoot {
  bool accepted = false;
  double dlambda = 0;
};

ArcLengthRoot arc_length_root(const Eigen::VectorXd& step_increment, const Eigen::VectorXd& du_r,
                              const Eigen::VectorXd& du_f, double arc_length, const Eigen::VectorXd& previous_step);

}
