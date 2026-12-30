#pragma once
#include "grain/nonlinear.h"
#include "grain/warping.h"

namespace grain {

struct CorotWarpingResults {
  std::vector<Eigen::Matrix<double, 7, 1>> node_disp;
  std::vector<Vec12> bar_forces;
  std::vector<Eigen::Vector2d> bimoments;
  int iterations = 0;
};
CorotWarpingResults solve_corotational_warping(const Model& model, Id case_id, const WarpingSpec& spec,
                                               const CorotOptions& opt = {});

}
