#pragma once
#include <Eigen/Sparse>
#include <string>
#include <vector>

#include "grain/geo/phase_solver.h"

namespace grain::geo {

Eigen::MatrixXd null_motions(const Eigen::SparseMatrix<double>& K);

std::vector<UnrestrainedPart> unrestrained_parts(const PhaseContext& ctx, const State& state);

std::string described(const std::vector<UnrestrainedPart>& parts);

}
