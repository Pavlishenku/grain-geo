#pragma once
#include <Eigen/Sparse>
#include <vector>

#include "grain/geo/consolidation.h"

namespace grain::geo {

double void_ratio_in_place(const SoilMaterial& m);
double permeability_rate(const SoilMaterial& m);
double permeability_ratio(const SoilMaterial& m, double volumetric_strain);

bool permeability_varies(const PressureField& f, const PressureFieldInput& in);
PointWeights permeability_ratios(const PressureField& f, const PressureFieldInput& in,
                                 const std::vector<std::vector<PointState>>& points);

using PointFlows = std::vector<std::vector<Eigen::Vector2d>>;
Eigen::SparseMatrix<double> permeability_coupling(const PressureField& f, const PressureFieldInput& in,
                                                  const std::vector<int>& equation, int rows,
                                                  const std::vector<int>& column, int columns, const PointFlows& v);

}
