#include "grain/geo/permeability.h"

#include <cmath>
#include <cstddef>

namespace grain::geo {

double void_ratio_in_place(const SoilMaterial& m) { return m.porosity / (1 - m.porosity); }

double permeability_rate(const SoilMaterial& m) {
  return m.c_k ? std::log(10.0) * (1 + void_ratio_in_place(m)) / *m.c_k : 0.0;
}

double permeability_ratio(const SoilMaterial& m, double volumetric_strain) {
  return m.c_k ? std::exp(permeability_rate(m) * volumetric_strain) : 1.0;
}

bool permeability_varies(const PressureField& f, const PressureFieldInput& in) {
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e)
    if (!f.element_nodes[e].empty() && in.material[e]->c_k) return true;
  return false;
}

PointWeights permeability_ratios(const PressureField& f, const PressureFieldInput& in,
                                 const std::vector<std::vector<PointState>>& points) {
  PointWeights r(f.element_nodes.size());
  for (std::size_t e = 0; e < r.size(); ++e) {
    if (f.element_nodes[e].empty()) continue;
    for (const PointState& point : points[e]) r[e].push_back(permeability_ratio(*in.material[e], point.volumetric_strain));
  }
  return r;
}

Eigen::SparseMatrix<double> permeability_coupling(const PressureField& f, const PressureFieldInput& in,
                                                  const std::vector<int>& equation, int rows,
                                                  const std::vector<int>& column, int columns, const PointFlows& v) {
  return coupling_matrix(f, in, equation, rows, column, columns, [&](std::size_t e, std::size_t qi) {
    const double rate = permeability_rate(*in.material[e]);
    return rate == 0 ? Eigen::RowVectorXd() : Eigen::RowVectorXd(rate * v[e][qi].transpose() * f.grad[e][qi]);
  });
}

}
