#pragma once
#include <vector>

#include "grain/geo/consolidation.h"
#include "grain/geo/flow_system.h"
#include "grain/geo/project.h"
#include "grain/geo/soil_point.h"

namespace grain::geo {

struct ActivePressure {
  double p_a = 0;
  double S = 1;
  double derivative = 1;
};
ActivePressure active_pressure(const HydraulicModel& m, double p_w, double gamma_w);

FlowSystem coupled_flow_system(const PressureField& f, const PressureFieldInput& in, bool axisymmetric,
                               const FlowConditions& conditions);

void set_coupled_pressures(const PressureField& f, const std::vector<const SoilMaterial*>& material,
                           const std::vector<std::vector<double>>& p_steady, const std::vector<double>& p,
                           std::vector<std::vector<PointState>>& points);

struct CouplingWeights {
  PointWeights active, saturation;
};
CouplingWeights coupling_weights(const PressureField& f, const std::vector<const SoilMaterial*>& material,
                                 const std::vector<std::vector<PointState>>& points);

PointSuctions coupled_suctions(const PressureField& f, const std::vector<const SoilMaterial*>& material,
                               const std::vector<double>& p);
Eigen::SparseMatrix<double> suction_coupling(const PressureField& f, const PressureFieldInput& in,
                                             const std::vector<int>& equation, int rows, const std::vector<int>& column,
                                             int columns, const std::vector<std::vector<PointState>>& points);

std::vector<std::vector<double>> reference_flow_pressure(const Project& project, const Phase& phase,
                                                         const std::vector<std::vector<StressPointGeometry>>& geometry,
                                                         const std::vector<bool>& active,
                                                         const std::vector<const SoilMaterial*>& material,
                                                         const std::vector<std::array<int, 2>>& ties);

}
