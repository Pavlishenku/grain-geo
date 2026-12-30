#pragma once
#include <limits>
#include <vector>

#include "grain/geo/flow.h"
#include "grain/geo/heat_conditions.h"
#include "grain/geo/thermal_material.h"

namespace grain::geo {

struct HeatProblem {
  FlowProblem flow;
  std::vector<double> p_w;
  std::vector<ThermalMaterial> materials;
  WaterProperties water;
  IceProperties ice;
  std::vector<HeatBoundary> boundaries;
  std::vector<HeatSource> sources;
  std::vector<HeatInterface> interfaces;
  std::vector<HeatExchanger> exchangers;
  bool dry = false;
  std::vector<double> flow_temperature;
};

struct HeatSolution {
  double time = 0;
  std::vector<double> T;
  std::vector<double> outflow;
  double stored = 0;
  std::vector<HeatExchangerState> exchangers;
  int iterations = 0;
};

HeatSolution steady_heat(const HeatProblem& problem, const HeatOptions& options = {}, const std::vector<double>& start = {});

std::vector<HeatSolution> transient_heat(const HeatProblem& problem, const std::vector<double>& initial,
                                         const std::vector<double>& times, const HeatOptions& options = {});

std::vector<double> geothermal_temperatures(const Mesh& mesh, double surface_temperature, double y_surface, double gradient);

struct HeatPoint {
  int element = -1;
  Point2 x;
  double T = 0;
  double ice = 0;
  Point2 flux;
  double peclet = 0;
};
std::vector<HeatPoint> heat_points(const HeatProblem& problem, const std::vector<double>& T);

}
