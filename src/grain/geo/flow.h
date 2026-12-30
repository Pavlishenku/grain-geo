#pragma once
#include <limits>
#include <optional>
#include <vector>

#include "grain/geo/flow_conditions.h"
#include "grain/geo/hydraulic.h"
#include "grain/geo/project.h"

namespace grain::geo {

constexpr double kWaterBulkModulus = 2.2e9;

struct FlowMaterial {
  double k_x = 0, k_y = 0;
  HydraulicModel hydraulic;
  double porosity = 0.3;
  std::optional<double> specific_storage;
};

struct FlowProblem {
  Mesh mesh;
  bool axisymmetric = false;
  double gamma_w = 9.81e3;
  std::vector<int> cluster_material;
  std::vector<FlowMaterial> materials;
  std::vector<FlowBoundary> boundaries;
  std::vector<FlowWell> wells;
  std::vector<FlowInterface> interfaces;
};

struct FlowOptions {
  double tolerance = 1e-8;
  double mass_balance_tolerance = 1e-3;
  int max_iterations = 200;
  double relaxation = 1.0;
  double theta = 1.0;
  int startup_steps = 0;
};

struct FlowSolution {
  double time = 0;
  std::vector<double> p_w;
  std::vector<double> outflow;
  int iterations = 0;
  double mass_balance_error = 0;
};

FlowSolution steady_flow(const FlowProblem& problem, const FlowOptions& options = {},
                         const std::vector<double>& start = {});

std::vector<FlowSolution> transient_flow(const FlowProblem& problem, const std::vector<double>& initial,
                                         const std::vector<double>& times, const FlowOptions& options = {});

struct FlowPoint {
  int element = -1;
  Point2 x;
  double p_w = 0, head = 0, S = 1, k_rel = 1;
  Point2 q;
};
std::vector<FlowPoint> flow_points(const FlowProblem& problem, const std::vector<double>& p_w);

struct FreeSurfaceSegment {
  Point2 a, b;
};
std::vector<FreeSurfaceSegment> free_surface(const FlowProblem& problem, const std::vector<double>& p_w);

double boundary_outflow(const FlowProblem& problem, const FlowSolution& solution, const Point2& a, const Point2& b,
                        double arc_angle = 0);

}
