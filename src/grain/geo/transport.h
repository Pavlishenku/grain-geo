#pragma once
#include <vector>

#include <Eigen/Dense>

#include "grain/geo/advection.h"
#include "grain/geo/flow.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

struct TransportMaterial {
  double longitudinal_dispersivity = 0;
  double transverse_dispersivity = 0;
  double diffusion = 0;
  double retardation = 1;
  double decay = 0;
};

struct TransportBoundary {
  enum class Kind { Concentration, MassFlux };
  Kind kind = Kind::Concentration;
  Point2 a, b;
  double arc_angle = 0;
  double value = 0;
  FlowTimeFunction variation;
};

struct TransportProblem {
  FlowProblem flow;
  std::vector<double> p_w;
  std::vector<TransportMaterial> materials;
  std::vector<TransportBoundary> boundaries;
};

struct TransportOptions {
  double theta = 1;
  bool stabilized = true;
  int startup_steps = 0;
};

struct TransportSolution {
  double time = 0;
  std::vector<double> c;
  std::vector<double> outflow;
  double mass = 0;
};

std::vector<TransportSolution> transient_transport(const TransportProblem& problem, const std::vector<double>& initial,
                                                   const std::vector<double>& times,
                                                   const TransportOptions& options = {});

Eigen::Matrix2d transport_hessian(const TriangleElement& element, const std::vector<Point2>& nodes, double xi,
                                  double eta, const std::vector<double>& f);

}
