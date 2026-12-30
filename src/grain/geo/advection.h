#pragma once
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <vector>

#include "grain/geo/flow.h"
#include "grain/geo/flow_system.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

constexpr double kTriangleCorner[3][2] = {{0, 0}, {1, 0}, {0, 1}};

struct ElementPoint {
  ShapeVector N;
  ShapeGradient grad;
  std::vector<Eigen::Matrix2d> hessian;
  Eigen::Matrix2d J;
  Point2 x;
};
ElementPoint element_point(const TriangleElement& el, const std::vector<Point2>& x, double xi, double eta);

struct PointWater {
  double theta = 0, S = 1;
  Eigen::Vector2d q;
};
PointWater point_water(const FlowMaterial& m, const ElementPoint& p, const Eigen::VectorXd& pe, double gamma_w);

double streamline_length(const std::vector<Point2>& x, const Eigen::Vector2d& q);

double supg_tau(double speed, double kappa, double length);

struct BoundaryEdge {
  const FlowFieldEdge* edge = nullptr;
  std::size_t element = 0;
  int k = 0;
};
std::vector<BoundaryEdge> boundary_edges(const FlowField& field, const TriangleElement& el);

Eigen::VectorXd solve_free(const Eigen::SparseMatrix<double>& K, const Eigen::VectorXd& b, const std::vector<int>& index,
                           int count, const char* who);

}
