#pragma once
#include <Eigen/Dense>
#include <array>
#include <functional>
#include <vector>

#include "grain/geo/project.h"

namespace grain::geo {

constexpr int kMaxTriangleNodes = 15;
constexpr int kMaxTriangleDofs = 2 * kMaxTriangleNodes;

struct NaturalPoint {
  double xi = 0, eta = 0, weight = 0;
};

struct TriangleElement {
  ElementType type = ElementType::T6;
  int order = 2;
  int nodes = 6;
  std::vector<std::array<int, 3>> node_index;
  std::vector<NaturalPoint> stress_points;
  std::vector<double> edge_abscissa, edge_weight;
};

const TriangleElement& triangle_element(ElementType type);
const TriangleElement& lagrange_triangle(int order);

using ShapeVector = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxTriangleNodes, 1>;
using ShapeGradient = Eigen::Matrix<double, Eigen::Dynamic, 2, 0, kMaxTriangleNodes, 2>;
void triangle_shape(const TriangleElement& element, double xi, double eta, ShapeVector& N, ShapeGradient& dN);

using ShapeHessian = Eigen::Matrix<double, Eigen::Dynamic, 3, 0, kMaxTriangleNodes, 3>;
void triangle_shape_hessian(const TriangleElement& element, double xi, double eta, ShapeHessian& H);

std::vector<int> triangle_edge_nodes(const TriangleElement& element, int k);

ShapeVector edge_shape(int order, double s);
ShapeVector edge_shape_derivative(int order, double s);

struct GaussRule {
  std::vector<double> abscissa, weight;
};
GaussRule gauss_legendre(int points);
std::vector<double> newton_cotes_weights(int order);

using StrainMatrix = Eigen::Matrix<double, 4, Eigen::Dynamic, 0, 4, kMaxTriangleDofs>;
struct StressPointGeometry {
  StrainMatrix B;
  ShapeVector N;
  double dV = 0;
  Point2 x;
};

std::vector<StressPointGeometry> triangle_geometry(const TriangleElement& element, const std::vector<Point2>& nodes,
                                                   bool axisymmetric = false);

Point2 edge_point(const std::vector<Point2>& nodes, const ShapeVector& N);

using Traction = std::function<std::array<double, 2>(const Point2&)>;
std::vector<std::array<double, 2>> edge_forces(const TriangleElement& element, const Point2& a, const Point2& b,
                                               const Traction& traction, bool axisymmetric = false);

using EdgeTraction = std::function<std::array<double, 2>(const Point2& x, const Point2& tangent)>;
std::vector<std::array<double, 2>> edge_forces(const TriangleElement& element, const std::vector<Point2>& nodes,
                                               const EdgeTraction& traction, bool axisymmetric = false);
using MaterialEdgeTraction = std::function<std::array<double, 2>(const ShapeVector& N, const Point2& tangent)>;
std::vector<std::array<double, 2>> edge_forces(const TriangleElement& element, const std::vector<Point2>& nodes,
                                               const MaterialEdgeTraction& traction, bool axisymmetric = false);

}
