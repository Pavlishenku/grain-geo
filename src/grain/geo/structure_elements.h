#pragma once
#include <Eigen/Dense>
#include <vector>

#include "grain/geo/point.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

constexpr double kStructureStiffnessFraction = 1e-6;

struct LinePoint {
  double xi = 0;
  double weight = 0;
  ShapeVector N, dN;
  Point2 s, n;
};
LinePoint line_point(const std::vector<Point2>& nodes, double xi, double rule_weight);
std::vector<LinePoint> line_points(const std::vector<Point2>& nodes, int count);
std::vector<double> extrapolate_to_nodes(int order, const std::vector<LinePoint>& points, const std::vector<double>& values);

struct PlateSection {
  double EA = 0, EI = 0, kGA = 0;
  bool elastoplastic = false;
  double Np_c = 0, Np_t = 0, Mp = 0;
  bool elliptic = false;
  double EA2 = 0, nu = 0;
};

using PlateStrain = Eigen::Vector3d;
using PlateTangent = Eigen::Matrix3d;
struct PlatePoint {
  double N = 0, V = 0, M = 0;
  bool plastic = false;
  PlateTangent D = PlateTangent::Zero();
  double N_theta = 0, M_theta = 0;
};

PlateTangent plate_elastic_matrix(const PlateSection& section);
PlatePoint plate_update(const PlateSection& section, const PlatePoint& committed, const PlateStrain& d_strain);

using PlateStrainMatrix = Eigen::Matrix<double, 3, Eigen::Dynamic>;
PlateStrainMatrix plate_strain_matrix(const LinePoint& point);

using ShellStrain = Eigen::Matrix<double, 5, 1>;
using ShellTangent = Eigen::Matrix<double, 5, 5>;
using ShellStrainMatrix = Eigen::Matrix<double, 5, Eigen::Dynamic>;
ShellTangent shell_elastic_matrix(const PlateSection& section);
PlatePoint shell_update(const PlateSection& section, const PlatePoint& committed, const ShellStrain& d_strain);
ShellStrainMatrix shell_strain_matrix(const LinePoint& point, double r);

struct BarPoint {
  double N = 0;
  double e = 0;
  bool plastic = false;
  double tangent = 0;
};
BarPoint geogrid_update(double EA, double Np, const BarPoint& committed, double d_eps);

using BarStrainMatrix = Eigen::Matrix<double, 1, Eigen::Dynamic>;
BarStrainMatrix bar_strain_matrix(const LinePoint& point);

struct InterfaceLaw {
  double k_n = 0, k_s = 0;
  bool plastic = false;
  double c = 0, tan_phi = 0, tan_psi = 0, sigma_t = 0;
  double residual = 1;
  bool gap_closure = false;
};

struct InterfacePoint {
  double sigma_n = 0, tau = 0;
  int status = 0;
  Eigen::Matrix2d D = Eigen::Matrix2d::Zero();
  bool mobilised = false;
  double gap = 0;
};
InterfacePoint interface_update(const InterfaceLaw& law, const InterfacePoint& committed, const Eigen::Vector2d& d_jump);

struct AnchorLaw {
  double k = 0;
  double N_min = 0, N_max = 0;
  double N_res_min = 0, N_res_max = 0;
  std::vector<std::pair<double, double>> table;
};
struct AnchorPoint {
  double N = 0;
  bool at_bound = false;
  double tangent = 0;
  double elongation = 0;
  bool broken_t = false, broken_c = false;
};
std::pair<double, double> anchor_table_force(const std::vector<std::pair<double, double>>& table, double dL);
AnchorPoint anchor_update(const AnchorLaw& law, const AnchorPoint& committed, double d_elongation);

}
