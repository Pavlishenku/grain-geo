#pragma once
#include <Eigen/Sparse>
#include <vector>

#include "grain/geo/flow.h"
#include "grain/geo/mesh_edges.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

constexpr double kFlowSupportTolerance = 1e-9;

double flow_extent(const std::vector<Point2>& nodes);

struct FlowFieldPoint {
  ShapeVector N;
  ShapeGradient grad;
  double dV = 0;
  Point2 x;
  double compressibility = 0;
  double mobility = 1;
};

struct FlowFieldElement {
  int element = -1;
  int material = -1;
  std::vector<int> nodes;
  std::vector<FlowFieldPoint> points;
};

struct FlowFieldEdge {
  std::vector<Point2> geometry;
  std::vector<int> nodes;
  int count = 0;
};

struct FlowFieldLineEdge {
  int line = -1;
  std::vector<int> left, right;
  std::vector<Point2> geometry;
};

struct FlowField {
  int order = 2;
  bool axisymmetric = false;
  std::vector<Point2> nodes;
  std::vector<FlowFieldElement> elements;
  std::vector<FlowFieldEdge> edges;
  std::vector<FlowFieldLineEdge> lines;
};

FlowField mesh_flow_field(const FlowProblem& problem);
FlowField unchecked_flow_field(const FlowProblem& problem);

std::vector<double> edge_integrals(int order, const std::vector<Point2>& x, bool axisymmetric);
Eigen::MatrixXd edge_mass(int order, const std::vector<Point2>& x, bool axisymmetric);

class FlowSystem {
 public:
  FlowSystem(FlowField field, std::vector<FlowMaterial> materials, FlowConditions conditions, double gamma_w);

  void set_compressibility(const std::vector<std::vector<double>>& c);
  void set_mobility(const std::vector<std::vector<double>>& m);

  void set_values(double t_new, double t_old, double theta);

  std::size_t size() const { return n_; }
  bool fixed(std::size_t i) const { return fixed_[i] || !node_active_[i]; }

  struct Assembly {
    Eigen::VectorXd r;
    std::vector<Eigen::Triplet<double>> K;
    double storage = 0;
    Eigen::VectorXd stored, gravity;
    std::vector<Eigen::Triplet<double>> C;
  };
  Assembly assemble(const std::vector<double>& p, const std::vector<double>* previous, double dt, double theta,
                    const std::vector<double>* explicit_part) const;

  std::vector<double> conduction(const std::vector<double>& p) const;

  void impose(std::vector<double>& p) const;

  bool update_switching(const std::vector<double>& p, const std::vector<double>& outflow);
  void hold_switching();
  bool any_fixed() const;

  std::vector<double> outflow(const Eigen::VectorXd& r, const std::vector<double>& p) const;
  double node_flux(std::size_t i, const std::vector<double>& p) const;
  double balance(const std::vector<double>& out, double stored_rate) const;

  std::size_t master(std::size_t i) const { return master_[i]; }

  const FlowField& field() const { return field_; }
  const std::vector<FlowMaterial>& materials() const { return materials_; }
  double gamma_w() const { return gamma_w_; }
  double tolerance() const { return tol_; }

 private:
  void set_interfaces();
  void set_boundaries();
  void set_wells();

  struct HeadNode {
    std::size_t node, boundary;
    double y;
  };
  struct UnitLoad {
    std::size_t node, source;
    double value;
  };
  enum class Held { Free, Max, Min };
  struct FlowLink {
    std::vector<int> left, right;
    double leakance;
    Eigen::MatrixXd M;
  };

  FlowField field_;
  std::vector<FlowMaterial> materials_;
  FlowConditions conditions_;
  double gamma_w_;
  std::size_t n_;
  double tol_ = 0;
  std::vector<std::size_t> master_;
  std::vector<FlowLink> links_;
  std::vector<bool> node_active_, fixed_, switching_, bounded_;
  std::vector<Held> held_;
  std::vector<double> switch_value_, bound_max_, bound_min_;
  std::vector<double> value_, load_, flux_;
  std::vector<HeadNode> heads_;
  std::vector<UnitLoad> flux_units_, well_units_, evaporation_units_;
  std::vector<double> potential_evaporation_, climate_humidity_, climate_temperature_;
  double no_flow_ = 0;
};

}
