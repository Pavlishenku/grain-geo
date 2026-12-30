#pragma once
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <string>
#include <vector>

#include "grain/geo/advection.h"
#include "grain/geo/heat.h"

namespace grain::geo {

class HeatSystem;
HeatSolution advance_heat(const HeatSystem& sys, Eigen::VectorXd& X, double t0, double t1, bool first, const HeatOptions& options);
void validate(const HeatOptions& options);

class HeatSystem {
 public:
  explicit HeatSystem(const HeatProblem& problem, bool stabilized);
  HeatSystem(const HeatSystem&) = delete;
  HeatSystem& operator=(const HeatSystem&) = delete;

  struct Step {
    double t0 = 0, t1 = 0, theta = 1;
    bool transient = true;
    double dt() const { return t1 - t0; }
  };

  std::size_t nodes() const { return n_; }
  std::size_t size() const { return size_; }
  bool linear() const { return linear_; }
  bool held() const;

  Eigen::VectorXd unknowns(const std::vector<double>& T) const;
  void impose(Eigen::VectorXd& X, double t) const;

  Eigen::VectorXd residual(const Eigen::VectorXd& X, const Eigen::VectorXd& previous, const Step& step,
                           Eigen::SparseMatrix<double>* tangent) const;
  const std::vector<int>& free_index() const { return index_; }
  int free_count() const { return free_; }
  void follow_masters(Eigen::VectorXd& X) const;

  HeatSolution solution(const Eigen::VectorXd& X, const Eigen::VectorXd& previous, const Eigen::VectorXd& r,
                        const Step& step) const;

  void set_flow(const std::vector<double>& p_w, const std::vector<double>& T);

  std::vector<HeatPoint> points(const std::vector<double>& T) const;

 private:
  struct Point {
    ElementPoint shape;
    double dV = 0;
    PointWater water;
  };
  struct Element {
    std::vector<int> nodes;
    std::vector<int> mesh_nodes;
    const FlowMaterial* flow = nullptr;
    const ThermalMaterial* material = nullptr;
    double porosity = 0;
    int element = -1, cluster = -1;
    std::vector<Point2> x;
    std::vector<Point> points;
  };
  struct UnitLoad {
    std::size_t node, source;
    double value;
  };
  struct Convection {
    std::vector<int> nodes;
    std::size_t boundary;
    Eigen::MatrixXd M;
  };
  struct Contact {
    std::vector<int> left, right;
    Eigen::MatrixXd M;
  };
  struct LineNode {
    int node, left, right;
  };
  struct PipePoint {
    Eigen::VectorXd N, dN;
    double weight = 0;
    double upwind = 0;
  };
  struct PipeEdge {
    std::vector<int> soil, fluid;
    std::vector<PipePoint> points;
  };
  struct Pipe {
    std::vector<int> fluid;
    std::vector<Point2> x;
    std::vector<PipeEdge> edges;
    double share = 1;
  };
  struct Flow {
    ThermalState state;
    double water_capacity = 0;
    double peclet = 0;
    double tau = 0;
  };
  Flow flow(const Element& e, const Point& p, double T) const;

  Point point(const Element& e, const NaturalPoint& at) const;
  PointWater water(const Element& e, const ElementPoint& p) const;
  void check_state() const;
  void set_interfaces(const FlowField& field);
  void set_elements(const FlowField& field);
  void set_boundaries(const FlowField& field);
  void set_sources(const FlowField& field);
  void set_pipes(const FlowField& field);
  void number_unknowns();

  void add_elements(const Eigen::VectorXd& X, const Eigen::VectorXd& previous, const Step& s, Eigen::VectorXd& r,
                    std::vector<Eigen::Triplet<double>>* K) const;
  void add_edges(const Eigen::VectorXd& weighted, const Step& s, Eigen::VectorXd& r, std::vector<Eigen::Triplet<double>>* K) const;
  void add_pipes(const Eigen::VectorXd& X, const Eigen::VectorXd& previous, const Step& s, Eigen::VectorXd& r,
                 std::vector<Eigen::Triplet<double>>* K) const;
  void add_loads(const Step& s, Eigen::VectorXd& r) const;
  double exchange(const HeatBoundary& b) const;

  HeatProblem problem_;
  bool stabilized_ = true, linear_ = true, axisymmetric_ = false;
  std::size_t n_ = 0, size_ = 0;
  double tol_ = 0;
  std::vector<int> master_;
  std::vector<LineNode> line_nodes_;
  std::vector<bool> active_;
  std::vector<int> held_by_;
  std::vector<Element> elements_;
  std::vector<UnitLoad> boundary_loads_, source_loads_;
  std::vector<Convection> convections_;
  std::vector<Contact> contacts_;
  std::vector<Pipe> pipes_;
  std::vector<int> index_;
  int free_ = 0;
};

}
