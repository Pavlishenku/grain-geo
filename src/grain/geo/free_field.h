#pragma once
#include <Eigen/Dense>
#include <vector>

#include "grain/geo/dynamic_model.h"

namespace grain::geo {

struct ColumnState {
  std::vector<int> nodes;
  Eigen::VectorXd u, v, a;
  std::vector<ElementState> points;
  std::vector<std::vector<Stress4>> origin;
};

struct BaseMotion {
  Motion x, y;
};

class FreeFieldColumn {
 public:
  FreeFieldColumn(const PhaseContext& ctx, const State& start, const std::vector<BoundaryEdge>& side, double outward,
                  const std::vector<WaveProperties>& waves, const BaseMotion& base, const ColumnState* previous);

  bool advance(const StepKinematics& k, const BaseMotion& base);
  void commit() { committed_ = trial_; }
  const ColumnState& state() const { return committed_.s; }

  void add_side_forces(bool trial, Eigen::VectorXd& f) const;

 private:
  struct Edge {
    int first = 0;
    std::vector<Point2> x;
    std::vector<LinePoint> points;
    std::vector<PointModel> models;
    std::vector<Tangent4> damping;
    double c_n = 0, c_t = 0;
  };
  struct Level {
    ColumnState s;
    Eigen::VectorXd balance;
  };

  void set_edges(const PhaseContext& ctx, const State& start, const std::vector<BoundaryEdge>& side,
                 const std::vector<WaveProperties>& waves);
  void set_matrices(const PhaseContext& ctx, const std::vector<BoundaryEdge>& side,
                    const std::vector<WaveProperties>& waves);
  void move_base(const BaseMotion& base, const ColumnState& from, ColumnState& to) const;
  Eigen::VectorXd base_forces(const BaseMotion& base) const;
  Eigen::VectorXd internal_forces(const ColumnState& s) const;
  std::vector<ElementState> stresses(const Eigen::VectorXd& du, double dt) const;
  Eigen::MatrixXd stiffness(const std::vector<ElementState>& points, bool elastic) const;

  int order_ = 2;
  double outward_ = 1;
  double tolerance_ = 0;
  int max_iterations_ = 0;
  bool incident_ = false;
  std::vector<Edge> edges_;
  std::vector<int> free_, moved_x_, moved_y_;
  Eigen::MatrixXd M_, C_, K_;
  double base_c_[2] = {0, 0};
  double scale_ = 0;
  Level committed_, trial_;
  ColumnState start_;
};

}
