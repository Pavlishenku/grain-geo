#pragma once
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <vector>

#include "grain/geo/phase_solver.h"

namespace grain::geo {

ConsolidationControl drainage_control(const DynamicDrainage& d);

class ExcessPressure {
 public:
  ExcessPressure(const PhaseContext& ctx, const std::vector<ElementState>& start);

  Eigen::Index unknowns() const { return p_.size(); }
  void set_points(const Eigen::VectorXd& dp, std::vector<ElementState>& points) const;
  struct Continuity {
    Eigen::VectorXd r;
    double scale = 0;
  };
  Continuity continuity(const Eigen::VectorXd& du, const Eigen::VectorXd& dp, double dt) const;
  struct System {
    Eigen::SparseMatrix<double> matrix;
    double a = 1;
  };
  System system(const Eigen::SparseMatrix<double>& effective_stiffness, double w, double dt) const;
  void commit(const Eigen::VectorXd& dp, const std::vector<ElementState>& points);

 private:
  const PhaseContext& ctx_;
  PressureFieldInput input() const;
  ConsolidationControl drainage_;
  CoupledMatrices m_;
  Eigen::VectorXd p_;
};

}
