#pragma once
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <array>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "grain/geo/phase_solver.h"
#include "grain/geo/pore_water.h"

namespace grain::geo {

constexpr double kGravity = 9.81;
constexpr double kRestForces = 1e-9;

void validate_dynamic_phase(const Project& project, const Phase& phase, const std::string& who);

BoundaryConditions phase_fixities(const Project& project, const Phase& phase);
bool sides_tied(const Phase& phase);

struct WaveProperties {
  double rho = 0;
  double E_oed = 0;
  double G = 0;
  double V_p() const;
  double V_s() const;
};

struct BoundaryEdge {
  int element = -1;
  std::vector<int> nodes;
};

struct DynamicSetup {
  DynamicSetup(const Project& project, const Phase& construction) : water(project, construction) {}
  bool axisymmetric = false;
  PoreWater water;
  std::vector<BoundaryEdge> x_min, x_max, base;
  BoundaryConditions::Fixity base_fixity = BoundaryConditions::Fixity::Full;
  using Moved = PhaseSetup::MovedGroup;
  std::vector<MotionHistory> motions;
  std::vector<Moved> moved;
  Eigen::SparseMatrix<double> added_mass;
  std::vector<std::pair<DynamicSignal, Eigen::VectorXd>> loads;
};

void set_boundary_edges(const Mesh& mesh, const std::vector<bool>& active, double tolerance, DynamicSetup& d);

std::vector<std::array<int, 2>> tied_side_nodes(const Mesh& mesh, const std::vector<bool>& node_active, double tolerance);

double density(const PhaseContext& ctx, int element, const Point2& x);

Eigen::VectorXd rigid_translation(const PhaseSetup& s, int component);

struct DynamicMatrices {
  Eigen::SparseMatrix<double> M;
  Eigen::SparseMatrix<double> C;
  Eigen::SparseMatrix<double> C_base;
  std::vector<WaveProperties> waves;
};
DynamicMatrices dynamic_matrices(const PhaseContext& ctx, const State& start);

struct StepKinematics {
  StepKinematics(const TimeIntegration& t, double dt);
  double dt = 0, beta = 0, gamma = 0, alpha = 0;
  double mass_factor() const { return 1 / (beta * dt * dt); }
  double damping_factor() const { return gamma / (beta * dt); }
  Eigen::VectorXd acceleration(const Eigen::VectorXd& du, const Eigen::VectorXd& v, const Eigen::VectorXd& a) const;
  Eigen::VectorXd velocity(const Eigen::VectorXd& v, const Eigen::VectorXd& a, const Eigen::VectorXd& a_new) const;
};

}
