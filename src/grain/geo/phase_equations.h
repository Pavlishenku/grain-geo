#pragma once
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <optional>
#include <utility>
#include <vector>

#include "grain/geo/phase_solver.h"

namespace grain::geo {

using ElementVector = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxTriangleDofs, 1>;
using ElementMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxTriangleDofs, kMaxTriangleDofs>;
using ModelField = std::vector<std::vector<PointModel>>;

std::vector<int> element_dofs(const std::vector<int>& nodes);

Eigen::VectorXd free_forces(const PhaseSetup& s, const Eigen::VectorXd& full);

Eigen::VectorXd free_values(const PhaseSetup& s, const Eigen::VectorXd& full);

Eigen::SparseMatrix<double> free_matrix(const PhaseSetup& s, const Eigen::SparseMatrix<double>& full);

Eigen::VectorXd full_vector(const PhaseSetup& s, const Eigen::VectorXd& free);

double global_error(const PhaseSetup& s, const Eigen::VectorXd& f_ext, const Eigen::VectorXd& f_int, double free_strain_load = 0);

Eigen::VectorXd internal_forces(const PhaseContext& ctx, const std::vector<ElementState>& points,
                                const StructureState& structures);
Eigen::VectorXd internal_forces(const PhaseContext& ctx, const std::vector<ElementGeometry>& geometry,
                                const StructureSetup& setup, const std::vector<ElementState>& points,
                                const StructureState& structures);

struct Tangent {
  Eigen::SparseMatrix<double> K;
  Eigen::VectorXd coupling;
};

class TangentAssembler {
 public:
  explicit TangentAssembler(const PhaseSetup& s) : s_(s), coupling_(Eigen::VectorXd::Zero(s.free_count)) {}
  void add(const std::vector<int>& dofs, const Eigen::Ref<const Eigen::MatrixXd>& Ke);
  void add(const std::vector<int>& rows, const std::vector<int>& columns, const Eigen::Ref<const Eigen::MatrixXd>& Ke);
  Tangent done();

 private:
  const PhaseSetup& s_;
  std::vector<Eigen::Triplet<double>> trip_;
  Eigen::VectorXd coupling_;
};

struct LocalError {
  double mean = 0;
  int inaccurate = 0;
  int plastic = 0;
  bool accepted(double tolerance) const;
};

bool has_free_strain(const PhaseSetup& s);

bool creeps(const PhaseContext& ctx);

class PhaseEquations {
 public:
  PhaseEquations(const PhaseContext& ctx, const State& committed, bool safety, const Eigen::VectorXd& f0,
                 double lambda0, std::optional<double> dt = std::nullopt);

  const Response& committed() const { return committed_; }

  void commit(Response r) { committed_ = std::move(r), iteration_ = 0; }
  void set_time_step(double dt) { dt_ = dt; }

  void set_step_strain(PointStrains strain, StructureStrains structures) {
    step_strain_ = std::move(strain), step_structures_ = std::move(structures);
  }

  void set_step_temperature(const PointWeights& celsius);

  double creep_error_ratio(const Response& after, double lambda) const;

  bool admissible(double lambda) const { return !safety_ || lambda > 0; }

  Eigen::VectorXd external_forces(double lambda) const { return safety_ ? f0_ : Eigen::VectorXd(f0_ + lambda * f_hat_); }

  Eigen::VectorXd internal_forces(const Response& r) const;

  Response stresses(const Eigen::VectorXd& du, double lambda, const PointSuctions* suction = nullptr) const;

  double free_strain_load(double d_lambda) const;

  Eigen::VectorXd shrinkage_forces(double d_lambda) const;

  Eigen::VectorXd load_vector(const Eigen::VectorXd& du, double lambda, const Response& points) const;

  LocalError local_error(const Response& before, const Response& after, const Eigen::VectorXd& d_du, double d_lambda,
                         double lambda, bool elastic, double tolerance,
                         const Response* assembled = nullptr) const;

  double step_deformation(const Eigen::VectorXd& du) const;

  enum class Stiffness { Consistent, Elastic, Vibration };
  Tangent tangent(const Response& r, double lambda, Stiffness stiffness) const;

 private:
  ModelField models_at(double lambda) const { return safety_ ? model_field(ctx_, lambda) : models_; }
  const ModelField& models_at_cached(double lambda) const;

  Strain4 free_strain(std::size_t element, std::size_t point, double d_lambda) const;
  double water_dilation(std::size_t element, std::size_t point) const;
  std::vector<ElementState> stresses_with(const ModelField& models, const Eigen::VectorXd& du, double d_lambda,
                                          const PointSuctions* suction = nullptr) const;
  std::optional<PointSuction> suction_at(std::size_t element, std::size_t point, double d_lambda) const;
  const std::vector<ElementGeometry>& geometry_of(const Response& r) const { return r.moved ? r.moved->soil : ctx_.geometry; }
  const StructureSetup& structures_of(const Response& r) const { return r.moved ? r.moved->structures : ctx_.setup.structures; }
  std::vector<ElementGeometry> geometry_at(const Eigen::VectorXd& du, double part) const;

  const PhaseContext& ctx_;
  Response committed_;
  bool safety_;
  ModelField models_;
  mutable ModelField cache_;
  Eigen::VectorXd f0_, f_hat_;
  double lambda0_ = 0;
  bool imposed_ = false;
  double time_ = 0;
  PointStrains step_strain_;
  StructureStrains step_structures_;
  std::optional<double> dt_;
  mutable int iteration_ = 0;
};

}
