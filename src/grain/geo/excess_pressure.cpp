#include "grain/geo/excess_pressure.h"

#include <array>
#include <set>
#include <utility>

#include "grain/geo/permeability.h"

namespace grain::geo {

ConsolidationControl drainage_control(const DynamicDrainage& d) {
  ConsolidationControl c;
  c.theta = d.theta;
  c.closed_x_min = d.closed_x_min, c.closed_x_max = d.closed_x_max;
  c.closed_y_min = d.closed_y_min, c.closed_y_max = d.closed_y_max;
  return c;
}

ExcessPressure::ExcessPressure(const PhaseContext& ctx, const std::vector<ElementState>& start)
    : ctx_(ctx), drainage_(drainage_control(*ctx.phase.dynamics.consolidation)) {
  const PhaseSetup& s = ctx.setup;
  const PressureFieldInput in = input();
  m_ = coupled_matrices(s.pressure, in, s.equation, s.free_count, water_compressibility(s.pressure, in, start));
  if (permeability_varies(s.pressure, in)) m_.H = permeability_matrix(s.pressure, in, permeability_ratios(s.pressure, in, start));
  p_ = project_pressures(s.pressure, in, start);
}

void ExcessPressure::commit(const Eigen::VectorXd& dp, const std::vector<ElementState>& points) {
  p_ += dp;
  const PressureField& f = ctx_.setup.pressure;
  const PressureFieldInput in = input();
  if (permeability_varies(f, in)) m_.H = permeability_matrix(f, in, permeability_ratios(f, in, points));
}

PressureFieldInput ExcessPressure::input() const {
  static const std::set<std::pair<int, int>> kNoFaces;
  static const std::vector<std::array<int, 2>> kNoTies;
  const PhaseSetup& s = ctx_.setup;
  return {ctx_.mesh, ctx_.geometry, s.active, s.material, kNoFaces, kNoTies, drainage_, s.pressure.gamma_w, 0.0};
}

void ExcessPressure::set_points(const Eigen::VectorXd& dp, std::vector<ElementState>& points) const {
  set_point_pressures(ctx_.setup.pressure, p_ + dp, points);
}

ExcessPressure::Continuity ExcessPressure::continuity(const Eigen::VectorXd& du, const Eigen::VectorXd& dp, double dt) const {
  const Eigen::VectorXd volume = volumetric_change(ctx_.setup.pressure, input(), du), storage = m_.S * dp;
  const Eigen::VectorXd flow = dt * (m_.H * (p_ + drainage_.theta * dp));
  return {volume + storage + flow, volume.norm() + storage.norm() + flow.norm()};
}

ExcessPressure::System ExcessPressure::system(const Eigen::SparseMatrix<double>& effective_stiffness, double w,
                                              double dt) const {
  const Eigen::SparseMatrix<double> A = w * (m_.S + drainage_.theta * dt * m_.H), Q = w * m_.Q;
  System out;
  out.a = pressure_scaling(effective_stiffness, A);
  out.matrix = coupled_matrix(effective_stiffness, Q, Q, A, out.a);
  return out;
}

}
