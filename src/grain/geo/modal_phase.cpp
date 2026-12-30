#include "grain/geo/modal_phase.h"

#include <Eigen/SparseCholesky>
#include <cmath>
#include <numbers>
#include <string>

#include "grain/core.h"
#include "grain/eigsolve.h"
#include "grain/geo/dynamic_model.h"
#include "grain/geo/phase_equations.h"
#include "grain/geo/step_record.h"

namespace grain::geo {

namespace {

constexpr double kAsymmetry = 1e-9;
constexpr double kMasslessPair = 1e-12;

SpMat elastic_stiffness(const PhaseContext& ctx, const State& state) {
  PhaseEquations equations(ctx, state, false, ctx.setup.f_target, 0.0, 0.0);
  const SpMat K = equations.tangent(equations.committed(), 0.0, PhaseEquations::Stiffness::Vibration).K;
  const SpMat T = K.transpose();
  if ((K - T).norm() > kAsymmetry * K.norm()) throw Error("analyse modale : rigidité élastique non symétrique");
  return SpMat(0.5 * (K + T));
}

void factorize_supported(const SpMat& K, FactorCache& factor) {
  bool held = true;
  try {
    factor.factorize(K);
  } catch (const Error&) {
    held = false;
  }
  if (!held || !positive_definite(factor))
    throw Error("analyse modale : le modèle peut se déplacer sans se déformer (appuis, structure ou partie du sol non tenus)");
}

Eigen::VectorXd mass_solve(const SpMat& M, Eigen::VectorXd c) {
  std::vector<Eigen::Triplet<double>> massless;
  for (Eigen::Index i = 0; i < M.rows(); ++i)
    if (M.coeff(i, i) == 0) massless.emplace_back(i, i, 1.0), c(i) = 0;
  SpMat A(M.rows(), M.cols());
  A.setFromTriplets(massless.begin(), massless.end());
  A += M;
  const Eigen::SimplicialLDLT<SpMat> ldlt(A);
  if (ldlt.info() != Eigen::Success) throw Error("analyse modale : matrice de masse singulière");
  return ldlt.solve(c);
}

std::vector<Point2> translations(const Eigen::VectorXd& full, std::size_t nodes) {
  std::vector<Point2> out(nodes);
  for (std::size_t n = 0; n < nodes; ++n)
    out[n] = {full(node_dof(static_cast<int>(n), 0)), full(node_dof(static_cast<int>(n), 1))};
  return out;
}

}

void validate_modal_phase(const Project& p, const Phase& ph, const std::string& who) {
  if (ph.modal.n_modes < 1) throw Error("projet géotechnique : " + who + " : nombre de modes < 1");
  if (ph.modal.tied_sides && p.axisymmetric)
    throw Error("projet géotechnique : " + who + " : en axisymétrie, les bords latéraux ne se lient pas");
}

PhaseOutcome modal_phase(const PhaseContext& ctx, const State& state) {
  const PhaseSetup& s = ctx.setup;
  const SpMat K = elastic_stiffness(ctx, state);
  const SpMat M_full = dynamic_matrices(ctx, state).M;
  const SpMat M = free_matrix(s, M_full);
  FactorCache factor;
  factorize_supported(K, factor);
  LowestPairsOptions lowest;
  lowest.n_modes = ctx.phase.modal.n_modes;
  lowest.factor = &factor;
  CertifiedPairs certified = lowest_pencil_pairs(K, M, lowest);
  if (!certified.warning.empty()) {
    lowest.block_size = 1;
    certified = lowest_pencil_pairs(K, M, lowest);
  }

  PhaseOutcome out;
  PhaseResult& res = out.result;
  ModalResult& modal = res.modal;
  std::array<Eigen::VectorXd, 2> c;
  for (int d = 0; d < 2; ++d) {
    c[static_cast<std::size_t>(d)] = free_forces(s, M_full * rigid_translation(s, d));
    if (d == 0 && s.dynamics->axisymmetric) c[0].setZero();
  }
  modal.total_mass = {c[0].dot(mass_solve(M, c[0])), c[1].dot(mass_solve(M, c[1]))};
  double largest = 0;
  for (const PencilPair& pair : certified.pairs) {
    if (static_cast<int>(modal.modes.size()) == lowest.n_modes) break;
    largest = std::max(largest, pair.mu);
    if (!(pair.mu > kMasslessPair * largest)) break;
    const Eigen::VectorXd phi = pair.x / std::sqrt(pair.x.dot(M * pair.x));
    ModalResult::Mode mode;
    mode.frequency = 1 / (2 * std::numbers::pi * std::sqrt(pair.mu));
    mode.participation = {phi.dot(c[0]), phi.dot(c[1])};
    mode.effective_mass = {mode.participation.x * mode.participation.x, mode.participation.y * mode.participation.y};
    mode.shape = translations(full_vector(s, phi), ctx.mesh.nodes.size());
    modal.modes.push_back(std::move(mode));
  }
  if (!certified.warning.empty())
    res.message = "analyse modale : " + std::to_string(modal.modes.size()) + " modes sur " + std::to_string(lowest.n_modes) +
                  " demandés, sans preuve qu'il n'en manque pas";
  else if (static_cast<int>(modal.modes.size()) < lowest.n_modes)
    res.message = "analyse modale : le modèle n'a que " + std::to_string(modal.modes.size()) + " modes";
  res.completed = certified.warning.empty();
  res.sum_m_stage = 1;
  res.time = state.time;
  record_step(ctx, state, res, 0);
  res.reaction = support_reactions(ctx, state, s.f_target);
  return out;
}

}
