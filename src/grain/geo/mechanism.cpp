#include "grain/geo/mechanism.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <set>

#include "grain/geo/phase_equations.h"
#include "grain/geo/updated_mesh.h"

namespace grain::geo {

namespace {

constexpr double kFreeEigenvalue = 1e-12;
constexpr double kShift = 1e-11;
constexpr int kInverseIterations = 4;
constexpr Eigen::Index kFirstBlock = 8;
constexpr double kRigidStrain = 1e-6;
constexpr double kMoves = 1e-6;
constexpr double kSameMotion = 1e-6;

Eigen::MatrixXd orthonormal(const Eigen::MatrixXd& X) {
  const Eigen::HouseholderQR<Eigen::MatrixXd> qr(X);
  return qr.householderQ() * Eigen::MatrixXd::Identity(X.rows(), X.cols());
}

Eigen::MatrixXd span_of(const Eigen::MatrixXd& X) {
  if (X.cols() == 0 || X.rows() == 0) return Eigen::MatrixXd(X.rows(), 0);
  const Eigen::JacobiSVD<Eigen::MatrixXd> svd(X, Eigen::ComputeThinU);
  const Eigen::VectorXd& s = svd.singularValues();
  Eigen::Index rank = 0;
  while (rank < s.size() && s(rank) > kMoves * s(0)) ++rank;
  return svd.matrixU().leftCols(rank);
}

Eigen::MatrixXd without_soil_strain(const PhaseContext& ctx, const Eigen::MatrixXd& motions) {
  const PhaseSetup& s = ctx.setup;
  const Eigen::MatrixXd basis = orthonormal(motions);
  Eigen::MatrixXd squares = Eigen::MatrixXd::Zero(basis.cols(), basis.cols());
  for (std::size_t e = 0; e < ctx.mesh.elements.size(); ++e) {
    if (!s.active[e]) continue;
    const std::vector<int>& nodes = ctx.mesh.elements[e];
    Eigen::MatrixXd ue = Eigen::MatrixXd::Zero(2 * static_cast<Eigen::Index>(nodes.size()), basis.cols());
    for (std::size_t i = 0; i < nodes.size(); ++i)
      for (int k = 0; k < 2; ++k)
        if (const int eq = s.equation[static_cast<std::size_t>(node_dof(nodes[i], k))]; eq >= 0)
          ue.row(2 * static_cast<Eigen::Index>(i) + k) = basis.row(eq);
    if (ue.isZero(0)) continue;
    const std::vector<Point2>& x = s.position.empty() ? ctx.mesh.nodes : s.position;
    const Point2 &a = x[static_cast<std::size_t>(nodes[0])], &b = x[static_cast<std::size_t>(nodes[1])];
    const double h = std::hypot(b.x - a.x, b.y - a.y);
    const ElementGeometry geometry =
        s.position.empty() ? ctx.geometry[e] : moved_element(ctx.mesh, e, x, ctx.geometry[e], s.axisymmetric);
    for (const StressPointGeometry& g : geometry) {
      const Eigen::MatrixXd strain = h * (g.B * ue);
      squares += strain.transpose() * strain;
    }
  }
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> modes(squares);
  const auto rigid = (modes.eigenvalues().array() < kRigidStrain * kRigidStrain).count();
  return basis * modes.eigenvectors().leftCols(rigid);
}

class Parts {
 public:
  explicit Parts(std::size_t n) : parent_(n) { std::iota(parent_.begin(), parent_.end(), 0); }
  int of(int i) {
    while (parent_[at(i)] != i) i = parent_[at(i)] = parent_[at(parent_[at(i)])];
    return i;
  }
  void join(int i, int j) { parent_[at(of(i))] = of(j); }

 private:
  static std::size_t at(int i) { return static_cast<std::size_t>(i); }
  std::vector<int> parent_;
};

bool contains(const Eigen::MatrixXd& basis, const Eigen::VectorXd& v) {
  const double norm = v.norm();
  return norm > 0 && (v - basis * (basis.transpose() * v)).norm() < kSameMotion * norm;
}

void classify(const std::vector<Point2>& position, const Eigen::MatrixXd& motions, UnrestrainedPart& part) {
  const Eigen::MatrixXd basis = span_of(motions);
  const auto n = static_cast<Eigen::Index>(part.nodes.size());
  Eigen::MatrixXd rigid = Eigen::MatrixXd::Zero(2 * n, 3);
  for (Eigen::Index i = 0; i < n; ++i) {
    const Point2& x = position[static_cast<std::size_t>(part.nodes[static_cast<std::size_t>(i)])];
    rigid(2 * i, 0) = rigid(2 * i + 1, 1) = 1;
    rigid(2 * i, 2) = part.centre.y - x.y;
    rigid(2 * i + 1, 2) = x.x - part.centre.x;
  }
  part.x = contains(basis, rigid.col(0));
  part.y = contains(basis, rigid.col(1));
  const Eigen::MatrixXd body = span_of(rigid);
  const Eigen::VectorXd cosines = Eigen::JacobiSVD<Eigen::MatrixXd>(basis.transpose() * body).singularValues();
  const auto common = (cosines.array() > 1 - kSameMotion).count();
  part.rotation = common > (part.x ? 1 : 0) + (part.y ? 1 : 0);
  part.internal = basis.cols() > common;
}

std::string number(double v) {
  char text[32];
  std::snprintf(text, sizeof text, "%.2f", v == 0 ? 0.0 : v);
  std::string s = text;
  std::replace(s.begin(), s.end(), '.', ',');
  return s;
}

std::string described(const UnrestrainedPart& part) {
  std::string s = part.clusters.empty() ? "structure" : part.clusters.size() == 1 ? "cluster " : "clusters ";
  for (std::size_t i = 0; i < part.clusters.size(); ++i) s += (i > 0 ? ", " : "") + std::to_string(part.clusters[i] + 1);
  s += " (" + std::to_string(part.nodes.size()) + " nœuds autour de x = " + number(part.centre.x) +
       " m, y = " + number(part.centre.y) + " m), libre";
  std::vector<std::string> motions;
  if (part.x) motions.push_back("en translation horizontale");
  if (part.y) motions.push_back("en translation verticale");
  if (part.rotation) motions.push_back("en rotation");
  if (part.internal) motions.push_back("autour d'une articulation ou d'un point");
  for (std::size_t i = 0; i < motions.size(); ++i) s += (i == 0 ? " " : i + 1 == motions.size() ? " et " : ", ") + motions[i];
  return s;
}

}

Eigen::MatrixXd null_motions(const Eigen::SparseMatrix<double>& K) {
  const Eigen::Index n = K.rows();
  if (n == 0) return Eigen::MatrixXd(0, 0);
  Eigen::VectorXd m = K.diagonal();
  const double largest = m.maxCoeff();
  if (!(largest > 0)) return Eigen::MatrixXd::Identity(n, n);
  m = m.unaryExpr([largest](double v) { return v > 0 ? v : largest; });
  const Eigen::VectorXd scale = m.cwiseSqrt().cwiseInverse();
  const Eigen::SparseMatrix<double> A = scale.asDiagonal() * K * scale.asDiagonal();
  Eigen::SparseMatrix<double> identity(n, n);
  identity.setIdentity();
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> shifted(A + kShift * identity);
  if (shifted.info() != Eigen::Success) return Eigen::MatrixXd(n, 0);
  std::mt19937 draw(1);
  for (Eigen::Index block = std::min(kFirstBlock, n);; block = std::min(2 * block, n)) {
    Eigen::MatrixXd X(n, block);
    for (Eigen::Index j = 0; j < block; ++j)
      for (Eigen::Index i = 0; i < n; ++i) X(i, j) = static_cast<double>(draw()) / static_cast<double>(std::mt19937::max()) - 0.5;
    for (int k = 0; k < kInverseIterations; ++k) X = orthonormal(shifted.solve(X));
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ritz(X.transpose() * (A * X));
    const auto free = (ritz.eigenvalues().array() < kFreeEigenvalue).count();
    if (free == block && block < n) continue;
    Eigen::MatrixXd motions = scale.asDiagonal() * (X * ritz.eigenvectors().leftCols(free));
    for (Eigen::Index j = 0; j < free; ++j) motions.col(j) /= motions.col(j).cwiseAbs().maxCoeff();
    return motions;
  }
}

std::vector<UnrestrainedPart> unrestrained_parts(const PhaseContext& ctx, const State& state) {
  const PhaseSetup& s = ctx.setup;
  if (s.free_count == 0) return {};
  const PhaseEquations eq(ctx, state, false, internal_forces(ctx, state.points, state.structures), 0);
  const Eigen::SparseMatrix<double> K = eq.tangent(eq.committed(), 0, PhaseEquations::Stiffness::Elastic).K;
  Eigen::MatrixXd motions = null_motions(K);
  if (motions.cols() > 0) motions = without_soil_strain(ctx, motions);
  if (motions.cols() == 0) return {};
  motions /= motions.cwiseAbs().maxCoeff();

  const std::vector<Point2>& position = s.position.empty() ? ctx.mesh.nodes : s.position;
  const auto equations = static_cast<std::size_t>(s.free_count);
  std::vector<bool> moves(equations);
  for (std::size_t i = 0; i < equations; ++i) moves[i] = motions.row(static_cast<Eigen::Index>(i)).cwiseAbs().maxCoeff() > kMoves;
  Parts parts(equations);
  for (Eigen::Index j = 0; j < K.outerSize(); ++j)
    for (Eigen::SparseMatrix<double>::InnerIterator it(K, j); it; ++it)
      if (it.value() != 0 && moves[static_cast<std::size_t>(it.row())] && moves[static_cast<std::size_t>(it.col())])
        parts.join(static_cast<int>(it.row()), static_cast<int>(it.col()));

  std::map<int, UnrestrainedPart> found;
  const auto equation = [&](int node, int k) { return s.equation[static_cast<std::size_t>(node_dof(node, k))]; };
  std::vector<int> part_of(ctx.mesh.nodes.size(), -1);
  for (std::size_t n = 0; n < ctx.mesh.nodes.size(); ++n) {
    if (!s.node_active[n]) continue;
    for (int k = 0; k < 2 && part_of[n] < 0; ++k)
      if (const int e = equation(static_cast<int>(n), k); e >= 0 && moves[static_cast<std::size_t>(e)]) part_of[n] = parts.of(e);
    if (part_of[n] >= 0) found[part_of[n]].nodes.push_back(static_cast<int>(n));
  }
  std::map<int, std::set<int>> clusters;
  for (std::size_t e = 0; e < ctx.mesh.elements.size(); ++e) {
    if (!s.active[e]) continue;
    for (int n : ctx.mesh.elements[e])
      if (const int part = part_of[static_cast<std::size_t>(n)]; part >= 0) clusters[part].insert(ctx.mesh.element_cluster[e]);
  }
  std::vector<UnrestrainedPart> out;
  for (auto& [root, part] : found) {
    part.clusters.assign(clusters[root].begin(), clusters[root].end());
    const auto n = static_cast<Eigen::Index>(part.nodes.size());
    Eigen::MatrixXd of_nodes = Eigen::MatrixXd::Zero(2 * n, motions.cols());
    for (Eigen::Index i = 0; i < n; ++i) {
      const int node = part.nodes[static_cast<std::size_t>(i)];
      const Point2& x = position[static_cast<std::size_t>(node)];
      part.centre.x += x.x / static_cast<double>(n), part.centre.y += x.y / static_cast<double>(n);
      for (int k = 0; k < 2; ++k)
        if (const int e = equation(node, k); e >= 0) of_nodes.row(2 * i + k) = motions.row(e);
    }
    classify(position, of_nodes, part);
    out.push_back(std::move(part));
  }
  return out;
}

std::string described(const std::vector<UnrestrainedPart>& parts) {
  std::string s;
  for (const UnrestrainedPart& part : parts) s += (s.empty() ? "partie du modèle que rien ne retient : " : " ; ") + described(part);
  return s;
}

}
