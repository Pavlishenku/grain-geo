#include "grain/geo/structure_elements.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kYieldTolerance = 1e-12;

using Vector2 = Eigen::Vector2d;
using Matrix2 = Eigen::Matrix2d;

std::array<Vector2, 4> diamond_faces(const PlateSection& s) {
  const double nt = 1 / s.Np_t, nc = 1 / s.Np_c, m = 1 / s.Mp;
  return {Vector2(nt, m), Vector2(nt, -m), Vector2(-nc, m), Vector2(-nc, -m)};
}

struct DiamondReturn {
  Vector2 force;
  bool plastic = false;
  Matrix2 D;
};

bool inside(const std::array<Vector2, 4>& faces, const Vector2& t) {
  for (const Vector2& a : faces)
    if (a.dot(t) - 1 > kYieldTolerance) return false;
  return true;
}

DiamondReturn diamond_return(const PlateSection& s, const Vector2& trial) {
  const Matrix2 D = Vector2(s.EA, s.EI).asDiagonal();
  const std::array<Vector2, 4> faces = diamond_faces(s);
  if (inside(faces, trial)) return {trial, false, D};
  for (const Vector2& a : faces) {
    const double f = a.dot(trial) - 1;
    if (f <= 0) continue;
    const Vector2 Da = D * a;
    const double dlambda = f / a.dot(Da);
    const Vector2 t = trial - dlambda * Da;
    if (inside(faces, t)) return {t, true, D - Da * Da.transpose() / a.dot(Da)};
  }
  for (std::size_t k = 0; k < faces.size(); ++k)
    for (std::size_t l = k + 1; l < faces.size(); ++l) {
      Matrix2 A;
      A << faces[k].transpose(), faces[l].transpose();
      if (std::fabs(A.determinant()) <= kYieldTolerance * A.cwiseAbs().maxCoeff() * A.cwiseAbs().maxCoeff()) continue;
      const Vector2 corner = A.lu().solve(Vector2(1, 1));
      Matrix2 flows;
      flows << D * faces[k], D * faces[l];
      const Vector2 lambda = flows.lu().solve(trial - corner);
      if (lambda.minCoeff() >= -kYieldTolerance * lambda.cwiseAbs().maxCoeff())
        return {corner, true, kStructureStiffnessFraction * D};
    }
  throw Error("plaque élastoplastique : retour sur le losange N-M impossible");
}

constexpr int kEllipseIterations = 100;

DiamondReturn ellipse_return(const PlateSection& s, const Vector2& trial) {
  const Matrix2 D = Vector2(s.EA, s.EI).asDiagonal();
  const double Np = trial(0) >= 0 ? s.Np_t : s.Np_c;
  const double a = 1 / (Np * Np), b = 1 / (s.Mp * s.Mp);
  auto yield = [&](const Vector2& t) { return a * t(0) * t(0) + b * t(1) * t(1) - 1; };
  if (yield(trial) <= kYieldTolerance) return {trial, false, D};
  const double cN = 2 * s.EA * a, cM = 2 * s.EI * b;
  double dlambda = 0;
  Vector2 force = trial;
  for (int it = 0; it < kEllipseIterations; ++it) {
    const double rN = 1 / (1 + cN * dlambda), rM = 1 / (1 + cM * dlambda);
    force = Vector2(trial(0) * rN, trial(1) * rM);
    const double g = yield(force);
    if (std::fabs(g) <= kYieldTolerance) break;
    const double dg = -2 * (a * force(0) * force(0) * cN * rN + b * force(1) * force(1) * cM * rM);
    dlambda -= g / dg;
    if (it + 1 == kEllipseIterations) throw Error("plaque élastoplastique : retour sur l'ellipse N-M sans convergence");
  }
  const Vector2 n(2 * a * force(0), 2 * b * force(1));
  const Matrix2 Xi = Vector2(1 / (1 / s.EA + dlambda * 2 * a), 1 / (1 / s.EI + dlambda * 2 * b)).asDiagonal();
  const Vector2 Xn = Xi * n;
  return {force, true, Xi - Xn * Xn.transpose() / n.dot(Xn)};
}

double lagrange(const std::vector<double>& x, std::size_t i, double t) {
  double v = 1;
  for (std::size_t j = 0; j < x.size(); ++j)
    if (j != i) v *= (t - x[j]) / (x[i] - x[j]);
  return v;
}

}

LinePoint line_point(const std::vector<Point2>& nodes, double xi, double rule_weight) {
  const int order = static_cast<int>(nodes.size()) - 1;
  LinePoint p;
  p.xi = xi;
  p.N = edge_shape(order, xi);
  p.dN = edge_shape_derivative(order, xi);
  Point2 t{0, 0};
  for (std::size_t j = 0; j < nodes.size(); ++j) {
    const double d = p.dN(static_cast<Eigen::Index>(j));
    t.x += d * nodes[j].x, t.y += d * nodes[j].y;
  }
  const double J = std::hypot(t.x, t.y);
  p.s = {t.x / J, t.y / J};
  p.n = {-p.s.y, p.s.x};
  p.weight = rule_weight * J;
  p.dN /= J;
  return p;
}

std::vector<LinePoint> line_points(const std::vector<Point2>& nodes, int count) {
  const GaussRule rule = gauss_legendre(count);
  std::vector<LinePoint> out;
  for (std::size_t g = 0; g < rule.abscissa.size(); ++g) out.push_back(line_point(nodes, rule.abscissa[g], rule.weight[g]));
  return out;
}

std::vector<double> extrapolate_to_nodes(int order, const std::vector<LinePoint>& points, const std::vector<double>& values) {
  std::vector<double> x;
  for (const LinePoint& p : points) x.push_back(p.xi);
  std::vector<double> out;
  for (int j = 0; j <= order; ++j) {
    const double t = -1 + 2.0 * j / order;
    double v = 0;
    for (std::size_t i = 0; i < x.size(); ++i) v += values[i] * lagrange(x, i, t);
    out.push_back(v);
  }
  return out;
}

PlateTangent plate_elastic_matrix(const PlateSection& s) { return Eigen::Vector3d(s.EA, s.kGA, s.EI).asDiagonal(); }

PlatePoint plate_update(const PlateSection& s, const PlatePoint& committed, const PlateStrain& d) {
  PlatePoint out;
  out.V = committed.V + s.kGA * d(1);
  const Vector2 trial(committed.N + s.EA * d(0), committed.M + s.EI * d(2));
  out.D = plate_elastic_matrix(s);
  if (!s.elastoplastic) {
    out.N = trial(0), out.M = trial(1);
    return out;
  }
  const DiamondReturn r = s.elliptic ? ellipse_return(s, trial) : diamond_return(s, trial);
  out.N = r.force(0), out.M = r.force(1);
  out.plastic = r.plastic;
  out.D(0, 0) = r.D(0, 0), out.D(0, 2) = r.D(0, 1), out.D(2, 0) = r.D(1, 0), out.D(2, 2) = r.D(1, 1);
  return out;
}

PlateStrainMatrix plate_strain_matrix(const LinePoint& p) {
  const auto nodes = static_cast<int>(p.N.size());
  PlateStrainMatrix B = PlateStrainMatrix::Zero(3, 3 * nodes);
  for (int j = 0; j < nodes; ++j) {
    B(0, 3 * j) = p.dN(j) * p.s.x, B(0, 3 * j + 1) = p.dN(j) * p.s.y;
    B(1, 3 * j) = p.dN(j) * p.n.x, B(1, 3 * j + 1) = p.dN(j) * p.n.y;
    B(1, 3 * j + 2) = -p.N(j);
    B(2, 3 * j + 2) = p.dN(j);
  }
  return B;
}

ShellTangent shell_elastic_matrix(const PlateSection& s) {
  ShellTangent D = ShellTangent::Zero();
  const double coupling = s.nu * std::sqrt(s.EA * s.EA2);
  D(0, 0) = s.EA, D(0, 3) = D(3, 0) = coupling, D(3, 3) = s.EA2;
  D(1, 1) = s.kGA;
  D(2, 2) = D(4, 4) = s.EI, D(2, 4) = D(4, 2) = s.nu * s.EI;
  return D;
}

PlatePoint shell_update(const PlateSection& s, const PlatePoint& committed, const ShellStrain& d) {
  ShellStrain f;
  f << committed.N, committed.V, committed.M, committed.N_theta, committed.M_theta;
  f += shell_elastic_matrix(s) * d;
  PlatePoint out;
  out.N = f(0), out.V = f(1), out.M = f(2), out.N_theta = f(3), out.M_theta = f(4);
  out.D = plate_elastic_matrix(s);
  return out;
}

ShellStrainMatrix shell_strain_matrix(const LinePoint& p, double r) {
  const auto nodes = static_cast<int>(p.N.size());
  ShellStrainMatrix B = ShellStrainMatrix::Zero(5, 3 * nodes);
  B.topRows(3) = plate_strain_matrix(p);
  for (int j = 0; j < nodes; ++j) {
    B(3, 3 * j) = p.N(j) / r;
    B(4, 3 * j + 2) = p.N(j) * p.s.x / r;
  }
  return B;
}

BarPoint geogrid_update(double EA, double Np, const BarPoint& committed, double d_eps) {
  BarPoint out;
  const double e = committed.e + d_eps, e_p = Np / EA;
  if (e >= e_p) {
    out.e = e_p, out.N = Np, out.plastic = true, out.tangent = kStructureStiffnessFraction * EA;
  } else if (e <= 0) {
    out.e = e, out.N = 0, out.tangent = kStructureStiffnessFraction * EA;
  } else {
    out.e = e, out.N = EA * e, out.tangent = EA;
  }
  return out;
}

BarStrainMatrix bar_strain_matrix(const LinePoint& p) {
  const auto nodes = static_cast<int>(p.N.size());
  BarStrainMatrix B(1, 2 * nodes);
  for (int j = 0; j < nodes; ++j) B(0, 2 * j) = p.dN(j) * p.s.x, B(0, 2 * j + 1) = p.dN(j) * p.s.y;
  return B;
}

namespace {

InterfaceLaw current_strength(const InterfaceLaw& law, bool mobilised) {
  if (!mobilised || law.residual == 1) return law;
  InterfaceLaw r = law;
  r.c *= law.residual, r.tan_phi *= law.residual, r.sigma_t *= law.residual;
  r.tan_psi = std::min(law.tan_psi, r.tan_phi);
  return r;
}

InterfacePoint coulomb_update(const InterfaceLaw& law, const InterfacePoint& committed, const Eigen::Vector2d& d_jump) {
  const Matrix2 De = Vector2(law.k_n, law.k_s).asDiagonal();
  InterfacePoint out;
  out.sigma_n = committed.sigma_n + law.k_n * d_jump(0);
  out.tau = committed.tau + law.k_s * d_jump(1);
  out.D = De;
  if (!law.plastic) return out;
  const double sign = out.tau >= 0 ? 1.0 : -1.0;
  const double scale = law.c + std::fabs(out.sigma_n) * law.tan_phi + std::fabs(law.sigma_t) + std::fabs(out.tau);
  const double tol = kYieldTolerance * scale;
  auto coulomb = [&](double sn, double t) { return std::fabs(t) + sn * law.tan_phi - law.c; };
  const double f_c = coulomb(out.sigma_n, out.tau), f_t = out.sigma_n - law.sigma_t;
  if (f_c <= tol && f_t <= tol) return out;
  if (f_t > tol && coulomb(law.sigma_t, out.tau) <= tol) {
    out.sigma_n = law.sigma_t;
    out.status = 2;
    out.D(0, 0) = kStructureStiffnessFraction * law.k_n;
    return out;
  }
  if (f_c > tol) {
    const double dlambda = f_c / (law.k_s + law.k_n * law.tan_phi * law.tan_psi);
    const double sn = out.sigma_n - dlambda * law.k_n * law.tan_psi;
    const double t = std::fabs(out.tau) - dlambda * law.k_s;
    if (t >= 0 && sn <= law.sigma_t + tol) {
      const Vector2 n(law.tan_phi, sign), m(law.tan_psi, sign);
      out.sigma_n = sn, out.tau = sign * t, out.status = 1;
      out.D = De - (De * m) * (De * n).transpose() / n.dot(De * m);
      return out;
    }
  }
  out.sigma_n = law.sigma_t;
  out.tau = sign * std::max(law.c - law.sigma_t * law.tan_phi, 0.0);
  out.status = 2;
  out.D = kStructureStiffnessFraction * De;
  return out;
}

}

InterfacePoint interface_update(const InterfaceLaw& law, const InterfacePoint& committed, const Eigen::Vector2d& d_jump) {
  Eigen::Vector2d jump = d_jump;
  double gap = committed.gap;
  if (law.gap_closure && gap > 0 && jump(0) < 0) {
    const double closing = std::min(-jump(0), gap);
    jump(0) += closing, gap -= closing;
  }
  const InterfaceLaw strength = current_strength(law, committed.mobilised);
  InterfacePoint out = coulomb_update(strength, committed, jump);
  out.mobilised = committed.mobilised || out.status != 0;
  const double trial_sigma_n = committed.sigma_n + law.k_n * jump(0);
  if (out.status == 2) gap += std::max(trial_sigma_n - out.sigma_n, 0.0) / law.k_n;
  out.gap = gap;
  if (law.gap_closure && gap > 0 && out.status != 2) {
    out.status = 2;
    out.D.row(0).setZero();
    out.D(0, 0) = kStructureStiffnessFraction * law.k_n;
  }
  return out;
}

std::pair<double, double> anchor_table_force(const std::vector<std::pair<double, double>>& table, double dL) {
  if (dL <= table.front().first) return {table.front().second, 0.0};
  if (dL >= table.back().first) return {table.back().second, 0.0};
  std::size_t i = 1;
  while (table[i].first < dL) ++i;
  const auto& [e0, F0] = table[i - 1];
  const auto& [e1, F1] = table[i];
  const double slope = (F1 - F0) / (e1 - e0);
  return {F0 + slope * (dL - e0), slope};
}

AnchorPoint anchor_update(const AnchorLaw& law, const AnchorPoint& committed, double d_elongation) {
  AnchorPoint out = committed;
  out.elongation = committed.elongation + d_elongation;
  if (!law.table.empty()) {
    const auto [N, slope] = anchor_table_force(law.table, out.elongation);
    out.N = N;
    out.at_bound = !(slope > 0);
    out.tangent = std::max(slope, kStructureStiffnessFraction * law.k);
    return out;
  }
  const double lo = committed.broken_c ? law.N_res_min : law.N_min;
  const double hi = committed.broken_t ? law.N_res_max : law.N_max;
  const double trial = committed.N + law.k * d_elongation;
  out.N = std::clamp(trial, lo, hi);
  out.at_bound = out.N != trial;
  out.tangent = out.at_bound ? kStructureStiffnessFraction * law.k : law.k;
  out.broken_t = committed.broken_t || trial >= law.N_max;
  out.broken_c = committed.broken_c || trial <= law.N_min;
  return out;
}

}
