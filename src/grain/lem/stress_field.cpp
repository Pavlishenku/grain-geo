#include "grain/lem/stress_field.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

#include "grain/core.h"
#include "grain/errors.h"
#include "grain/geo/mesh_locator.h"
#include "grain/lem/analysis.h"

namespace grain::lem {

namespace {

void check(bool ok, const std::string& msg) { require(ok, "coefficient sur un champ de contraintes : " + msg); }

using Components = Eigen::RowVector4d;

struct LinearField {
  Point2 origin;
  Eigen::Matrix<double, 3, 4> coefficients = Eigen::Matrix<double, 3, 4>::Zero();
  bool present = false;
  Components at(const Point2& p) const {
    return Eigen::RowVector3d(1, p.x - origin.x, p.y - origin.y) * coefficients;
  }
};

LinearField fitted(const std::vector<const StressSample*>& samples) {
  LinearField out;
  out.present = !samples.empty();
  if (!out.present) return out;
  const auto n = static_cast<Eigen::Index>(samples.size());
  for (const StressSample* s : samples) {
    out.origin.x += s->at.x / static_cast<double>(n);
    out.origin.y += s->at.y / static_cast<double>(n);
  }
  Eigen::MatrixXd A(n, 3), b(n, 4);
  for (Eigen::Index i = 0; i < n; ++i) {
    const StressSample& s = *samples[static_cast<std::size_t>(i)];
    A.row(i) << 1, s.at.x - out.origin.x, s.at.y - out.origin.y;
    b.row(i) << s.sxx, s.syy, s.sxy, s.p_w;
  }
  out.coefficients = A.completeOrthogonalDecomposition().solve(b);
  return out;
}

std::vector<LinearField> element_fields(const StressField& field) {
  std::vector<std::vector<const StressSample*>> of(field.mesh.elements.size());
  for (const StressSample& s : field.samples) {
    check(s.element >= 0 && static_cast<std::size_t>(s.element) < of.size(), "point de contrainte hors du maillage");
    check(std::isfinite(s.sxx) && std::isfinite(s.syy) && std::isfinite(s.sxy) && std::isfinite(s.p_w),
          "contraintes finies attendues");
    of[static_cast<std::size_t>(s.element)].push_back(&s);
  }
  std::vector<LinearField> out;
  for (const auto& samples : of) out.push_back(fitted(samples));
  return out;
}

double degrees(double radians) { return radians * 180 / kPi; }

}

StressField stress_field(const geo::Mesh& mesh, const geo::PhaseResult& phase) {
  StressField out{mesh, {}};
  for (std::size_t e = 0; e < phase.stress.size(); ++e) {
    if (e < phase.element_active.size() && !phase.element_active[e]) continue;
    for (const geo::PhaseResult::StressPoint& p : phase.stress[e])
      out.samples.push_back({static_cast<int>(e), p.position, p.sxx, p.syy, p.sxy, p.p_w});
  }
  return out;
}

StressFieldResult stress_field_factor(const SlopeModel& model, const SlipSurface& surface, const StressField& field,
                                      const StressFieldOptions& options) {
  check(options.intervals >= 3, "au moins 3 intervalles attendus");
  check(surface.side_angles.empty(), "les faces inclinées sont réservées à la méthode de Sarma");
  for (const SlopeMaterial& m : model.materials)
    check(m.suction == SlopeMaterial::Suction::Ignored,
          "matériau « " + m.name + " » : la succion est déjà dans les contraintes effectives");
  SlopeModel bare;
  bare.geometry = model.geometry;
  bare.polygon_material = model.polygon_material;
  bare.materials = model.materials;
  const PreparedSlope slope(bare);
  const SlicedMass mass = slice_mass(slope, surface, {options.intervals, std::nullopt, {}});
  const std::vector<LinearField> fields = element_fields(field);
  const geo::MeshLocator locator(field.mesh);

  StressFieldResult out;
  int hint = -1;
  for (const Slice& s : mass.slices) {
    StressFieldResult::Point p;
    p.at = s.middle();
    p.material = s.material;
    const double dx = s.base_right.x - s.base_left.x, dy = s.base_right.y - s.base_left.y;
    p.length = std::hypot(dx, dy);
    const geo::MeshPoint where = locator.locate(p.at, hint);
    hint = where.element;
    const LinearField& local = fields[static_cast<std::size_t>(where.element)];
    check(local.present, "la surface passe hors du sol calculé");
    const Components v = local.at(p.at);
    const double tx = dx / p.length, ty = dy / p.length, nx = ty, ny = -tx;
    const double qx = v(0) * nx + v(2) * ny, qy = v(2) * nx + v(1) * ny;
    p.sigma_n = -(qx * nx + qy * ny);
    p.tau_m = -(qx * tx + qy * ty);
    p.u = v(3);
    p.alpha = -degrees(std::atan2(dy, dx));
    const BaseStrength strength = base_strength(slope.model.materials[static_cast<std::size_t>(s.material)],
                                                {p.at, 0, -p.alpha, p.sigma_n}, slope.model.gamma_w);
    p.tau_f = std::max(0.0, strength.c + p.sigma_n * strength.tan_phi);
    out.resisting += p.tau_f * p.length;
    out.mobilised += p.tau_m * p.length;
    out.points.push_back(p);
  }
  out.direction = options.direction;
  if (options.direction == Direction::Automatic) out.direction = out.mobilised < 0 ? Direction::Left : Direction::Right;
  if (out.direction == Direction::Left) {
    out.mobilised = -out.mobilised;
    for (StressFieldResult::Point& p : out.points) p.tau_m = -p.tau_m, p.alpha = -p.alpha;
  }
  check(out.mobilised > 0, "les contraintes n'entraînent pas la masse dans le sens de glissement");
  out.factor = out.resisting / out.mobilised;
  return out;
}

}
