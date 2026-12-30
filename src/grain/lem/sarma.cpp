#include "grain/lem/sarma.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"
#include "grain/errors.h"
#include "grain/lem/loads.h"
#include "grain/lem/strength.h"

namespace grain::lem {

namespace {

constexpr double kFactorRange = 1e4, kFactorGrowth = 1.5;
constexpr double kLift = 10;
constexpr double kEndTolerances = 1e3;
constexpr double kNegligiblePiece = 1e-3;
constexpr int kFieldParts = 8;

struct March {
  std::vector<double> N, E, X;
};

Point2 along_side(const SarmaSide& s) {
  const double d = std::hypot(s.top.x - s.bottom.x, s.top.y - s.bottom.y);
  if (d == 0) return {0, 1};
  return {(s.top.x - s.bottom.x) / d, (s.top.y - s.bottom.y) / d};
}

March march(const SarmaMass& m, double F, double k, double with_loads) {
  March out;
  const std::size_t n = m.mass.slices.size();
  out.N.resize(n);
  out.E.assign(n + 1, 0);
  out.X.assign(n + 1, 0);
  Point2 pushed{0, 0};
  for (std::size_t i = 0; i < n; ++i) {
    const CanonicalSlice s = m.mass.slices[i].at(F);
    const bool end = i + 1 == n;
    const SarmaSide& side = m.sides[i + 1];
    const Point2 a = along_side(side), normal{a.y, -a.x};
    const double T = end ? 0 : side.T / F;
    const double x0 = end ? 0 : with_loads * (side.C - side.P * side.T) / F;
    const double t = s.T / F, s0 = with_loads * (s.C - s.U * s.T) / F;
    const Point2 tb{s.cos_a, -s.sin_a}, nb{s.sin_a, s.cos_a};
    const Point2 p{nb.x - t * tb.x, nb.y - t * tb.y}, q{normal.x - T * a.x, normal.y - T * a.y};
    const Point2 r{-(pushed.x + with_loads * s.H + k * m.weight[i] - s0 * tb.x + x0 * a.x),
                   -(pushed.y - with_loads * s.V - s0 * tb.y + x0 * a.y)};
    const double det = -p.x * q.y + q.x * p.y;
    require_converged(std::fabs(det) > 1e-12, "équilibre limite : bloc de Sarma indéterminé (base et face parallèles à "
                                              "la résultante limite)");
    const double N = (-r.x * q.y + q.x * r.y) / det, E = (p.x * r.y - p.y * r.x) / det;
    const double X = x0 + E * T;
    out.N[i] = N;
    out.E[i + 1] = E;
    out.X[i + 1] = X;
    pushed = {E * normal.x - X * a.x, E * normal.y - X * a.y};
  }
  return out;
}

double critical_acceleration(const SarmaMass& m, double F) {
  const double e0 = march(m, F, 0, 1).E.back(), e1 = march(m, F, 1, 0).E.back();
  require_converged(e1 != 0, "équilibre limite : accélération critique de Sarma indéterminée");
  return -e0 / e1;
}

Point2 ground_point(const SoilColumns& columns, const Point2& base, double angle) {
  const Point2 a{std::sin(angle * kPi / 180), std::cos(angle * kPi / 180)};
  std::size_t k = columns.slab_at(base.x, a.x < 0);
  while (true) {
    const Slab& slab = columns.slabs()[k];
    const Line& g = slab.ground();
    const double climb = a.y - g.slope * a.x;
    if (climb > 0) {
      const double t = (g.at(base.x) - base.y) / climb;
      const double x = base.x + t * a.x;
      if (t >= 0 && x >= slab.x0 - columns.tolerance() && x <= slab.x1 + columns.tolerance())
        return {x, base.y + t * a.y};
    }
    const bool stop = a.x == 0 || (a.x > 0 ? k + 1 >= columns.slabs().size() : k == 0);
    require(!stop, "équilibre limite : une face de bloc ne rencontre pas le terrain");
    a.x > 0 ? ++k : --k;
  }
}

const SlopeMaterial& mohr_coulomb(const PreparedSlope& slope, int material) {
  const SlopeMaterial& m = slope.model.materials[static_cast<std::size_t>(material)];
  using Strength = SlopeMaterial::Strength;
  require(m.strength == Strength::MohrCoulomb || m.strength == Strength::Impenetrable,
          "équilibre limite : méthode de Sarma : résistances de Mohr-Coulomb attendues (enveloppe, Hoek-Brown et "
          "anisotropie refusées)");
  return m;
}

}

SlicedMass inclined_blocks(const PreparedSlope& slope, const SlipSurface& surface) {
  const auto check = [](bool ok, const char* msg) { require(ok, std::string("équilibre limite : ") + msg); };
  check(surface.kind == SlipSurface::Kind::Polyline && surface.side_angles.size() == surface.points.size(),
        "blocs de Sarma : une polyligne et un angle de face par sommet attendus");
  for (const double a : surface.side_angles)
    check(std::fabs(a) < 90, "blocs de Sarma : angles des faces dans ]-90, 90[ degrés attendus");
  const SoilColumns& columns = slope.columns;
  const std::vector<Point2>& p = surface.points;
  const std::size_t n = p.size() - 1;
  std::vector<Point2> top(n + 1);
  for (std::size_t j = 0; j <= n; ++j) {
    const std::size_t k = columns.slab_at(p[j].x, j > 0);
    const double cover = columns.slabs()[k].ground().at(p[j].x) - p[j].y;
    const double close = kEndTolerances * columns.tolerance();
    check(cover >= -close, "blocs de Sarma : un sommet de la surface est au-dessus du terrain");
    if ((j == 0 || j == n) && cover > close) {
      const std::size_t outer = columns.slab_at(p[j].x, j == 0);
      check(outer != k && columns.slabs()[outer].ground().at(p[j].x) <= p[j].y + close,
            "blocs de Sarma : les extrémités de la surface doivent être sur le terrain");
      top[j] = {p[j].x, p[j].y + cover};
      continue;
    }
    top[j] = cover <= close ? p[j] : ground_point(columns, p[j], surface.side_angles[j]);
    check(j == 0 || top[j].x >= top[j - 1].x, "blocs de Sarma : deux faces se croisent");
  }
  SlicedMass out;
  for (std::size_t j = 0; j < n; ++j) {
    Slice s;
    s.base_left = p[j];
    s.base_right = p[j + 1];
    s.top_left = top[j].y;
    s.top_right = top[j + 1].y;
    const double lift = kLift * columns.tolerance();
    const std::vector<SegmentPiece> pieces = columns.cut({p[j].x, p[j].y + lift}, {p[j + 1].x, p[j + 1].y + lift});
    const auto length = [](const SegmentPiece& q) { return std::hypot(q.b.x - q.a.x, q.b.y - q.a.y); };
    double whole = 0, longest = 0;
    for (const SegmentPiece& piece : pieces) {
      whole += length(piece);
      if (length(piece) > longest) longest = length(piece), s.material = piece.material;
    }
    check(longest > 0, "la surface de glissement sort du massif de sol par sa base");
    for (const SegmentPiece& piece : pieces)
      check(piece.material == s.material || length(piece) <= kNegligiblePiece * whole,
            "blocs de Sarma : la base d'un bloc traverse deux couches, ajouter un sommet à leur limite");
    const auto side_normal = [&](std::size_t i, double sign) {
      const double dx = top[i].x - p[i].x, dy = top[i].y - p[i].y;
      return dy > 0 ? Point2{sign * dy, -sign * dx} : Point2{sign, 0};
    };
    const std::vector<HalfPlane> region{{p[j], {-(p[j + 1].y - p[j].y), p[j + 1].x - p[j].x}},
                                        {p[j], side_normal(j, 1)},
                                        {p[j + 1], side_normal(j + 1, -1)}};
    s.soil = columns.weigh(std::min(p[j].x, top[j].x), std::max(p[j + 1].x, top[j + 1].x), region, slope.model.materials);
    s.u = pore_pressure(slope, slope.model.materials[static_cast<std::size_t>(s.material)], s.middle());
    if (top[j + 1].x > top[j].x) add_ground_loads(slope, top[j].x, top[j + 1].x, s);
    out.slices.push_back(std::move(s));
  }
  add_concentrated_loads(slope, out);
  return out;
}

SarmaMass sarma_mass(const PreparedSlope& slope, const SlicedMass& sliced, const std::vector<BaseStrength>& strength,
                     Direction direction, const std::vector<double>& side_angles) {
  SarmaMass out;
  out.mass = canonical_mass(sliced, strength, direction, {0, slope.model.k_v}, std::nullopt);
  const double sign = direction == Direction::Right ? 1 : -1;
  const std::size_t n = sliced.slices.size();
  for (const Slice& s : sliced.slices) mohr_coulomb(slope, s.material);
  for (std::size_t k = 0; k <= n; ++k) {
    const std::size_t i = sign > 0 ? k : n - k;
    if (k < n) out.weight.push_back(sliced.slices[sign > 0 ? k : n - 1 - k].soil.weight);
    const bool end = i == 0 || i == n;
    const Point2 bottom = i < n ? sliced.slices[i].base_left : sliced.slices[n - 1].base_right;
    SarmaSide side;
    side.bottom = side.top = {sign * bottom.x, bottom.y};
    if (!end) {
      const Point2 top = side_angles.empty() ? Point2{bottom.x, sliced.slices[i].top_left}
                                             : ground_point(slope.columns, bottom, side_angles[i]);
      side.top = {sign * top.x, top.y};
      const double d = std::hypot(top.x - bottom.x, top.y - bottom.y);
      for (const SegmentPiece& piece : slope.columns.cut(bottom, top)) {
        const double ds = std::hypot(piece.b.x - piece.a.x, piece.b.y - piece.a.y);
        const SlopeMaterial& m = mohr_coulomb(slope, piece.material);
        const int parts = slope.pore_field ? kFieldParts : 1;
        for (int j = 0; j < parts; ++j) {
          const double w = (j + 0.5) / parts;
          const Point2 at{piece.a.x + w * (piece.b.x - piece.a.x), piece.a.y + w * (piece.b.y - piece.a.y)};
          const BaseStrength s = base_strength(m, {at, pore_pressure(slope, m, at)}, slope.model.gamma_w);
          side.C += s.c * ds / parts;
          side.T += s.tan_phi * ds / parts / d;
          side.P += s.u * ds / parts;
        }
      }
    }
    out.sides.push_back(side);
  }
  return out;
}

SarmaState solve_sarma(const SarmaMass& mass, double k_h, const AnalysisOptions& options) {
  SarmaState out;
  out.critical_acceleration = critical_acceleration(mass, 1);
  const auto excess = [&](double F) {
    ++out.iterations;
    return critical_acceleration(mass, F) - k_h;
  };
  double a = 1, fa = out.critical_acceleration - k_h, b = a, fb = fa;
  while (fa * fb > 0) {
    b = fa > 0 ? b * kFactorGrowth : b / kFactorGrowth;
    require_converged(b < kFactorRange && b > 1 / kFactorRange,
                      "équilibre limite : aucun coefficient de sécurité ne donne l'accélération demandée (Sarma)",
                      out.iterations);
    fb = excess(b);
    if (fa * fb > 0) a = b, fa = fb;
  }
  while (fa != 0 && fb != 0 && std::fabs(b - a) > options.tolerance * a) {
    require_converged(out.iterations < options.max_iterations, "équilibre limite : la méthode de Sarma ne converge pas",
                      out.iterations);
    const double c = a + (b - a) * fa / (fa - fb), fc = excess(c);
    if (fc * fb < 0) a = b, fa = fb;
    else fa /= 2;
    b = c, fb = fc;
    if (std::fabs(fc) <= options.tolerance) break;
  }
  out.factor = fa == 0 ? a : b;
  March m = march(mass, out.factor, k_h, 1);
  out.S.resize(m.N.size());
  for (std::size_t i = 0; i < m.N.size(); ++i) {
    const CanonicalSlice& s = mass.mass.slices[i];
    out.S[i] = (s.C + (m.N[i] - s.U) * s.T) / out.factor;
  }
  out.N = std::move(m.N);
  out.E = std::move(m.E);
  out.X = std::move(m.X);
  return out;
}

}
