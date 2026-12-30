#include "grain/geo/embedded_beam.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kPieceTolerance = 1e-9;
constexpr double kIsfSkin = 2.5, kIsfFoot = 25.0, kIsfExponent = -0.75;

const Point2& corner(const Mesh& mesh, std::size_t e, int k) {
  return mesh.nodes[static_cast<std::size_t>(mesh.elements[e][static_cast<std::size_t>(k)])];
}

bool clip(const Mesh& mesh, std::size_t e, const Point2& a, const Point2& b, double& t0, double& t1) {
  t0 = 0, t1 = 1;
  const Point2 &c0 = corner(mesh, e, 0), &c1 = corner(mesh, e, 1), &c2 = corner(mesh, e, 2);
  const double area2 = (c1.x - c0.x) * (c2.y - c0.y) - (c1.y - c0.y) * (c2.x - c0.x);
  const double orient = area2 > 0 ? 1.0 : -1.0;
  const Point2* p[3] = {&c0, &c1, &c2};
  const double scale = std::fabs(area2);
  for (int k = 0; k < 3; ++k) {
    const Point2 &u = *p[k], &v = *p[(k + 1) % 3];
    auto side = [&](const Point2& x) { return orient * ((v.x - u.x) * (x.y - u.y) - (v.y - u.y) * (x.x - u.x)); };
    const double fa = side(a), fb = side(b);
    const double tol = 1e-12 * scale;
    if (fa < -tol && fb < -tol) return false;
    if (fa >= -tol && fb >= -tol) continue;
    const double t = fa / (fa - fb);
    if (fb > fa) t0 = std::max(t0, t);
    else t1 = std::min(t1, t);
  }
  return t1 > t0;
}

}

HostPoint host_point(const Mesh& mesh, int element, const Point2& x) {
  const auto e = static_cast<std::size_t>(element);
  const Point2 &c0 = corner(mesh, e, 0), &c1 = corner(mesh, e, 1), &c2 = corner(mesh, e, 2);
  const double a = c1.x - c0.x, b = c2.x - c0.x, c = c1.y - c0.y, d = c2.y - c0.y;
  const double det = a * d - b * c;
  const double xi = (d * (x.x - c0.x) - b * (x.y - c0.y)) / det;
  const double eta = (-c * (x.x - c0.x) + a * (x.y - c0.y)) / det;
  HostPoint h;
  h.element = element;
  h.nodes = mesh.elements[e];
  ShapeGradient dN;
  triangle_shape(triangle_element(mesh.element_type), xi, eta, h.N, dN);
  return h;
}

std::vector<EmbeddedLayout> embedded_layout(const Project& p) {
  const Mesh& mesh = p.mesh;
  const int P = triangle_element(mesh.element_type).order;
  std::vector<EmbeddedLayout> out;
  int next = 0;
  for (std::size_t i = 0; i < p.structures.embedded_beams.size(); ++i) {
    const EmbeddedBeam& beam = p.structures.embedded_beams[i];
    const std::string who = "pieu ancré " + std::to_string(i) + " (" + beam.name + ")";
    const Point2 &a = beam.head, &b = beam.foot;
    struct Piece {
      double t0, t1;
      int host;
    };
    std::vector<Piece> pieces;
    for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
      double t0 = 0, t1 = 0;
      if (clip(mesh, e, a, b, t0, t1) && t1 - t0 > kPieceTolerance) pieces.push_back({t0, t1, static_cast<int>(e)});
    }
    std::sort(pieces.begin(), pieces.end(), [](const Piece& l, const Piece& r) { return l.t0 < r.t0; });
    std::vector<Piece> kept;
    for (const Piece& q : pieces)
      if (kept.empty() || q.t0 >= kept.back().t1 - kPieceTolerance) kept.push_back(q);
    bool covered = !kept.empty() && kept.front().t0 <= kPieceTolerance && kept.back().t1 >= 1 - kPieceTolerance;
    for (std::size_t k = 1; k < kept.size(); ++k) covered = covered && std::fabs(kept[k].t0 - kept[k - 1].t1) <= kPieceTolerance;
    if (!covered) throw Error("projet géotechnique : " + who + " hors du maillage de sol (la ligne de la tête au pied doit être dans le sol)");
    EmbeddedLayout lay;
    lay.first_node = next;
    for (std::size_t k = 0; k < kept.size(); ++k) {
      const double t0 = k == 0 ? 0.0 : kept[k - 1].t1, t1 = k + 1 == kept.size() ? 1.0 : kept[k].t1;
      EmbeddedLayout::Element el;
      el.host = kept[k].host;
      for (int j = 0; j <= P; ++j) {
        const double t = t0 + (t1 - t0) * j / P;
        el.x.push_back({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)});
        el.nodes.push_back(next + static_cast<int>(k) * P + j);
      }
      lay.elements.push_back(std::move(el));
    }
    lay.node_count = static_cast<int>(kept.size()) * P + 1;
    next += lay.node_count;
    out.push_back(std::move(lay));
  }
  return out;
}

int embedded_node_count(const std::vector<EmbeddedLayout>& layout) {
  int n = 0;
  for (const EmbeddedLayout& l : layout) n += l.node_count;
  return n;
}

double isf_rs(double spacing, double D) { return kIsfSkin * std::pow(spacing / D, kIsfExponent); }
double isf_kf(double spacing, double D) { return kIsfFoot * std::pow(spacing / D, kIsfExponent); }

}
