#include "grain/geo/predicates.h"

#include <cmath>
#include <vector>

namespace grain::geo {

namespace {

constexpr double kEpsilon = 0x1p-53;
constexpr double kOrientBound = (3.0 + 16.0 * kEpsilon) * kEpsilon;
constexpr double kInCircleBound = (10.0 + 96.0 * kEpsilon) * kEpsilon;

using Expansion = std::vector<double>;

void two_sum(double a, double b, double& x, double& y) {
  x = a + b;
  const double bv = x - a, av = x - bv;
  y = (a - av) + (b - bv);
}

Expansion difference(double a, double b) {
  double x = 0, y = 0;
  two_sum(a, -b, x, y);
  Expansion e;
  if (y != 0) e.push_back(y);
  if (x != 0) e.push_back(x);
  return e;
}

Expansion grow(const Expansion& e, double b) {
  Expansion h;
  double q = b;
  for (double c : e) {
    double sum = 0, err = 0;
    two_sum(q, c, sum, err);
    if (err != 0) h.push_back(err);
    q = sum;
  }
  if (q != 0) h.push_back(q);
  return h;
}

Expansion sum(const Expansion& e, const Expansion& f) {
  Expansion h = e;
  for (double c : f) h = grow(h, c);
  return h;
}

Expansion scale(const Expansion& e, double b) {
  Expansion h;
  if (e.empty() || b == 0) return h;
  auto push = [&h](double v) {
    if (v != 0) h.push_back(v);
  };
  double q = e[0] * b;
  push(std::fma(e[0], b, -q));
  for (std::size_t i = 1; i < e.size(); ++i) {
    const double p1 = e[i] * b, p0 = std::fma(e[i], b, -p1);
    double s = 0, err = 0;
    two_sum(q, p0, s, err);
    push(err);
    two_sum(p1, s, q, err);
    push(err);
  }
  push(q);
  return h;
}

Expansion product(const Expansion& e, const Expansion& f) {
  Expansion h;
  for (double c : f) h = sum(h, scale(e, c));
  return h;
}

Expansion negate(Expansion e) {
  for (double& c : e) c = -c;
  return e;
}

int sign_of(const Expansion& e) { return e.empty() ? 0 : (e.back() > 0 ? 1 : -1); }
int sign_of(double v) { return (v > 0) - (v < 0); }

int orientation_exact(const Point2& a, const Point2& b, const Point2& c) {
  const Expansion acx = difference(a.x, c.x), acy = difference(a.y, c.y);
  const Expansion bcx = difference(b.x, c.x), bcy = difference(b.y, c.y);
  return sign_of(sum(product(acx, bcy), negate(product(acy, bcx))));
}

int in_circle_exact(const Point2& a, const Point2& b, const Point2& c, const Point2& d) {
  const Expansion adx = difference(a.x, d.x), ady = difference(a.y, d.y);
  const Expansion bdx = difference(b.x, d.x), bdy = difference(b.y, d.y);
  const Expansion cdx = difference(c.x, d.x), cdy = difference(c.y, d.y);
  auto lift = [](const Expansion& x, const Expansion& y) { return sum(product(x, x), product(y, y)); };
  auto cross = [](const Expansion& x1, const Expansion& y1, const Expansion& x2, const Expansion& y2) {
    return sum(product(x1, y2), negate(product(y1, x2)));
  };
  const Expansion det = sum(sum(product(lift(adx, ady), cross(bdx, bdy, cdx, cdy)),
                                product(lift(bdx, bdy), cross(cdx, cdy, adx, ady))),
                            product(lift(cdx, cdy), cross(adx, ady, bdx, bdy)));
  return sign_of(det);
}

}

int orientation(const Point2& a, const Point2& b, const Point2& c) {
  const double left = (a.x - c.x) * (b.y - c.y), right = (a.y - c.y) * (b.x - c.x);
  const double det = left - right;
  const double bound = kOrientBound * (std::fabs(left) + std::fabs(right));
  if (det > bound || -det > bound) return sign_of(det);
  return orientation_exact(a, b, c);
}

int in_circle(const Point2& a, const Point2& b, const Point2& c, const Point2& d) {
  const double adx = a.x - d.x, ady = a.y - d.y, bdx = b.x - d.x, bdy = b.y - d.y, cdx = c.x - d.x, cdy = c.y - d.y;
  const double bdxcdy = bdx * cdy, cdxbdy = cdx * bdy, cdxady = cdx * ady, adxcdy = adx * cdy;
  const double adxbdy = adx * bdy, bdxady = bdx * ady;
  const double alift = adx * adx + ady * ady, blift = bdx * bdx + bdy * bdy, clift = cdx * cdx + cdy * cdy;
  const double det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);
  const double permanent = (std::fabs(bdxcdy) + std::fabs(cdxbdy)) * alift +
                           (std::fabs(cdxady) + std::fabs(adxcdy)) * blift +
                           (std::fabs(adxbdy) + std::fabs(bdxady)) * clift;
  const double bound = kInCircleBound * permanent;
  if (det > bound || -det > bound) return sign_of(det);
  return in_circle_exact(a, b, c, d);
}

}
