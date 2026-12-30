#include "grain/geo/delaunay.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <string>

#include "grain/core.h"
#include "grain/geo/predicates.h"

namespace grain::geo {

namespace {

constexpr double kEnclosingScale = 20.0;
constexpr double kSmallInputAngle = 60.0;
constexpr double kShellRatioTolerance = 1e-3;

constexpr double kDegree = kPi / 180;

double dot(const Point2& o, const Point2& a, const Point2& b) {
  return (a.x - o.x) * (b.x - o.x) + (a.y - o.y) * (b.y - o.y);
}
double distance(const Point2& a, const Point2& b) { return std::hypot(b.x - a.x, b.y - a.y); }

Point2 circumcentre(const Point2& a, const Point2& b, const Point2& c) {
  const double bx = b.x - a.x, by = b.y - a.y, cx = c.x - a.x, cy = c.y - a.y;
  const double d = 2 * (bx * cy - by * cx);
  const double b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
  return {a.x + (cy * b2 - by * c2) / d, a.y + (bx * c2 - cx * b2) / d};
}

struct Triangle {
  std::array<int, 3> v{};
  std::array<int, 3> n{-1, -1, -1};
  std::array<bool, 3> constrained{};
  int cluster = -1;
  bool alive = true;
};

struct SegmentOrigin {
  int a = -1, b = -1;
};

struct Location {
  int tri = -1, edge = -1, vertex = -1;
};

struct Walk {
  Location location;
  int u = -1, v = -1;
};

class Mesher {
 public:
  Mesher(const DelaunayInput& input, const RefinementOptions& options) : input_(input), options_(options) {}

  DelaunayMesh run() {
    triangulate_vertices();
    for (std::size_t s = 0; s < input_.segments.size(); ++s) {
      current_segment_ = static_cast<int>(s);
      insert_segment(map_[static_cast<std::size_t>(input_.segments[s][0])], map_[static_cast<std::size_t>(input_.segments[s][1])]);
    }
    classify_regions();
    refine();
    return output();
  }

 private:
  const DelaunayInput& input_;
  const RefinementOptions& options_;
  std::vector<Point2> pts_;
  std::vector<bool> input_vertex_;
  std::vector<SegmentOrigin> origin_;
  std::vector<int> vertex_tri_;
  std::vector<int> map_;
  std::vector<Triangle> tri_;
  std::vector<std::array<int, 2>> encroach_stack_;
  std::map<std::pair<int, int>, int> piece_segment_;
  int current_segment_ = -1;
  int last_ = 0;
  int alive_count_ = 0;

  const Point2& P(int v) const { return pts_[static_cast<std::size_t>(v)]; }
  Triangle& T(int t) { return tri_[static_cast<std::size_t>(t)]; }
  const Triangle& T(int t) const { return tri_[static_cast<std::size_t>(t)]; }

  static int index_of(const Triangle& t, int v) {
    for (int k = 0; k < 3; ++k)
      if (t.v[static_cast<std::size_t>(k)] == v) return k;
    return -1;
  }
  static int neighbour_index(const Triangle& t, int u) {
    for (int k = 0; k < 3; ++k)
      if (t.n[static_cast<std::size_t>(k)] == u) return k;
    return -1;
  }
  static int vtx(const Triangle& t, int k) { return t.v[static_cast<std::size_t>((k % 3 + 3) % 3)]; }
  static int nbr(const Triangle& t, int k) { return t.n[static_cast<std::size_t>((k % 3 + 3) % 3)]; }
  static bool con(const Triangle& t, int k) { return t.constrained[static_cast<std::size_t>((k % 3 + 3) % 3)]; }

  void touch(int t) {
    for (int v : T(t).v) vertex_tri_[static_cast<std::size_t>(v)] = t;
  }
  void replace_neighbour(int nb, int old_t, int new_t) {
    if (nb < 0) return;
    const int k = neighbour_index(T(nb), old_t);
    T(nb).n[static_cast<std::size_t>(k)] = new_t;
  }
  int new_triangle(const std::array<int, 3>& v, const std::array<int, 3>& n, const std::array<bool, 3>& c, int cluster) {
    Triangle t;
    t.v = v, t.n = n, t.constrained = c, t.cluster = cluster;
    tri_.push_back(t);
    ++alive_count_;
    return static_cast<int>(tri_.size()) - 1;
  }
  int add_vertex(const Point2& p, bool is_input, SegmentOrigin origin = {}) {
    pts_.push_back(p);
    input_vertex_.push_back(is_input);
    origin_.push_back(origin);
    vertex_tri_.push_back(-1);
    return static_cast<int>(pts_.size()) - 1;
  }

  void flip(int t, int i) {
    const Triangle old = T(t);
    const int u = nbr(old, i);
    const Triangle oldu = T(u);
    const int k = neighbour_index(oldu, t);
    const int a = vtx(old, i), b = vtx(old, i + 1), c = vtx(old, i + 2), d = vtx(oldu, k);
    const int n_ca = nbr(old, i + 1), n_ab = nbr(old, i + 2), n_bd = nbr(oldu, k + 1), n_dc = nbr(oldu, k + 2);
    const bool c_ca = con(old, i + 1), c_ab = con(old, i + 2), c_bd = con(oldu, k + 1), c_dc = con(oldu, k + 2);
    T(t).v = {a, b, d}, T(t).n = {n_bd, u, n_ab}, T(t).constrained = {c_bd, false, c_ab};
    T(u).v = {a, d, c}, T(u).n = {n_dc, n_ca, t}, T(u).constrained = {c_dc, c_ca, false};
    replace_neighbour(n_bd, u, t);
    replace_neighbour(n_ca, t, u);
    touch(t), touch(u);
  }

  void legalize(std::vector<int> stack, int p) {
    while (!stack.empty()) {
      const int t = stack.back();
      stack.pop_back();
      const int i = index_of(T(t), p);
      if (i < 0) continue;
      const int u = nbr(T(t), i);
      if (u < 0 || con(T(t), i)) continue;
      const int d = vtx(T(u), neighbour_index(T(u), t));
      if (in_circle(P(T(t).v[0]), P(T(t).v[1]), P(T(t).v[2]), P(d)) > 0) {
        flip(t, i);
        stack.push_back(t);
        stack.push_back(u);
      }
    }
  }

  std::vector<int> insert_in_triangle(int t, int p) {
    const Triangle old = T(t);
    const int a = old.v[0], b = old.v[1], c = old.v[2];
    const int n_bc = old.n[0], n_ca = old.n[1], n_ab = old.n[2];
    const int t2 = new_triangle({b, c, p}, {-1, t, n_bc}, {false, false, old.constrained[0]}, old.cluster);
    const int t3 = new_triangle({c, a, p}, {t, t2, n_ca}, {false, false, old.constrained[1]}, old.cluster);
    T(t2).n[0] = t3;
    T(t).v = {a, b, p}, T(t).n = {t2, t3, n_ab}, T(t).constrained = {false, false, old.constrained[2]};
    replace_neighbour(n_bc, t, t2);
    replace_neighbour(n_ca, t, t3);
    touch(t), touch(t2), touch(t3);
    return {t, t2, t3};
  }

  std::vector<int> insert_on_edge(int t, int i, int p) {
    const Triangle old = T(t);
    const int u = nbr(old, i);
    const int a = vtx(old, i), b = vtx(old, i + 1), c = vtx(old, i + 2);
    const bool c_bc = con(old, i), c_ca = con(old, i + 1), c_ab = con(old, i + 2);
    const int n_ca = nbr(old, i + 1), n_ab = nbr(old, i + 2);
    const int t2 = new_triangle({a, p, c}, {-1, n_ca, t}, {c_bc, c_ca, false}, old.cluster);
    T(t).v = {a, b, p}, T(t).n = {-1, t2, n_ab}, T(t).constrained = {c_bc, false, c_ab};
    replace_neighbour(n_ca, t, t2);
    touch(t), touch(t2);
    if (u < 0) return {t, t2};
    const Triangle oldu = T(u);
    const int k = neighbour_index(oldu, t);
    const int d = vtx(oldu, k);
    const int n_bd = nbr(oldu, k + 1), n_dc = nbr(oldu, k + 2);
    const bool c_bd = con(oldu, k + 1), c_dc = con(oldu, k + 2);
    const int u2 = new_triangle({d, p, b}, {t, n_bd, u}, {c_bc, c_bd, false}, oldu.cluster);
    T(u).v = {d, c, p}, T(u).n = {t2, u2, n_dc}, T(u).constrained = {c_bc, false, c_dc};
    T(t).n[0] = u2;
    T(t2).n[0] = u;
    replace_neighbour(n_bd, u, u2);
    touch(u), touch(u2);
    return {t, t2, u, u2};
  }

  std::vector<int> triangles_around(int a) const {
    std::vector<int> out;
    const int t0 = vertex_tri_[static_cast<std::size_t>(a)];
    int t = t0, next = -1;
    do {
      out.push_back(t);
      next = nbr(T(t), index_of(T(t), a) + 1);
      t = next;
    } while (t >= 0 && t != t0);
    if (next < 0) {
      for (t = nbr(T(t0), index_of(T(t0), a) + 2); t >= 0; t = nbr(T(t), index_of(T(t), a) + 2))
        out.insert(out.begin(), t);
    }
    return out;
  }

  std::pair<int, int> find_edge(int a, int b) const {
    for (int t : triangles_around(a)) {
      const int k = index_of(T(t), b);
      if (k >= 0) return {t, 3 - k - index_of(T(t), a)};
    }
    return {-1, -1};
  }

  Location classify(int t, const Point2& p) const {
    const Triangle& tr = T(t);
    int zeros = 0, zero_edge = -1, other_zero = -1;
    for (int i = 0; i < 3; ++i) {
      const int o = orientation(P(vtx(tr, i + 1)), P(vtx(tr, i + 2)), p);
      if (o < 0) return {};
      if (o == 0) {
        other_zero = zero_edge;
        zero_edge = i;
        ++zeros;
      }
    }
    if (zeros == 0) return {t, -1, -1};
    if (zeros == 1) return {t, zero_edge, -1};
    return {t, -1, vtx(tr, 3 - zero_edge - other_zero)};
  }

  Location locate(const Point2& p) const {
    int t = last_;
    if (!T(t).alive) t = first_alive();
    const std::size_t limit = 4 * tri_.size() + 16;
    for (std::size_t step = 0; step < limit; ++step) {
      int moved = -1;
      for (int k0 = 0; k0 < 3 && moved < 0; ++k0) {
        const int i = (k0 + static_cast<int>(step)) % 3;
        if (orientation(P(vtx(T(t), i + 1)), P(vtx(T(t), i + 2)), p) < 0) moved = i;
      }
      if (moved < 0) return classify(t, p);
      t = nbr(T(t), moved);
      if (t < 0) return {};
    }
    for (std::size_t s = 0; s < tri_.size(); ++s)
      if (tri_[s].alive) {
        const Location l = classify(static_cast<int>(s), p);
        if (l.tri >= 0) return l;
      }
    return {};
  }

  int first_alive() const {
    for (std::size_t s = 0; s < tri_.size(); ++s)
      if (tri_[s].alive) return static_cast<int>(s);
    return -1;
  }

  bool insert_vertex(int p, const Location& at) {
    if (at.tri < 0 || at.vertex >= 0) return false;
    const std::vector<int> around = at.edge >= 0 ? insert_on_edge(at.tri, at.edge, p) : insert_in_triangle(at.tri, p);
    legalize(around, p);
    last_ = vertex_tri_[static_cast<std::size_t>(p)];
    return true;
  }

  void triangulate_vertices() {
    const auto& in = input_.vertices;
    double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
    for (const Point2& p : in) x0 = std::min(x0, p.x), x1 = std::max(x1, p.x), y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
    const Point2 centre{(x0 + x1) / 2, (y0 + y1) / 2};
    const double r = kEnclosingScale * std::max(std::hypot(x1 - x0, y1 - y0), 1.0);
    for (int k = 0; k < 3; ++k) {
      const double angle = kPi / 2 + 2 * kPi * k / 3;
      add_vertex({centre.x + r * std::cos(angle), centre.y + r * std::sin(angle)}, false);
    }
    new_triangle({0, 1, 2}, {-1, -1, -1}, {false, false, false}, -1);
    touch(0);
    for (const Point2& p : in) {
      const Location at = locate(p);
      if (at.vertex >= 0) {
        map_.push_back(at.vertex);
        continue;
      }
      const int v = add_vertex(p, true);
      insert_vertex(v, at);
      map_.push_back(v);
    }
  }

  std::vector<std::array<int, 2>> crossings(int a, int b, int& on_segment) const {
    std::vector<std::array<int, 2>> out;
    on_segment = -1;
    const Point2& A = P(a);
    const Point2& B = P(b);
    int t = -1, right = -1, left = -1;
    for (int s : triangles_around(a)) {
      const int k = index_of(T(s), a);
      const int c = vtx(T(s), k + 1), d = vtx(T(s), k + 2);
      for (int w : {c, d})
        if (orientation(A, B, P(w)) == 0 && dot(A, P(w), B) > 0) {
          on_segment = w;
          return out;
        }
      if (orientation(A, B, P(c)) < 0 && orientation(A, B, P(d)) > 0) {
        t = s, right = c, left = d;
        break;
      }
    }
    if (t < 0) throw Error("maillage : segment non retrouvé dans la triangulation (géométrie dégénérée)");
    out.push_back({right, left});
    for (;;) {
      const int w = 3 - index_of(T(t), right) - index_of(T(t), left);
      const int u = nbr(T(t), w);
      const int e = vtx(T(u), neighbour_index(T(u), t));
      if (e == b) return out;
      const int o = orientation(A, B, P(e));
      if (o == 0) {
        on_segment = e;
        return out;
      }
      if (o > 0) left = e;
      else right = e;
      out.push_back({right, left});
      t = u;
    }
  }

  bool edges_cross(int p, int q, int a, int b) const {
    return orientation(P(a), P(b), P(p)) * orientation(P(a), P(b), P(q)) < 0 &&
           orientation(P(p), P(q), P(a)) * orientation(P(p), P(q), P(b)) < 0;
  }

  void set_constrained(int a, int b) {
    piece_segment_[{std::min(a, b), std::max(a, b)}] = current_segment_;
    const auto [t, i] = find_edge(a, b);
    T(t).constrained[static_cast<std::size_t>(i)] = true;
    const int u = nbr(T(t), i);
    if (u >= 0) T(u).constrained[static_cast<std::size_t>(neighbour_index(T(u), t))] = true;
  }

  void recover(int a, int b, std::vector<std::array<int, 2>> crossing) {
    std::deque<std::array<int, 2>> queue(crossing.begin(), crossing.end());
    std::vector<std::array<int, 2>> fresh;
    std::size_t guard = 0;
    const std::size_t limit = 64 * (queue.size() + 1) * (queue.size() + 1);
    while (!queue.empty()) {
      if (++guard > limit) throw Error("maillage : insertion d'un segment impossible (géométrie dégénérée)");
      const std::array<int, 2> e = queue.front();
      queue.pop_front();
      const auto [t, i] = find_edge(e[0], e[1]);
      const int p = vtx(T(t), i);
      const int u = nbr(T(t), i);
      const int q = vtx(T(u), neighbour_index(T(u), t));
      if (orientation(P(p), P(q), P(e[0])) * orientation(P(p), P(q), P(e[1])) < 0) {
        flip(t, i);
        if (edges_cross(p, q, a, b)) queue.push_back({p, q});
        else fresh.push_back({p, q});
      } else {
        queue.push_back(e);
      }
    }
    for (bool changed = true; changed;) {
      changed = false;
      for (auto& e : fresh) {
        if ((e[0] == a && e[1] == b) || (e[0] == b && e[1] == a)) continue;
        const auto [t, i] = find_edge(e[0], e[1]);
        if (t < 0 || con(T(t), i)) continue;
        const int u = nbr(T(t), i);
        const int d = vtx(T(u), neighbour_index(T(u), t));
        if (in_circle(P(T(t).v[0]), P(T(t).v[1]), P(T(t).v[2]), P(d)) > 0) {
          const int p = vtx(T(t), i);
          flip(t, i);
          e = {p, d};
          changed = true;
        }
      }
    }
  }

  void insert_segment(int a0, int b0) {
    std::vector<std::array<int, 2>> pending{{a0, b0}};
    while (!pending.empty()) {
      const auto [a, b] = pending.back();
      pending.pop_back();
      if (a == b) continue;
      if (find_edge(a, b).first >= 0) {
        set_constrained(a, b);
        continue;
      }
      int on_segment = -1;
      const auto crossing = crossings(a, b, on_segment);
      if (on_segment >= 0) {
        pending.push_back({a, on_segment});
        pending.push_back({on_segment, b});
        continue;
      }
      recover(a, b, crossing);
      set_constrained(a, b);
    }
  }

  void classify_regions() {
    std::vector<int> region(tri_.size(), -1);
    for (std::size_t s = 0; s < tri_.size(); ++s) {
      if (region[s] >= 0) continue;
      const Triangle& t0 = tri_[s];
      const Point2 centroid{(P(t0.v[0]).x + P(t0.v[1]).x + P(t0.v[2]).x) / 3,
                            (P(t0.v[0]).y + P(t0.v[1]).y + P(t0.v[2]).y) / 3};
      const bool touches_enclosing = t0.v[0] < 3 || t0.v[1] < 3 || t0.v[2] < 3;
      const int cluster = touches_enclosing ? -1 : input_.region_of(centroid);
      std::vector<int> stack{static_cast<int>(s)};
      region[s] = 1;
      while (!stack.empty()) {
        const int t = stack.back();
        stack.pop_back();
        T(t).cluster = cluster;
        for (int k = 0; k < 3; ++k) {
          const int u = nbr(T(t), k);
          if (u >= 0 && !con(T(t), k) && region[static_cast<std::size_t>(u)] < 0) {
            region[static_cast<std::size_t>(u)] = 1;
            stack.push_back(u);
          }
        }
      }
    }
    for (Triangle& t : tri_)
      if (t.cluster < 0) {
        t.alive = false;
        --alive_count_;
      }
    for (Triangle& t : tri_)
      for (int& u : t.n)
        if (u >= 0 && !tri_[static_cast<std::size_t>(u)].alive) u = -1;
    std::fill(vertex_tri_.begin(), vertex_tri_.end(), -1);
    for (std::size_t s = 0; s < tri_.size(); ++s)
      if (tri_[s].alive) touch(static_cast<int>(s));
    last_ = first_alive();
  }

  bool encroached(int a, int b) const {
    const auto [t, i] = find_edge(a, b);
    if (t < 0) return false;
    if (dot(P(vtx(T(t), i)), P(a), P(b)) < 0) return true;
    const int u = nbr(T(t), i);
    return u >= 0 && dot(P(vtx(T(u), neighbour_index(T(u), t))), P(a), P(b)) < 0;
  }

  void check_size() const {
    if (options_.on_insert) options_.on_insert(alive_count_);
    if (alive_count_ > options_.max_elements)
      throw Error("maillage : plus de " + std::to_string(options_.max_elements) +
                  " éléments (max_elements) ; augmenter la limite ou choisir un maillage plus grossier");
  }

  void push_subsegments_around(int p) {
    for (int t : triangles_around(p)) {
      const int i = index_of(T(t), p);
      if (con(T(t), i)) encroach_stack_.push_back({vtx(T(t), i + 1), vtx(T(t), i + 2)});
    }
  }

  void split_subsegment(int a, int b) {
    const auto [t, i] = find_edge(a, b);
    if (t < 0 || !con(T(t), i)) return;
    const Point2& A = P(a);
    const Point2& B = P(b);
    const double L = distance(A, B);
    double s = 0.5;
    if (input_vertex_[static_cast<std::size_t>(a)] != input_vertex_[static_cast<std::size_t>(b)]) {
      double d = 1;
      while (d > 2 * L / 3) d /= 2;
      while (d < L / 3) d *= 2;
      s = input_vertex_[static_cast<std::size_t>(a)] ? d / L : 1 - d / L;
    }
    const SegmentOrigin origin = origin_of(a, b);
    Point2 x{A.x + s * (B.x - A.x), A.y + s * (B.y - A.y)};
    if (input_.place_on_segment) x = input_.place_on_segment(segment_of(a, b), x);
    const int p = add_vertex(x, false, origin);
    insert_vertex(p, {t, i, -1});
    encroach_stack_.push_back({a, p});
    encroach_stack_.push_back({p, b});
    push_subsegments_around(p);
    check_size();
  }

  SegmentOrigin origin_of(int a, int b) const {
    if (!input_vertex_[static_cast<std::size_t>(a)]) return origin_[static_cast<std::size_t>(a)];
    if (!input_vertex_[static_cast<std::size_t>(b)]) return origin_[static_cast<std::size_t>(b)];
    return {a, b};
  }
  int segment_of(int a, int b) const {
    const SegmentOrigin o = origin_of(a, b);
    return piece_segment_.at({std::min(o.a, o.b), std::max(o.a, o.b)});
  }

  void split_encroached() {
    while (!encroach_stack_.empty()) {
      const auto [a, b] = encroach_stack_.back();
      encroach_stack_.pop_back();
      if (encroached(a, b)) split_subsegment(a, b);
    }
  }

  struct Shape {
    double cos_min = 1;
    int shortest = 0;
    double longest = 0;
  };
  Shape shape(const Triangle& t) const {
    double l2[3];
    for (int k = 0; k < 3; ++k) {
      const Point2& p = P(vtx(t, k + 1));
      const Point2& q = P(vtx(t, k + 2));
      l2[k] = (p.x - q.x) * (p.x - q.x) + (p.y - q.y) * (p.y - q.y);
    }
    Shape s;
    s.shortest = static_cast<int>(std::min_element(l2, l2 + 3) - l2);
    const double a = l2[s.shortest], b = l2[(s.shortest + 1) % 3], c = l2[(s.shortest + 2) % 3];
    s.cos_min = (b + c - a) / (2 * std::sqrt(b * c));
    s.longest = std::sqrt(std::max({l2[0], l2[1], l2[2]}));
    return s;
  }

  bool limited_by_input_angle(int p, int q) const {
    if (input_vertex_[static_cast<std::size_t>(p)] || input_vertex_[static_cast<std::size_t>(q)]) return false;
    const SegmentOrigin s1 = origin_[static_cast<std::size_t>(p)], s2 = origin_[static_cast<std::size_t>(q)];
    if (s1.a < 0 || s2.a < 0) return false;
    int apex = -1, o1 = -1, o2 = -1;
    for (const auto& [x, y] : {std::pair{s1.a, s1.b}, std::pair{s1.b, s1.a}})
      for (const auto& [z, w] : {std::pair{s2.a, s2.b}, std::pair{s2.b, s2.a}})
        if (x == z && y != w) apex = x, o1 = y, o2 = w;
    if (apex < 0) return false;
    const Point2& Z = P(apex);
    const double cos_angle = dot(Z, P(o1), P(o2)) / (distance(Z, P(o1)) * distance(Z, P(o2)));
    if (cos_angle < std::cos(kSmallInputAngle * kDegree)) return false;
    const double dp = distance(Z, P(p)), dq = distance(Z, P(q));
    return std::fabs(dp - dq) <= kShellRatioTolerance * std::max(dp, dq);
  }

  bool bad(const Triangle& t) const {
    const Shape s = shape(t);
    const Point2 centroid{(P(t.v[0]).x + P(t.v[1]).x + P(t.v[2]).x) / 3, (P(t.v[0]).y + P(t.v[1]).y + P(t.v[2]).y) / 3};
    if (s.longest > options_.size(centroid, t.cluster)) return true;
    if (options_.min_angle <= 0 || s.cos_min <= std::cos(options_.min_angle * kDegree)) return false;
    return !limited_by_input_angle(vtx(t, s.shortest + 1), vtx(t, s.shortest + 2));
  }

  Walk walk_to(int t, const Point2& c) const {
    const Triangle& t0 = T(t);
    const Point2 s{(P(t0.v[0]).x + P(t0.v[1]).x + P(t0.v[2]).x) / 3, (P(t0.v[0]).y + P(t0.v[1]).y + P(t0.v[2]).y) / 3};
    const std::size_t limit = tri_.size() + 16;
    for (std::size_t step = 0; step < limit; ++step) {
      const Triangle& tr = T(t);
      int exit = -1;
      bool outside = false;
      for (int k = 0; k < 3; ++k) {
        const Point2& p = P(vtx(tr, k + 1));
        const Point2& q = P(vtx(tr, k + 2));
        if (orientation(p, q, c) >= 0) continue;
        outside = true;
        if (orientation(s, c, p) * orientation(s, c, q) <= 0) exit = k;
      }
      if (!outside) return {classify(t, c)};
      if (exit < 0)
        for (int k = 0; k < 3 && exit < 0; ++k)
          if (orientation(P(vtx(tr, k + 1)), P(vtx(tr, k + 2)), c) < 0) exit = k;
      if (con(tr, exit) || nbr(tr, exit) < 0) return {{}, vtx(tr, exit + 1), vtx(tr, exit + 2)};
      t = nbr(tr, exit);
    }
    return {};
  }

  bool split_triangle(int t) {
    const Triangle& tr = T(t);
    const Point2 c = circumcentre(P(tr.v[0]), P(tr.v[1]), P(tr.v[2]));
    const Walk w = walk_to(t, c);
    if (w.u >= 0) {
      split_subsegment(w.u, w.v);
      return true;
    }
    if (w.location.tri < 0 || w.location.vertex >= 0) return false;
    std::vector<int> cavity{w.location.tri}, seen{w.location.tri};
    std::vector<std::array<int, 2>> hit;
    for (std::size_t k = 0; k < cavity.size(); ++k) {
      const Triangle& ct = T(cavity[k]);
      for (int e = 0; e < 3; ++e) {
        const int a = vtx(ct, e + 1), b = vtx(ct, e + 2);
        const int u = nbr(ct, e);
        if (con(ct, e) || u < 0) {
          if (dot(c, P(a), P(b)) < 0) hit.push_back({a, b});
          continue;
        }
        if (std::find(seen.begin(), seen.end(), u) != seen.end()) continue;
        seen.push_back(u);
        const Triangle& ut = T(u);
        if (in_circle(P(ut.v[0]), P(ut.v[1]), P(ut.v[2]), c) > 0) cavity.push_back(u);
      }
    }
    if (!hit.empty()) {
      for (const auto& [a, b] : hit) split_subsegment(a, b);
      return true;
    }
    const int p = add_vertex(c, false);
    if (!insert_vertex(p, w.location)) {
      pts_.pop_back(), input_vertex_.pop_back(), origin_.pop_back(), vertex_tri_.pop_back();
      return false;
    }
    push_subsegments_around(p);
    check_size();
    return true;
  }

  void refine() {
    for (std::size_t s = 0; s < tri_.size(); ++s) {
      if (!tri_[s].alive) continue;
      for (int k = 0; k < 3; ++k)
        if (con(tri_[s], k)) encroach_stack_.push_back({vtx(tri_[s], k + 1), vtx(tri_[s], k + 2)});
    }
    split_encroached();
    for (bool progress = true; progress;) {
      progress = false;
      std::vector<int> queue;
      for (std::size_t s = 0; s < tri_.size(); ++s)
        if (tri_[s].alive && bad(tri_[s])) queue.push_back(static_cast<int>(s));
      for (int t : queue) {
        if (!T(t).alive || !bad(T(t)) || !split_triangle(t)) continue;
        progress = true;
        split_encroached();
      }
    }
  }

  DelaunayMesh output() const {
    DelaunayMesh m;
    std::vector<int> renumber(pts_.size(), -1);
    std::vector<bool> used(pts_.size(), false);
    for (const Triangle& t : tri_)
      if (t.alive)
        for (int v : t.v) used[static_cast<std::size_t>(v)] = true;
    for (std::size_t v = 0; v < pts_.size(); ++v)
      if (used[v]) {
        renumber[v] = static_cast<int>(m.vertices.size());
        m.vertices.push_back(pts_[v]);
      }
    for (const Triangle& t : tri_) {
      if (!t.alive) continue;
      m.triangles.push_back({renumber[static_cast<std::size_t>(t.v[0])], renumber[static_cast<std::size_t>(t.v[1])],
                             renumber[static_cast<std::size_t>(t.v[2])]});
      m.cluster.push_back(t.cluster);
      for (int k = 0; k < 3; ++k) {
        const int a = renumber[static_cast<std::size_t>(vtx(t, k + 1))], b = renumber[static_cast<std::size_t>(vtx(t, k + 2))];
        if (con(t, k) && (nbr(t, k) < 0 || a < b)) {
          m.subsegments.push_back({a, b});
          m.subsegment_segment.push_back(segment_of(vtx(t, k + 1), vtx(t, k + 2)));
        }
      }
    }
    return m;
  }
};

}

DelaunayMesh refined_delaunay(const DelaunayInput& input, const RefinementOptions& options) {
  return Mesher(input, options).run();
}

}
