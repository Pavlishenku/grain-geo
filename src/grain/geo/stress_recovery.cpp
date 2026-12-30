#include "grain/geo/stress_recovery.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>

#include <Eigen/Dense>

#include "grain/core.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPointsPerTerm = 1.3;

int term_count(int degree) { return (degree + 1) * (degree + 2) / 2; }

struct Sample {
  Point2 x;
  double value = 0;
};

struct Polynomial {
  Point2 origin;
  double size = 1;
  int degree = 0;
  Eigen::VectorXd coefficients;

  Eigen::RowVectorXd terms(const Point2& p) const {
    Eigen::RowVectorXd t(term_count(degree));
    const double X = (p.x - origin.x) / size, Y = (p.y - origin.y) / size;
    Eigen::Index k = 0;
    for (int d = 0; d <= degree; ++d)
      for (int j = 0; j <= d; ++j) t(k++) = std::pow(X, d - j) * std::pow(Y, j);
    return t;
  }
  double at(const Point2& p) const { return terms(p) * coefficients; }
};

Polynomial fit(const std::vector<Sample>& samples, int degree) {
  Polynomial p;
  const double n = static_cast<double>(samples.size());
  for (const Sample& s : samples) p.origin.x += s.x.x / n, p.origin.y += s.x.y / n;
  p.size = 0;
  for (const Sample& s : samples) p.size = std::max(p.size, std::hypot(s.x.x - p.origin.x, s.x.y - p.origin.y));
  if (!(p.size > 0)) p.size = 1;
  Eigen::VectorXd values(static_cast<Eigen::Index>(samples.size()));
  for (std::size_t i = 0; i < samples.size(); ++i) values(static_cast<Eigen::Index>(i)) = samples[i].value;
  for (p.degree = degree;; --p.degree) {
    const Eigen::Index terms = term_count(p.degree);
    if (values.size() < terms) continue;
    Eigen::MatrixXd A(values.size(), terms);
    for (std::size_t i = 0; i < samples.size(); ++i) A.row(static_cast<Eigen::Index>(i)) = p.terms(samples[i].x);
    const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(A);
    if (qr.rank() < terms) continue;
    p.coefficients = qr.solve(values);
    return p;
  }
}

std::vector<std::vector<Sample>> samples_of(const Mesh& mesh, const PointValues& values) {
  const TriangleElement& el = triangle_element(mesh.element_type);
  std::vector<ShapeVector> N(el.stress_points.size());
  ShapeGradient dN;
  for (std::size_t q = 0; q < N.size(); ++q) triangle_shape(el, el.stress_points[q].xi, el.stress_points[q].eta, N[q], dN);
  std::vector<std::vector<Sample>> out(mesh.elements.size());
  if (values.size() > out.size()) throw Error("valeurs aux nœuds : une liste par élément du maillage attendue");
  for (std::size_t e = 0; e < values.size(); ++e) {
    if (!values[e].empty() && values[e].size() != N.size())
      throw Error("valeurs aux nœuds : " + std::to_string(N.size()) + " valeurs par élément attendues");
    for (std::size_t q = 0; q < values[e].size(); ++q) {
      if (!std::isfinite(values[e][q])) continue;
      Sample s{{0, 0}, values[e][q]};
      for (std::size_t i = 0; i < mesh.elements[e].size(); ++i) {
        const Point2& x = mesh.nodes[static_cast<std::size_t>(mesh.elements[e][i])];
        s.x.x += N[q](static_cast<Eigen::Index>(i)) * x.x, s.x.y += N[q](static_cast<Eigen::Index>(i)) * x.y;
      }
      out[e].push_back(s);
    }
  }
  return out;
}

ElementNodeValues extrapolated(const Mesh& mesh, const std::vector<std::vector<Sample>>& samples) {
  const int degree = mesh.element_type == ElementType::T6 ? 1 : 2;
  struct Mean {
    double sum = 0;
    int count = 0;
  };
  std::map<std::pair<int, int>, Mean> means;
  for (std::size_t e = 0; e < samples.size(); ++e) {
    if (samples[e].empty()) continue;
    const Polynomial p = fit(samples[e], degree);
    for (int n : mesh.elements[e]) {
      Mean& m = means[{mesh.element_cluster[e], n}];
      m.sum += p.at(mesh.nodes[static_cast<std::size_t>(n)]);
      ++m.count;
    }
  }
  ElementNodeValues out(mesh.elements.size());
  for (std::size_t e = 0; e < samples.size(); ++e)
    if (!samples[e].empty())
      for (int n : mesh.elements[e]) {
        const Mean& m = means.at({mesh.element_cluster[e], n});
        out[e].push_back(m.sum / m.count);
      }
  return out;
}

class Patches {
 public:
  Patches(const Mesh& mesh, const std::vector<std::vector<Sample>>& samples) : mesh_(mesh), samples_(samples) {
    for (std::size_t e = 0; e < samples.size(); ++e)
      if (!samples[e].empty())
        for (int corner = 0; corner < 3; ++corner) around_[key(e, corner)].push_back(static_cast<int>(e));
  }
  const Polynomial& at(std::size_t e, int corner) {
    const auto k = key(e, corner);
    const auto found = fitted_.find(k);
    return found != fitted_.end() ? found->second : fitted_.emplace(k, fitted(k)).first->second;
  }

 private:
  using Key = std::pair<int, int>;
  Key key(std::size_t e, int corner) const {
    return {mesh_.element_cluster[e], mesh_.elements[e][static_cast<std::size_t>(corner)]};
  }
  Polynomial fitted(const Key& k) const {
    const int degree = triangle_element(mesh_.element_type).order;
    std::set<int> patch(around_.at(k).begin(), around_.at(k).end());
    std::vector<Sample> points;
    for (;;) {
      points.clear();
      for (int e : patch)
        points.insert(points.end(), samples_[static_cast<std::size_t>(e)].begin(), samples_[static_cast<std::size_t>(e)].end());
      if (static_cast<double>(points.size()) >= kPointsPerTerm * term_count(degree)) break;
      std::set<int> wider = patch;
      for (int e : patch)
        for (int corner = 0; corner < 3; ++corner) {
          const auto& ring = around_.at(key(static_cast<std::size_t>(e), corner));
          wider.insert(ring.begin(), ring.end());
        }
      if (wider.size() == patch.size()) break;
      patch = std::move(wider);
    }
    return fit(points, degree);
  }

  const Mesh& mesh_;
  const std::vector<std::vector<Sample>>& samples_;
  std::map<Key, std::vector<int>> around_;
  std::map<Key, Polynomial> fitted_;
};

ElementNodeValues from_patches(const Mesh& mesh, const std::vector<std::vector<Sample>>& samples) {
  const TriangleElement& el = triangle_element(mesh.element_type);
  Patches patches(mesh, samples);
  ElementNodeValues out(mesh.elements.size());
  for (std::size_t e = 0; e < samples.size(); ++e) {
    if (samples[e].empty()) continue;
    for (std::size_t i = 0; i < mesh.elements[e].size(); ++i) {
      const Point2& x = mesh.nodes[static_cast<std::size_t>(mesh.elements[e][i])];
      double v = 0;
      for (int corner = 0; corner < 3; ++corner) {
        const int a = el.node_index[i][static_cast<std::size_t>(corner)];
        if (a > 0) v += patches.at(e, corner).at(x) * a / el.order;
      }
      out[e].push_back(v);
    }
  }
  return out;
}

}

ElementNodeValues recovered_values(const Mesh& mesh, const PointValues& values, Recovery recovery) {
  const auto samples = samples_of(mesh, values);
  return recovery == Recovery::Patch ? from_patches(mesh, samples) : extrapolated(mesh, samples);
}

std::vector<double> nodal_means(const Mesh& mesh, const ElementNodeValues& values) {
  std::map<std::pair<int, int>, double> given;
  for (std::size_t e = 0; e < values.size(); ++e)
    for (std::size_t i = 0; i < values[e].size(); ++i) given[{mesh.elements[e][i], mesh.element_cluster[e]}] = values[e][i];
  std::vector<double> sum(mesh.nodes.size(), 0), count(mesh.nodes.size(), 0);
  for (const auto& [key, v] : given) sum[static_cast<std::size_t>(key.first)] += v, ++count[static_cast<std::size_t>(key.first)];
  for (std::size_t n = 0; n < sum.size(); ++n) sum[n] = count[n] > 0 ? sum[n] / count[n] : kNaN;
  return sum;
}

}
