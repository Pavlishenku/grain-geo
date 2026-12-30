#include "grain/design_point.h"

#include <algorithm>
#include <cmath>
#include <optional>

#include "grain/distributions.h"
#include "grain/errors.h"

namespace grain {

namespace {

constexpr double kMerit = 1;
constexpr int kHalvings = 6;
constexpr int kBlindSteps = 2;
constexpr double kAlignment = 0.05;

void check(bool ok, const std::string& msg) { require(ok, "fiabilité : " + msg); }

class Search {
 public:
  Search(const LimitStateFunction& g, int variables, const DesignPointOptions& options) : g_(g), n_(variables), options_(options) {}

  DesignPoint run() {
    u_ = VecX::Zero(n_);
    value_ = at(u_);
    check(std::isfinite(value_), "le calcul n'aboutit pas pour les valeurs médianes des paramètres");
    check(value_ > 0, "les valeurs médianes des paramètres sont déjà en défaillance");
    double previous = 0;
    int blind = 0;
    for (int k = 1; k <= options_.iterations; ++k) {
      out_.iterations = k;
      const std::optional<VecX> slope = gradient();
      if (!slope) return stop("un gradient n'a pas pu être calculé : le calcul n'aboutit pas autour du point");
      const double norm = slope->norm();
      if (norm == 0) return stop("les paramètres n'ont pas d'effet sur le critère autour du point");
      const VecX alpha = -*slope / norm;
      const double beta = alpha.dot(u_) + value_ / norm;
      keep(alpha, beta);
      const bool aligned = (u_ - alpha.dot(u_) * alpha).norm() <= kAlignment;
      if (aligned && std::fabs(beta - previous) <= options_.tolerance && std::fabs(value_) <= options_.tolerance * norm) {
        out_.converged = true;
        return out_;
      }
      previous = beta;
      const Step step = advance(beta * alpha, norm);
      if (step == Step::None) return stop("le pas vers l'état limite s'annule sans l'atteindre");
      blind = step == Step::Blind ? blind + 1 : 0;
      if (blind == kBlindSteps)
        return stop("le critère ne varie pas régulièrement d'un calcul à son voisin : réduisez la tolérance de l'équilibre des calculs");
    }
    return stop("nombre maximal d'itérations atteint");
  }

 private:
  enum class Step {
    Useful,
    Blind,
    None
  };

  double at(const VecX& u) {
    ++out_.evaluations;
    return g_(u.transpose())[0];
  }

  std::optional<VecX> gradient() {
    const double h = options_.difference;
    MatX rows(2 * n_, n_);
    for (int i = 0; i < n_; ++i) {
      rows.row(2 * i) = rows.row(2 * i + 1) = u_.transpose();
      rows(2 * i, i) += h, rows(2 * i + 1, i) -= h;
    }
    const std::vector<double> g = g_(rows);
    out_.evaluations += 2 * n_;
    VecX slope(n_);
    for (int i = 0; i < n_; ++i) {
      const double above = g[static_cast<std::size_t>(2 * i)], below = g[static_cast<std::size_t>(2 * i + 1)];
      const bool up = std::isfinite(above), down = std::isfinite(below);
      if (!up && !down) return std::nullopt;
      slope[i] = up && down ? (above - below) / (2 * h) : up ? (above - value_) / h : (value_ - below) / h;
    }
    return slope;
  }

  Step advance(const VecX& target, double slope) {
    const double c = (2 * std::max(u_.norm(), target.norm()) + kMerit) / slope;
    const auto merit = [&](const VecX& u, double g) { return u.squaredNorm() / 2 + c * std::fabs(g); };
    const double start = merit(u_, value_);
    double t = 1;
    for (int k = 0; k <= kHalvings; ++k, t /= 2) {
      const VecX u = u_ + t * (target - u_);
      const double g = at(u);
      if (!std::isfinite(g)) continue;
      const bool useful = merit(u, g) < start || (u - u_).norm() <= options_.tolerance;
      if (useful || k == kHalvings) {
        u_ = u, value_ = g;
        return useful ? Step::Useful : Step::Blind;
      }
    }
    return Step::None;
  }

  void keep(const VecX& alpha, double beta) {
    out_.alpha = alpha, out_.beta = beta, out_.u = beta * alpha;
    out_.failure_probability = normal_cdf(-beta);
  }
  DesignPoint stop(const std::string& why) {
    out_.message = why;
    return out_;
  }

  const LimitStateFunction& g_;
  int n_;
  const DesignPointOptions& options_;
  VecX u_;
  double value_ = 0;
  DesignPoint out_;
};

}

DesignPoint design_point(const LimitStateFunction& g, int variables, const DesignPointOptions& options) {
  check(variables > 0, "au moins un paramètre aléatoire attendu");
  check(options.iterations > 0, "au moins une itération attendue");
  check(options.tolerance > 0 && options.difference > 0, "une tolérance et un pas de différence strictement positifs sont attendus");
  return Search(g, variables, options).run();
}

}
