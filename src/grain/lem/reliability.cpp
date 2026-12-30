#include "grain/lem/reliability.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "grain/core.h"
#include "grain/errors.h"
#include "grain/lem/analysis.h"
#include "grain/parallel.h"
#include "grain/sampling.h"

namespace grain::lem {

namespace {

using Quantity = RandomParameter::Quantity;

constexpr int kBatch = 64;
constexpr double kLargestFriction = 89;
constexpr double kLargestPoreRatio = 0.999;

void check(bool ok, const std::string& msg) { require(ok, "fiabilité : " + msg); }

bool of_material(Quantity q) { return q != Quantity::PhreaticShift && q != Quantity::SeismicCoefficient; }

void check_parameter(const SlopeModel& model, const RandomParameter& p, std::size_t index) {
  const std::string who = "fiabilité : paramètre " + std::to_string(index + 1);
  validate_distribution(p.distribution, who);
  if (p.quantity == Quantity::PhreaticShift)
    require(!model.phreatic.points.empty(), who + " : le modèle n'a pas de niveau phréatique");
  if (!of_material(p.quantity)) return;
  require(p.material >= 0 && static_cast<std::size_t>(p.material) < model.materials.size(), who + " : matériau inconnu");
  const SlopeMaterial& m = model.materials[static_cast<std::size_t>(p.material)];
  if (p.quantity == Quantity::Cohesion || p.quantity == Quantity::Friction)
    require(m.strength == SlopeMaterial::Strength::MohrCoulomb,
            who + " : la résistance de « " + m.name + " » n'est pas de Mohr-Coulomb");
  if (p.quantity == Quantity::PoreRatio)
    require(m.pore_water == SlopeMaterial::PoreWater::Ratio, who + " : « " + m.name + " » n'a pas de coefficient r_u");
}

struct Bounds {
  double low = -std::numeric_limits<double>::infinity(), high = std::numeric_limits<double>::infinity();
};
Bounds bounds_of(Quantity q) {
  switch (q) {
    case Quantity::Cohesion: return {0, Bounds{}.high};
    case Quantity::Friction: return {0, kLargestFriction};
    case Quantity::UnitWeight: return {0, Bounds{}.high};
    case Quantity::PoreRatio: return {0, kLargestPoreRatio};
    case Quantity::PhreaticShift:
    case Quantity::SeismicCoefficient: break;
  }
  return {};
}

void apply(const RandomParameter& p, double value, SlopeModel& model) {
  SlopeMaterial* m = of_material(p.quantity) ? &model.materials[static_cast<std::size_t>(p.material)] : nullptr;
  switch (p.quantity) {
    case Quantity::Cohesion: m->c = value; break;
    case Quantity::Friction: m->phi = value; break;
    case Quantity::UnitWeight:
      m->gamma_sat += value - m->gamma_unsat;
      m->gamma_unsat = value;
      break;
    case Quantity::PoreRatio: m->r_u = value; break;
    case Quantity::PhreaticShift:
      for (Point2& q : model.phreatic.points) q.y += value;
      break;
    case Quantity::SeismicCoefficient: model.k_h = value; break;
  }
}

void summarise(ReliabilityResult& out) {
  out.failed = static_cast<int>(std::count_if(out.factors.begin(), out.factors.end(), [](double F) { return !std::isfinite(F); }));
  check(out.failed < static_cast<int>(out.factors.size()), "aucun tirage n'a de solution");
  const Moments m = moments(out.factors);
  out.mean = m.mean, out.standard_deviation = m.standard_deviation;
  const int below = static_cast<int>(std::count_if(out.factors.begin(), out.factors.end(), [](double F) { return F < 1; }));
  const FailureEstimate e = failure_estimate(below, m.count);
  out.failure_probability = e.probability, out.coefficient_of_variation = e.coefficient_of_variation, out.beta = e.beta;
}

}

ReliabilityResult reliability(const SlopeModel& model, const SlipSurface& surface,
                              const std::vector<RandomParameter>& parameters, const ReliabilityOptions& options) {
  check(!parameters.empty(), "au moins un paramètre aléatoire attendu");
  check(options.samples >= 2, "au moins deux tirages attendus");
  for (std::size_t i = 0; i < parameters.size(); ++i) check_parameter(model, parameters[i], i);
  std::vector<Distribution> laws;
  for (const RandomParameter& p : parameters) laws.push_back(p.distribution);
  const MatX L = correlation_factor(laws, options.correlation);
  check_options(options.analysis);
  { const PreparedSlope valid(model); }

  const MatX z = normal_draws(options.sampling, options.samples, L, options.seed);

  ReliabilityResult out;
  for (int from = 0; from < options.samples && !out.interrupted; from += kBatch) {
    const int n = std::min(kBatch, options.samples - from);
    for (int i = from; i < from + n; ++i) {
      std::vector<double>& x = out.samples.emplace_back();
      for (std::size_t j = 0; j < parameters.size(); ++j) {
        const double drawn = from_normal(parameters[j].distribution, z(i, static_cast<Eigen::Index>(j)));
        const Bounds b = bounds_of(parameters[j].quantity);
        x.push_back(std::clamp(drawn, b.low, b.high));
        if (x.back() != drawn) ++out.bounded;
      }
    }
    out.factors.resize(out.samples.size(), kNotComputed);
    parallel_for(static_cast<std::size_t>(n), options.threads, [&](std::size_t k) {
      const std::size_t i = static_cast<std::size_t>(from) + k;
      SlopeModel drawn = model;
      for (std::size_t j = 0; j < parameters.size(); ++j) apply(parameters[j], out.samples[i][j], drawn);
      try {
        out.factors[i] = analyse_prepared(PreparedSlope(drawn), surface, options.analysis).factor;
      } catch (const Error&) {
      }
    });
    if (options.on_progress && !options.on_progress(from + n, options.samples)) out.interrupted = from + n < options.samples;
  }
  summarise(out);
  return out;
}

}
