#include "grain/geo/reliability.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "grain/errors.h"

namespace grain::geo {

namespace {

struct Interrupted {};

void check(bool ok, const std::string& msg) { require(ok, "fiabilité : " + msg); }

class RandomStudy {
 public:
  RandomStudy(const Project& project, const RandomModel& random, const std::vector<FailureLimit>& limits, const StudyOptions& options)
      : random_(random), limits_(limits), options_(options), factor_(factor(random)), model_(project, parameters(random), criteria(limits)) {
    for (const FailureLimit& l : limits)
      check(std::isfinite(l.limit), "une limite finie est attendue pour « " + l.criterion.name + " »");
    if (options.on_progress)
      options_.on_progress = [this, ask = options.on_progress](int done, int total) { return !(stopped_ = !ask(done, total)); };
  }
  RandomStudy(const RandomStudy&) = delete;
  RandomStudy& operator=(const RandomStudy&) = delete;

  bool stopped() const { return stopped_; }

  const MatX& factor() const { return factor_; }

  std::vector<StudyRun> run(const MatX& z) const {
    std::vector<std::vector<double>> values;
    for (Eigen::Index i = 0; i < z.rows(); ++i) values.push_back(at(z.row(i)));
    return model_.run(values, options_);
  }
  std::vector<double> at(const VecX& z) const {
    std::vector<double> x;
    for (std::size_t j = 0; j < random_.variables.size(); ++j)
      x.push_back(from_normal(random_.variables[j].distribution, z[static_cast<Eigen::Index>(j)]));
    return x;
  }

  double margin(const StudyRun& r, std::size_t limit) const {
    const FailureLimit& l = limits_[limit];
    return l.side == FailureLimit::Side::Below ? r.values[limit] - l.limit : l.limit - r.values[limit];
  }
  enum class Outcome { Safe, Failure, Collapse, Excluded };
  Outcome outcome(const StudyRun& r, std::size_t limit) const {
    if (r.collapsed[limit]) return Outcome::Collapse;
    const double m = margin(r, limit);
    return !std::isfinite(m) ? Outcome::Excluded : m < 0 ? Outcome::Failure : Outcome::Safe;
  }

 private:
  static MatX factor(const RandomModel& random) {
    check(!random.variables.empty(), "au moins un paramètre aléatoire attendu");
    std::vector<Distribution> laws;
    for (const RandomVariable& v : random.variables) {
      validate_distribution(v.distribution, "fiabilité : paramètre « " + v.parameter.name + " »");
      laws.push_back(v.distribution);
    }
    return correlation_factor(laws, random.correlation);
  }
  static std::vector<StudyParameter> parameters(const RandomModel& random) {
    std::vector<StudyParameter> out;
    for (const RandomVariable& v : random.variables) out.push_back(v.parameter);
    return out;
  }
  static std::vector<StudyCriterion> criteria(const std::vector<FailureLimit>& limits) {
    std::vector<StudyCriterion> out;
    for (const FailureLimit& l : limits) out.push_back(l.criterion);
    return out;
  }

  const RandomModel& random_;
  const std::vector<FailureLimit>& limits_;
  StudyOptions options_;
  mutable bool stopped_ = false;
  MatX factor_;
  StudyModel model_;
};

using Outcome = RandomStudy::Outcome;

FormResult search(const RandomStudy& study, const DesignPointOptions& options) {
  const MatX& L = study.factor();
  bool median = true;
  const LimitStateFunction g = [&](const MatX& u) {
    const std::vector<StudyRun> runs = study.run(u * L.transpose());
    if (study.stopped() || static_cast<Eigen::Index>(runs.size()) < u.rows()) throw Interrupted{};
    check(!median || std::isfinite(study.margin(runs[0], 0)),
          "aucun résultat pour les valeurs médianes des paramètres : " + runs[0].message);
    median = false;
    std::vector<double> out;
    for (const StudyRun& r : runs) out.push_back(study.margin(r, 0));
    return out;
  };
  FormResult out;
  try {
    out.point = design_point(g, static_cast<int>(L.rows()), options);
  } catch (const Interrupted&) {
    out.interrupted = true;
    return out;
  }
  if (out.point.u.size() > 0) out.parameters = study.at(L * out.point.u);
  return out;
}

}

ReliabilityStudy sample_reliability(const Project& project, const RandomModel& random, const std::vector<FailureLimit>& limits,
                                    const SamplingOptions& sampling, const StudyOptions& options) {
  check(!limits.empty(), "au moins un critère de défaillance attendu");
  check(sampling.samples >= 2, "au moins deux tirages attendus");
  const RandomStudy study(project, random, limits, options);
  ReliabilityStudy out;
  out.runs = study.run(normal_draws(sampling.sampling, sampling.samples, study.factor(), sampling.seed));
  out.interrupted = out.runs.size() < static_cast<std::size_t>(sampling.samples);
  for (std::size_t l = 0; l < limits.size(); ++l) {
    ReliabilityEstimate e;
    std::vector<double> values;
    int failures = 0;
    for (const StudyRun& r : out.runs) {
      const Outcome o = study.outcome(r, l);
      failures += o == Outcome::Failure || o == Outcome::Collapse;
      e.collapsed += o == Outcome::Collapse;
      e.excluded += o == Outcome::Excluded;
      values.push_back(r.values[l]);
    }
    const int kept = static_cast<int>(out.runs.size()) - e.excluded;
    check(kept > 0 || out.interrupted,
          "aucun tirage n'a de résultat pour « " + limits[l].criterion.name + " » : " + (out.runs.empty() ? "" : out.runs[0].message));
    if (kept > 0) e.failure = failure_estimate(failures, kept);
    e.moments = moments(values);
    out.estimates.push_back(e);
  }
  return out;
}

FormResult first_order_reliability(const Project& project, const RandomModel& random, const FailureLimit& limit,
                                   const DesignPointOptions& options, const StudyOptions& study) {
  const std::vector<FailureLimit> limits{limit};
  return search(RandomStudy(project, random, limits, study), options);
}

ImportanceResult importance_sampling(const Project& project, const RandomModel& random, const FailureLimit& limit, int samples,
                                     std::uint64_t seed, const DesignPointOptions& options, const StudyOptions& study_options) {
  check(samples >= 2, "au moins deux tirages attendus");
  const std::vector<FailureLimit> limits{limit};
  const RandomStudy study(project, random, limits, study_options);
  ImportanceResult out;
  out.form = search(study, options);
  out.interrupted = out.form.interrupted;
  if (!out.form.point.converged) return out;
  const VecX& centre = out.form.point.u;
  const auto n = centre.size();
  const MatX w = normal_draws(Sampling::MonteCarlo, samples, MatX::Identity(n, n), seed);
  out.runs = study.run((w.rowwise() + centre.transpose()) * study.factor().transpose());
  out.interrupted = out.runs.size() < static_cast<std::size_t>(samples);
  std::vector<double> weights;
  for (std::size_t i = 0; i < out.runs.size(); ++i) {
    const Outcome o = study.outcome(out.runs[i], 0);
    out.collapsed += o == Outcome::Collapse;
    out.excluded += o == Outcome::Excluded;
    if (o == Outcome::Excluded) continue;
    const double weight = std::exp(-w.row(static_cast<Eigen::Index>(i)).dot(centre) - centre.squaredNorm() / 2);
    weights.push_back(o == Outcome::Safe ? 0 : weight);
  }
  check(!weights.empty() || out.interrupted, "aucun tirage n'a de résultat pour « " + limit.criterion.name + " »");
  const Moments m = moments(weights);
  out.failure.probability = m.mean;
  out.failure.beta = reliability_index(m.mean);
  out.failure.coefficient_of_variation =
      m.mean > 0 ? m.standard_deviation / (m.mean * std::sqrt(m.count)) : std::numeric_limits<double>::infinity();
  return out;
}

}
