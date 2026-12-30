#include "grain/geo/parameter_study.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "grain/errors.h"

namespace grain::geo {

namespace {

constexpr double kNoValue = std::numeric_limits<double>::quiet_NaN();
constexpr double kRounding = 1e-12;

StudyModel model_of(const Project& project, const std::vector<ParameterRange>& ranges, const std::vector<StudyCriterion>& criteria) {
  std::vector<StudyParameter> parameters;
  for (const ParameterRange& r : ranges) {
    require(std::isfinite(r.lower) && std::isfinite(r.upper) && r.lower < r.upper,
            "étude : paramètre « " + r.parameter.name + " » : une borne inférieure plus petite que la borne supérieure est attendue");
    parameters.push_back(r.parameter);
  }
  return {project, std::move(parameters), criteria};
}

void rank(const std::vector<double>& change, double threshold, std::vector<double>& score, std::vector<int>& retained) {
  double sum = 0;
  for (const double d : change)
    if (std::isfinite(d)) sum += std::fabs(d);
  for (const double d : change) score.push_back(!std::isfinite(d) ? kNoValue : sum > 0 ? std::fabs(d) / sum : 0);
  std::vector<int> order(change.size());
  std::iota(order.begin(), order.end(), 0);
  const auto unknown = [&](int i) { return !std::isfinite(change[static_cast<std::size_t>(i)]); };
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    if (unknown(a) || unknown(b)) return unknown(a) && !unknown(b);
    return score[static_cast<std::size_t>(a)] > score[static_cast<std::size_t>(b)];
  });
  double reached = 0;
  for (const int i : order) {
    if (!unknown(i) && (sum == 0 || reached >= threshold - kRounding)) break;
    retained.push_back(i);
    if (!unknown(i)) reached += score[static_cast<std::size_t>(i)];
  }
}

void widen(double& lowest, double& highest, double value) {
  lowest = std::min(lowest, value), highest = std::max(highest, value);
}
void widen(std::vector<std::vector<double>>& lowest, std::vector<std::vector<double>>& highest,
           const std::vector<std::vector<double>>& value) {
  for (std::size_t e = 0; e < value.size(); ++e)
    for (std::size_t n = 0; n < value[e].size(); ++n) widen(lowest[e][n], highest[e][n], value[e][n]);
}
template <class Forces>
void widen(std::vector<Forces>& lowest, std::vector<Forces>& highest, const std::vector<Forces>& value) {
  for (std::size_t i = 0; i < value.size(); ++i) {
    widen(lowest[i].N, highest[i].N, value[i].N);
    widen(lowest[i].Q, highest[i].Q, value[i].Q);
    widen(lowest[i].M, highest[i].M, value[i].M);
  }
}

void add(VariationResult::PhaseEnvelope& e, const PhaseResult& r) {
  if (!r.completed) return;
  if (e.runs++ == 0) {
    e.lowest_displacement = e.highest_displacement = r.displacement;
    e.lowest = e.highest = r.structures;
    return;
  }
  for (std::size_t n = 0; n < r.displacement.size(); ++n) {
    widen(e.lowest_displacement[n].x, e.highest_displacement[n].x, r.displacement[n].x);
    widen(e.lowest_displacement[n].y, e.highest_displacement[n].y, r.displacement[n].y);
  }
  widen(e.lowest.plates, e.highest.plates, r.structures.plates);
  widen(e.lowest.geogrids, e.highest.geogrids, r.structures.geogrids);
  widen(e.lowest.embedded_beams, e.highest.embedded_beams, r.structures.embedded_beams);
  for (std::size_t a = 0; a < r.structures.anchor_forces.size(); ++a)
    widen(e.lowest.anchor_forces[a], e.highest.anchor_forces[a], r.structures.anchor_forces[a]);
}

VariationResult::Envelope envelope(const std::vector<StudyRun>& runs, std::size_t criterion) {
  VariationResult::Envelope e{kNoValue, kNoValue};
  for (std::size_t i = 0; i < runs.size(); ++i) {
    const double y = runs[i].values[criterion];
    if (!std::isfinite(y)) continue;
    if (e.lowest_run < 0 || y < e.lowest) e.lowest = y, e.lowest_run = static_cast<int>(i);
    if (e.highest_run < 0 || y > e.highest) e.highest = y, e.highest_run = static_cast<int>(i);
  }
  return e;
}

}

SensitivityResult sensitivity(const Project& project, const std::vector<ParameterRange>& ranges,
                              const std::vector<StudyCriterion>& criteria, double threshold, const StudyOptions& options) {
  require(threshold > 0 && threshold <= 1, "étude : un seuil entre 0 et 1 est attendu");
  const StudyModel model = model_of(project, ranges, criteria);
  const std::vector<double> reference = model.reference();
  std::vector<std::vector<double>> values{reference};
  for (std::size_t i = 0; i < ranges.size(); ++i)
    for (const double bound : {ranges[i].lower, ranges[i].upper}) {
      values.push_back(reference);
      values.back()[i] = bound;
    }
  std::vector<StudyRun> runs = model.run(values, options);
  SensitivityResult out;
  out.interrupted = runs.size() < values.size();
  if (out.interrupted) return out;
  require(!runs[0].refused, "étude : " + runs[0].message);
  out.reference = std::move(runs[0]);
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    out.lower.push_back(std::move(runs[2 * i + 1]));
    out.upper.push_back(std::move(runs[2 * i + 2]));
  }
  out.change.resize(criteria.size()), out.score.resize(criteria.size()), out.retained.resize(criteria.size());
  std::vector<bool> kept(ranges.size(), false);
  for (std::size_t c = 0; c < criteria.size(); ++c) {
    for (std::size_t i = 0; i < ranges.size(); ++i) out.change[c].push_back(out.upper[i].values[c] - out.lower[i].values[c]);
    rank(out.change[c], threshold, out.score[c], out.retained[c]);
    for (const int i : out.retained[c]) kept[static_cast<std::size_t>(i)] = true;
  }
  for (std::size_t i = 0; i < kept.size(); ++i)
    if (kept[i]) out.retained_for_any.push_back(static_cast<int>(i));
  return out;
}

VariationResult variation(const Project& project, const std::vector<ParameterRange>& ranges,
                          const std::vector<StudyCriterion>& criteria, const StudyOptions& options) {
  require(ranges.size() <= static_cast<std::size_t>(kMostVariedParameters),
          "étude : " + std::to_string(kMostVariedParameters) + " paramètres au plus pour toutes les combinaisons de leurs bornes");
  const StudyModel model = model_of(project, ranges, criteria);
  std::vector<std::vector<double>> values(std::size_t{1} << ranges.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    for (std::size_t j = 0; j < ranges.size(); ++j) values[i].push_back((i >> j) & 1 ? ranges[j].upper : ranges[j].lower);

  VariationResult out;
  for (const StudyCriterion& c : criteria)
    if (std::none_of(out.phases.begin(), out.phases.end(), [&](const auto& e) { return e.phase == c.phase; }))
      out.phases.emplace_back().phase = c.phase;
  out.runs = model.run(values, options, [&](std::size_t, const Results& results) {
    for (auto& e : out.phases) {
      e.curves.emplace_back();
      if (results.phases.empty()) continue;
      const PhaseResult& r = results.phases[static_cast<std::size_t>(model.phase_index(e.phase))];
      e.curves.back() = r.history;
      add(e, r);
    }
  });
  out.interrupted = out.runs.size() < values.size();
  if (!out.runs.empty() && std::all_of(out.runs.begin(), out.runs.end(), [](const StudyRun& r) { return r.refused; }))
    throw Error("étude : aucune combinaison n'est acceptée ; la première : " + out.runs[0].message);
  for (std::size_t c = 0; c < criteria.size(); ++c) out.criteria.push_back(envelope(out.runs, c));
  return out;
}

}
