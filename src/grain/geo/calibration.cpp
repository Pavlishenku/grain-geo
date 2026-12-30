#include "grain/geo/calibration.h"

#include <algorithm>
#include <cmath>
#include <map>

#include "grain/core.h"
#include "grain/parallel.h"

namespace grain::geo {

namespace {

constexpr double kSameAbscissa = 1e-6;

struct Reading {
  LabReading of;
  double at(const std::vector<LabPoint>& points, std::size_t i, std::size_t first, std::size_t last) const {
    const LabPoint& p = points[i];
    switch (of) {
      case LabReading::AxialStrain: return -p.strain[1];
      case LabReading::VolumetricStrain: return -p.volumetric_strain;
      case LabReading::DeviatoricStrain: return p.deviatoric_strain;
      case LabReading::ShearStrain: return p.strain[3];
      case LabReading::Deviator: return p.stress[0] - p.stress[1];
      case LabReading::MeanStress: return p.p;
      case LabReading::ShearStress: return p.stress[3];
      case LabReading::VerticalStress: return -p.stress[1];
      case LabReading::HorizontalStress: return -p.stress[0];
      case LabReading::ExcessPressure: return p.p_excess;
      case LabReading::Time: return p.time;
      case LabReading::Stage:
        return i == first ? p.stage + (first > 0 ? 1 : 0)
                          : p.stage + static_cast<double>(i - first) / static_cast<double>(last - first);
    }
    return 0;
  }
};

void validate(const std::vector<LabExperiment>& experiments) {
  if (experiments.empty()) throw Error("calage : aucun essai");
  for (const LabExperiment& e : experiments) {
    const std::string who = "calage : essai « " + e.name + " »";
    if (!e.test) throw Error(who + " : sans conditions d'essai");
    if (e.curves.empty()) throw Error(who + " : aucune courbe mesurée");
    for (const LabCurve& c : e.curves) {
      const std::string curve = who + ", courbe « " + c.name + " »";
      if (c.points.empty()) throw Error(curve + " : aucune mesure");
      if (c.x == c.y) throw Error(curve + " : la même grandeur en abscisse et en ordonnée");
      if (!(c.weight >= 0) || !std::isfinite(c.weight)) throw Error(curve + " : poids négatif");
      if (c.scale && !(*c.scale > 0 && std::isfinite(*c.scale))) throw Error(curve + " : échelle négative ou nulle");
      double largest = 0;
      for (const auto& [x, y] : c.points) {
        if (!std::isfinite(x) || !std::isfinite(y)) throw Error(curve + " : mesure non finie");
        largest = std::max(largest, std::fabs(y));
      }
      if (!c.scale && largest == 0) throw Error(curve + " : mesures toutes nulles, une échelle est à donner");
    }
  }
}

double scale_of(const LabCurve& c) {
  if (c.scale) return *c.scale;
  double largest = 0;
  for (const auto& [x, y] : c.points) largest = std::max(largest, std::fabs(y));
  return largest;
}

using Model = std::vector<std::vector<std::vector<double>>>;

std::optional<Model> model_of(const SoilMaterial& m, const std::vector<LabExperiment>& experiments) {
  Model out(experiments.size());
  std::vector<char> reached(experiments.size(), 1);
  parallel_for(experiments.size(), 0, [&](std::size_t e) {
    const LabResult result = run_lab_test(experiments[e].test(m));
    for (const LabCurve& c : experiments[e].curves) {
      auto values = read_lab_curve(result, c);
      if (!values) {
        reached[e] = 0;
        return;
      }
      out[e].push_back(std::move(*values));
    }
  });
  if (std::find(reached.begin(), reached.end(), 0) != reached.end()) return std::nullopt;
  return out;
}

Eigen::VectorXd residuals_of(const Model& model, const std::vector<LabExperiment>& experiments) {
  std::vector<double> r;
  for (std::size_t e = 0; e < experiments.size(); ++e)
    for (std::size_t k = 0; k < experiments[e].curves.size(); ++k) {
      const LabCurve& c = experiments[e].curves[k];
      const double factor = std::sqrt(c.weight) / scale_of(c);
      for (std::size_t j = 0; j < c.points.size(); ++j) r.push_back(factor * (model[e][k][j] - c.points[j].second));
    }
  return Eigen::Map<const Eigen::VectorXd>(r.data(), static_cast<Eigen::Index>(r.size()));
}

}

std::vector<std::pair<double, double>> lab_curve_path(const LabResult& result, const LabCurve& c) {
  std::vector<std::pair<double, double>> out;
  const std::vector<LabPoint>& points = result.points;
  const Reading x{c.x}, y{c.y};
  for (std::size_t first = 0; first + 1 < points.size();) {
    std::size_t last = first + 1;
    while (last + 1 < points.size() && points[last + 1].stage == points[first + 1].stage) ++last;
    if (!c.stage || points[last].stage == *c.stage)
      for (std::size_t i = out.empty() ? first : first + 1; i <= last; ++i)
        out.emplace_back(x.at(points, i, first, last), y.at(points, i, first, last));
    first = last;
  }
  return out;
}

std::optional<std::vector<double>> read_lab_curve(const LabResult& result, const LabCurve& curve) {
  const auto path = lab_curve_path(result, curve);
  if (path.empty()) {
    if (!result.completed) return std::nullopt;
    throw Error("calage : courbe « " + curve.name + " » : l'essai n'a pas l'étape lue");
  }
  const auto [least, most] = std::minmax_element(path.begin(), path.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  const double same = kSameAbscissa * (most->first - least->first);
  const double way = path.back().first >= path.front().first ? 1 : -1;
  double reached = path.front().first;
  for (const auto& [x, y] : path) {
    if (way * (x - reached) < -same)
      throw Error("calage : courbe « " + curve.name + " » : l'abscisse revient en arrière pendant l'essai (une seule étape, ou le rang des étapes en abscisse)");
    if (way * (x - reached) > 0) reached = x;
  }
  std::vector<double> out;
  for (const auto& [x, y] : curve.points) {
    const double before = way * (path.front().first - x), after = way * (x - reached);
    if (before > same || after > same) {
      if (after > same && !result.completed) return std::nullopt;
      throw Error("calage : courbe « " + curve.name + " » : une mesure est hors du domaine parcouru par l'essai");
    }
    const auto next = std::find_if(path.begin(), path.end(), [&](const auto& p) { return way * (p.first - x) > same; });
    const auto& [x0, y0] = *std::prev(next);
    if (next == path.end()) out.push_back(y0);
    else out.push_back(y0 + (x - x0) / (next->first - x0) * (next->second - y0));
  }
  return out;
}

SoilMaterial with_parameters(SoilMaterial base, const std::vector<SoilParameter>& parameters, const Eigen::VectorXd& x) {
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const double value = x[static_cast<Eigen::Index>(i)];
    set_soil_parameter(base, parameters[i].name, value);
    for (const auto& [name, ratio] : parameters[i].tied) set_soil_parameter(base, name, ratio * value);
  }
  return base;
}

LabCalibration calibrate_soil(const std::function<SoilMaterial(const Eigen::VectorXd&)>& material,
                              const std::vector<LabExperiment>& experiments,
                              const std::vector<BoundedParameter>& parameters, const LeastSquaresOptions& options) {
  validate(experiments);
  bool started = false;
  const Residuals residuals = [&](const Eigen::VectorXd& x) -> std::optional<Eigen::VectorXd> {
    if (!started) {
      started = true;
      const auto model = model_of(material(x), experiments);
      if (!model) throw Error("calage : avec les paramètres de départ, une éprouvette rompt avant la dernière mesure");
      return residuals_of(*model, experiments);
    }
    try {
      const auto model = model_of(material(x), experiments);
      return model ? std::optional(residuals_of(*model, experiments)) : std::nullopt;
    } catch (const Error&) {
      return std::nullopt;
    }
  };
  LabCalibration out;
  out.fit = fit_least_squares(residuals, parameters, options);
  out.model = *model_of(material(out.fit.x), experiments);
  return out;
}

}
