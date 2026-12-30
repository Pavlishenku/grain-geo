#pragma once
#include <optional>
#include <vector>

#include "grain/geo/mohr_coulomb.h"
#include "grain/geo/pore_water.h"
#include "grain/geo/project.h"
#include "grain/geo/soil_point.h"

namespace grain::geo {

std::optional<double> phreatic_level_at(const PhreaticLevel& level, double x);
double pore_pressure(const PhreaticLevel& level, double gamma_w, const Point2& p);
double unit_weight(const SoilMaterial& m, const PoreWater& water, const Point2& p, int hint = -1);

double overburden_total_stress(const Mesh& mesh, const std::vector<bool>& element_active,
                               const std::vector<const SoilMaterial*>& element_material, const PoreWater& water,
                               const Point2& p);

double k0_coefficient(const SoilMaterial& m);

struct K0Stress {
  Stress4 sigma;
  PlasticStatus status = PlasticStatus::Elastic;
  bool bounded = false;
  double sigma_p = 0;
};
ConsolidationHistory initial_consolidation(const SoilMaterial& m, double sigma_v_effective);
K0Stress k0_effective_stress(const SoilMaterial& m, const PointModel& pm, double sigma_v_effective);

Stress4 k0nc_stress(const SoilMaterial& m, const PointModel& pm, double sigma_p);
HardeningState initial_history(const PointModel& pm, const Stress4& sigma, const Stress4& preconsolidation);

void change_material(const SoilMaterial& from, const SoilMaterial& to, double y, double p_w_from, double p_w_to,
                     PointState& point);

}
