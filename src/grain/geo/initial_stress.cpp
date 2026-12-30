#include "grain/geo/initial_stress.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kDegree = kPi / 180;

struct Crossing {
  double y_low = 0, y_high = 0;
  const SoilMaterial* material = nullptr;
  int element = -1;
};

Crossing vertical_crossing(const Point2& a, const Point2& b, const Point2& c, double px) {
  Crossing out{0, 0, nullptr};
  std::vector<double> ys;
  const Point2* corners[3] = {&a, &b, &c};
  for (int k = 0; k < 3; ++k) {
    const Point2& p = *corners[k];
    const Point2& q = *corners[(k + 1) % 3];
    if ((p.x - px) * (q.x - px) > 0) continue;
    if (p.x == q.x) {
      ys.push_back(p.y);
      ys.push_back(q.y);
    } else {
      const double t = (px - p.x) / (q.x - p.x);
      ys.push_back(p.y + t * (q.y - p.y));
    }
  }
  if (ys.size() < 2) return out;
  out.y_low = *std::min_element(ys.begin(), ys.end());
  out.y_high = *std::max_element(ys.begin(), ys.end());
  return out;
}

}

std::optional<double> phreatic_level_at(const PhreaticLevel& level, double x) {
  const std::vector<Point2>& pts = level.points;
  if (pts.empty()) return std::nullopt;
  if (x <= pts.front().x) return pts.front().y;
  if (x >= pts.back().x) return pts.back().y;
  for (std::size_t i = 1; i < pts.size(); ++i)
    if (x <= pts[i].x) {
      const double t = (x - pts[i - 1].x) / (pts[i].x - pts[i - 1].x);
      return pts[i - 1].y + t * (pts[i].y - pts[i - 1].y);
    }
  return pts.back().y;
}

double pore_pressure(const PhreaticLevel& level, double gamma_w, const Point2& p) {
  const std::optional<double> y = phreatic_level_at(level, p.x);
  return y ? gamma_w * std::max(0.0, *y - p.y) : 0.0;
}

double unit_weight(const SoilMaterial& m, const PoreWater& water, const Point2& p, int hint) {
  if (m.drainage == SoilMaterial::Drainage::NonPorous || water.dry()) return m.gamma_unsat;
  return water.saturated(p, hint) ? m.gamma_sat : m.gamma_unsat;
}

double overburden_total_stress(const Mesh& mesh, const std::vector<bool>& element_active,
                               const std::vector<const SoilMaterial*>& element_material, const PoreWater& water,
                               const Point2& p) {
  std::vector<Crossing> pieces;
  std::vector<double> cuts{p.y};
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    if (!element_active[e]) continue;
    const auto& n = mesh.elements[e];
    Crossing cr = vertical_crossing(mesh.nodes[static_cast<std::size_t>(n[0])], mesh.nodes[static_cast<std::size_t>(n[1])],
                                    mesh.nodes[static_cast<std::size_t>(n[2])], p.x);
    cr.y_low = std::max(cr.y_low, p.y);
    if (cr.y_high <= cr.y_low) continue;
    cr.material = element_material[e];
    cr.element = static_cast<int>(e);
    pieces.push_back(cr);
    cuts.push_back(cr.y_low);
    cuts.push_back(cr.y_high);
  }
  std::sort(cuts.begin(), cuts.end());
  double weight = 0, y_top = p.y;
  for (std::size_t i = 1; i < cuts.size(); ++i) {
    const double y0 = cuts[i - 1], y1 = cuts[i];
    if (y1 <= y0) continue;
    const double ym = 0.5 * (y0 + y1);
    const auto it = std::find_if(pieces.begin(), pieces.end(),
                                 [ym](const Crossing& c) { return c.y_low <= ym && ym <= c.y_high; });
    if (it == pieces.end()) continue;
    const std::optional<double> y_s = water.dry() ? std::nullopt : water.saturation_change(p.x, y0, y1, it->element);
    for (const auto& [a, b] : {std::pair{y0, y_s.value_or(y1)}, std::pair{y_s.value_or(y1), y1}}) {
      if (b <= a) continue;
      weight += unit_weight(*it->material, water, {p.x, 0.5 * (a + b)}, it->element) * (b - a);
    }
    y_top = std::max(y_top, y1);
  }
  if (!water.dry()) weight += water.pressure({p.x, y_top});
  return -weight;
}

double k0_coefficient(const SoilMaterial& m) {
  if (m.K0) return *m.K0;
  if (m.model == SoilMaterial::Model::HardeningSoil && m.hardening.K0_nc) return *m.hardening.K0_nc;
  if (m.model == SoilMaterial::Model::SoftSoil && m.soft_soil.K0_nc) return *m.soft_soil.K0_nc;
  if (m.model == SoilMaterial::Model::ModifiedCamClay) return 1 - critical_state_sine(m.modified_cam_clay.M);
  if (m.model == SoilMaterial::Model::Casm) return 1 - critical_state_sine(m.casm.law.M);
  if (m.model == SoilMaterial::Model::Barcelona) return 1 - critical_state_sine(m.barcelona.law.M);
  if (m.model == SoilMaterial::Model::SekiguchiOhta) return sekiguchi_ohta_parameters(m).K0_nc;
  if (m.model == SoilMaterial::Model::Pm4Sand) return 1 - std::sin(m.pm4sand.phi_cv);
  if (m.model == SoilMaterial::Model::Pm4Silt) return 1 - std::sin(m.pm4silt.phi_cv);
  if (m.model == SoilMaterial::Model::NorSand) return 1 - critical_state_sine(m.norsand.M_tc);
  if (m.model == SoilMaterial::Model::Ubc3dPlm) return 1 - std::sin(m.ubc3d.phi_cv);
  if (m.model == SoilMaterial::Model::SanisandMs) return 1 - critical_state_sine(m.sanisand_ms.M);
  if (m.model == SoilMaterial::Model::Hypoplastic) return 1 - std::sin(m.hypoplastic.phi_c);
  if (const auto a = anisotropic_elasticity(m)) return anisotropic_k0(*a);
  if (m.model == SoilMaterial::Model::HoekBrown) return m.nu / (1 - m.nu);
  if (is_concrete(m)) return m.concrete.nu / (1 - m.concrete.nu);
  if (m.model == SoilMaterial::Model::NgiAdp) return 1;
  if (is_user_defined(m)) throw Error("matériau « " + m.name + " » : K0 est à donner pour une loi de l'utilisateur");
  if (m.model != SoilMaterial::Model::LinearElastic) return 1 - std::sin(m.phi * kDegree);
  return m.nu / (1 - m.nu);
}

namespace {

struct Interval {
  double low, high;
  PlasticStatus high_status;
};

Interval admissible(const MohrCoulombParameters& p, double lo, double hi) {
  const double s = std::sin(p.phi), cc = 2 * p.c * std::cos(p.phi);
  const double active = ((1 - s) * lo + cc) / (1 + s);
  const double passive = ((1 + s) * hi - cc) / (1 - s);
  const double tension = mohr_coulomb_tension_limit(p);
  return {passive, std::min(active, tension), tension < active ? tension_status(p) : PlasticStatus::MohrCoulomb};
}

Interval admissible(const HoekBrownParameters& p, double lo, double hi) {
  return {hoek_brown_minor_limit(p, hi), hoek_brown_major_limit(p, lo), PlasticStatus::MohrCoulomb};
}

Interval below(const Interval& r, double limit, PlasticStatus cut) {
  return limit < r.high ? Interval{r.low, limit, cut} : r;
}
Interval both(const Interval& r, const Interval& s) { return below({std::max(r.low, s.low), r.high, r.high_status}, s.high, s.high_status); }

double bound(double s, const Interval& range, K0Stress& out) {
  if (s > range.high) {
    out.bounded = true;
    out.status = range.high_status;
    return range.high;
  }
  if (s < range.low) {
    out.bounded = true;
    out.status = PlasticStatus::MohrCoulomb;
    return range.low;
  }
  return s;
}

double preconsolidation_stress(const SoilMaterial& m, double sigma_v) {
  return m.POP > 0 ? sigma_v - m.POP : m.OCR * sigma_v;
}

}

ConsolidationHistory initial_consolidation(const SoilMaterial& m, double sigma_v_effective) {
  return {sigma_v_effective, preconsolidation_stress(m, sigma_v_effective)};
}

K0Stress k0_effective_stress(const SoilMaterial& m, const PointModel& pm, double sigma_v_effective) {
  K0Stress out;
  const double sv = sigma_v_effective;
  const bool strength_only = m.shansep && m.drainage == SoilMaterial::Drainage::UndrainedC;
  const double sp = strength_only ? sv : preconsolidation_stress(m, sv);
  out.sigma_p = sp;
  const auto anisotropy = anisotropic_elasticity(m);
  const double unloading = anisotropy ? anisotropic_k0(*anisotropy) : pm.nu / (1 - pm.nu);
  double sh = k0_coefficient(m) * sp - unloading * (sp - sv);
  if (pm.ngi_adp && !m.K0) sh = std::min(sv + 2 * pm.ngi_adp->tau_0, 0.0);
  double sz = m.K0_z ? *m.K0_z * sv : sh;
  if (pm.plastic && pm.jointed_rock) {
    const JointLateralRange r = jointed_rock_lateral_range(*pm.jointed_rock, sv);
    Interval range{r.low, r.high, r.opening};
    if (const std::optional<RockMatrix>& matrix = pm.jointed_rock->matrix) {
      const MohrCoulombParameters p{0, 0, matrix->c, matrix->phi, matrix->psi, 0};
      const double tension = matrix_tension_limit(*matrix);
      const PlasticStatus cut = matrix->tensile_strength ? PlasticStatus::TensionCutOff : PlasticStatus::Apex;
      sh = bound(sh, both(range, below(admissible(p, sv, sv), tension, cut)), out);
      sz = bound(sz, below(admissible(p, std::min(sh, sv), std::max(sh, sv)), tension, cut), out);
    } else {
      sh = bound(sh, range, out);
    }
  } else if (pm.plastic && pm.hoek_brown) {
    const HoekBrownParameters& p = *pm.hoek_brown;
    sh = bound(sh, admissible(p, sv, sv), out);
    sz = bound(sz, admissible(p, std::min(sh, sv), std::max(sh, sv)), out);
  } else if (pm.plastic && pm.ngi_adp) {
    const Stress4 s(sh, sv, sz, 0);
    out.sigma = ngi_adp_bounded(*pm.ngi_adp, s);
    if (ngi_adp_stress_level(*pm.ngi_adp, s) > 1) {
      out.bounded = true;
      out.status = PlasticStatus::MohrCoulomb;
    }
    return out;
  } else if (pm.plastic && !pm.user) {
    const MohrCoulombParameters& p = pm.strength;
    sh = bound(sh, admissible(p, sv, sv), out);
    sz = bound(sz, admissible(p, std::min(sh, sv), std::max(sh, sv)), out);
  }
  out.sigma << sh, sv, sz, 0;
  return out;
}

Stress4 k0nc_stress(const SoilMaterial& m, const PointModel& pm, double sigma_p) {
  double K0nc = 0;
  if (pm.soft_soil) K0nc = pm.soft_soil->K0_nc;
  else if (pm.hardening) K0nc = pm.hardening->K0_nc;
  else if (pm.barcelona) K0nc = 1 - critical_state_sine(pm.barcelona->p.M);
  else if (pm.cam_clay) K0nc = k0_coefficient(m);
  else if (pm.casm) K0nc = 1 - critical_state_sine(pm.casm->p.M);
  else if (pm.sekiguchi_ohta) K0nc = pm.sekiguchi_ohta->K0_nc;
  else return Stress4::Zero();
  Stress4 s;
  s << K0nc * sigma_p, sigma_p, K0nc * sigma_p, 0;
  return s;
}

HardeningState initial_history(const PointModel& pm, const Stress4& sigma, const Stress4& preconsolidation) {
  HardeningState k;
  if (pm.soft_soil) k.p_p = initial_cap_pressure(*pm.soft_soil, sigma, preconsolidation);
  if (pm.cam_clay) k.p_p = initial_cam_clay_pressure(*pm.cam_clay, sigma, preconsolidation);
  if (pm.casm) k.p_p = initial_casm_pressure(*pm.casm, sigma, preconsolidation);
  if (pm.sekiguchi_ohta) k.p_p = initial_sekiguchi_ohta_pressure(*pm.sekiguchi_ohta, sigma, preconsolidation);
  if (pm.ngi_adp) k.gamma_p = ngi_adp_plastic_strain(*pm.ngi_adp, sigma);
  if (pm.hardening) k = initial_hardening(*pm.hardening, sigma, preconsolidation);
  return k;
}

void change_material(const SoilMaterial& from, const SoilMaterial& to, double y, double p_w_from, double p_w_to,
                     PointState& point) {
  if (carries_pore_pressure(from) != carries_pore_pressure(to)) {
    point.sigma += (p_w_to - p_w_from) * Stress4(1, 1, 1, 0);
    point.p_excess = 0;
  }
  point.user = {};
  PointModelOptions at_point;
  at_point.start = &point;
  const PointModel pm = point_model(to, y, at_point);
  const Stress4 seen = k0nc_stress(to, pm, preconsolidation_stress(to, std::min(point.sigma(1), 0.0)));
  const HardeningState before = point.hardening;
  const UnsaturatedState unsaturated = point.barcelona;
  start_barcelona(pm, unsaturated.suction, seen, point);
  HardeningState k = pm.barcelona ? point.hardening : initial_history(pm, point.sigma, seen);
  if (from.model == to.model) {
    k.gamma_p = std::max(k.gamma_p, before.gamma_p);
    k.p_p = std::max(k.p_p, before.p_p);
    k.volumetric_strain = before.volumetric_strain;
    k.small_strain = before.small_strain;
    point.barcelona.s_0 = std::max(point.barcelona.s_0, unsaturated.s_0);
  }
  point.hardening = k;
  point.concrete = {};
  point.volumetric_strain = 0;
  point.creep_strain = 0;
  point.swelling = {};
  point.viscoelastic = {};
  point.pm4sand = {}, point.pm4silt = {}, point.norsand = {}, point.ubc3d = {}, point.hypoplastic = {}, point.sanisand_ms = {};
  point.D = elastic_tangent(pm, point);
}

}
