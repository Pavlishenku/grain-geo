#include "grain/geo/lab_test.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

#include "grain/core.h"
#include "grain/geo/initial_stress.h"
#include "grain/geo/soil_point.h"
#include "grain/geo/soil_validation.h"

namespace grain::geo {

namespace {

using Control = LabStage::Control;

constexpr int kMaxIterations = 60;
constexpr int kMaxLineSearch = 10;
constexpr double kTolerance = 1e-9, kLeastScale = 1e3;
constexpr double kSlowConvergence = 0.1;
constexpr double kSmallestIncrement = 1e-7;
constexpr double kRankTolerance = 1e-9;
constexpr double kInitialStressTolerance = 1e-6;
constexpr double kHoldGrowth = 1.3;

constexpr const char* kWho = "essai de laboratoire : ";

void require(bool ok, const std::string& msg) {
  if (!ok) throw Error(kWho + msg);
}

bool is_total(const SoilMaterial& m) { return m.drainage == SoilMaterial::Drainage::UndrainedC; }

Stress4 vector_of(const std::array<double, 4>& a) { return Stress4(a[0], a[1], a[2], a[3]); }
std::array<double, 4> array_of(const Stress4& v) { return {v(0), v(1), v(2), v(3)}; }
const Stress4 kUnit(1, 1, 1, 0);
constexpr int kAxial = 1;

double trace(const Stress4& v) { return v(0) + v(1) + v(2); }

struct Sample {
  PointState point;
  Strain4 strain = Strain4::Zero();
  double time = 0;
  double creep_length = 1;
};

class StageDriver {
 public:
  StageDriver(const LabTest& test, const LabStage& stage, const Sample& start, int& integrations)
      : stage_(stage), start_(start), total0_(start.point.sigma - start.point.p_excess * kUnit), integrations_(integrations) {
    PointModelOptions o;
    o.ignore_undrained = !stage.undrained;
    o.start = &start_.point;
    model_ = point_model(test.material, test.material.y_ref, o);
    constant_volume_ = stage.undrained && !is_total(test.material) && !generates_excess_pressure(test.material);
    for (int i = 0; i < 4; ++i)
      if (stage.control[static_cast<std::size_t>(i)] == Control::Stress) free_.push_back(i);
  }

  bool advance(const Sample& at, double s, double ds, Sample& out) const {
    const Stress4 increment = vector_of(stage_.increment);
    const Stress4 target = total0_ + (s + ds) * increment;
    const double dt = ds * stage_.duration;
    const double p_drained = start_.point.p_excess * std::max(1 - s - ds, 0.0);
    Trial t;
    for (int i = 0; i < 4; ++i)
      if (std::find(free_.begin(), free_.end(), i) == free_.end()) t.d_eps(i) = ds * increment(i);
    t.p = stage_.undrained ? at.point.p_excess : p_drained;
    const double scale = std::max({kLeastScale, target.cwiseAbs().maxCoeff(), at.point.sigma.cwiseAbs().maxCoeff()});
    t.suction = suction_at(s + ds);
    evaluate(at, target, dt, t);
    if (!free_.empty()) {
      Tangent4 D = elastic_tangent(model_, at.point);
      for (int i = 0; t.error > kTolerance * scale; ++i) {
        const Strain4 from = t.d_eps;
        const Stress4 sigma = total(t);
        const double error = t.error;
        if (i == kMaxIterations || !correct(at, target, dt, D, i == 0, t)) return false;
        const Strain4 step = t.d_eps - from;
        if (i > 0 && t.error > kSlowConvergence * error && step.squaredNorm() > 0)
          D += (total(t) - sigma - D * step) * step.transpose() / step.squaredNorm();
        else
          D = t.point.D;
      }
    }
    if (!t.point.sigma.allFinite()) return false;
    out.creep_length = creep_length(at.point, t.point, dt);
    out.point = t.point;
    out.strain = at.strain + t.d_eps;
    out.time = at.time + dt;
    return true;
  }

 private:
  double creep_length(const PointState& before, const PointState& after, double dt) const {
    const double largest = std::max({deviatoric_stress(before), deviatoric_stress(after), kLeastScale});
    return creep_step_length(std::max(creep_error(model_, before, after, dt) / (kCreepStepTolerance * largest),
                                      swelling_error_ratio(model_, before, after, dt)));
  }

  std::optional<PointSuction> suction_at(double s) const {
    if (!stage_.suction) return std::nullopt;
    const double from = start_.point.barcelona.suction.s;
    return PointSuction{from + s * (*stage_.suction - from), 0, 0};
  }

  struct Trial {
    Strain4 d_eps = Strain4::Zero();
    std::optional<PointSuction> suction;
    double p = 0;
    PointState point;
    Eigen::VectorXd residual;
    double error = 0;
  };

  void evaluate(const Sample& at, const Stress4& target, double dt, Trial& t) const {
    ++integrations_;
    t.point = update_point(model_, at.point, t.d_eps, dt, 1, t.suction ? &*t.suction : nullptr);
    if (stage_.undrained && !constant_volume_) t.p = t.point.p_excess;
    t.point.p_excess = t.p;
    const auto n = static_cast<Eigen::Index>(free_.size());
    t.residual.resize(n + (constant_volume_ ? 1 : 0));
    for (Eigen::Index a = 0; a < n; ++a) {
      const int i = free_[static_cast<std::size_t>(a)];
      t.residual(a) = target(i) - (t.point.sigma(i) - t.p * kUnit(i));
    }
    if (constant_volume_) t.residual(n) = -trace(t.d_eps) * stiffness(at);
    t.error = t.residual.size() > 0 ? t.residual.cwiseAbs().maxCoeff() : 0;
    if (!std::isfinite(t.error)) t.error = std::numeric_limits<double>::infinity();
  }

  Stress4 total(const Trial& t) const { return t.point.sigma - (constant_volume_ ? 0 : t.p) * kUnit; }

  double stiffness(const Sample& at) const { return elastic_tangent(model_, at.point).cwiseAbs().maxCoeff(); }

  bool correct(const Sample& at, const Stress4& target, double dt, const Tangent4& D, bool first, Trial& t) const {
    const auto n = static_cast<Eigen::Index>(free_.size());
    const Eigen::Index size = t.residual.size();
    const double E = stiffness(at);
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(size, size);
    for (Eigen::Index a = 0; a < n; ++a) {
      const int i = free_[static_cast<std::size_t>(a)];
      for (Eigen::Index b = 0; b < n; ++b) K(a, b) = D(i, free_[static_cast<std::size_t>(b)]);
      if (constant_volume_) K(a, n) = -E * kUnit(i), K(n, a) = E * kUnit(i);
    }
    Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> solver;
    solver.setThreshold(kRankTolerance);
    solver.compute(K);
    const Eigen::VectorXd x = solver.solve(t.residual);
    if (!x.allFinite()) return false;
    double length = 1;
    Trial whole;
    for (int k = 0; k < kMaxLineSearch; ++k, length /= 2) {
      Trial next = t;
      for (Eigen::Index a = 0; a < n; ++a) next.d_eps(free_[static_cast<std::size_t>(a)]) += length * x(a);
      if (constant_volume_) next.p += length * E * x(n);
      evaluate(at, target, dt, next);
      if (next.error < t.error) {
        t = next;
        return true;
      }
      if (k == 0) whole = next;
    }
    if (!first || !std::isfinite(whole.error)) return false;
    t = whole;
    return true;
  }

  const LabStage& stage_;
  const Sample start_;
  const Stress4 total0_;
  int& integrations_;
  PointModel model_;
  bool constant_volume_ = false;
  std::vector<int> free_;
};

LabPoint recorded(const SoilMaterial& m, const Sample& a, int stage) {
  LabPoint out;
  if (const UnsaturatedState& u = a.point.barcelona; u.started) {
    out.suction = u.suction.s, out.void_ratio = u.e;
    if (m.barcelona.law.suction_increase) out.largest_suction = u.s_0;
  }
  out.stage = stage;
  out.time = a.time;
  out.strain = array_of(a.strain);
  out.stress = array_of(a.point.sigma);
  out.p_excess = a.point.p_excess;
  out.status = a.point.status;
  out.preconsolidation = a.point.hardening.p_p;
  const auto deviator_norm2 = [](const Stress4& v, double shear) {
    const double m = trace(v) / 3;
    return (v(0) - m) * (v(0) - m) + (v(1) - m) * (v(1) - m) + (v(2) - m) * (v(2) - m) + 2 * shear * shear;
  };
  out.p = -trace(a.point.sigma) / 3;
  out.q = std::sqrt(1.5 * deviator_norm2(a.point.sigma, a.point.sigma(3)));
  out.volumetric_strain = trace(a.strain);
  out.deviatoric_strain = std::sqrt(2.0 / 3 * deviator_norm2(a.strain, a.strain(3) / 2));
  return out;
}

std::vector<double> stage_marks(const LabStage& stage) {
  std::vector<double> marks;
  double d = 1, sum = 0;
  for (int i = 0; i < stage.steps; ++i, d *= stage.growth) marks.push_back(sum += d);
  for (double& m : marks) m /= sum;
  marks.back() = 1;
  return marks;
}

void validate_stage(const LabTest& test, const LabStage& g, std::size_t i) {
  const std::string who = "étape " + std::to_string(i + 1) + (g.name.empty() ? "" : " (" + g.name + ")") + " : ";
  require(g.steps >= 1, who + "au moins un pas");
  require(g.growth > 0 && std::isfinite(g.growth), who + "raison des pas <= 0");
  require(g.duration >= 0 && std::isfinite(g.duration), who + "durée négative ou non finie");
  for (double v : g.increment) require(std::isfinite(v), who + "consigne non finie");
  using D = SoilMaterial::Drainage;
  require(!g.undrained || test.material.drainage != D::NonPorous, who + "un matériau non poreux n'a pas d'essai non drainé");
  require(g.undrained || !is_total(test.material),
          who + "un matériau non drainé C (paramètres totaux) n'a que des essais non drainés");
  const bool constant_volume = g.undrained && test.material.drainage == D::Drained;
  const bool normal_stress =
      g.control[0] == Control::Stress || g.control[1] == Control::Stress || g.control[2] == Control::Stress;
  require(!constant_volume || normal_stress,
          who + "à volume constant, une contrainte normale au moins doit être imposée");
  require(!g.suction || (is_barcelona(test.material) && std::isfinite(*g.suction) && *g.suction >= 0),
          who + "une succion imposée, positive ou nulle, demande le modèle de Barcelone");
  require(!g.undrained || !is_barcelona(test.material), who + "le modèle de Barcelone n'a que des essais drainés, à succion imposée");
  require(!plane_strain_only(test.material) ||
              (g.control[2] == Control::Strain && g.increment[2] == 0),
          who + the_sand_law(test.material) + " est formulé en déformations planes : la déformation zz reste nulle (pas d'essai triaxial)");
}

}

LabResult run_lab_test(const LabTest& test, const std::function<bool(double)>& progress) {
  const SoilMaterial& m = test.material;
  validate_soil_material(m, kWho + ("matériau (" + m.name + ")"));
  require_user_library(m, kWho + ("matériau (" + m.name + ")"));
  require(!test.stages.empty(), "aucune étape");
  for (std::size_t i = 0; i < test.stages.size(); ++i) validate_stage(test, test.stages[i], i);
  require(std::isfinite(test.initial_suction) && test.initial_suction >= 0 && (test.initial_suction == 0 || is_barcelona(m)),
          "une succion initiale, positive ou nulle, demande le modèle de Barcelone");
  require(test.preconsolidation >= 0 && std::isfinite(test.preconsolidation), "contrainte de préconsolidation négative");

  Sample sample;
  sample.point.sigma = vector_of(test.initial_stress);
  require(sample.point.sigma.allFinite(), "contrainte initiale non finie");
  sample.point.consolidation = consolidated({0, -test.preconsolidation}, sample.point.sigma(kAxial));
  PointModelOptions at_start;
  at_start.start = &sample.point;
  const PointModel pm = point_model(m, m.y_ref, at_start);
  const Stress4 seen = test.history == LabTest::History::Isotropic ? Stress4(-test.preconsolidation * kUnit)
                                                                   : k0nc_stress(m, pm, -test.preconsolidation);
  sample.point.hardening = initial_history(pm, sample.point.sigma, seen);
  start_barcelona(pm, {test.initial_suction, 0, 0}, seen, sample.point);
  const Stress4 returned = update_point(pm, sample.point, Strain4::Zero()).sigma;
  const double scale = std::max(kLeastScale, sample.point.sigma.cwiseAbs().maxCoeff());
  require((returned - sample.point.sigma).cwiseAbs().maxCoeff() <= kInitialStressTolerance * scale,
          "la contrainte initiale dépasse la résistance du matériau");

  std::size_t total = 0;
  for (const LabStage& g : test.stages) total += static_cast<std::size_t>(g.steps);
  LabResult out;
  out.points.push_back(recorded(test.material, sample, 0));
  for (std::size_t i = 0; i < test.stages.size(); ++i) {
    const LabStage& stage = test.stages[i];
    const StageDriver driver(test, stage, sample, out.integrations);
    double s = 0;
    for (const double mark : stage_marks(stage)) {
      double ds = mark - s;
      while (s < mark) {
        ds = std::min(ds, mark - s);
        Sample next;
        bool balanced = false;
        try {
          balanced = driver.advance(sample, s, ds, next);
        } catch (const UserModelStop& stop) {
          out.points.push_back(recorded(test.material, sample, static_cast<int>(i)));
          out.message = stop.what();
          return out;
        } catch (const Error&) {
          if (!is_user_defined(m)) throw;
        }
        if (balanced && next.creep_length < 1) {
          ds *= next.creep_length;
        } else if (balanced) {
          sample = next;
          s = mark - s - ds <= kSmallestIncrement * ds ? mark : s + ds;
          ds *= std::min(2.0, next.creep_length);
        } else if ((ds /= 2) < kSmallestIncrement) {
          out.points.push_back(recorded(test.material, sample, static_cast<int>(i)));
          out.message = "rupture de l'éprouvette à l'étape " + std::to_string(i + 1) +
                        (stage.name.empty() ? "" : " (" + stage.name + ")") + " : la contrainte imposée n'est plus équilibrée";
          return out;
        }
      }
      out.points.push_back(recorded(test.material, sample, static_cast<int>(i)));
      if (progress && !progress(static_cast<double>(out.points.size() - 1) / static_cast<double>(total))) {
        out.message = "essai interrompu";
        return out;
      }
    }
    if (!stage.undrained) sample.point.consolidation = consolidated(sample.point.consolidation, sample.point.sigma(kAxial));
  }
  out.completed = true;
  return out;
}

namespace {

constexpr int kShear = 3;

void require_positive(double v, const std::string& what) {
  require(v > 0 && std::isfinite(v), what + " doit être positive");
}

std::vector<LabStage> shearing(LabStage base, int i, double strain, double sign, const std::optional<LabCycles>& cycles) {
  const auto k = static_cast<std::size_t>(i);
  if (!cycles) {
    base.control[k] = Control::Strain;
    base.increment[k] = sign * strain;
    return {base};
  }
  require_positive(cycles->amplitude, "l'amplitude des cycles");
  require(cycles->count >= 1, "au moins un cycle");
  std::vector<LabStage> out;
  const auto add = [&](const std::string& name, double amount, int quarters) {
    LabStage g = base;
    g.name = name;
    g.control[k] = cycles->control;
    g.increment[k] = sign * amount * cycles->amplitude;
    g.duration = base.duration * quarters / 4;
    g.steps = base.steps * quarters;
    out.push_back(g);
  };
  for (int c = 1; c <= cycles->count; ++c) {
    const std::string name = "cycle " + std::to_string(c);
    if (c == 1) add(name, 1, 1); else add(name, 2, 2);
    add(name, -2, 2);
  }
  add("cycle " + std::to_string(cycles->count), 1, 1);
  return out;
}

double initial_k0(const SoilMaterial& m, const std::optional<double>& K0) {
  const double k = K0 ? *K0 : k0_coefficient(m);
  require_positive(k, "K0");
  return k;
}

}

LabTest triaxial_test(const SoilMaterial& m, const TriaxialTest& t) {
  require_positive(t.cell_pressure, "la pression de cellule");
  if (t.axial_pressure) require_positive(*t.axial_pressure, "la contrainte axiale initiale");
  LabTest out;
  out.material = m;
  const double r = -t.cell_pressure;
  out.initial_stress = {r, t.axial_pressure ? -*t.axial_pressure : r, r, 0};
  out.history = t.axial_pressure ? LabTest::History::K0 : LabTest::History::Isotropic;
  out.preconsolidation = t.preconsolidation;
  LabStage g;
  g.name = "cisaillement";
  g.control = {Control::Stress, Control::Strain, Control::Stress, Control::Strain};
  g.undrained = t.undrained;
  g.duration = t.duration;
  g.steps = t.steps;
  out.stages = shearing(g, kAxial, t.axial_strain, -1, t.cycles);
  return out;
}

LabTest oedometer_test(const SoilMaterial& m, const OedometerTest& t) {
  require_positive(t.initial_pressure, "la contrainte initiale");
  LabTest out;
  out.material = m;
  const double h = -initial_k0(m, t.K0) * t.initial_pressure;
  out.initial_stress = {h, -t.initial_pressure, h, 0};
  out.history = LabTest::History::K0;
  out.preconsolidation = t.preconsolidation;
  LabStage g;
  g.steps = t.steps;
  if (t.rate) {
    require_positive(*t.rate, "la vitesse de déformation");
    require_positive(t.axial_strain, "la déformation axiale");
    require(t.pressures.empty(), "un essai à vitesse constante n'a pas de paliers");
    g.name = "vitesse constante";
    g.increment[kAxial] = -t.axial_strain;
    g.duration = t.axial_strain / *t.rate;
    out.stages = {g};
    return out;
  }
  require(!t.pressures.empty(), "aucun palier de charge");
  require(t.loading_time >= 0 && t.load_duration >= 0, "durée de palier négative");
  g.control[kAxial] = Control::Stress;
  double before = t.initial_pressure;
  for (std::size_t i = 0; i < t.pressures.size(); ++i) {
    require_positive(t.pressures[i], "la contrainte d'un palier");
    LabStage load = g;
    load.name = "palier " + std::to_string(i + 1);
    load.increment[kAxial] = before - t.pressures[i];
    load.duration = t.loading_time;
    out.stages.push_back(load);
    if (t.load_duration > 0) {
      LabStage hold = g;
      hold.name = load.name + ", maintien";
      hold.duration = t.load_duration;
      hold.growth = kHoldGrowth;
      out.stages.push_back(hold);
    }
    before = t.pressures[i];
  }
  return out;
}

LabTest simple_shear_test(const SoilMaterial& m, const SimpleShearTest& t) {
  require_positive(t.vertical_pressure, "la contrainte verticale");
  LabTest out;
  out.material = m;
  const double h = -initial_k0(m, t.K0) * t.vertical_pressure;
  out.initial_stress = {h, -t.vertical_pressure, h, 0};
  out.history = LabTest::History::K0;
  out.preconsolidation = t.preconsolidation;
  LabStage g;
  g.name = "cisaillement";
  g.control = {Control::Strain, Control::Stress, Control::Strain, Control::Strain};
  g.undrained = t.undrained;
  g.duration = t.duration;
  g.steps = t.steps;
  out.stages = shearing(g, kShear, t.shear_strain, 1, t.cycles);
  return out;
}

}
