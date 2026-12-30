#include "grain/geo/monopile_modes.h"

#include <algorithm>
#include <cmath>

#include <Eigen/Eigenvalues>

#include "grain/geo/monopile_beam.h"

namespace grain::geo {

namespace {

constexpr int kMostElements = 200;
constexpr double kLeastMu = 1e-10;

void need(bool ok, const std::string& message) {
  if (!ok) throw Error("monopieu : " + message);
}

struct Tube {
  double D = 0, t = 0, E = 0, nu = 0;
};

void check(const WindTurbine& w) {
  need(w.density > 0, "la masse volumique doit être positive");
  need(w.tower.empty() || (w.E > 0 && w.nu >= 0 && w.nu < 0.5), "E de la tour doit être positif et nu compris dans [0 ; 0,5[");
  need(w.nacelle_mass >= 0 && w.nacelle_inertia >= 0 && w.nacelle_height >= 0,
       "la masse, l'inertie et la hauteur du centre de la nacelle doivent être positives ou nulles");
  for (const TowerSegment& s : w.tower)
    need(s.height > 0 && s.t > 0 && s.t < std::min(s.D_bottom, s.D_top) / 2,
         "chaque tronçon de la tour demande une hauteur, deux diamètres et une épaisseur positifs, l'épaisseur sous le rayon");
}

double tower_height(const WindTurbine& w) {
  double H = 0;
  for (const TowerSegment& s : w.tower) H += s.height;
  return H;
}

Tube tube_at(const MonopileModel& m, const WindTurbine& w, double z) {
  const double above = -m.pile.h - z;
  if (above <= 0 || w.tower.empty()) return {m.pile.D, wall_thickness(m.pile, z), m.pile.E, m.pile.nu};
  double bottom = 0;
  for (const TowerSegment& s : w.tower) {
    if (above <= bottom + s.height || &s == &w.tower.back()) {
      const double r = std::min((above - bottom) / s.height, 1.0);
      return {s.D_bottom + (s.D_top - s.D_bottom) * r, s.t, w.E, w.nu};
    }
    bottom += s.height;
  }
  return {};
}

}

std::vector<MonopileMode> monopile_modes(const MonopileModel& m, const WindTurbine& turbine, MonopileSupport support, int count) {
  validate(m), check(turbine);
  const bool clamped = support == MonopileSupport::ClampedAtGround;
  const double top = -m.pile.h - tower_height(turbine), bottom = clamped ? 0 : m.pile.L;
  need(top < bottom, "un encastrement au niveau du sol demande une partie hors sol");

  std::vector<double> stops{top, -m.pile.h, 0, bottom};
  double z = -m.pile.h;
  for (std::size_t i = 0; i + 1 < turbine.tower.size(); ++i) stops.push_back(z -= turbine.tower[i].height);
  for (const WallThickness& part : m.pile.wall) stops.push_back(part.top);
  for (const MonopileLayer& layer : m.layers) stops.push_back(layer.top);
  std::erase_if(stops, [&](double s) { return s < top || s > bottom; });
  std::sort(stops.begin(), stops.end());
  const double size = std::max(m.pile.L / m.elements, (bottom - top) / kMostElements);
  const BeamLine line = beam_line(stops, size);

  const int n = line.unknowns(), nodes = int(line.z.size());
  MatX K = MatX::Zero(n, n), M = MatX::Zero(n, n);
  const PileSize pile{m.pile.D, m.pile.L};
  for (int e = 0; e < line.elements(); ++e) {
    const double from = line.z[std::size_t(e)], l = line.z[std::size_t(e) + 1] - from;
    BeamMatrix k = BeamMatrix::Zero(), mass = BeamMatrix::Zero();
    for (const BeamGauss& g : beam_gauss()) {
      const double depth = from + g.x * l;
      const BeamShapes s = beam_shapes(g.x * l, l);
      const Tube tube = tube_at(m, turbine, depth);
      const TubeSection section = thin_tube(tube.D, tube.t);
      const double shear = m.pile.shear_factor * tube.E / (2 * (1 + tube.nu)) * section.A;
      k += g.w * l * (tube.E * section.I * s.dpsi * s.dpsi.transpose() + shear * s.gamma * s.gamma.transpose());
      mass += g.w * l * turbine.density * (section.A * s.v * s.v.transpose() + section.I * s.psi * s.psi.transpose());
      if (depth > 0) {
        const ShaftReaction r = shaft_reaction(m.layers[std::size_t(monopile_layer(m, depth))].curves, monopile_soil(m, depth), pile, 0, 0);
        k += g.w * l * (r.dp_dv * s.v * s.v.transpose() + r.dm_dpsi * s.psi * s.psi.transpose());
      }
    }
    const auto dofs = line.of(e);
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j) {
        K(dofs[std::size_t(i)], dofs[std::size_t(j)]) += k(i, j);
        M(dofs[std::size_t(i)], dofs[std::size_t(j)]) += mass(i, j);
      }
  }
  const double m_N = turbine.nacelle_mass, e_N = turbine.nacelle_height;
  M(0, 0) += m_N, M(0, 1) += m_N * e_N, M(1, 0) += m_N * e_N, M(1, 1) += turbine.nacelle_inertia + m_N * e_N * e_N;

  std::vector<int> free;
  const int base = 2 * (nodes - 1);
  for (int i = 0; i < n; ++i)
    if (!clamped || (i != base && i != base + 1)) free.push_back(i);
  if (!clamped) {
    const MonopileCurves& curves = m.layers[std::size_t(monopile_layer(m, monopile_base(m)))].curves;
    const BaseReaction r = base_reaction(curves, monopile_soil(m, monopile_base(m)), pile, 0, 0);
    K(base, base) += r.H.slope, K(base + 1, base + 1) += r.M.slope;
  }
  need(count >= 1 && count <= 2 * line.elements(), "le nombre de modes demandés doit être compris entre 1 et deux par élément");

  const MatX Kf = K(free, free), Mf = M(free, free);
  const Eigen::GeneralizedSelfAdjointEigenSolver<MatX> solver(Mf, Kf);
  need(solver.info() == Eigen::Success, "les modes propres n'ont pas été trouvés");
  std::vector<MonopileMode> out;
  for (int i = 0; i < count; ++i) {
    const int column = int(free.size()) - 1 - i;
    const double mu = solver.eigenvalues()[column];
    need(mu > kLeastMu * solver.eigenvalues()[int(free.size()) - 1],
         "les masses sont trop petites pour le nombre de modes demandés : demandez moins de modes");
    VecX phi = VecX::Zero(n);
    for (std::size_t k = 0; k < free.size(); ++k) phi[free[k]] = solver.eigenvectors()(int(k), column);
    double largest = 0;
    for (int k = 0; k < nodes; ++k)
      if (std::fabs(phi[2 * k]) > std::fabs(largest)) largest = phi[2 * k];
    MonopileMode mode;
    mode.frequency = 1 / (2 * kPi * std::sqrt(mu));
    mode.modal_mass = mu / (largest * largest);
    for (int k = 0; k < nodes; ++k) mode.shape.push_back({line.z[std::size_t(k)], phi[2 * k] / largest, phi[2 * k + 1] / largest});
    out.push_back(std::move(mode));
  }
  return out;
}

}
