#include "grain/geo/structure_validation.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"

namespace grain::geo {
namespace {

void require_valid(bool ok, const std::string& msg) {
  if (!ok) throw Error(msg);
}

bool positive(double v) { return v > 0 && std::isfinite(v); }

void require_expansion(double alpha, const std::string& who) {
  require_valid(alpha >= 0 && std::isfinite(alpha), who + " : coefficient de dilatation >= 0 [1/K]");
}

void validate_anchor_table(const AnchorMaterial& m, const std::string& who) {
  bool origin = false, increasing = true, finite = true;
  for (std::size_t k = 0; k < m.table.size(); ++k) {
    const auto& [dL, F] = m.table[k];
    finite = finite && std::isfinite(dL) && std::isfinite(F);
    origin = origin || (dL == 0 && F == 0);
    if (k > 0) increasing = increasing && dL > m.table[k - 1].first;
  }
  require_valid(finite && origin && increasing && m.table.size() >= 2,
                who + " : table F(ΔL) d'au moins deux points finis, ΔL strictement croissant, passant par (0, 0)");
  require_valid(m.F_max_t == kUnbounded && m.F_max_c == kUnbounded && !m.F_res_t && !m.F_res_c,
                who + " : une table F(ΔL) exclut F_max et F_res");
}

}

void validate_structure_material(const PlateMaterial& m, const std::string& who) {
  require_valid(positive(m.EA) && positive(m.EI), who + " : EA et EI > 0");
  require_valid(m.nu > -1 && m.nu < 0.5, who + " : coefficient de Poisson hors de ]-1, 0,5[");
  require_valid(m.w >= 0 && std::isfinite(m.w), who + " : poids w négatif");
  if (m.elastoplastic)
    require_valid(m.Np_c > 0 && m.Np_t > 0 && m.Mp > 0, who + " : limites N_p,c, N_p,t et M_p > 0");
  require_valid(!m.EA2 || positive(*m.EA2), who + " : EA_2 > 0");
  require_expansion(m.expansion, who);
  require_valid(!m.thermal_thickness || positive(*m.thermal_thickness), who + " : épaisseur thermique > 0 [m]");
}

void validate_structure_material(const GeogridMaterial& m, const std::string& who) {
  require_valid(positive(m.EA) && m.Np > 0, who + " : EA et N_p > 0");
  require_expansion(m.expansion, who);
}

void validate_structure_material(const AnchorMaterial& m, const std::string& who) {
  require_valid(positive(m.EA), who + " : EA > 0");
  require_expansion(m.expansion, who);
  require_valid(positive(m.spacing), who + " : espacement L_s > 0");
  require_valid(m.F_max_t > 0 && m.F_max_c > 0, who + " : forces maximales > 0");
  require_valid(!m.F_res_t || (*m.F_res_t > 0 && *m.F_res_t <= m.F_max_t), who + " : F_res,t hors de ]0, F_max,t]");
  require_valid(!m.F_res_c || (*m.F_res_c > 0 && *m.F_res_c <= m.F_max_c), who + " : F_res,c hors de ]0, F_max,c]");
  if (!m.table.empty()) validate_anchor_table(m, who);
}

namespace {

void validate_skin_table(const EmbeddedBeamMaterial& m, const std::string& who) {
  require_valid(m.T_max_table.size() >= 2, who + " : la table T_max(s) a au moins deux points");
  double largest = 0;
  for (std::size_t k = 0; k < m.T_max_table.size(); ++k) {
    const auto& [s, T] = m.T_max_table[k];
    require_valid(std::isfinite(s) && s >= 0 && std::isfinite(T) && T >= 0, who + " : distances et T_max de la table finis et >= 0");
    require_valid(k == 0 || s > m.T_max_table[k - 1].first, who + " : distances de la table T_max(s) croissantes");
    largest = std::max(largest, T);
  }
  require_valid(largest > 0, who + " : table T_max(s) nulle partout");
}

}

void validate_structure_material(const EmbeddedBeamMaterial& m, const std::string& who) {
  using Behaviour = EmbeddedBeamMaterial::Behaviour;
  using Skin = EmbeddedBeamMaterial::Skin;
  require_valid(positive(m.E) && positive(m.A) && (m.behaviour == Behaviour::Cable || positive(m.I)), who + " : E, A et I finis et > 0");
  require_valid(m.nu > -1 && m.nu < 0.5, who + " : coefficient de Poisson hors de ]-1, 0,5[");
  require_expansion(m.expansion, who);
  require_valid(m.gamma >= 0 && std::isfinite(m.gamma), who + " : poids volumique négatif");
  if (m.skin == Skin::Table) validate_skin_table(m, who);
  if (m.skin == Skin::SoilStrength) require_valid(m.R_inter > 0 && m.R_inter <= 1, who + " : R_inter hors de ]0, 1]");
  if (m.skin == Skin::Bond) {
    require_valid(m.c_bond >= 0 && std::isfinite(m.c_bond), who + " : adhérence c_b finie et >= 0");
    require_valid(m.phi_bond >= 0 && m.phi_bond < 90, who + " : angle de frottement φ_b hors de [0, 90°[");
    require_valid(m.c_bond > 0 || m.phi_bond > 0, who + " : adhérence c_b et angle φ_b nuls tous les deux");
  }
  require_valid(m.N_max_t > 0 && m.N_max_c > 0, who + " : efforts limites N_max,t et N_max,c > 0");
  require_valid(positive(m.D) && positive(m.spacing), who + " : diamètre D et espacement L_s finis et > 0");
  require_valid(m.T_max_head > 0 && m.T_max_foot > 0 && m.F_max > 0, who + " : T_max et F_max > 0");
  for (const auto& k : {m.R_S, m.R_N, m.K_F})
    require_valid(!k || positive(*k), who + " : raideurs d'interface R_S, R_N, K_F finies et > 0");
  if (m.behaviour != Behaviour::Pile)
    require_valid(m.F_max == kUnbounded && !m.K_F, who + " : un scellement ou un câble est sans pointe (F_max et K_F non donnés)");
}

}
