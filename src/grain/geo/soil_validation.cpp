#include "grain/geo/soil_validation.h"

#include <cmath>

#include "grain/core.h"
#include "grain/geo/soil_point.h"

namespace grain::geo {

namespace {

void require_valid(bool ok, const std::string& msg) {
  if (!ok) throw Error(msg);
}

const char* drainage_name(SoilMaterial::Drainage d) {
  switch (d) {
    case SoilMaterial::Drainage::Drained: return "drainé";
    case SoilMaterial::Drainage::UndrainedA: return "non drainé A";
    case SoilMaterial::Drainage::UndrainedB: return "non drainé B";
    case SoilMaterial::Drainage::UndrainedC: return "non drainé C";
    case SoilMaterial::Drainage::NonPorous: return "non poreux";
  }
  return "";
}

void validate_drainage(const SoilMaterial& m, const std::string& who) {
  using D = SoilMaterial::Drainage;
  const bool elastic = m.model == SoilMaterial::Model::LinearElastic;
  const bool hardening = m.model == SoilMaterial::Model::HardeningSoil;
  const bool effective_only = m.model == SoilMaterial::Model::SoftSoil ||
                              m.model == SoilMaterial::Model::ModifiedCamClay ||
                              m.model == SoilMaterial::Model::SekiguchiOhta || starts_from_stress_in_place(m) || is_casm(m) ||
                              m.model == SoilMaterial::Model::HoekBrown || m.model == SoilMaterial::Model::JointedRock ||
                              is_user_defined(m);
  require_valid(!effective_only || (m.drainage != D::UndrainedB && m.drainage != D::UndrainedC),
                who + " : le Soft Soil, le Cam-Clay modifié, le CASM, le Sekiguchi-Ohta, le PM4Sand, le PM4Silt, le NorSand, l'UBC3D-PLM, le SANISAND-MS, "
                      "la loi hypoplastique, le Hoek-Brown, la roche à joints et les lois de l'utilisateur n'admettent que "
                      "les drainages drainé, non drainé A et non poreux (résistance effective, 7.1)");
  require_valid(!is_barcelona(m) || m.drainage == D::Drained,
                who + " : le modèle de Barcelone n'admet que le drainage drainé (7.18) ; l'eau se calcule par une phase de "
                      "consolidation ou couplée");
  require_valid(!(elastic && m.drainage == D::UndrainedB),
                who + " : le drainage non drainé B (résistance s_u) demande un modèle élastoplastique");
  require_valid(!(hardening && m.drainage == D::UndrainedC),
                who + " : le Hardening Soil n'admet pas le drainage non drainé C (paramètres totaux, 7.1)");
  require_valid(!(elastic && m.anisotropy && m.drainage == D::UndrainedC),
                who + " : l'élasticité anisotrope n'admet pas le drainage non drainé C (paramètres totaux isotropes, 7.1)");
  require_valid(m.model != SoilMaterial::Model::NgiAdp || m.drainage == D::UndrainedC,
                who + " : le NGI-ADP n'admet que le drainage non drainé C (contraintes totales, 7.12)");
  const double nu = skeleton_poisson(m);
  require_valid(!m.skempton_B || m.drainage == D::UndrainedA || m.drainage == D::UndrainedB,
                who + " : le coefficient de Skempton B ne s'applique qu'aux drainages non drainés A et B");
  require_valid(!m.skempton_B || (*m.skempton_B > 0 && *m.skempton_B < 1),
                who + " : coefficient de Skempton B hors de ]0, 1[");
  if ((m.drainage == D::UndrainedA || m.drainage == D::UndrainedB) && !m.skempton_B)
    require_valid(m.nu_u > nu && m.nu_u < 0.5,
                  who + " : coefficient de Poisson non drainé nu_u hors de ]nu, 0,5[ (nu_ur pour le Hardening Soil et le Soft Soil)");
  if (m.drainage == D::UndrainedC) {
    require_valid(m.E_u > 0 || m.model == SoilMaterial::Model::NgiAdp, who + " : module non drainé E_u <= 0 (drainage non drainé C)");
    require_valid(m.nu_u > -1 && m.nu_u < 0.5, who + " : coefficient de Poisson non drainé nu_u hors de ]-1, 0,5[");
  }
  const bool tresca = m.drainage == D::UndrainedB || m.drainage == D::UndrainedC;
  if (!elastic && tresca && !m.shansep)
    require_valid(m.c > 0 || m.c_inc > 0, who + " : résistance non drainée s_u nulle (c = 0 et c_inc = 0, drainage " +
                                              drainage_name(m.drainage) + ")");
}

void validate_hardening_soil(const SoilMaterial& m, const std::string& who) {
  require_valid(m.E_inc == 0, who + " : le Hardening Soil n'admet pas E_inc (rigidité fonction de la contrainte)");
  require_valid(m.c_inc == 0 || m.drainage == SoilMaterial::Drainage::UndrainedB,
                who + " : le Hardening Soil n'admet c_inc qu'en non drainé B (s_u croissant avec la profondeur)");
  require_valid(!m.hardening.small_strain || m.hardening.small_strain->G0_ref > 0,
                who + " : HSsmall : le module G0_ref doit être strictement positif");
  try {
    (void)calibrated_hardening(hardening_parameters(m, m.y_ref));
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_soft_soil(const SoilMaterial& m, const std::string& who) {
  require_valid(m.E_inc == 0, who + " : le Soft Soil n'admet pas E_inc (rigidité fonction de la contrainte)");
  require_valid(m.c_inc == 0, who + " : le Soft Soil n'admet pas c_inc");
  require_valid(!m.soft_soil.creep || m.soft_soil.creep->mu_star > 0,
                who + " : Soft Soil Creep : l'indice de fluage modifié mu* doit être strictement positif");
  try {
    (void)calibrated_soft_soil(soft_soil_parameters(m, m.y_ref));
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_cam_clay(const SoilMaterial& m, const std::string& who) {
  require_valid(m.E_inc == 0, who + " : le Cam-Clay modifié n'admet pas E_inc (rigidité fonction de la contrainte)");
  require_valid(m.c_inc == 0, who + " : le Cam-Clay modifié n'admet pas c_inc");
  require_valid(m.modified_cam_clay.e0 > 0, who + " : l'indice des vides initial e0 du Cam-Clay modifié doit être positif");
  try {
    validate_modified_cam_clay(cam_clay_model(m).p);
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_casm_material(const SoilMaterial& m, const std::string& who) {
  require_valid(m.E_inc == 0 && m.c_inc == 0, who + " : le CASM n'admet ni E_inc ni c_inc");
  require_valid(m.casm.e_0 > 0, who + " : l'indice des vides initial e_0 du CASM doit être positif");
  require_valid(!m.casm.Gamma || *m.casm.Gamma > 1, who + " : la position Gamma de la ligne d'état critique du CASM (v à 1 kPa) doit dépasser 1");
  require_valid(!m.casm.Gamma || (m.OCR == 1 && m.POP == 0),
                who + " : CASM : la préconsolidation vient de Gamma et de e_0 ; ne pas donner aussi un OCR ou un POP");
  try {
    validate_casm(m.casm.law);
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_barcelona_material(const SoilMaterial& m, const std::string& who) {
  const SoilMaterial::Barcelona& b = m.barcelona;
  require_valid(m.E_inc == 0 && m.c_inc == 0, who + " : le modèle de Barcelone n'admet ni E_inc ni c_inc");
  require_valid(b.e_0 > 0, who + " : l'indice des vides initial e_0 du modèle de Barcelone doit être positif");
  require_valid(!b.p_0_star || *b.p_0_star > 0, who + " : la pression de préconsolidation saturée p_0* doit être positive");
  require_valid(b.law.nu >= 0 && b.law.nu < 0.5, who + " : nu du modèle de Barcelone hors de [0 ; 0,5[");
  try {
    validate_barcelona(b.law);
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_sekiguchi_ohta_material(const SoilMaterial& m, const std::string& who) {
  require_valid(m.E_inc == 0, who + " : le Sekiguchi-Ohta n'admet pas E_inc (rigidité fonction de la contrainte)");
  require_valid(m.c_inc == 0, who + " : le Sekiguchi-Ohta n'admet pas c_inc");
  require_valid(!m.sekiguchi_ohta.viscosity || m.sekiguchi_ohta.viscosity->alpha_star > 0,
                who + " : Sekiguchi-Ohta : le coefficient de compression secondaire alpha* doit être strictement positif");
  try {
    validate_sekiguchi_ohta(sekiguchi_ohta_parameters(m));
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_sand_law_material(const SoilMaterial& m, const std::string& who) {
  const std::string law = " : " + the_sand_law(m) + " n'admet ";
  require_valid(m.E_inc == 0, who + law + "pas E_inc (rigidité fonction de la contrainte)");
  require_valid(m.c_inc == 0, who + law + "pas c_inc");
  require_valid(m.OCR == 1 && m.POP == 0, who + law + "ni OCR ni POP (sa mémoire part de la contrainte en place)");
  try {
    if (m.model == SoilMaterial::Model::NorSand) validate_norsand(m.norsand);
    else if (m.model == SoilMaterial::Model::Pm4Silt) validate_pm4silt(m.pm4silt);
    else if (m.model == SoilMaterial::Model::Ubc3dPlm) validate_ubc3d(m.ubc3d);
    else if (m.model == SoilMaterial::Model::Hypoplastic) validate_hypoplastic(m.hypoplastic);
    else if (m.model == SoilMaterial::Model::SanisandMs) validate_sanisand_ms(m.sanisand_ms);
    else validate_pm4sand(m.pm4sand);
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_concrete_material(const SoilMaterial& m, const std::string& who) {
  using D = SoilMaterial::Drainage;
  require_valid(m.drainage == D::Drained || m.drainage == D::NonPorous,
                who + " : le béton n'admet que les drainages drainé et non poreux (7.17)");
  require_valid(m.E_inc == 0 && m.c_inc == 0, who + " : le béton n'admet ni E_inc ni c_inc");
  require_valid(m.OCR == 1 && m.POP == 0, who + " : le béton n'admet ni OCR ni POP");
  try {
    validate_concrete(m.concrete);
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_hoek_brown_material(const SoilMaterial& m, const std::string& who) {
  require_valid(m.E_inc == 0, who + " : le Hoek-Brown n'admet pas E_inc");
  require_valid(m.c_inc == 0, who + " : le Hoek-Brown n'admet pas c_inc");
  require_valid(!m.hoek_brown.softening || !(m.rock_creep || m.swelling || m.viscoelasticity),
                who + " : l'adoucissement du Hoek-Brown ne se combine ni avec le fluage, ni avec le gonflement, ni avec la viscoélasticité (7.21)");
  try {
    validate_hoek_brown(hoek_brown_parameters(m));
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_anisotropy(const SoilMaterial& m, const std::string& who) {
  require_valid(m.model == SoilMaterial::Model::LinearElastic,
                who + " : l'élasticité anisotrope ne s'applique qu'au modèle élastique linéaire");
  require_valid(m.E_inc == 0, who + " : l'élasticité anisotrope n'admet pas E_inc");
  try {
    validate_anisotropic_elasticity(*anisotropic_elasticity(m));
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_jointed_rock_material(const SoilMaterial& m, const std::string& who) {
  require_valid(m.E_inc == 0, who + " : la roche à joints n'admet pas E_inc");
  require_valid(m.c_inc == 0, who + " : la roche à joints n'admet pas c_inc");
  try {
    validate_jointed_rock(jointed_rock_parameters(m));
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_ngi_adp_material(const SoilMaterial& m, const std::string& who) {
  require_valid(m.E_inc == 0, who + " : le NGI-ADP n'admet pas E_inc (G_ur est proportionnel à s_u^A)");
  require_valid(m.shansep || (m.OCR == 1 && m.POP == 0),
                who + " : le NGI-ADP n'admet ni OCR ni POP (l'histoire du sol est dans ses résistances) sans SHANSEP");
  require_valid(m.shansep || m.c > 0, who + " : NGI-ADP : la résistance active s_u^A à la cote y_ref doit être strictement positive");
  try {
    validate_ngi_adp(ngi_adp_parameters(m, m.y_ref));
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_shansep_material(const SoilMaterial& m, const std::string& who) {
  using D = SoilMaterial::Drainage;
  const bool tresca = m.model == SoilMaterial::Model::MohrCoulomb &&
                      (m.drainage == D::UndrainedB || m.drainage == D::UndrainedC);
  require_valid(tresca || m.model == SoilMaterial::Model::NgiAdp,
                who + " : la résistance SHANSEP demande un Mohr-Coulomb en non drainé B ou C, ou un NGI-ADP");
  require_valid(m.c_inc == 0, who + " : la résistance SHANSEP n'admet pas c_inc (elle suit la contrainte de consolidation)");
  try {
    validate_shansep(*m.shansep);
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

void validate_rock_creep_material(const SoilMaterial& m, const std::string& who) {
  using Model = SoilMaterial::Model;
  using D = SoilMaterial::Drainage;
  require_valid(m.model == Model::MohrCoulomb || m.model == Model::HoekBrown || (m.model == Model::LinearElastic && !m.anisotropy),
                who + " : le fluage des roches s'ajoute à l'élasticité linéaire isotrope, au Mohr-Coulomb ou au Hoek-Brown (7.19)");
  require_valid(m.drainage != D::UndrainedB && m.drainage != D::UndrainedC,
                who + " : le fluage des roches n'admet que les drainages drainé, non drainé A et non poreux (7.19)");
  try {
    validate_rock_creep(*m.rock_creep);
  } catch (const Error& e) {
    throw Error(who + " : " + e.what());
  }
}

void validate_swelling_material(const SoilMaterial& m, const std::string& who) {
  using Model = SoilMaterial::Model;
  using D = SoilMaterial::Drainage;
  require_valid(m.model == Model::MohrCoulomb || m.model == Model::HoekBrown || (m.model == Model::LinearElastic && !m.anisotropy),
                who + " : le gonflement s'ajoute à l'élasticité linéaire isotrope, au Mohr-Coulomb ou au Hoek-Brown (7.21)");
  require_valid(m.drainage != D::UndrainedB && m.drainage != D::UndrainedC,
                who + " : le gonflement n'admet que les drainages drainé, non drainé A et non poreux (7.21)");
  require_valid(!m.rock_creep, who + " : le gonflement et le fluage d'une même roche ne se combinent pas");
  try {
    validate_swelling(*m.swelling);
  } catch (const Error& e) {
    throw Error(who + " : " + e.what());
  }
}

void validate_viscoelastic_material(const SoilMaterial& m, const std::string& who) {
  using Model = SoilMaterial::Model;
  using D = SoilMaterial::Drainage;
  require_valid(m.model == Model::MohrCoulomb || m.model == Model::HoekBrown || (m.model == Model::LinearElastic && !m.anisotropy),
                who + " : la viscoélasticité s'ajoute à l'élasticité linéaire isotrope, au Mohr-Coulomb ou au Hoek-Brown (7.21)");
  require_valid(m.drainage != D::UndrainedB && m.drainage != D::UndrainedC,
                who + " : la viscoélasticité n'admet que les drainages drainé, non drainé A et non poreux (7.21)");
  require_valid(!m.rock_creep && !m.swelling,
                who + " : la viscoélasticité d'une roche ne se combine ni avec son fluage ni avec son gonflement");
  try {
    validate_viscoelasticity(*m.viscoelasticity);
  } catch (const Error& e) {
    throw Error(who + " : " + e.what());
  }
}

void validate_user_material(const SoilMaterial& m, const std::string& who) {
  require_valid(m.E_inc == 0 && m.c_inc == 0, who + " : une loi de l'utilisateur n'admet ni E_inc ni c_inc");
  for (const double p : m.user.parameters)
    require_valid(std::isfinite(p), who + " : paramètre non fini de la loi de l'utilisateur");
  require_valid(m.user.number >= 1, who + " : le numéro du modèle de la bibliothèque commence à 1");
}

}

void validate_soil_material(const SoilMaterial& m, const std::string& who) {
  require_valid(m.E > 0, who + " : module E <= 0");
  require_valid(m.nu > -1 && m.nu < 0.5, who + " : coefficient de Poisson hors de ]-1, 0,5[");
  require_valid(m.gamma_unsat >= 0 && m.gamma_sat >= 0, who + " : poids volumique négatif");
  require_valid(m.c >= 0, who + " : cohésion négative");
  require_valid(m.c_inc >= 0, who + " : accroissement de cohésion c_inc négatif");
  require_valid(m.E_inc >= 0 && std::isfinite(m.E_inc), who + " : accroissement de module E_inc négatif");
  require_valid(m.phi >= 0 && m.phi < 90, who + " : angle de frottement hors de [0, 90[ degrés");
  require_valid(m.psi >= 0 && m.psi <= m.phi, who + " : angle de dilatance hors de [0, phi]");
  require_valid(m.tensile_strength >= 0, who + " : résistance en traction négative");
  require_valid(!m.K0 || *m.K0 > 0, who + " : K0 <= 0");
  require_valid(std::isfinite(m.k_x) && std::isfinite(m.k_y) && m.k_x >= 0 && m.k_y >= 0,
                who + " : perméabilité k_x ou k_y négative ou non finie");
  require_valid(!m.c_k || (std::isfinite(*m.c_k) && *m.c_k > 0),
                who + " : l'indice de variation de la perméabilité c_k doit être strictement positif");
  require_valid(!m.K0_z || *m.K0_z > 0, who + " : K0_z <= 0");
  require_valid(m.OCR >= 1, who + " : OCR < 1");
  require_valid(m.POP >= 0, who + " : POP négatif");
  require_valid(m.OCR == 1 || m.POP == 0, who + " : OCR et POP donnés ensemble");
  const bool tresca = m.drainage == SoilMaterial::Drainage::UndrainedB || m.drainage == SoilMaterial::Drainage::UndrainedC;
  require_valid(m.model == SoilMaterial::Model::LinearElastic || m.model == SoilMaterial::Model::ModifiedCamClay ||
                    m.model == SoilMaterial::Model::SekiguchiOhta || starts_from_stress_in_place(m) ||
                    m.model == SoilMaterial::Model::HoekBrown || m.model == SoilMaterial::Model::JointedRock || is_concrete(m) ||
                    is_barcelona(m) || is_casm(m) || is_user_defined(m) || tresca ||
                    m.c > 0 || m.phi > 0 || m.c_inc > 0,
                who + " : Mohr-Coulomb sans cohésion ni frottement");
  if (m.shansep) validate_shansep_material(m, who);
  if (m.rock_creep) validate_rock_creep_material(m, who);
  if (m.swelling) validate_swelling_material(m, who);
  if (m.viscoelasticity) validate_viscoelastic_material(m, who);
  if (m.anisotropy) validate_anisotropy(m, who);
  if (m.model == SoilMaterial::Model::JointedRock) validate_jointed_rock_material(m, who);
  if (starts_from_stress_in_place(m)) validate_sand_law_material(m, who);
  if (is_concrete(m)) validate_concrete_material(m, who);
  if (is_user_defined(m)) validate_user_material(m, who);
  validate_drainage(m, who);
  if (m.model == SoilMaterial::Model::HardeningSoil) validate_hardening_soil(m, who);
  if (m.model == SoilMaterial::Model::SoftSoil) validate_soft_soil(m, who);
  if (m.model == SoilMaterial::Model::ModifiedCamClay) validate_cam_clay(m, who);
  if (is_barcelona(m)) validate_barcelona_material(m, who);
  if (is_casm(m)) validate_casm_material(m, who);
  if (m.model == SoilMaterial::Model::SekiguchiOhta) validate_sekiguchi_ohta_material(m, who);
  if (m.model == SoilMaterial::Model::HoekBrown) validate_hoek_brown_material(m, who);
  if (m.model == SoilMaterial::Model::NgiAdp) validate_ngi_adp_material(m, who);
}

void require_user_library(const SoilMaterial& m, const std::string& who) {
  if (!is_user_defined(m)) return;
  try {
    (void)user_law(m.user);
  } catch (const Error& e) {
    throw Error(who + " : " + e.what());
  }
}

}
