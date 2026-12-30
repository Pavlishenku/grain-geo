#pragma once
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "grain/geo/cpt_reader.h"
#include "grain/geo/project.h"

namespace grain::geo {

struct CptSettings {
  double water_depth = 0;
  std::optional<double> unit_weight;
  double specific_gravity = 2.65;
  double gamma_w = 9.81e3;
  double N_kt = 14;
  double k_OCR = 0.33;
  double min_thickness = 0.5;
};

struct CptPoint {
  double depth = 0;
  double gamma = 0;
  double sigma_v = 0, u_0 = 0, sigma_v_eff = 0;
  double q_n = 0;
  double Q_t = 0, Q_tn = 0, F_r = 0, B_q = 0;
  double n = 0, I_c = 0;
  int zone = 0;
};

struct CptEstimate {
  double mean = 0, deviation = 0;
};

struct CptLayer {
  double top = 0, base = 0;
  int zone = 0;
  double I_c = 0;
  double zone_share = 0;
  bool drained = false;
  CptEstimate q_t;
  std::optional<CptEstimate> gamma, M, k, G_0;
  std::optional<CptEstimate> phi, D_r;
  std::optional<CptEstimate> s_u, OCR, K_0;
};

struct CptInterpretation {
  std::vector<CptPoint> points;
  std::vector<CptLayer> layers;
};

std::string_view cpt_zone_name(int zone);

int cpt_zone(double Q_tn, double F_r);
const std::vector<double>& cpt_index_limits();
double cpt_sensitive_limit(double F_r);
double cpt_stiff_limit(double F_r);

CptInterpretation interpret_cpt(const ConePenetrationTest& test, const CptSettings& settings);

SoilMaterial cpt_material(const CptLayer& layer, const std::string& name);

}
