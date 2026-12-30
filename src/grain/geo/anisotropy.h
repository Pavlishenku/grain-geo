#pragma once

namespace grain::geo {

struct TransverseIsotropy {
  double E1 = 0, nu1 = 0;
  double E2 = 0, nu2 = 0;
  double G2 = 0;
};

struct Orthotropy {
  double E1 = 0, E2 = 0, E3 = 0;
  double nu12 = 0, nu13 = 0, nu23 = 0;
  double G12 = 0;
};

}
