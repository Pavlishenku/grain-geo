#pragma once
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "grain/geo/mohr_coulomb.h"

namespace grain::geo {

inline constexpr double kLeastPerturbation = 1e-7;
inline constexpr double kPerturbation = 1e-3;

enum class UserConvention { Grain, Plaxis };

struct UserModel {
  std::string library;
  UserConvention convention = UserConvention::Grain;
  int number = 1;
  std::vector<double> parameters;
};

struct UserModelDescription {
  struct Quantity {
    std::string name, unit;
  };
  std::string name;
  std::vector<Quantity> parameters, state;
  bool time_dependent = false, tangent = false, reentrant = false, reduces_strength = false;
};
std::vector<UserModelDescription> user_models(const std::string& library, UserConvention convention);

void set_user_library_guard(std::function<bool(const std::string& library)> allowed);

class UserModelStop : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct UserPoint {
  int element = 0, point = 0, phase = 0;
  double x = 0, y = 0;
  bool undrained = false;
  double OCR = 1, POP = 0;
  double length = 1;
  double msf = 1;
};

struct UserState {
  bool initialised = false;
  std::vector<double> variables;
  Strain4 strain = Strain4::Zero();
  double time = 0;
  int step = 0;
};

struct UserIncrement {
  Strain4 d_eps = Strain4::Zero();
  double dt = 0;
  double p_excess = 0;
  double saturation = 1, suction = 0;
  int iteration = 1;
};

struct UserUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  UserState state;
  PlasticStatus status = PlasticStatus::Elastic;
  std::optional<double> p_excess;
};

class UserLaw {
 public:
  virtual ~UserLaw() = default;
  int state_count() const { return state_count_; }
  bool time_dependent() const { return description_.time_dependent; }
  bool reduces_strength() const { return description_.reduces_strength; }
  const UserModelDescription& description() const { return description_; }

  UserState initialised(const UserPoint& at, const Stress4& sigma) const;
  UserUpdate update(const UserPoint& at, const Stress4& sigma, const UserState& state, const UserIncrement& increment) const;
  Tangent4 elastic(const UserPoint& at, const Stress4& sigma, const UserState& state) const;
  std::optional<double> water_stiffness(const UserPoint& at, const Stress4& sigma, const UserState& state) const;

 protected:
  struct Arguments;
  struct Results;
  virtual Results call(int task, const Arguments& a) const = 0;
  virtual int water_task() const;
  void describe(UserModelDescription description, int state_count);

 private:
  Results checked(int task, const Arguments& a) const;
  Results stressed(const Arguments& a) const;
  Tangent4 tangent(const Arguments& a, const Results& r) const;

  UserModelDescription description_;
  int state_count_ = 0;
};

std::shared_ptr<const UserLaw> user_law(const UserModel& m);

}
