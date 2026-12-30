#pragma once
#include <Eigen/Dense>
#include <deque>

namespace grain::geo {

class SubspaceAccelerator {
 public:
  explicit SubspaceAccelerator(int m) : m_(m) {}

  Eigen::VectorXd correction(const Eigen::VectorXd& v);

 private:
  struct Pair {
    Eigen::VectorXd delta, w;
  };
  int m_;
  std::deque<Pair> pairs_;
  Eigen::VectorXd last_v_, last_delta_;
};

}
