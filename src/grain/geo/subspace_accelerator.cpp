#include "grain/geo/subspace_accelerator.h"

namespace grain::geo {

namespace {
constexpr double kIndependentColumns = 1e-10;
}

Eigen::VectorXd SubspaceAccelerator::correction(const Eigen::VectorXd& v) {
  if (m_ <= 0) return v;
  if (last_delta_.size() == v.size() && last_v_ != v) {
    pairs_.push_back({last_delta_, last_v_ - v});
    if (static_cast<int>(pairs_.size()) > m_) pairs_.pop_front();
  }
  last_v_ = v;
  last_delta_ = v;
  if (pairs_.empty()) return v;
  const auto columns = static_cast<Eigen::Index>(pairs_.size());
  Eigen::MatrixXd W(v.size(), columns), D(v.size(), columns);
  for (Eigen::Index i = 0; i < columns; ++i) {
    const Pair& p = pairs_[static_cast<std::size_t>(i)];
    const double scale = 1 / p.w.norm();
    W.col(i) = scale * p.w;
    D.col(i) = scale * p.delta;
  }
  Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(W);
  qr.setThreshold(kIndependentColumns);
  const Eigen::VectorXd c = qr.solve(v);
  last_delta_ = D * c + (v - W * c);
  return last_delta_;
}

}
