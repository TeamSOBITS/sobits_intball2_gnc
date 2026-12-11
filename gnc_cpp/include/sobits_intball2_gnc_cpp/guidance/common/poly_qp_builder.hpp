#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sobits_intball2_gnc::guidance::common
{

// Generic piecewise polynomial QP builder in normalized segment time tau in [0, 1].
// Shared across polynomial-QP planners (corridor_qp, astrobee_qp, minimum-snap QP).
// Variable layout: axis ax in {0, 1, 2}, segment s in {0..n_seg-1}, coef k in {0..n_coef-1}
//   varIndex(ax, s, k) = ax * (n_seg * n_coef) + s * n_coef + k
class PolyQpBuilder
{
public:
  PolyQpBuilder(const std::vector<double>& seg_times, int n_coef = 6)
    : seg_times_(seg_times),
      n_seg_(static_cast<int>(seg_times.size())),
      n_coef_(n_coef),
      n1_(n_seg_ * n_coef),
      n_vars_(3 * n1_)
  {
    if (n_seg_ <= 0 || n_coef_ < 4)
    {
      throw std::invalid_argument("PolyQpBuilder: invalid n_seg or n_coef");
    }
    for (double T : seg_times_)
    {
      if (!std::isfinite(T) || T <= 0.0)
      {
        throw std::invalid_argument("PolyQpBuilder: seg_times must be positive and finite");
      }
    }
  }

  int nSeg() const { return n_seg_; }
  int nCoef() const { return n_coef_; }
  int nVars() const { return n_vars_; }
  int varIndex(int ax, int s, int k) const { return ax * n1_ + s * n_coef_ + k; }

  // Normalized polynomial derivative basis at tau in [0, 1]: d^order/dtau^order (tau^k)
  static std::vector<double> basisRow(double tau, int order, int n_coef)
  {
    std::vector<double> r(static_cast<std::size_t>(n_coef), 0.0);
    for (int k = order; k < n_coef; ++k)
    {
      double c = 1.0;
      for (int m = 0; m < order; ++m) c *= static_cast<double>(k - m);
      r[static_cast<std::size_t>(k)] = c * std::pow(tau, k - order);
    }
    return r;
  }

  // Build normalized upper-triangular Hessian P for integral of ||p^(deriv_order)(t)||^2 dt.
  // deriv_order = 3 -> minimum jerk, deriv_order = 4 -> minimum snap.
  Eigen::SparseMatrix<double, Eigen::ColMajor> buildDerivativeHessian(int deriv_order = 3,
                                                                      bool normalize = true) const
  {
    const int d = deriv_order;
    const int time_pow = 2 * d - 1;
    std::vector<double> coeff(static_cast<std::size_t>(n_coef_), 0.0);
    for (int k = d; k < n_coef_; ++k)
    {
      double c = 1.0;
      for (int m = 0; m < d; ++m) c *= static_cast<double>(k - m);
      coeff[static_cast<std::size_t>(k)] = c;
    }

    double p_max = 0.0;
    for (int s = 0; s < n_seg_; ++s)
    {
      const double inv_t = 1.0 / std::pow(seg_times_[s], time_pow);
      for (int i = d; i < n_coef_; ++i)
      {
        for (int j = i; j < n_coef_; ++j)
        {
          const int pw = (i - d) + (j - d);
          const double v = coeff[i] * coeff[j] / static_cast<double>(pw + 1) * inv_t;
          if (std::abs(v) > p_max) p_max = std::abs(v);
        }
      }
    }
    const double p_scale = (normalize && p_max > 0.0) ? (1.0 / p_max) : 1.0;

    std::vector<Eigen::Triplet<double>> triplets;
    for (int ax = 0; ax < 3; ++ax)
    {
      for (int s = 0; s < n_seg_; ++s)
      {
        const double inv_t = 1.0 / std::pow(seg_times_[s], time_pow);
        for (int i = d; i < n_coef_; ++i)
        {
          for (int j = i; j < n_coef_; ++j)
          {
            const int pw = (i - d) + (j - d);
            const double v = (coeff[i] * coeff[j] / static_cast<double>(pw + 1) * inv_t) * p_scale;
            if (v != 0.0)
            {
              triplets.emplace_back(varIndex(ax, s, i), varIndex(ax, s, j), v);
            }
          }
        }
      }
    }
    Eigen::SparseMatrix<double, Eigen::ColMajor> P(n_vars_, n_vars_);
    P.setFromTriplets(triplets.begin(), triplets.end());
    P.makeCompressed();
    return P;
  }

  void addAxisBasisRow(int ax, int s, const std::vector<double>& basis,
                       double scale, double lo, double hi)
  {
    for (int k = 0; k < n_coef_; ++k)
    {
      const double v = basis[static_cast<std::size_t>(k)] * scale;
      if (v != 0.0) a_triplets_.emplace_back(row_, varIndex(ax, s, k), v);
    }
    l_vec_.push_back(lo);
    u_vec_.push_back(hi);
    ++row_;
  }

  void addCoupledBasisRow(int s, const std::vector<double>& basis,
                          const Eigen::Vector3d& weights, double lo, double hi)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      if (weights[ax] == 0.0) continue;
      for (int k = 0; k < n_coef_; ++k)
      {
        const double v = weights[ax] * basis[static_cast<std::size_t>(k)];
        if (v != 0.0) a_triplets_.emplace_back(row_, varIndex(ax, s, k), v);
      }
    }
    l_vec_.push_back(lo);
    u_vec_.push_back(hi);
    ++row_;
  }

  // Standard boundary + continuity equalities:
  //   endpoint positions (waypoints[s], waypoints[s+1])
  //   start v0, a0; end v_tail, a_tail (0); C^1..C^cont_order junction continuity.
  void addWaypointAndContinuityEqualities(const std::vector<Eigen::Vector3d>& waypoints,
                                          const Eigen::Vector3d& v0,
                                          const Eigen::Vector3d& a0,
                                          const Eigen::Vector3d& v_tail,
                                          int cont_order = 2,
                                          bool pin_interior_waypoints = true)
  {
    const auto b0_0 = basisRow(0.0, 0, n_coef_);
    const auto b1_0 = basisRow(1.0, 0, n_coef_);
    const auto b0_1 = basisRow(0.0, 1, n_coef_);
    const auto b1_1 = basisRow(1.0, 1, n_coef_);
    const auto b0_2 = basisRow(0.0, 2, n_coef_);
    const auto b1_2 = basisRow(1.0, 2, n_coef_);

    for (int ax = 0; ax < 3; ++ax)
    {
      if (pin_interior_waypoints)
      {
        for (int s = 0; s < n_seg_; ++s)
        {
          addAxisBasisRow(ax, s, b0_0, 1.0, waypoints[s][ax], waypoints[s][ax]);
          addAxisBasisRow(ax, s, b1_0, 1.0, waypoints[s + 1][ax], waypoints[s + 1][ax]);
        }
      }
      else
      {
        // Only pin start and goal; interior junctions enforce C0 continuity instead.
        addAxisBasisRow(ax, 0, b0_0, 1.0, waypoints.front()[ax], waypoints.front()[ax]);
        addAxisBasisRow(ax, n_seg_ - 1, b1_0, 1.0, waypoints.back()[ax], waypoints.back()[ax]);
        for (int s = 0; s < n_seg_ - 1; ++s)
        {
          for (int k = 0; k < n_coef_; ++k)
          {
            if (b1_0[k] != 0.0) a_triplets_.emplace_back(row_, varIndex(ax, s, k), b1_0[k]);
            if (b0_0[k] != 0.0) a_triplets_.emplace_back(row_, varIndex(ax, s + 1, k), -b0_0[k]);
          }
          l_vec_.push_back(0.0);
          u_vec_.push_back(0.0);
          ++row_;
        }
      }

      addAxisBasisRow(ax, 0, b0_1, 1.0 / seg_times_[0], v0[ax], v0[ax]);
      addAxisBasisRow(ax, 0, b0_2, 1.0 / (seg_times_[0] * seg_times_[0]), a0[ax], a0[ax]);
      addAxisBasisRow(ax, n_seg_ - 1, b1_1, 1.0 / seg_times_[n_seg_ - 1], v_tail[ax], v_tail[ax]);
      addAxisBasisRow(ax, n_seg_ - 1, b1_2,
                      1.0 / (seg_times_[n_seg_ - 1] * seg_times_[n_seg_ - 1]), 0.0, 0.0);

      for (int s = 0; s < n_seg_ - 1; ++s)
      {
        for (int ord = 1; ord <= cont_order; ++ord)
        {
          const auto b1_o = basisRow(1.0, ord, n_coef_);
          const auto b0_o = basisRow(0.0, ord, n_coef_);
          const double inv_cur = 1.0 / std::pow(seg_times_[s], ord);
          const double inv_nxt = 1.0 / std::pow(seg_times_[s + 1], ord);
          for (int k = 0; k < n_coef_; ++k)
          {
            const double v1 = b1_o[k] * inv_cur;
            const double v2 = -b0_o[k] * inv_nxt;
            if (v1 != 0.0) a_triplets_.emplace_back(row_, varIndex(ax, s, k), v1);
            if (v2 != 0.0) a_triplets_.emplace_back(row_, varIndex(ax, s + 1, k), v2);
          }
          l_vec_.push_back(0.0);
          u_vec_.push_back(0.0);
          ++row_;
        }
      }
    }
  }

  void addWrenchEnvelopeRows(int s,
                             const Eigen::MatrixXd& wrench_H_world,
                             const Eigen::VectorXd& wrench_h,
                             int n_w_seg)
  {
    if (wrench_H_world.rows() == 0 || wrench_h.size() != wrench_H_world.rows()) return;
    const double inv_T2 = 1.0 / (seg_times_[s] * seg_times_[s]);
    const double inf = std::numeric_limits<double>::infinity();
    const int nw = std::max(2, n_w_seg);
    for (int i = 0; i < nw; ++i)
    {
      const double tau = static_cast<double>(i) / static_cast<double>(nw - 1);
      const auto ba = basisRow(tau, 2, n_coef_);
      for (Eigen::Index r = 0; r < wrench_H_world.rows(); ++r)
      {
        const Eigen::Vector3d w(
            wrench_H_world(r, 0) * inv_T2,
            wrench_H_world(r, 1) * inv_T2,
            wrench_H_world(r, 2) * inv_T2);
        addCoupledBasisRow(s, ba, w, -inf, wrench_h[r]);
      }
    }
  }

  void finalizeConstraints(Eigen::SparseMatrix<double, Eigen::ColMajor>& A,
                           Eigen::VectorXd& l,
                           Eigen::VectorXd& u) const
  {
    A.resize(row_, n_vars_);
    A.setFromTriplets(a_triplets_.begin(), a_triplets_.end());
    A.makeCompressed();
    l = Eigen::Map<const Eigen::VectorXd>(l_vec_.data(), row_);
    u = Eigen::Map<const Eigen::VectorXd>(u_vec_.data(), row_);
  }

private:
  std::vector<double> seg_times_;
  int n_seg_ = 0;
  int n_coef_ = 6;
  int n1_ = 0;
  int n_vars_ = 0;
  int row_ = 0;
  std::vector<Eigen::Triplet<double>> a_triplets_;
  std::vector<double> l_vec_;
  std::vector<double> u_vec_;
};

}  // namespace sobits_intball2_gnc::guidance::common
