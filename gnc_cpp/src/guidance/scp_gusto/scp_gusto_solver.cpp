#include "sobits_intball2_gnc_cpp/guidance/scp_gusto/scp_gusto_solver.hpp"

#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sobits_intball2_gnc::guidance::scp_gusto
{
namespace
{

// 13 antipodal pairs = 26 faces of an inscribed rhombicuboctahedron.
std::vector<Eigen::Vector3d> velocityPolyhedronDirections()
{
  std::vector<Eigen::Vector3d> dirs;
  dirs.reserve(13);
  dirs.emplace_back(1.0, 0.0, 0.0);
  dirs.emplace_back(0.0, 1.0, 0.0);
  dirs.emplace_back(0.0, 0.0, 1.0);
  const double s2 = 1.0 / std::sqrt(2.0);
  dirs.emplace_back(s2, s2, 0.0);
  dirs.emplace_back(s2, -s2, 0.0);
  dirs.emplace_back(s2, 0.0, s2);
  dirs.emplace_back(s2, 0.0, -s2);
  dirs.emplace_back(0.0, s2, s2);
  dirs.emplace_back(0.0, s2, -s2);
  const double s3 = 1.0 / std::sqrt(3.0);
  dirs.emplace_back(s3, s3, s3);
  dirs.emplace_back(s3, s3, -s3);
  dirs.emplace_back(s3, -s3, s3);
  dirs.emplace_back(s3, -s3, -s3);
  return dirs;
}

}  // namespace

ScpSubproblemSolver::ScpSubproblemSolver(const ScpSubproblemConfig& cfg,
                                         const Eigen::MatrixXd& H_world,
                                         const Eigen::VectorXd& h_env)
  : cfg_(cfg)
{
  const int K = cfg_.n_knots;
  const int Kp1 = K + 1;
  const int C = cfg_.n_constr;
  const double dt = cfg_.dt;
  if (K <= 0 || C <= 0 || dt <= 0.0 || cfg_.penalty_w <= 0.0)
  {
    throw std::invalid_argument("Invalid ScpSubproblemConfig");
  }
  if (H_world.rows() != h_env.size() || (H_world.rows() > 0 && H_world.cols() != 3))
  {
    throw std::invalid_argument("Invalid H_world / h_env dimensions");
  }

  const int offV = 3 * Kp1;
  const int offA = offV + 3 * Kp1;
  const int offS = offA + 3 * K;
  n_vars_ = offS + C * Kp1;

  auto idxX = [&](int k, int ax) { return 3 * k + ax; };
  auto idxV = [&](int k, int ax) { return offV + 3 * k + ax; };
  auto idxA = [&](int k, int ax) { return offA + 3 * k + ax; };
  auto idxS = [&](int c, int k) { return offS + c * Kp1 + k; };

  std::vector<Eigen::Triplet<double>> p_triplets;
  p_triplets.reserve(static_cast<std::size_t>(6 * K));
  for (int k = 0; k < K; ++k)
  {
    double diag = 2.0 * dt;
    if (K > 1)
    {
      diag += (k == 0 || k == K - 1) ? (2.0 * cfg_.rate_w) : (4.0 * cfg_.rate_w);
    }
    for (int ax = 0; ax < 3; ++ax)
    {
      p_triplets.emplace_back(idxA(k, ax), idxA(k, ax), diag);
      if (k + 1 < K)
      {
        p_triplets.emplace_back(idxA(k, ax), idxA(k + 1, ax), -2.0 * cfg_.rate_w);
      }
    }
  }
  Eigen::SparseMatrix<double, Eigen::ColMajor> P(n_vars_, n_vars_);
  P.setFromTriplets(p_triplets.begin(), p_triplets.end());
  P.makeCompressed();

  Eigen::VectorXd q = Eigen::VectorXd::Zero(n_vars_);
  for (int c = 0; c < C; ++c)
    for (int k = 0; k < Kp1; ++k)
      q[idxS(c, k)] = cfg_.penalty_w;

  std::vector<Eigen::Triplet<double>> a_triplets;
  std::vector<double> l_vec, u_vec;
  int row = 0;
  const double inf = std::numeric_limits<double>::infinity();

  for (int ax = 0; ax < 3; ++ax)
  {
    a_triplets.emplace_back(row, idxX(0, ax), 1.0);
    l_vec.push_back(cfg_.start[ax]); u_vec.push_back(cfg_.start[ax]); ++row;
  }
  for (int ax = 0; ax < 3; ++ax)
  {
    a_triplets.emplace_back(row, idxV(0, ax), 1.0);
    l_vec.push_back(cfg_.v0[ax]); u_vec.push_back(cfg_.v0[ax]); ++row;
  }
  for (int ax = 0; ax < 3; ++ax)
  {
    a_triplets.emplace_back(row, idxX(K, ax), 1.0);
    l_vec.push_back(cfg_.target[ax]); u_vec.push_back(cfg_.target[ax]); ++row;
  }
  if (cfg_.is_final)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      a_triplets.emplace_back(row, idxV(K, ax), 1.0);
      l_vec.push_back(0.0); u_vec.push_back(0.0); ++row;
    }
  }

  const double half_dt2 = 0.5 * dt * dt;
  for (int k = 0; k < K; ++k)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      a_triplets.emplace_back(row, idxX(k + 1, ax), 1.0);
      a_triplets.emplace_back(row, idxX(k, ax), -1.0);
      a_triplets.emplace_back(row, idxV(k, ax), -dt);
      a_triplets.emplace_back(row, idxA(k, ax), -half_dt2);
      l_vec.push_back(0.0); u_vec.push_back(0.0); ++row;

      a_triplets.emplace_back(row, idxV(k + 1, ax), 1.0);
      a_triplets.emplace_back(row, idxV(k, ax), -1.0);
      a_triplets.emplace_back(row, idxA(k, ax), -dt);
      l_vec.push_back(0.0); u_vec.push_back(0.0); ++row;
    }
  }

  // GU-03: Apply rotated world-frame wrench half-spaces H_world * a <= h_env when provided.
  // Only fall back to the axis-aligned a_max_axis box when no wrench envelope is supplied,
  // avoiding erroneous world-axis clipping of body-frame asymmetric thrust limits.
  if (H_world.rows() > 0)
  {
    for (int k = 0; k < K; ++k)
    {
      for (Eigen::Index r = 0; r < H_world.rows(); ++r)
      {
        for (int ax = 0; ax < 3; ++ax)
          if (H_world(r, ax) != 0.0) a_triplets.emplace_back(row, idxA(k, ax), H_world(r, ax));
        l_vec.push_back(-inf); u_vec.push_back(h_env[r]); ++row;
      }
    }
  }
  else
  {
    for (int k = 0; k < K; ++k)
    {
      for (int ax = 0; ax < 3; ++ax)
      {
        a_triplets.emplace_back(row, idxA(k, ax), 1.0);
        l_vec.push_back(-cfg_.a_max_axis[ax]); u_vec.push_back(cfg_.a_max_axis[ax]); ++row;
      }
    }
  }

  // GU-M2: Compute conservative inscribed acceleration radius from active acceleration
  // constraints so initial knots remain physically reachable when ||v0|| > 0.885 * v_cap.
  double a_inscribed = inf;
  if (H_world.rows() > 0)
  {
    for (Eigen::Index r = 0; r < H_world.rows(); ++r)
    {
      const double nrm = H_world.row(r).norm();
      if (nrm > 1e-12)
      {
        a_inscribed = std::min(a_inscribed, h_env[r] / nrm);
      }
    }
    if (!std::isfinite(a_inscribed) || a_inscribed < 0.0)
    {
      a_inscribed = 0.0;
    }
  }
  else
  {
    a_inscribed = std::max(0.0, cfg_.a_max_axis.minCoeff());
  }
  const double a_brake = 0.85 * a_inscribed;
  const double v0_norm = cfg_.v0.norm();
  const Eigen::Vector3d v0_hat =
      (v0_norm > 1e-12) ? Eigen::Vector3d(cfg_.v0 / v0_norm) : Eigen::Vector3d::Zero();

  const auto v_dirs = velocityPolyhedronDirections();
  // Inscribed 26-face rhombicuboctahedron: furthest vertex norm is ~1.1281 * R,
  // so R = 0.885 * v_cap strictly guarantees ||v||_2 <= v_cap in all directions.
  const double v_poly_cap = 0.885 * cfg_.v_cap;
  for (int k = 1; k < Kp1; ++k)
  {
    for (const auto& d : v_dirs)
    {
      for (int ax = 0; ax < 3; ++ax)
        if (d[ax] != 0.0) a_triplets.emplace_back(row, idxV(k, ax), d[ax]);
      const double d_dot_v0 = d.dot(cfg_.v0);
      const double d_dot_hat = d.dot(v0_hat);
      const double u_k = (d_dot_v0 > v_poly_cap)
                             ? std::max(v_poly_cap, d_dot_v0 - k * a_brake * dt * std::max(0.0, d_dot_hat))
                             : v_poly_cap;
      const double l_k = (d_dot_v0 < -v_poly_cap)
                             ? std::min(-v_poly_cap, d_dot_v0 - k * a_brake * dt * std::min(0.0, d_dot_hat))
                             : -v_poly_cap;
      l_vec.push_back(l_k); u_vec.push_back(u_k); ++row;
    }
  }

  for (int c = 0; c < C; ++c)
    for (int k = 0; k < Kp1; ++k)
    {
      a_triplets.emplace_back(row, idxS(c, k), 1.0);
      l_vec.push_back(0.0); u_vec.push_back(inf); ++row;
    }

  row_trust_start_ = row;
  for (int k = 0; k < Kp1; ++k)
    for (int ax = 0; ax < 3; ++ax)
    {
      a_triplets.emplace_back(row, idxX(k, ax), 1.0);
      l_vec.push_back(-1e4); u_vec.push_back(1e4); ++row;
    }

  row_obs_start_ = row;
  for (int c = 0; c < C; ++c)
    for (int k = 0; k < Kp1; ++k)
    {
      for (int ax = 0; ax < 3; ++ax) a_triplets.emplace_back(row, idxX(k, ax), 1e-9);
      a_triplets.emplace_back(row, idxS(c, k), 1.0);
      l_vec.push_back(-1e6); u_vec.push_back(inf); ++row;
    }

  n_rows_ = row;
  Eigen::SparseMatrix<double, Eigen::ColMajor> A(n_rows_, n_vars_);
  A.setFromTriplets(a_triplets.begin(), a_triplets.end());
  A.makeCompressed();

  obs_ax_indices_.assign(static_cast<std::size_t>(C * Kp1 * 3), -1);
  for (int col = 0; col < 3 * Kp1; ++col)
  {
    const int k = col / 3;
    const int ax = col % 3;
    for (Eigen::SparseMatrix<double, Eigen::ColMajor>::InnerIterator it(A, col); it; ++it)
    {
      const int r = static_cast<int>(it.row());
      if (r >= row_obs_start_)
      {
        const int obs_idx = r - row_obs_start_;
        const int c = obs_idx / Kp1;
        if (obs_idx % Kp1 == k)
        {
          obs_ax_indices_[static_cast<std::size_t>((c * Kp1 + k) * 3 + ax)] =
              static_cast<c_int>(&it.value() - A.valuePtr());
        }
      }
    }
  }

  obs_s_indices_.assign(static_cast<std::size_t>(C * Kp1), -1);
  for (int flat_ck = 0; flat_ck < C * Kp1; ++flat_ck)
  {
    const int col = offS + flat_ck;
    for (Eigen::SparseMatrix<double, Eigen::ColMajor>::InnerIterator it(A, col); it; ++it)
    {
      if (static_cast<int>(it.row()) == row_obs_start_ + flat_ck)
      {
        obs_s_indices_[static_cast<std::size_t>(flat_ck)] =
            static_cast<c_int>(&it.value() - A.valuePtr());
      }
    }
  }

  Eigen::VectorXd l = Eigen::Map<Eigen::VectorXd>(l_vec.data(), n_rows_);
  Eigen::VectorXd u = Eigen::Map<Eigen::VectorXd>(u_vec.data(), n_rows_);
  common::OsqpOptions opts;
  opts.eps_abs = cfg_.eps;
  opts.eps_rel = cfg_.eps;
  opts.max_iter = cfg_.max_iter;
  opts.time_limit_s = cfg_.time_limit_s;
  opts.polish = cfg_.polish;
  opts.warm_start = true;
  if (!workspace_.setup(P, q, A, l, u, opts))
  {
    throw std::runtime_error("ScpSubproblemSolver: osqp_setup failed");
  }
}

ScpSubproblemResult ScpSubproblemSolver::solve(const Eigen::MatrixXd& ref,
                                               double rho,
                                               const Eigen::MatrixXd& G_all,
                                               const Eigen::VectorXd& H_all,
                                               double penalty_weight)
{
  const int K = cfg_.n_knots;
  const int Kp1 = K + 1;
  const int C = cfg_.n_constr;

  if (ref.rows() != Kp1 || ref.cols() != 3 ||
      G_all.rows() != C * Kp1 || G_all.cols() != 3 ||
      H_all.size() != C * Kp1)
  {
    throw std::invalid_argument("ScpSubproblemSolver::solve dimension mismatch");
  }

  const double eff_omega = (penalty_weight > 0.0) ? penalty_weight : cfg_.penalty_w;
  // Exact equivalent to updating linear cost q[s] = eff_omega:
  // g^T x + (w0 / eff_omega) * s >= H  ==>  w0 * s = eff_omega * max(0, H - g^T x).
  const c_float slack_coeff = static_cast<c_float>(cfg_.penalty_w / eff_omega);

  auto& l_v = workspace_.mutableLower();
  auto& u_v = workspace_.mutableUpper();
  auto& a_x = workspace_.mutableAValues();

  for (int k = 0; k < Kp1; ++k)
    for (int ax = 0; ax < 3; ++ax)
    {
      const int r = row_trust_start_ + 3 * k + ax;
      l_v[r] = static_cast<c_float>(ref(k, ax) - rho);
      u_v[r] = static_cast<c_float>(ref(k, ax) + rho);
    }

  for (int c = 0; c < C; ++c)
    for (int k = 0; k < Kp1; ++k)
    {
      const int flat_ck = c * Kp1 + k;
      l_v[row_obs_start_ + flat_ck] = static_cast<c_float>(H_all[flat_ck]);
      for (int ax = 0; ax < 3; ++ax)
      {
        const c_int pos = obs_ax_indices_[static_cast<std::size_t>(flat_ck * 3 + ax)];
        if (pos >= 0) a_x[static_cast<std::size_t>(pos)] = static_cast<c_float>(G_all(flat_ck, ax));
      }
      const c_int s_pos = obs_s_indices_[static_cast<std::size_t>(flat_ck)];
      if (s_pos >= 0) a_x[static_cast<std::size_t>(s_pos)] = slack_coeff;
    }

  workspace_.pushAValues();
  workspace_.pushBounds();
  auto solved = workspace_.solve();

  ScpSubproblemResult res;
  res.status = solved.status;
  if (solved.success)
  {
    res.success = true;
    const int offV = 3 * Kp1;
    const int offA = offV + 3 * Kp1;
    res.X.resize(Kp1, 3);
    res.V.resize(Kp1, 3);
    res.A.resize(K, 3);
    for (int k = 0; k < Kp1; ++k)
      for (int ax = 0; ax < 3; ++ax)
      {
        res.X(k, ax) = solved.x[3 * k + ax];
        res.V(k, ax) = solved.x[offV + 3 * k + ax];
      }
    for (int k = 0; k < K; ++k)
      for (int ax = 0; ax < 3; ++ax)
        res.A(k, ax) = solved.x[offA + 3 * k + ax];
  }
  return res;
}


namespace
{

constexpr double kDegenerateDistSq = 1e-18;  // dist < 1e-9

void selectSeparatedNearest(const Eigen::MatrixXd& pts,
                            const Eigen::Vector3d& xk,
                            int k_slots,
                            int knn_query,
                            double min_spacing,
                            std::vector<Eigen::Vector3d>& out)
{
  out.clear();
  const Eigen::Index n = pts.rows();
  if (n == 0 || k_slots <= 0) return;
  std::vector<std::pair<double, Eigen::Index>> d2;
  d2.reserve(static_cast<std::size_t>(n));
  for (Eigen::Index i = 0; i < n; ++i)
  {
    const double dx = pts(i, 0) - xk.x();
    const double dy = pts(i, 1) - xk.y();
    const double dz = pts(i, 2) - xk.z();
    const double sq = dx * dx + dy * dy + dz * dz;
    // GU-M1: Skip degenerate zero-distance obstacle points rather than fabricating a dummy +Z normal.
    if (sq < kDegenerateDistSq) continue;
    d2.emplace_back(sq, i);
  }
  if (d2.empty()) return;
  const int k_q = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(knn_query), d2.size()));
  std::partial_sort(d2.begin(), d2.begin() + k_q, d2.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });

  const double sp2 = min_spacing * min_spacing;
  for (int i = 0; i < k_q; ++i)
  {
    const Eigen::Index idx = d2[static_cast<std::size_t>(i)].second;
    const Eigen::Vector3d p(pts(idx, 0), pts(idx, 1), pts(idx, 2));
    bool ok = true;
    for (const auto& q : out)
    {
      if ((p - q).squaredNorm() < sp2)
      {
        ok = false;
        break;
      }
    }
    if (ok)
    {
      out.push_back(p);
      if (static_cast<int>(out.size()) >= k_slots) break;
    }
  }
}

// GU-M3: Exempt fixed initial knot k = 0 (X(0) == start) from point violation aggregation
// so slight initial intrusion into the inflation buffer does not reject valid escape trajectories.
double truePointViolation(const Eigen::MatrixXd& positions,
                          const Eigen::MatrixXd& depth_pts,
                          const Eigen::MatrixXd& static_pts,
                          double half_res,
                          double infl_depth,
                          double infl_wall)
{
  double total = 0.0;
  const Eigen::Index n_k = positions.rows();
  for (Eigen::Index k = 1; k < n_k; ++k)
  {
    const Eigen::Vector3d xk = positions.row(k).transpose();
    if (depth_pts.rows() > 0)
    {
      double min_d2 = std::numeric_limits<double>::infinity();
      for (Eigen::Index i = 0; i < depth_pts.rows(); ++i)
      {
        const double dx = depth_pts(i, 0) - xk.x();
        const double dy = depth_pts(i, 1) - xk.y();
        const double dz = depth_pts(i, 2) - xk.z();
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < min_d2) min_d2 = d2;
      }
      const double surf = std::sqrt(min_d2) - half_res;
      if (surf < infl_depth) total += (infl_depth - surf);
    }
    if (static_pts.rows() > 0)
    {
      double min_d2 = std::numeric_limits<double>::infinity();
      for (Eigen::Index i = 0; i < static_pts.rows(); ++i)
      {
        const double dx = static_pts(i, 0) - xk.x();
        const double dy = static_pts(i, 1) - xk.y();
        const double dz = static_pts(i, 2) - xk.z();
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < min_d2) min_d2 = d2;
      }
      const double surf = std::sqrt(min_d2) - half_res;
      if (surf < infl_wall) total += (infl_wall - surf);
    }
  }
  return total;
}

double linearizedViolation(const Eigen::MatrixXd& positions,
                           const Eigen::MatrixXd& G_all,
                           const Eigen::VectorXd& H_all,
                           int C,
                           int Kp1)
{
  double total = 0.0;
  for (int c = 0; c < C; ++c)
  {
    for (int k = 1; k < Kp1; ++k)
    {
      const int flat = c * Kp1 + k;
      const Eigen::Vector3d g = G_all.row(flat).transpose();
      if (g.squaredNorm() <= 0.0) continue;
      const double v = H_all[flat] - g.dot(positions.row(k).transpose());
      if (v > 0.0) total += v;
    }
  }
  return total;
}

double computeEffort(const Eigen::MatrixXd& A, double dt, double rate_w)
{
  double eff = A.squaredNorm() * dt;
  if (A.rows() > 1)
  {
    const Eigen::MatrixXd dA = A.bottomRows(A.rows() - 1) - A.topRows(A.rows() - 1);
    eff += rate_w * dA.squaredNorm();
  }
  return eff;
}

}  // namespace

ScpTrajectoryResult ScpSubproblemSolver::solveTrajectory(
    const Eigen::MatrixXd& ref_init,
    const Eigen::MatrixXd& depth_pts,
    const Eigen::MatrixXd& static_pts,
    double resolution,
    const ScpOuterLoopConfig& lcfg)
{
  const int Kp1 = cfg_.n_knots + 1;
  const int C = lcfg.k_depth + lcfg.k_static;
  if (C != cfg_.n_constr)
  {
    throw std::invalid_argument("ScpSubproblemSolver::solveTrajectory: k_depth + k_static != n_constr");
  }
  if (ref_init.rows() != Kp1 || ref_init.cols() != 3)
  {
    throw std::invalid_argument("ScpSubproblemSolver::solveTrajectory: ref_init dimension mismatch");
  }
  if ((depth_pts.rows() > 0 && depth_pts.cols() != 3) ||
      (static_pts.rows() > 0 && static_pts.cols() != 3))
  {
    throw std::invalid_argument("ScpSubproblemSolver::solveTrajectory: point cloud must have 3 columns");
  }

  const double half_res = 0.5 * resolution;
  const double req_d = lcfg.inflation_depth_m + lcfg.buffer_depth_m;
  const double req_s = lcfg.inflation_wall_m + lcfg.buffer_wall_m;

  Eigen::MatrixXd ref = ref_init;
  Eigen::MatrixXd G_all(C * Kp1, 3);
  Eigen::VectorXd H_all(C * Kp1);
  std::vector<Eigen::Vector3d> d_sel, s_sel;

  ScpTrajectoryResult best;
  double best_effort = std::numeric_limits<double>::infinity();
  double delta = lcfg.rho0;
  double omega = cfg_.penalty_w;
  const double omega_max = std::max(lcfg.omega_max, cfg_.penalty_w);
  const double omega_grow = std::max(lcfg.omega_grow, 1.0);
  bool has_cur = false;
  bool prev_viol_valid = false;
  double prev_viol = std::numeric_limits<double>::infinity();

  for (int it = 0; it < lcfg.max_iter; ++it)
  {
    best.iters = it + 1;
    G_all.setZero();
    H_all.setConstant(-1e6);

    // GU-M3: Linearize obstacle constraints only for movable knots k = 1 .. K.
    for (int k = 1; k < Kp1; ++k)
    {
      const Eigen::Vector3d xk = ref.row(k).transpose();
      selectSeparatedNearest(depth_pts, xk, lcfg.k_depth, lcfg.knn_query, lcfg.point_spacing_m, d_sel);
      selectSeparatedNearest(static_pts, xk, lcfg.k_static, lcfg.knn_query, lcfg.point_spacing_m, s_sel);

      auto fillSlot = [&](int c, const Eigen::Vector3d& q, double req_c) {
        const Eigen::Vector3d vec = xk - q;
        const double dist = vec.norm();
        // GU-M1: Do not fabricate a dummy +Z normal on degenerate zero-distance obstacle points.
        if (dist < 1e-9)
        {
          return;
        }
        const Eigen::Vector3d g = vec / dist;
        const double d_surf = dist - half_res;
        const int flat = c * Kp1 + k;
        G_all.row(flat) = g.transpose();
        H_all[flat] = req_c - d_surf + g.dot(xk);
      };

      for (std::size_t i = 0; i < d_sel.size(); ++i)
        fillSlot(static_cast<int>(i), d_sel[i], req_d);
      for (std::size_t i = 0; i < s_sel.size(); ++i)
        fillSlot(lcfg.k_depth + static_cast<int>(i), s_sel[i], req_s);
    }

    auto sub = solve(ref, delta, G_all, H_all, omega);
    best.status = sub.status;
    if (!sub.success)
    {
      if (!has_cur && (sub.status == "primal infeasible" || sub.status == "primal infeasible inaccurate"))
      {
        break;
      }
      delta *= lcfg.rho_shrink;
      if (delta < lcfg.rho_min)
      {
        if (omega < omega_max && omega_grow > 1.0 && (!best.success || best.violation > lcfg.viol_tol))
        {
          omega = std::min(omega * omega_grow, omega_max);
          delta = lcfg.rho0;
          continue;
        }
        break;
      }
      continue;
    }

    const double effort = computeEffort(sub.A, cfg_.dt, cfg_.rate_w);
    const double viol = truePointViolation(
        sub.X, depth_pts, static_pts, half_res, lcfg.inflation_depth_m, lcfg.inflation_wall_m);
    const double viol_req = truePointViolation(
        sub.X, depth_pts, static_pts, half_res, req_d, req_s);
    const double lin_viol = linearizedViolation(sub.X, G_all, H_all, C, Kp1);
    const double merit = effort + omega * viol;

    // GU-01: GuSTO (Bonalli et al., 2019) relative approximation error rho_k
    // comparing true vs linearized penalized cost on the same req_d/req_s margins.
    const double m_true_req = effort + omega * viol_req;
    const double m_lin = effort + omega * lin_viol;
    const double rho_k = (m_true_req - m_lin) / std::max(std::abs(m_lin), 1e-9);

    const bool accept_step = (rho_k <= lcfg.gusto_rho_accept) || (!has_cur && viol <= lcfg.viol_tol);

    if (accept_step)
    {
      const double step = has_cur ? (sub.X - ref).cwiseAbs().maxCoeff()
                                  : std::numeric_limits<double>::infinity();

      const bool better =
          !best.success ||
          (viol <= lcfg.viol_tol && best.violation > lcfg.viol_tol) ||
          (viol <= lcfg.viol_tol && best.violation <= lcfg.viol_tol && effort < best_effort - lcfg.merit_eps) ||
          (viol > lcfg.viol_tol && best.violation > lcfg.viol_tol && viol < best.violation - 1e-12);
      if (better)
      {
        best.success = true;
        best.merit = merit;
        best.violation = viol;
        best_effort = effort;
        best.X = sub.X;
        best.V = sub.V;
        best.A = sub.A;
      }

      ref = std::move(sub.X);
      has_cur = true;

      // Layer 1: Trust-region radius Delta update based on rho_k.
      if (rho_k <= lcfg.gusto_rho_good)
      {
        delta = std::min(delta * lcfg.rho_grow, lcfg.rho_max);
      }
      else
      {
        delta = std::max(delta * lcfg.rho_shrink, lcfg.rho_min);
      }

      if (viol <= lcfg.viol_tol && step <= lcfg.step_tol)
      {
        best.converged = true;
        break;
      }

      // Layer 2: Escalate penalty weight omega when state constraints remain violated inside Delta.
      if (viol > lcfg.viol_tol && omega < omega_max && omega_grow > 1.0 &&
          (step <= lcfg.step_tol || (prev_viol_valid && viol >= prev_viol * 0.95)))
      {
        omega = std::min(omega * omega_grow, omega_max);
      }
      prev_viol = viol;
      prev_viol_valid = true;
    }
    else
    {
      // Poor linearization accuracy: reject step and shrink trust-region radius Delta.
      delta *= lcfg.rho_shrink;
      if (delta < lcfg.rho_min)
      {
        if (omega < omega_max && omega_grow > 1.0 && (!best.success || best.violation > lcfg.viol_tol))
        {
          omega = std::min(omega * omega_grow, omega_max);
          delta = lcfg.rho0;
        }
        else
        {
          break;
        }
      }
    }
  }
  if (best.success && best.violation > lcfg.viol_tol)
  {
    best.success = false;
  }
  return best;
}

}  // namespace sobits_intball2_gnc::guidance::scp_gusto
