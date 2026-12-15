#include "sobits_intball2_gnc_cpp/guidance/ipc_mpc/ipc_mpc_solver.hpp"
#include "sobits_intball2_gnc_cpp/guidance/common/osqp_helper.hpp"

#include <Eigen/Sparse>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sobits_intball2_gnc::guidance::ipc_mpc
{

namespace
{

// IP-M1: 13 antipodal unit-normal pairs defining a 26-hedron (3 axis + 6 edge + 4 corner pairs).
// The circumradius of { v : |n_i^T v| <= 1 } is sqrt(9 - 2*sqrt(2) - 2*sqrt(6)) ~= 1.1280915,
// so scaling the apothem to v_cap / circumradius guarantees ||v||_2 <= v_cap at every vertex.
std::array<Eigen::Vector3d, 13> buildInscribedVelocityNormals()
{
  const double s2 = 1.0 / std::sqrt(2.0);
  const double s3 = 1.0 / std::sqrt(3.0);
  return {
      Eigen::Vector3d(1.0, 0.0, 0.0),
      Eigen::Vector3d(0.0, 1.0, 0.0),
      Eigen::Vector3d(0.0, 0.0, 1.0),
      Eigen::Vector3d(s2, s2, 0.0),
      Eigen::Vector3d(s2, -s2, 0.0),
      Eigen::Vector3d(s2, 0.0, s2),
      Eigen::Vector3d(s2, 0.0, -s2),
      Eigen::Vector3d(0.0, s2, s2),
      Eigen::Vector3d(0.0, s2, -s2),
      Eigen::Vector3d(s3, s3, s3),
      Eigen::Vector3d(s3, s3, -s3),
      Eigen::Vector3d(s3, -s3, s3),
      Eigen::Vector3d(s3, -s3, -s3),
  };
}

double poly26Circumradius()
{
  return std::sqrt(9.0 - 2.0 * std::sqrt(2.0) - 2.0 * std::sqrt(6.0));
}

// Radially project a0 into H_world * (mass * a) <= h_env when violated.
// Since 0 is strictly inside the wrench envelope (h_r > 0), scaling a0 toward 0
// guarantees feasibility in O(R) without failing.
Eigen::Vector3d projectAccelToEnvelope(const Eigen::Vector3d& a0,
                                       const Eigen::MatrixXd& H_world,
                                       const Eigen::VectorXd& h_env,
                                       double mass)
{
  if (H_world.rows() == 0)
  {
    return a0;
  }
  const Eigen::Vector3d f0 = mass * a0;
  double alpha = 1.0;
  bool violated = false;
  for (Eigen::Index r = 0; r < H_world.rows(); ++r)
  {
    const double lhs = H_world(r, 0) * f0.x() + H_world(r, 1) * f0.y() + H_world(r, 2) * f0.z();
    const double rhs = h_env(r);
    if (lhs > rhs)
    {
      violated = true;
      if (rhs <= 0.0)
      {
        alpha = 0.0;
      }
      else if (lhs > 1e-12)
      {
        alpha = std::min(alpha, 0.995 * rhs / lhs);
      }
    }
  }
  if (!violated)
  {
    return a0;
  }
  alpha = std::clamp(alpha, 0.0, 1.0);
  return alpha * a0;
}

struct AccelBoundRow
{
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();
  double lb = -std::numeric_limits<double>::infinity();
  double ub = std::numeric_limits<double>::infinity();
};

// Normalize wrench rows H_world * (mass * a) <= h to unit-normal acceleration
// bounds and merge exact antipodal pairs (n_i + n_j ~= 0) into two-sided rows
// lb <= n^T a <= ub. Preserves the exact polytope while halving row count for
// symmetric wrench envelopes.
std::vector<AccelBoundRow> buildCompactAccelBounds(const Eigen::MatrixXd& H_world,
                                                   const Eigen::VectorXd& h_env,
                                                   double mass)
{
  const double inf = std::numeric_limits<double>::infinity();
  const int R = static_cast<int>(H_world.rows());
  std::vector<Eigen::Vector3d> normals;
  std::vector<double> rhs_vals;
  normals.reserve(static_cast<std::size_t>(R));
  rhs_vals.reserve(static_cast<std::size_t>(R));

  for (int f = 0; f < R; ++f)
  {
    const Eigen::Vector3d row(H_world(f, 0), H_world(f, 1), H_world(f, 2));
    const double n_norm = row.norm();
    if (n_norm < 1e-12)
    {
      continue;
    }
    normals.push_back(row / n_norm);
    rhs_vals.push_back(h_env(f) / (mass * n_norm));
  }

  const int M = static_cast<int>(normals.size());
  std::vector<bool> used(static_cast<std::size_t>(M), false);
  std::vector<AccelBoundRow> out;
  out.reserve(static_cast<std::size_t>(M));

  for (int i = 0; i < M; ++i)
  {
    if (used[static_cast<std::size_t>(i)])
    {
      continue;
    }
    used[static_cast<std::size_t>(i)] = true;
    AccelBoundRow br;
    br.normal = normals[static_cast<std::size_t>(i)];
    br.ub = rhs_vals[static_cast<std::size_t>(i)];
    br.lb = -inf;

    for (int j = i + 1; j < M; ++j)
    {
      if (used[static_cast<std::size_t>(j)])
      {
        continue;
      }
      if ((normals[static_cast<std::size_t>(i)] + normals[static_cast<std::size_t>(j)]).norm() < 1e-6)
      {
        used[static_cast<std::size_t>(j)] = true;
        br.lb = -rhs_vals[static_cast<std::size_t>(j)];
        break;
      }
    }
    out.push_back(br);
  }
  return out;
}

bool isFiniteNonNegative(double val)
{
  return std::isfinite(val) && val >= 0.0;
}

}  // namespace

IpcMpcResult solveIpcMpc(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::MatrixXd& p_ref,
    const Eigen::MatrixXd& v_ref,
    const std::vector<SegmentCorridor>& corridors,
    const std::vector<int>& seg_indices,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const IpcMpcConfig& cfg,
    const Eigen::MatrixXd* warm_start_u)
{
  using Clock = std::chrono::steady_clock;
  const auto t_start = Clock::now();

  if (!p0.allFinite() || !v0.allFinite() || !a0.allFinite())
  {
    throw std::invalid_argument("p0, v0, and a0 must be finite");
  }
  const int N = static_cast<int>(p_ref.rows());
  if (N < 1 || p_ref.cols() != 3 || v_ref.rows() != N || v_ref.cols() != 3)
  {
    throw std::invalid_argument("p_ref and v_ref must have shape (N, 3) with N >= 1");
  }
  if (!p_ref.allFinite() || !v_ref.allFinite())
  {
    throw std::invalid_argument("p_ref and v_ref must be finite");
  }
  if (!std::isfinite(cfg.dt) || cfg.dt <= 0.0)
  {
    throw std::invalid_argument("dt must be positive and finite");
  }
  if (!std::isfinite(cfg.mass) || cfg.mass <= 0.0)
  {
    throw std::invalid_argument("mass must be positive and finite");
  }
  if (!std::isfinite(cfg.v_cap) || cfg.v_cap <= 0.0)
  {
    throw std::invalid_argument("v_cap must be positive and finite");
  }
  if (!std::isfinite(cfg.j_max) || cfg.j_max <= 0.0)
  {
    throw std::invalid_argument("j_max must be positive and finite");
  }
  if (!isFiniteNonNegative(cfg.w_p) || !isFiniteNonNegative(cfg.w_v) ||
      !isFiniteNonNegative(cfg.w_a) || !isFiniteNonNegative(cfg.w_u) ||
      !isFiniteNonNegative(cfg.w_du) || !isFiniteNonNegative(cfg.w_pN) ||
      !isFiniteNonNegative(cfg.w_vN) || !isFiniteNonNegative(cfg.w_aN) ||
      !isFiniteNonNegative(cfg.w_s1) || !isFiniteNonNegative(cfg.w_s2))
  {
    throw std::invalid_argument("cost and slack weights must be finite and non-negative");
  }
  if (!std::isfinite(cfg.max_accept_sfc_slack_m))
  {
    throw std::invalid_argument("max_accept_sfc_slack_m must be finite");
  }
  if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0)
  {
    throw std::invalid_argument("eps must be positive and finite");
  }
  if (cfg.max_iter < 1)
  {
    throw std::invalid_argument("max_iter must be >= 1");
  }
  if (!isFiniteNonNegative(cfg.time_limit_s))
  {
    throw std::invalid_argument("time_limit_s must be finite and non-negative");
  }

  if (wrench_H_world.rows() != wrench_h.size())
  {
    throw std::invalid_argument("wrench_H_world row count must match wrench_h size");
  }
  const bool has_wrench = (wrench_H_world.rows() > 0);
  if (has_wrench)
  {
    if (wrench_H_world.cols() != 3)
    {
      throw std::invalid_argument("wrench_H_world must have shape (R, 3)");
    }
    if (!wrench_H_world.allFinite() || !wrench_h.allFinite())
    {
      throw std::invalid_argument("wrench_H_world and wrench_h must be finite");
    }
  }

  const int n_cor = static_cast<int>(corridors.size());
  if (!seg_indices.empty())
  {
    if (n_cor == 0)
    {
      throw std::invalid_argument("seg_indices must be empty when corridors is empty");
    }
    if (static_cast<int>(seg_indices.size()) != N)
    {
      throw std::invalid_argument("seg_indices must be empty or have length N");
    }
    for (int k = 0; k < N; ++k)
    {
      if (seg_indices[static_cast<std::size_t>(k)] < 0 ||
          seg_indices[static_cast<std::size_t>(k)] >= n_cor)
      {
        throw std::invalid_argument("seg_indices element out of range [0, corridors.size()-1]");
      }
    }
  }
  for (const auto& cor : corridors)
  {
    if (!cor.lo.allFinite() || !cor.hi.allFinite())
    {
      throw std::invalid_argument("corridor AABB bounds must be finite");
    }
    if ((cor.lo.array() > cor.hi.array()).any())
    {
      throw std::invalid_argument("corridor AABB lower bound must not exceed upper bound");
    }
    for (const auto& pl : cor.planes)
    {
      if (!pl.point.allFinite() || !pl.normal.allFinite())
      {
        throw std::invalid_argument("corridor half-space point and normal must be finite");
      }
    }
  }

  if (warm_start_u != nullptr)
  {
    if (warm_start_u->rows() != N || warm_start_u->cols() != 3)
    {
      throw std::invalid_argument("warm_start_u must have shape (N, 3)");
    }
    if (!warm_start_u->allFinite())
    {
      throw std::invalid_argument("warm_start_u must be finite");
    }
  }

  // Project initial acceleration into the wrench envelope so u=0 is always feasible.
  const Eigen::Vector3d a0_eff = projectAccelToEnvelope(a0, wrench_H_world, wrench_h, cfg.mass);
  const std::vector<AccelBoundRow> accel_bounds =
      has_wrench ? buildCompactAccelBounds(wrench_H_world, wrench_h, cfg.mass)
                 : std::vector<AccelBoundRow>{};

  const double h = cfg.dt;
  const double h2 = h * h;
  const double h3 = h2 * h;
  const double c_p_a = 0.5 * h2;
  const double c_p_u = (1.0 / 6.0) * h3;
  const double c_v_u = 0.5 * h2;

  // IP-M1: Inscribed 26-hedron velocity apothem guaranteeing ||v||_2 <= v_cap at every vertex,
  // relaxed minimally only if initial velocity or a0_eff drift already exceeds the polyhedron.
  const auto vel_normals = buildInscribedVelocityNormals();
  const double base_v_apothem = cfg.v_cap / poly26Circumradius();
  const Eigen::Vector3d v1_drift = v0 + h * a0_eff;
  double v0_poly = 0.0;
  double v1_min_poly = 0.0;
  for (const auto& n : vel_normals)
  {
    v0_poly = std::max(v0_poly, std::abs(n.dot(v0)));
    const double min_abs_v1 = std::abs(n.dot(v1_drift)) - c_v_u * cfg.j_max * n.lpNorm<1>();
    v1_min_poly = std::max(v1_min_poly, min_abs_v1);
  }
  const double v_apothem = std::max({base_v_apothem, v0_poly + 0.01, v1_min_poly + 0.005});

  // Sparse multiple-shooting decision vector z in R^(13*N):
  // For each stage r = 0..N-1 (input u_r, next state x_{r+1}, slack s_{r+1}):
  //   [u_r(0..2), p_{r+1}(0..2), v_{r+1}(0..2), a_{r+1}(0..2), s_{r+1}]
  constexpr int kBlock = 13;
  const int n_vars = kBlock * N;

  auto idxU = [](int r, int ax) -> int { return r * kBlock + ax; };
  auto idxP = [](int r, int ax) -> int { return r * kBlock + 3 + ax; };
  auto idxV = [](int r, int ax) -> int { return r * kBlock + 6 + ax; };
  auto idxA = [](int r, int ax) -> int { return r * kBlock + 9 + ax; };
  auto idxS = [](int r) -> int { return r * kBlock + 12; };

  // Build strictly upper-triangular sparse Hessian P (block-diagonal + w_du coupling)
  // and linear cost vector q.
  std::vector<Eigen::Triplet<double>> p_triplets;
  p_triplets.reserve(static_cast<std::size_t>(16 * N));
  Eigen::VectorXd q = Eigen::VectorXd::Zero(n_vars);

  const double ws2_reg = std::max(cfg.w_s2, 1e-9);
  const double w_du = (N >= 2 && cfg.w_du > 0.0) ? cfg.w_du : 0.0;
  constexpr double kDiagReg = 1e-9;

  for (int r = 0; r < N; ++r)
  {
    const double wp = (r == N - 1) ? cfg.w_pN : cfg.w_p;
    const double wv = (r == N - 1) ? cfg.w_vN : cfg.w_v;
    const double wa = (r == N - 1) ? cfg.w_aN : cfg.w_a;

    double wu_diag = cfg.w_u + kDiagReg;
    if (w_du > 0.0)
    {
      if (r > 0) wu_diag += w_du;
      if (r < N - 1) wu_diag += w_du;
    }

    for (int ax = 0; ax < 3; ++ax)
    {
      const int u_col = idxU(r, ax);
      p_triplets.emplace_back(u_col, u_col, wu_diag);
      if (w_du > 0.0 && r < N - 1)
      {
        p_triplets.emplace_back(u_col, idxU(r + 1, ax), -w_du);
      }

      const int p_col = idxP(r, ax);
      p_triplets.emplace_back(p_col, p_col, wp + kDiagReg);
      q(p_col) = -wp * p_ref(r, ax);

      const int v_col = idxV(r, ax);
      p_triplets.emplace_back(v_col, v_col, wv + kDiagReg);
      q(v_col) = -wv * v_ref(r, ax);

      const int a_col = idxA(r, ax);
      p_triplets.emplace_back(a_col, a_col, wa + kDiagReg);
    }

    const int s_col = idxS(r);
    p_triplets.emplace_back(s_col, s_col, ws2_reg);
    q(s_col) = cfg.w_s1;
  }

  Eigen::SparseMatrix<double, Eigen::ColMajor> P_upper(n_vars, n_vars);
  P_upper.setFromTriplets(p_triplets.begin(), p_triplets.end());
  P_upper.makeCompressed();

  // Build sparse constraint matrix A with bounds l <= A * z <= u
  const double inf = std::numeric_limits<double>::infinity();
  const int n_accel_rows = static_cast<int>(accel_bounds.size());
  const int n_vel_rows = static_cast<int>(vel_normals.size());

  std::vector<Eigen::Triplet<double>> a_triplets;
  std::vector<double> l_vec;
  std::vector<double> u_vec;

  const std::size_t est_rows =
      static_cast<std::size_t>(N * (9 + 4 + n_vel_rows + n_accel_rows + (n_cor > 0 ? 32 : 0)));
  l_vec.reserve(est_rows);
  u_vec.reserve(est_rows);
  a_triplets.reserve(est_rows * 4);

  auto pushRowBounds = [&](double lb, double ub) -> int {
    const int row = static_cast<int>(l_vec.size());
    l_vec.push_back(lb);
    u_vec.push_back(ub);
    return row;
  };

  // (A) ZOH triple-integrator dynamics equality constraints (9 * N rows)
  for (int r = 0; r < N; ++r)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      if (r == 0)
      {
        const double rhs_p = p0(ax) + h * v0(ax) + c_p_a * a0_eff(ax);
        const int row_p = pushRowBounds(rhs_p, rhs_p);
        a_triplets.emplace_back(row_p, idxP(0, ax), 1.0);
        a_triplets.emplace_back(row_p, idxU(0, ax), -c_p_u);

        const double rhs_v = v0(ax) + h * a0_eff(ax);
        const int row_v = pushRowBounds(rhs_v, rhs_v);
        a_triplets.emplace_back(row_v, idxV(0, ax), 1.0);
        a_triplets.emplace_back(row_v, idxU(0, ax), -c_v_u);

        const double rhs_a = a0_eff(ax);
        const int row_a = pushRowBounds(rhs_a, rhs_a);
        a_triplets.emplace_back(row_a, idxA(0, ax), 1.0);
        a_triplets.emplace_back(row_a, idxU(0, ax), -h);
      }
      else
      {
        const int row_p = pushRowBounds(0.0, 0.0);
        a_triplets.emplace_back(row_p, idxP(r, ax), 1.0);
        a_triplets.emplace_back(row_p, idxP(r - 1, ax), -1.0);
        a_triplets.emplace_back(row_p, idxV(r - 1, ax), -h);
        a_triplets.emplace_back(row_p, idxA(r - 1, ax), -c_p_a);
        a_triplets.emplace_back(row_p, idxU(r, ax), -c_p_u);

        const int row_v = pushRowBounds(0.0, 0.0);
        a_triplets.emplace_back(row_v, idxV(r, ax), 1.0);
        a_triplets.emplace_back(row_v, idxV(r - 1, ax), -1.0);
        a_triplets.emplace_back(row_v, idxA(r - 1, ax), -h);
        a_triplets.emplace_back(row_v, idxU(r, ax), -c_v_u);

        const int row_a = pushRowBounds(0.0, 0.0);
        a_triplets.emplace_back(row_a, idxA(r, ax), 1.0);
        a_triplets.emplace_back(row_a, idxA(r - 1, ax), -1.0);
        a_triplets.emplace_back(row_a, idxU(r, ax), -h);
      }
    }
  }

  // (B) Jerk box bounds, inscribed 26-hedron velocity bounds (IP-M1), and non-negative slack
  for (int r = 0; r < N; ++r)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      const int row_u = pushRowBounds(-cfg.j_max, cfg.j_max);
      a_triplets.emplace_back(row_u, idxU(r, ax), 1.0);
    }
    for (const auto& n : vel_normals)
    {
      const int row_v = pushRowBounds(-v_apothem, v_apothem);
      if (std::abs(n.x()) > 0.0) a_triplets.emplace_back(row_v, idxV(r, 0), n.x());
      if (std::abs(n.y()) > 0.0) a_triplets.emplace_back(row_v, idxV(r, 1), n.y());
      if (std::abs(n.z()) > 0.0) a_triplets.emplace_back(row_v, idxV(r, 2), n.z());
    }
    const int row_s = pushRowBounds(0.0, inf);
    a_triplets.emplace_back(row_s, idxS(r), 1.0);
  }

  // (C) Compact two-sided 6-DoF thrust envelope: lb <= n^T a_{r+1} <= ub
  if (n_accel_rows > 0)
  {
    for (int r = 0; r < N; ++r)
    {
      for (const auto& br : accel_bounds)
      {
        const int row = pushRowBounds(br.lb, br.ub);
        if (std::abs(br.normal.x()) > 0.0) a_triplets.emplace_back(row, idxA(r, 0), br.normal.x());
        if (std::abs(br.normal.y()) > 0.0) a_triplets.emplace_back(row, idxA(r, 1), br.normal.y());
        if (std::abs(br.normal.z()) > 0.0) a_triplets.emplace_back(row, idxA(r, 2), br.normal.z());
      }
    }
  }

  // (D) Multi-polytope SFC half-space & AABB constraints with p0 containment expansion + slack s_{r+1}
  if (n_cor > 0)
  {
    for (int r = 0; r < N; ++r)
    {
      const int seg_idx = seg_indices.empty()
                              ? std::min(r, n_cor - 1)
                              : seg_indices[static_cast<std::size_t>(r)];
      const SegmentCorridor& cor = corridors[static_cast<std::size_t>(seg_idx)];
      const int s_col = idxS(r);

      // Expand AABB of segment 0 to contain p0 so initial state is never clipped
      Eigen::Vector3d lo_eff = cor.lo;
      Eigen::Vector3d hi_eff = cor.hi;
      if (seg_idx == 0)
      {
        lo_eff = lo_eff.cwiseMin(p0 - Eigen::Vector3d::Constant(1e-3));
        hi_eff = hi_eff.cwiseMax(p0 + Eigen::Vector3d::Constant(1e-3));
      }

      // AABB lower: p_{r+1}(ax) + s_{r+1} >= lo_eff(ax)
      // AABB upper: p_{r+1}(ax) - s_{r+1} <= hi_eff(ax)
      for (int ax = 0; ax < 3; ++ax)
      {
        const int p_col = idxP(r, ax);
        {
          const int row = pushRowBounds(lo_eff(ax), inf);
          a_triplets.emplace_back(row, p_col, 1.0);
          a_triplets.emplace_back(row, s_col, 1.0);
        }
        {
          const int row = pushRowBounds(-inf, hi_eff(ax));
          a_triplets.emplace_back(row, p_col, 1.0);
          a_triplets.emplace_back(row, s_col, -1.0);
        }
      }

      // SFC half-spaces: n^T p_{r+1} + s_{r+1} >= n^T q (unit normal n so s_{r+1} is in meters)
      for (const auto& pl : cor.planes)
      {
        const double n_norm = pl.normal.norm();
        if (n_norm < 1e-9)
        {
          continue;
        }
        const Eigen::Vector3d n = pl.normal / n_norm;
        const double lb = n.dot(pl.point);
        const int row = pushRowBounds(lb, inf);
        if (std::abs(n.x()) > 0.0) a_triplets.emplace_back(row, idxP(r, 0), n.x());
        if (std::abs(n.y()) > 0.0) a_triplets.emplace_back(row, idxP(r, 1), n.y());
        if (std::abs(n.z()) > 0.0) a_triplets.emplace_back(row, idxP(r, 2), n.z());
        a_triplets.emplace_back(row, s_col, 1.0);
      }
    }
  }

  const int n_cons = static_cast<int>(l_vec.size());
  Eigen::SparseMatrix<double, Eigen::ColMajor> A(n_cons, n_vars);
  A.setFromTriplets(a_triplets.begin(), a_triplets.end());
  A.makeCompressed();

  Eigen::VectorXd l = Eigen::Map<const Eigen::VectorXd>(l_vec.data(), n_cons);
  Eigen::VectorXd u = Eigen::Map<const Eigen::VectorXd>(u_vec.data(), n_cons);

  common::OsqpOptions opts;
  opts.eps_abs = cfg.eps;
  opts.eps_rel = cfg.eps;
  opts.max_iter = cfg.max_iter;
  opts.time_limit_s = cfg.time_limit_s;
  opts.polish = cfg.polish;
  opts.warm_start = true;

  common::OsqpWorkspace ws;
  IpcMpcResult res;
  if (!ws.setup(P_upper, q, A, l, u, opts))
  {
    res.status = "setup_failed";
    res.solve_time_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    return res;
  }

  if (warm_start_u != nullptr)
  {
    std::vector<double> x0(static_cast<std::size_t>(n_vars), 0.0);
    Eigen::Vector3d pk = p0;
    Eigen::Vector3d vk = v0;
    Eigen::Vector3d ak = a0_eff;
    for (int r = 0; r < N; ++r)
    {
      const Eigen::Vector3d uk = warm_start_u->row(r).transpose();
      const Eigen::Vector3d p_next = pk + h * vk + c_p_a * ak + c_p_u * uk;
      const Eigen::Vector3d v_next = vk + h * ak + c_v_u * uk;
      const Eigen::Vector3d a_next = ak + h * uk;
      for (int ax = 0; ax < 3; ++ax)
      {
        x0[static_cast<std::size_t>(idxU(r, ax))] = uk(ax);
        x0[static_cast<std::size_t>(idxP(r, ax))] = p_next(ax);
        x0[static_cast<std::size_t>(idxV(r, ax))] = v_next(ax);
        x0[static_cast<std::size_t>(idxA(r, ax))] = a_next(ax);
      }
      x0[static_cast<std::size_t>(idxS(r))] = 0.0;
      pk = p_next;
      vk = v_next;
      ak = a_next;
    }
    ws.warmStartX(x0);
  }

  const auto solved = ws.solve();
  res.solve_time_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
  res.status = solved.status;
  res.success = solved.success && (solved.x.size() == n_vars);

  if (res.success)
  {
    res.U.resize(N, 3);
    double max_s = 0.0;
    for (int r = 0; r < N; ++r)
    {
      res.U(r, 0) = solved.x(idxU(r, 0));
      res.U(r, 1) = solved.x(idxU(r, 1));
      res.U(r, 2) = solved.x(idxU(r, 2));
      max_s = std::max(max_s, std::max(0.0, solved.x(idxS(r))));
    }

    // Roll out predicted states (N+1, 3) with exact ZOH triple integrator
    res.P.resize(N + 1, 3);
    res.V.resize(N + 1, 3);
    res.A.resize(N + 1, 3);
    res.P.row(0) = p0.transpose();
    res.V.row(0) = v0.transpose();
    res.A.row(0) = a0_eff.transpose();
    for (int r = 0; r < N; ++r)
    {
      const Eigen::RowVector3d pr = res.P.row(r);
      const Eigen::RowVector3d vr = res.V.row(r);
      const Eigen::RowVector3d ar = res.A.row(r);
      const Eigen::RowVector3d ur = res.U.row(r);
      res.P.row(r + 1) = pr + h * vr + c_p_a * ar + c_p_u * ur;
      res.V.row(r + 1) = vr + h * ar + c_v_u * ur;
      res.A.row(r + 1) = ar + h * ur;
    }

    // IP-01: Compute max_sfc_slack as the conservative maximum of the QP slack variables
    // and the actual geometric SFC/AABB violation of the rolled-out horizon positions.
    double max_geom_viol = 0.0;
    if (n_cor > 0)
    {
      for (int r = 0; r < N; ++r)
      {
        const int seg_idx = seg_indices.empty()
                                ? std::min(r, n_cor - 1)
                                : seg_indices[static_cast<std::size_t>(r)];
        const SegmentCorridor& cor = corridors[static_cast<std::size_t>(seg_idx)];
        Eigen::Vector3d lo_eff = cor.lo;
        Eigen::Vector3d hi_eff = cor.hi;
        if (seg_idx == 0)
        {
          lo_eff = lo_eff.cwiseMin(p0 - Eigen::Vector3d::Constant(1e-3));
          hi_eff = hi_eff.cwiseMax(p0 + Eigen::Vector3d::Constant(1e-3));
        }
        const Eigen::Vector3d pk = res.P.row(r + 1).transpose();
        for (int ax = 0; ax < 3; ++ax)
        {
          max_geom_viol = std::max(max_geom_viol, lo_eff(ax) - pk(ax));
          max_geom_viol = std::max(max_geom_viol, pk(ax) - hi_eff(ax));
        }
        for (const auto& pl : cor.planes)
        {
          const double n_norm = pl.normal.norm();
          if (n_norm < 1e-9)
          {
            continue;
          }
          const Eigen::Vector3d n = pl.normal / n_norm;
          max_geom_viol = std::max(max_geom_viol, n.dot(pl.point) - n.dot(pk));
        }
      }
    }

    res.max_slack = max_s;
    res.max_sfc_slack = std::max(max_s, max_geom_viol);

    if (cfg.max_accept_sfc_slack_m >= 0.0 && res.max_sfc_slack > cfg.max_accept_sfc_slack_m)
    {
      res.success = false;
      res.status = "sfc_slack_exceeded";
    }
  }

  return res;
}

}  // namespace sobits_intball2_gnc::guidance::ipc_mpc
