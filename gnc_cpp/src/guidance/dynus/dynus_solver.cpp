#include "sobits_intball2_gnc_cpp/guidance/dynus/dynus_solver.hpp"
#include "sobits_intball2_gnc_cpp/guidance/common/osqp_helper.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>

namespace sobits_intball2_gnc::guidance::dynus
{

namespace
{

constexpr double kPi = 3.14159265358979323846;

double wrapToPi(double angle)
{
  double a = std::fmod(angle + kPi, 2.0 * kPi);
  if (a < 0.0) a += 2.0 * kPi;
  return a - kPi;
}

double unwrapNear(double raw, double ref)
{
  return ref + wrapToPi(raw - ref);
}

// Row-normalize (mass * H_world, h) so each row has max(|row|) == 1.0.
void normalizeWrench(const Eigen::MatrixXd& wrench_H_world,
                     const Eigen::VectorXd& wrench_h,
                     double mass,
                     Eigen::MatrixXd& H_eff,
                     Eigen::VectorXd& h_eff)
{
  const Eigen::Index n_rows = wrench_H_world.rows();
  H_eff.resize(n_rows, 3);
  h_eff.resize(n_rows);
  for (Eigen::Index r = 0; r < n_rows; ++r)
  {
    Eigen::RowVector3d row = mass * wrench_H_world.row(r);
    const double scale = row.cwiseAbs().maxCoeff();
    if (scale > 1e-12)
    {
      H_eff.row(r) = row / scale;
      h_eff[r] = wrench_h[r] / scale;
    }
    else
    {
      H_eff.row(r).setZero();
      h_eff[r] = wrench_h[r];
    }
  }
}

Eigen::Vector3d projectAccelToEnvelope(const Eigen::Vector3d& a0,
                                       const Eigen::MatrixXd& H_eff,
                                       const Eigen::VectorXd& h_eff,
                                       const Eigen::Vector3d& a_max_axis,
                                       double ratio)
{
  double max_r = 0.0;
  for (int d = 0; d < 3; ++d)
  {
    if (a_max_axis[d] > 1e-12)
    {
      max_r = std::max(max_r, std::abs(a0[d]) / a_max_axis[d]);
    }
  }
  for (Eigen::Index r = 0; r < H_eff.rows(); ++r)
  {
    if (h_eff[r] > 1e-12)
    {
      const double lhs = H_eff.row(r).dot(a0);
      if (lhs > 0.0)
      {
        max_r = std::max(max_r, lhs / h_eff[r]);
      }
    }
  }
  if (max_r > ratio && max_r > 1e-12)
  {
    return a0 * (ratio / max_r);
  }
  return a0;
}

inline int varIdx(int seg, int cp, int axis)
{
  return (seg * 4 + cp) * 3 + axis;
}

void addUpperTriplet(std::vector<Eigen::Triplet<double>>& triplets,
                     int r,
                     int c,
                     double val)
{
  if (std::abs(val) <= 0.0) return;
  if (r <= c)
  {
    triplets.emplace_back(r, c, val);
  }
  else
  {
    triplets.emplace_back(c, r, val);
  }
}

bool checkDynusTrajFeasibility(const Eigen::VectorXd& x,
                               const std::vector<double>& seg_times,
                               const std::vector<SegmentCorridor>& corridors,
                               const Eigen::MatrixXd& H_eff,
                               const Eigen::VectorXd& h_eff,
                               const Eigen::Matrix4d& M_be2mv,
                               const Eigen::Vector3d& p0,
                               const Eigen::Vector3d& v0,
                               double v_max,
                               const Eigen::Vector3d& a_max_axis,
                               double tol)
{
  const int n_seg = static_cast<int>(seg_times.size());
  for (int i = 0; i < n_seg; ++i)
  {
    const double T = seg_times[static_cast<std::size_t>(i)];
    const double inv_T = 1.0 / T;
    const double inv_T2 = inv_T * inv_T;
    Eigen::Matrix<double, 4, 3> C;
    for (int k = 0; k < 4; ++k)
    {
      for (int d = 0; d < 3; ++d)
      {
        C(k, d) = x[varIdx(i, k, d)];
      }
    }
    if (i == 0)
    {
      const Eigen::Vector3d p_start = C.row(0).transpose();
      const Eigen::Vector3d v_start = (3.0 * inv_T) * (C.row(1) - C.row(0)).transpose();
      if ((p_start - p0).cwiseAbs().maxCoeff() > tol ||
          (v_start - v0).cwiseAbs().maxCoeff() > tol)
      {
        return false;
      }
    }
    const Eigen::Matrix<double, 4, 3> Q_mv = M_be2mv * C;
    const auto& cor = corridors[static_cast<std::size_t>(i)];
    for (int k = 0; k < 4; ++k)
    {
      const Eigen::Vector3d q = Q_mv.row(k).transpose();
      for (int d = 0; d < 3; ++d)
      {
        if (q[d] < cor.lo[d] - tol || q[d] > cor.hi[d] + tol)
        {
          return false;
        }
      }
      for (const auto& pl : cor.planes)
      {
        if (pl.normal.dot(q - pl.point) < -tol)
        {
          return false;
        }
      }
    }
    static constexpr double kInvSqrt2 = 0.70710678118654752440;
    static constexpr double kInvSqrt3 = 0.57735026918962576451;
    static constexpr double kVelDiagDirs[10][3] = {
        { kInvSqrt2,  kInvSqrt2,  0.0},
        { kInvSqrt2, -kInvSqrt2,  0.0},
        { kInvSqrt2,  0.0,        kInvSqrt2},
        { kInvSqrt2,  0.0,       -kInvSqrt2},
        { 0.0,        kInvSqrt2,  kInvSqrt2},
        { 0.0,        kInvSqrt2, -kInvSqrt2},
        { kInvSqrt3,  kInvSqrt3,  kInvSqrt3},
        { kInvSqrt3,  kInvSqrt3, -kInvSqrt3},
        { kInvSqrt3, -kInvSqrt3,  kInvSqrt3},
        { kInvSqrt3, -kInvSqrt3, -kInvSqrt3},
    };
    for (int k = 0; k < 3; ++k)
    {
      if (i == 0 && k == 0) continue;  // fixed to v0
      const Eigen::Vector3d vk = (3.0 * inv_T) * (C.row(k + 1) - C.row(k)).transpose();
      if (vk.cwiseAbs().maxCoeff() > v_max + tol)
      {
        return false;
      }
      for (int m = 0; m < 10; ++m)
      {
        const double proj =
            kVelDiagDirs[m][0] * vk[0] + kVelDiagDirs[m][1] * vk[1] + kVelDiagDirs[m][2] * vk[2];
        if (std::abs(proj) > v_max + tol)
        {
          return false;
        }
      }
    }
    const Eigen::Vector3d a0 = (6.0 * inv_T2) * (C.row(2) - 2.0 * C.row(1) + C.row(0)).transpose();
    const Eigen::Vector3d a1 = (6.0 * inv_T2) * (C.row(3) - 2.0 * C.row(2) + C.row(1)).transpose();
    for (int d = 0; d < 3; ++d)
    {
      if (std::abs(a0[d]) > a_max_axis[d] + tol ||
          std::abs(a1[d]) > a_max_axis[d] + tol)
      {
        return false;
      }
    }
    if (H_eff.rows() > 0)
    {
      for (Eigen::Index r = 0; r < H_eff.rows(); ++r)
      {
        if (H_eff.row(r).dot(a0) > h_eff[r] + tol ||
            H_eff.row(r).dot(a1) > h_eff[r] + tol)
        {
          return false;
        }
      }
    }
  }
  return true;
}

std::array<Eigen::Matrix<double, 4, 3>, 3> computeN3ClosedForm(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::Vector3d& pf,
    double T_stop)
{
  const double h = T_stop / 3.0;
  std::array<Eigen::Matrix<double, 4, 3>, 3> C;

  const Eigen::Vector3d c00 = p0;
  const Eigen::Vector3d c01 = p0 + (h / 3.0) * v0;
  const Eigen::Vector3d c02 = 2.0 * c01 - c00 + (h * h / 6.0) * a0;

  const Eigen::Vector3d c03 = (pf + 7.0 * c02 - 2.0 * c01) / 6.0;
  const Eigen::Vector3d c13 = (3.0 * pf - c02 + 2.0 * c03) / 4.0;
  const Eigen::Vector3d c10 = c03;
  const Eigen::Vector3d c11 = 2.0 * c03 - c02;
  const Eigen::Vector3d c12 = 2.0 * c13 - pf;
  const Eigen::Vector3d c20 = c13;

  C[0].row(0) = c00.transpose();
  C[0].row(1) = c01.transpose();
  C[0].row(2) = c02.transpose();
  C[0].row(3) = c03.transpose();

  C[1].row(0) = c10.transpose();
  C[1].row(1) = c11.transpose();
  C[1].row(2) = c12.transpose();
  C[1].row(3) = c13.transpose();

  C[2].row(0) = c20.transpose();
  C[2].row(1) = pf.transpose();
  C[2].row(2) = pf.transpose();
  C[2].row(3) = pf.transpose();

  return C;
}

Eigen::Vector3d evalCubicBezier(const Eigen::Matrix<double, 4, 3>& cp, double u)
{
  const double om = 1.0 - u;
  const double b0 = om * om * om;
  const double b1 = 3.0 * om * om * u;
  const double b2 = 3.0 * om * u * u;
  const double b3 = u * u * u;
  return (b0 * cp.row(0) + b1 * cp.row(1) + b2 * cp.row(2) + b3 * cp.row(3)).transpose();
}

double computeCurveMinClearance(const std::array<Eigen::Matrix<double, 4, 3>, 3>& C,
                                const Eigen::MatrixXd& obstacle_points)
{
  if (obstacle_points.rows() == 0)
  {
    return std::numeric_limits<double>::infinity();
  }
  double min_d2 = std::numeric_limits<double>::infinity();
  constexpr int kSamplesPerSeg = 10;
  for (int seg = 0; seg < 3; ++seg)
  {
    const int n_end = (seg == 2) ? kSamplesPerSeg : (kSamplesPerSeg - 1);
    for (int s = 0; s <= n_end; ++s)
    {
      const double u = static_cast<double>(s) / static_cast<double>(kSamplesPerSeg);
      const Eigen::Vector3d p = evalCubicBezier(C[static_cast<std::size_t>(seg)], u);
      const Eigen::VectorXd d2 = (obstacle_points.rowwise() - p.transpose()).rowwise().squaredNorm();
      min_d2 = std::min(min_d2, d2.minCoeff());
    }
  }
  return std::sqrt(std::max(0.0, min_d2));
}

// Clamped uniform cubic B-spline knots on [0, 1] for M control points (M >= 4).
std::vector<double> clampedCubicKnots(int M)
{
  constexpr int p = 3;
  const int n_knots = M + p + 1;
  std::vector<double> knots(static_cast<std::size_t>(n_knots), 0.0);
  const int n_spans = M - p;
  for (int i = 0; i <= p; ++i)
  {
    knots[static_cast<std::size_t>(i)] = 0.0;
    knots[static_cast<std::size_t>(n_knots - 1 - i)] = 1.0;
  }
  for (int j = 1; j < n_spans; ++j)
  {
    knots[static_cast<std::size_t>(p + j)] =
        static_cast<double>(j) / static_cast<double>(n_spans);
  }
  return knots;
}

// Cox-de Boor evaluation of B-spline basis of degree p at u in [0, 1].
Eigen::VectorXd evalBSplineBasis(int M, int p, const std::vector<double>& knots, double u)
{
  Eigen::VectorXd N = Eigen::VectorXd::Zero(M);
  const double uc = std::clamp(u, 0.0, 1.0);
  if (uc >= 1.0 - 1e-15)
  {
    N[M - 1] = 1.0;
    return N;
  }
  // Degree 0
  for (int i = 0; i < M; ++i)
  {
    if (uc >= knots[static_cast<std::size_t>(i)] &&
        uc < knots[static_cast<std::size_t>(i + 1)])
    {
      N[i] = 1.0;
    }
  }
  // Elevate degree 1..p
  for (int d = 1; d <= p; ++d)
  {
    Eigen::VectorXd N_next = Eigen::VectorXd::Zero(M);
    for (int i = 0; i < M; ++i)
    {
      const double denom1 = knots[static_cast<std::size_t>(i + d)] -
                            knots[static_cast<std::size_t>(i)];
      if (denom1 > 1e-15 && N[i] != 0.0)
      {
        N_next[i] += ((uc - knots[static_cast<std::size_t>(i)]) / denom1) * N[i];
      }
      if (i + 1 < M)
      {
        const double denom2 = knots[static_cast<std::size_t>(i + d + 1)] -
                              knots[static_cast<std::size_t>(i + 1)];
        if (denom2 > 1e-15 && N[i + 1] != 0.0)
        {
          N_next[i] += ((knots[static_cast<std::size_t>(i + d + 1)] - uc) / denom2) * N[i + 1];
        }
      }
    }
    N = N_next;
  }
  return N;
}

// Exact derivative d(psi)/du of a cubic clamped B-spline with control points q (size M).
double evalBSplineDerivU(const Eigen::VectorXd& q,
                         const std::vector<double>& knots,
                         double u)
{
  const int M = static_cast<int>(q.size());
  constexpr int p = 3;
  // Derivative is a degree-(p-1) B-spline on knots[1 .. end-1] with M-1 control points:
  //   d_j = p / (knots[j+p+1] - knots[j+1]) * (q[j+1] - q[j])
  std::vector<double> d_knots(knots.begin() + 1, knots.end() - 1);
  const Eigen::VectorXd B2 = evalBSplineBasis(M - 1, p - 1, d_knots, u);
  double deriv = 0.0;
  for (int j = 0; j < M - 1; ++j)
  {
    const double span = knots[static_cast<std::size_t>(j + p + 1)] -
                        knots[static_cast<std::size_t>(j + 1)];
    if (span > 1e-15)
    {
      const double dj = (static_cast<double>(p) / span) * (q[j + 1] - q[j]);
      deriv += B2[j] * dj;
    }
  }
  return deriv;
}

Eigen::Vector3d interpRows(const std::vector<double>& times,
                           const Eigen::MatrixXd& data,
                           double t)
{
  const std::size_t K = times.size();
  if (t <= times.front()) return data.row(0).transpose();
  if (t >= times.back()) return data.row(static_cast<Eigen::Index>(K - 1)).transpose();
  auto it = std::upper_bound(times.begin(), times.end(), t);
  const std::size_t hi = static_cast<std::size_t>(it - times.begin());
  const std::size_t lo = hi - 1;
  const double dt = times[hi] - times[lo];
  const double alpha = (dt > 1e-12) ? ((t - times[lo]) / dt) : 0.0;
  return ((1.0 - alpha) * data.row(static_cast<Eigen::Index>(lo)) +
          alpha * data.row(static_cast<Eigen::Index>(hi)))
      .transpose();
}

}  // namespace

Eigen::Matrix4d bezierToMinvoMatrix()
{
  // Cubic MINVO basis on u in [0, 1] (Tordesillas & How, MIT ACL DYNUS, BSD-3-Clause):
  //   m(u) = A_mv * [u^3, u^2, u, 1]^T
  //   b(u) = A_be * [u^3, u^2, u, 1]^T
  //   q_mv^T m(u) = c_be^T b(u)  <=>  q_mv = (A_mv^{-T} * A_be^T) * c_be
  Eigen::Matrix4d A_mv;
  A_mv << -3.4416308968564118,  6.9895481477801393, -4.4622887507045297, 0.9143714997808023,
           6.6792587327074839, -11.8459899015567469, 5.2523596690684613, 0.0,
          -6.6792587327074839,  8.1917862965657040, -1.5981560640774179, 0.0856285002191977,
           3.4416308968564118, -3.3353445427890960,  0.8080851457134866, 0.0;

  Eigen::Matrix4d A_be;
  A_be << -1.0,  3.0, -3.0, 1.0,
           3.0, -6.0,  3.0, 0.0,
          -3.0,  3.0,  0.0, 0.0,
           1.0,  0.0,  0.0, 0.0;

  return A_mv.inverse().transpose() * A_be.transpose();
}

DynusTrajResult solveDynusTraj(
    const std::vector<Eigen::Vector3d>& waypoints,
    const std::vector<double>& base_seg_times,
    const std::vector<SegmentCorridor>& corridors,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const DynusTrajConfig& cfg)
{
  const int n_seg = static_cast<int>(base_seg_times.size());
  if (n_seg <= 0 || static_cast<int>(waypoints.size()) != n_seg + 1 ||
      static_cast<int>(corridors.size()) != n_seg)
  {
    throw std::invalid_argument("solveDynusTraj: waypoints/base_seg_times/corridors size mismatch");
  }
  for (int i = 0; i < n_seg; ++i)
  {
    const double t_i = base_seg_times[static_cast<std::size_t>(i)];
    if (!std::isfinite(t_i) || t_i <= 0.0)
    {
      throw std::invalid_argument("solveDynusTraj: base_seg_times must be positive finite");
    }
  }
  const bool has_wrench = (wrench_H_world.rows() > 0);
  if (has_wrench && (wrench_H_world.cols() != 3 || wrench_h.size() != wrench_H_world.rows()))
  {
    throw std::invalid_argument("solveDynusTraj: wrench_H_world must be (R, 3) matching wrench_h (R)");
  }
  if (!std::isfinite(cfg.v_max) || cfg.v_max <= 0.0 || !std::isfinite(cfg.j_max) ||
      cfg.j_max <= 0.0 || !std::isfinite(cfg.mass) || cfg.mass <= 0.0)
  {
    throw std::invalid_argument("solveDynusTraj: v_max, j_max, mass must be positive finite");
  }
  for (const auto& wp : waypoints)
  {
    if (!wp.allFinite())
    {
      throw std::invalid_argument("solveDynusTraj: waypoints must be finite");
    }
  }
  if (!cfg.v0.allFinite() || !cfg.a0.allFinite() || !cfg.v_goal.allFinite() ||
      !cfg.a_max_axis.allFinite())
  {
    throw std::invalid_argument("solveDynusTraj: v0, a0, v_goal, a_max_axis must be finite");
  }
  if (has_wrench && (!wrench_H_world.allFinite() || !wrench_h.allFinite()))
  {
    throw std::invalid_argument("solveDynusTraj: wrench_H_world and wrench_h must be finite");
  }

  Eigen::MatrixXd H_eff;
  Eigen::VectorXd h_eff;
  if (has_wrench)
  {
    normalizeWrench(wrench_H_world, wrench_h, cfg.mass, H_eff, h_eff);
  }

  const Eigen::Matrix4d M_be2mv = bezierToMinvoMatrix();
  const std::vector<double> factors =
      cfg.time_factors.empty() ? std::vector<double>{0.85, 1.0, 1.2, 1.5, 2.0} : cfg.time_factors;

  Eigen::Vector3d a0_cur = projectAccelToEnvelope(
      cfg.a0, H_eff, h_eff, cfg.a_max_axis, cfg.a0_proj_ratio);

  const int n_vars = 12 * n_seg;
  const double inf = std::numeric_limits<double>::infinity();

  DynusTrajResult out;
  out.status = "unsolved";
  out.a0_used = a0_cur;

  const auto t_budget_start = std::chrono::steady_clock::now();
  const bool has_total_budget = (std::isfinite(cfg.total_time_budget_s) && cfg.total_time_budget_s > 0.0);
  bool budget_exhausted = false;

  const int max_decays = std::max(0, cfg.max_a0_decays);
  for (int decay = 0; decay <= max_decays && !budget_exhausted; ++decay)
  {
    for (double factor : factors)
    {
      if (!std::isfinite(factor) || factor <= 0.0) continue;
      double iter_time_limit = cfg.time_limit_s;
      if (has_total_budget)
      {
        const double elapsed_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_budget_start).count();
        const double remaining_s = cfg.total_time_budget_s - elapsed_s;
        if (remaining_s <= 0.005)
        {
          budget_exhausted = true;
          if (out.status == "unsolved")
          {
            out.status = "time_budget_exceeded";
          }
          break;
        }
        iter_time_limit = std::min(iter_time_limit, remaining_s);
      }

      std::vector<double> seg_times(static_cast<std::size_t>(n_seg));
      for (int i = 0; i < n_seg; ++i)
      {
        seg_times[static_cast<std::size_t>(i)] =
            factor * base_seg_times[static_cast<std::size_t>(i)];
      }

      // Build strictly upper-triangular P and linear term q.
      std::vector<Eigen::Triplet<double>> P_trips;
      P_trips.reserve(static_cast<std::size_t>(n_seg * 40 + n_vars));
      Eigen::VectorXd q = Eigen::VectorXd::Zero(n_vars);

      // Jerk Hessian: w_jerk * sum_i T_i * ||j_i||^2
      //   j_i = (6 / T_i^3) * (-c0 + 3 c1 - 3 c2 + c3)
      //   => 0.5 * x^T P x has weight 2 * w_jerk * (36 / T_i^5) * d * d^T
      static constexpr double kJerkCoeff[4] = {-1.0, 3.0, -3.0, 1.0};
      for (int i = 0; i < n_seg; ++i)
      {
        const double T = seg_times[static_cast<std::size_t>(i)];
        const double T5 = T * T * T * T * T;
        const double scale = 2.0 * cfg.w_jerk * 36.0 / std::max(T5, 1e-9);
        for (int d = 0; d < 3; ++d)
        {
          for (int a = 0; a < 4; ++a)
          {
            for (int b = a; b < 4; ++b)
            {
              addUpperTriplet(P_trips, varIdx(i, a, d), varIdx(i, b, d),
                              scale * kJerkCoeff[a] * kJerkCoeff[b]);
            }
          }
        }
      }

      // Interior waypoint regularization: w_wp * ||c_{i,3} - waypoints[i+1]||^2
      if (cfg.w_wp > 0.0)
      {
        for (int i = 0; i < n_seg - 1; ++i)
        {
          const Eigen::Vector3d& wp = waypoints[static_cast<std::size_t>(i + 1)];
          for (int d = 0; d < 3; ++d)
          {
            const int idx = varIdx(i, 3, d);
            addUpperTriplet(P_trips, idx, idx, 2.0 * cfg.w_wp);
            q[idx] -= 2.0 * cfg.w_wp * wp[d];
          }
        }
      }

      // Terminal position soft penalty: w_goal_pos * ||c_{last,3} - waypoints[n_seg]||^2
      if (cfg.w_goal_pos > 0.0)
      {
        const Eigen::Vector3d& p_goal = waypoints[static_cast<std::size_t>(n_seg)];
        for (int d = 0; d < 3; ++d)
        {
          const int idx = varIdx(n_seg - 1, 3, d);
          addUpperTriplet(P_trips, idx, idx, 2.0 * cfg.w_goal_pos);
          q[idx] -= 2.0 * cfg.w_goal_pos * p_goal[d];
        }
      }

      // Terminal velocity soft penalty: w_goal_vel * ||(3/T_last)*(c_{last,3} - c_{last,2}) - v_goal||^2
      if (cfg.w_goal_vel > 0.0)
      {
        const double s = 3.0 / seg_times.back();
        const double w2s2 = 2.0 * cfg.w_goal_vel * s * s;
        const double w2s = 2.0 * cfg.w_goal_vel * s;
        for (int d = 0; d < 3; ++d)
        {
          const int idx2 = varIdx(n_seg - 1, 2, d);
          const int idx3 = varIdx(n_seg - 1, 3, d);
          addUpperTriplet(P_trips, idx2, idx2, w2s2);
          addUpperTriplet(P_trips, idx3, idx3, w2s2);
          addUpperTriplet(P_trips, idx2, idx3, -w2s2);
          q[idx3] -= w2s * cfg.v_goal[d];
          q[idx2] += w2s * cfg.v_goal[d];
        }
      }

      // Small diagonal regularization for strict positive definiteness.
      for (int v = 0; v < n_vars; ++v)
      {
        addUpperTriplet(P_trips, v, v, 1e-8);
      }

      Eigen::SparseMatrix<double, Eigen::ColMajor> P(n_vars, n_vars);
      P.setFromTriplets(P_trips.begin(), P_trips.end());
      P.makeCompressed();

      // Build constraints A, l, u.
      std::vector<Eigen::Triplet<double>> A_trips;
      std::vector<double> l_vec;
      std::vector<double> u_vec;
      auto addRow = [&](double lo, double hi) -> int {
        const int r = static_cast<int>(l_vec.size());
        l_vec.push_back(lo);
        u_vec.push_back(hi);
        return r;
      };

      // 1) Start boundary equalities (p0, v0, a0).
      const double T0 = seg_times[0];
      for (int d = 0; d < 3; ++d)
      {
        // p(0) = c_{0,0} = p0
        const int r_p = addRow(waypoints[0][d], waypoints[0][d]);
        A_trips.emplace_back(r_p, varIdx(0, 0, d), 1.0);

        // v(0) = (3/T0)*(c_{0,1} - c_{0,0}) = v0
        const double rhs_v = (T0 / 3.0) * cfg.v0[d];
        const int r_v = addRow(rhs_v, rhs_v);
        A_trips.emplace_back(r_v, varIdx(0, 1, d), 1.0);
        A_trips.emplace_back(r_v, varIdx(0, 0, d), -1.0);

        // a(0) = (6/T0^2)*(c_{0,2} - 2 c_{0,1} + c_{0,0}) = a0_cur
        const double rhs_a = (T0 * T0 / 6.0) * a0_cur[d];
        const int r_a = addRow(rhs_a, rhs_a);
        A_trips.emplace_back(r_a, varIdx(0, 2, d), 1.0);
        A_trips.emplace_back(r_a, varIdx(0, 1, d), -2.0);
        A_trips.emplace_back(r_a, varIdx(0, 0, d), 1.0);
      }

      // 2) C^2 continuity equalities between segment i and i+1.
      for (int i = 0; i < n_seg - 1; ++i)
      {
        const double Ti = seg_times[static_cast<std::size_t>(i)];
        const double Tn = seg_times[static_cast<std::size_t>(i + 1)];
        const double Tmax = std::max(Ti, Tn);
        const double s1_i = Tmax / Ti;
        const double s1_n = Tmax / Tn;
        const double s2_i = (Tmax * Tmax) / (Ti * Ti);
        const double s2_n = (Tmax * Tmax) / (Tn * Tn);

        for (int d = 0; d < 3; ++d)
        {
          // C^0: c_{i,3} - c_{i+1,0} = 0
          const int r0 = addRow(0.0, 0.0);
          A_trips.emplace_back(r0, varIdx(i, 3, d), 1.0);
          A_trips.emplace_back(r0, varIdx(i + 1, 0, d), -1.0);

          // C^1: (Tmax/Ti)*(c_{i,3} - c_{i,2}) - (Tmax/Tn)*(c_{i+1,1} - c_{i+1,0}) = 0
          const int r1 = addRow(0.0, 0.0);
          A_trips.emplace_back(r1, varIdx(i, 3, d), s1_i);
          A_trips.emplace_back(r1, varIdx(i, 2, d), -s1_i);
          A_trips.emplace_back(r1, varIdx(i + 1, 1, d), -s1_n);
          A_trips.emplace_back(r1, varIdx(i + 1, 0, d), s1_n);

          // C^2: (Tmax/Ti)^2*(c_{i,3} - 2 c_{i,2} + c_{i,1})
          //    - (Tmax/Tn)^2*(c_{i+1,2} - 2 c_{i+1,1} + c_{i+1,0}) = 0
          const int r2 = addRow(0.0, 0.0);
          A_trips.emplace_back(r2, varIdx(i, 3, d), s2_i);
          A_trips.emplace_back(r2, varIdx(i, 2, d), -2.0 * s2_i);
          A_trips.emplace_back(r2, varIdx(i, 1, d), s2_i);
          A_trips.emplace_back(r2, varIdx(i + 1, 2, d), -s2_n);
          A_trips.emplace_back(r2, varIdx(i + 1, 1, d), 2.0 * s2_n);
          A_trips.emplace_back(r2, varIdx(i + 1, 0, d), -s2_n);
        }
      }

      // 3) Per-segment MINVO corridor, velocity, acceleration/wrench, and jerk inequalities.
      for (int i = 0; i < n_seg; ++i)
      {
        const double T = seg_times[static_cast<std::size_t>(i)];
        const auto& cor = corridors[static_cast<std::size_t>(i)];

        // 3a) MINVO position control points q_{i,k}^{mv} inside ST-SFC (box + half-spaces).
        for (int k = 0; k < 4; ++k)
        {
          for (int d = 0; d < 3; ++d)
          {
            const int r_box = addRow(cor.lo[d], cor.hi[d]);
            for (int j = 0; j < 4; ++j)
            {
              const double w = M_be2mv(k, j);
              if (std::abs(w) > 1e-15)
              {
                A_trips.emplace_back(r_box, varIdx(i, j, d), w);
              }
            }
          }
          for (const auto& pl : cor.planes)
          {
            const int r_pl = addRow(pl.normal.dot(pl.point), inf);
            for (int j = 0; j < 4; ++j)
            {
              const double w = M_be2mv(k, j);
              if (std::abs(w) > 1e-15)
              {
                for (int d = 0; d < 3; ++d)
                {
                  const double coeff = w * pl.normal[d];
                  if (std::abs(coeff) > 1e-15)
                  {
                    A_trips.emplace_back(r_pl, varIdx(i, j, d), coeff);
                  }
                }
              }
            }
          }
        }

        // 3b) Velocity control points (3 per segment): 26-face L2 polyhedron |u . v_{i,k}| <= v_max.
        static constexpr double kInvSqrt2 = 0.70710678118654752440;
        static constexpr double kInvSqrt3 = 0.57735026918962576451;
        static constexpr double kVelDiagDirs[10][3] = {
            { kInvSqrt2,  kInvSqrt2,  0.0},
            { kInvSqrt2, -kInvSqrt2,  0.0},
            { kInvSqrt2,  0.0,        kInvSqrt2},
            { kInvSqrt2,  0.0,       -kInvSqrt2},
            { 0.0,        kInvSqrt2,  kInvSqrt2},
            { 0.0,        kInvSqrt2, -kInvSqrt2},
            { kInvSqrt3,  kInvSqrt3,  kInvSqrt3},
            { kInvSqrt3,  kInvSqrt3, -kInvSqrt3},
            { kInvSqrt3, -kInvSqrt3,  kInvSqrt3},
            { kInvSqrt3, -kInvSqrt3, -kInvSqrt3},
        };
        const double v_bound = cfg.v_max * (T / 3.0);
        for (int k = 0; k < 3; ++k)
        {
          if (i == 0 && k == 0) continue;  // fixed by v(0) = v0
          for (int d = 0; d < 3; ++d)
          {
            const int r_vel = addRow(-v_bound, v_bound);
            A_trips.emplace_back(r_vel, varIdx(i, k + 1, d), 1.0);
            A_trips.emplace_back(r_vel, varIdx(i, k, d), -1.0);
          }
          for (int m = 0; m < 10; ++m)
          {
            const int r_vd = addRow(-v_bound, v_bound);
            for (int d = 0; d < 3; ++d)
            {
              const double c = kVelDiagDirs[m][d];
              if (std::abs(c) > 1e-15)
              {
                A_trips.emplace_back(r_vd, varIdx(i, k + 1, d), c);
                A_trips.emplace_back(r_vd, varIdx(i, k, d), -c);
              }
            }
          }
        }

        // 3c) Acceleration control points (2 per segment: a_{i,0}, a_{i,1}):
        //     Per-axis box AND 24-face 6-DoF wrench envelope H_w (m a_{i,k}) <= h_w.
        const double a_scale = (T * T) / 6.0;
        for (int k = 0; k < 2; ++k)
        {
          for (int d = 0; d < 3; ++d)
          {
            const double a_bound = cfg.a_max_axis[d] * a_scale;
            const int r_acc = addRow(-a_bound, a_bound);
            A_trips.emplace_back(r_acc, varIdx(i, k + 2, d), 1.0);
            A_trips.emplace_back(r_acc, varIdx(i, k + 1, d), -2.0);
            A_trips.emplace_back(r_acc, varIdx(i, k, d), 1.0);
          }
          if (has_wrench)
          {
            for (Eigen::Index r = 0; r < H_eff.rows(); ++r)
            {
              const int r_w = addRow(-inf, h_eff[r] * a_scale);
              for (int d = 0; d < 3; ++d)
              {
                const double h_rd = H_eff(r, d);
                if (std::abs(h_rd) > 1e-15)
                {
                  A_trips.emplace_back(r_w, varIdx(i, k + 2, d), h_rd);
                  A_trips.emplace_back(r_w, varIdx(i, k + 1, d), -2.0 * h_rd);
                  A_trips.emplace_back(r_w, varIdx(i, k, d), h_rd);
                }
              }
            }
          }
        }

        // 3d) Jerk bound: |j_i| <= j_max.
        const double j_bound = cfg.j_max * (T * T * T) / 6.0;
        for (int d = 0; d < 3; ++d)
        {
          const int r_j = addRow(-j_bound, j_bound);
          A_trips.emplace_back(r_j, varIdx(i, 3, d), 1.0);
          A_trips.emplace_back(r_j, varIdx(i, 2, d), -3.0);
          A_trips.emplace_back(r_j, varIdx(i, 1, d), 3.0);
          A_trips.emplace_back(r_j, varIdx(i, 0, d), -1.0);
        }
      }

      const int n_rows = static_cast<int>(l_vec.size());
      Eigen::SparseMatrix<double, Eigen::ColMajor> A(n_rows, n_vars);
      A.setFromTriplets(A_trips.begin(), A_trips.end());
      A.makeCompressed();

      Eigen::VectorXd l = Eigen::Map<const Eigen::VectorXd>(l_vec.data(), n_rows);
      Eigen::VectorXd u = Eigen::Map<const Eigen::VectorXd>(u_vec.data(), n_rows);

      common::OsqpOptions opts;
      opts.eps_abs = cfg.eps;
      opts.eps_rel = cfg.eps;
      opts.max_iter = cfg.max_iter;
      opts.time_limit_s = iter_time_limit;
      opts.polish = cfg.polish;
      opts.warm_start = false;

      const auto solved = common::solveOsqpOnce(P, q, A, l, u, opts);
      out.status = solved.status;
      if (solved.success &&
          checkDynusTrajFeasibility(solved.x, seg_times, corridors, H_eff, h_eff,
                                    M_be2mv, waypoints[0], cfg.v0, cfg.v_max,
                                    cfg.a_max_axis, cfg.feasibility_tol))
      {
        out.success = true;
        out.chosen_factor = factor;
        out.a0_decay_steps = decay;
        out.a0_used = a0_cur;
        out.seg_times = std::move(seg_times);
        out.bezier_cps_flat.assign(solved.x.data(), solved.x.data() + solved.x.size());

        out.minvo_cps_flat.resize(static_cast<std::size_t>(n_vars));
        for (int i = 0; i < n_seg; ++i)
        {
          Eigen::Matrix<double, 4, 3> C;
          for (int k = 0; k < 4; ++k)
          {
            for (int d = 0; d < 3; ++d)
            {
              C(k, d) = solved.x[varIdx(i, k, d)];
            }
          }
          const Eigen::Matrix<double, 4, 3> Q_mv = M_be2mv * C;
          for (int k = 0; k < 4; ++k)
          {
            for (int d = 0; d < 3; ++d)
            {
              out.minvo_cps_flat[static_cast<std::size_t>(varIdx(i, k, d))] = Q_mv(k, d);
            }
          }
        }
        return out;
      }
    }

    // All factors failed: decay a0 by a0_decay (0.5x) and retry.
    if (a0_cur.norm() < 1e-9)
    {
      break;
    }
    a0_cur *= cfg.a0_decay;
  }

  return out;
}

DynusSafeResult solveDynusSafeClosedForm(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::Vector3d& heading_dir,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const Eigen::MatrixXd& obstacle_points,
    const DynusSafeConfig& cfg)
{
  if (cfg.a_brake <= 0.0 || cfg.v_max <= 0.0 || cfg.mass <= 0.0)
  {
    throw std::invalid_argument("solveDynusSafeClosedForm: a_brake, v_max, mass must be positive");
  }
  const bool has_wrench = (wrench_H_world.rows() > 0);
  if (has_wrench && (wrench_H_world.cols() != 3 || wrench_h.size() != wrench_H_world.rows()))
  {
    throw std::invalid_argument("solveDynusSafeClosedForm: wrench_H_world/wrench_h mismatch");
  }
  if (obstacle_points.rows() > 0 && obstacle_points.cols() != 3)
  {
    throw std::invalid_argument("solveDynusSafeClosedForm: obstacle_points must have 3 columns");
  }
  if (!p0.allFinite() || !v0.allFinite() || !a0.allFinite() || !heading_dir.allFinite() ||
      !cfg.a_max_axis.allFinite())
  {
    throw std::invalid_argument("solveDynusSafeClosedForm: state and limit vectors must be finite");
  }

  Eigen::MatrixXd H_eff;
  Eigen::VectorXd h_eff;
  if (has_wrench)
  {
    normalizeWrench(wrench_H_world, wrench_h, cfg.mass, H_eff, h_eff);
  }

  const Eigen::Vector3d a0_proj = projectAccelToEnvelope(
      a0, H_eff, h_eff, cfg.a_max_axis, 0.95);

  const double v_norm = v0.norm();
  Eigen::Vector3d d_hat;
  if (v_norm > 1e-3)
  {
    d_hat = v0 / v_norm;
  }
  else if (heading_dir.norm() > 1e-6)
  {
    d_hat = heading_dir.normalized();
  }
  else
  {
    d_hat = Eigen::Vector3d(1.0, 0.0, 0.0);
  }

  // Cap effective braking deceleration by the directional wrench/axis envelope
  // along -d_hat (accounting for ~1.5x peak-to-mean deceleration in N=3 Bezier).
  double a_brake_eff = cfg.a_brake;
  {
    const Eigen::Vector3d brake_dir = -d_hat;
    double dir_ratio = 0.0;
    for (int d = 0; d < 3; ++d)
    {
      if (cfg.a_max_axis[d] > 1e-12)
      {
        dir_ratio = std::max(dir_ratio, std::abs(brake_dir[d]) / cfg.a_max_axis[d]);
      }
    }
    if (has_wrench)
    {
      for (Eigen::Index r = 0; r < H_eff.rows(); ++r)
      {
        if (h_eff[r] > 1e-12)
        {
          const double lhs = H_eff.row(r).dot(brake_dir);
          if (lhs > 0.0)
          {
            dir_ratio = std::max(dir_ratio, lhs / h_eff[r]);
          }
        }
      }
    }
    if (dir_ratio > 1e-12)
    {
      const double a_dir_max = 1.0 / dir_ratio;
      a_brake_eff = std::max(0.005, std::min(cfg.a_brake, 0.55 * a_dir_max));
    }
  }

  const double d_stop = std::max(
      cfg.min_stop_dist_m,
      (v_norm * v_norm) / (2.0 * a_brake_eff) + cfg.stop_margin_m);

  // Construct orthonormal lateral basis (u1, u2) perpendicular to d_hat.
  const Eigen::Vector3d ref_up =
      (std::abs(d_hat.z()) < 0.9) ? Eigen::Vector3d(0.0, 0.0, 1.0)
                                  : Eigen::Vector3d(1.0, 0.0, 0.0);
  const Eigen::Vector3d u1 = ref_up.cross(d_hat).normalized();
  const Eigen::Vector3d u2 = d_hat.cross(u1).normalized();

  const double max_T_stop =
      (std::isfinite(cfg.max_T_stop_s) && cfg.max_T_stop_s > 0.0) ? cfg.max_T_stop_s : 30.0;

  auto buildCandidate = [&](const Eigen::Vector3d& pf, int cand_idx) -> DynusSafeResult {
    const double dist = (pf - p0).norm();
    double T_stop = std::min(max_T_stop, std::max(1.5, 2.0 * dist / std::max(v_norm, 0.05)));
    Eigen::Vector3d a0_cand = a0_proj;
    double prev_v_ratio = std::numeric_limits<double>::infinity();
    double prev_max_ratio = std::numeric_limits<double>::infinity();
    std::array<Eigen::Matrix<double, 4, 3>, 3> C;
    std::array<Eigen::Matrix<double, 4, 3>, 3> best_C;
    double best_T_stop = T_stop;
    double best_viol = std::numeric_limits<double>::infinity();

    const int max_stretch_iters = std::max(0, cfg.max_time_stretch_iters);
    for (int iter = 0; iter <= max_stretch_iters; ++iter)
    {
      C = computeN3ClosedForm(p0, v0, a0_cand, pf, T_stop);
      const double h = T_stop / 3.0;
      const double inv_h2 = 1.0 / (h * h);

      // Unique acceleration vertices of the 3 piecewise-linear acceleration segments:
      // a_{0,0}, a_{0,1} (= a_{1,0}), a_{1,1} (= a_{2,0}), a_{2,1} (= 0).
      const std::array<Eigen::Vector3d, 3> a_verts = {
          (6.0 * inv_h2) * (C[0].row(2) - 2.0 * C[0].row(1) + C[0].row(0)).transpose(),
          (6.0 * inv_h2) * (C[0].row(3) - 2.0 * C[0].row(2) + C[0].row(1)).transpose(),
          (6.0 * inv_h2) * (C[1].row(3) - 2.0 * C[1].row(2) + C[1].row(1)).transpose(),
      };

      double max_ratio = 0.0;
      for (const auto& ak : a_verts)
      {
        for (int d = 0; d < 3; ++d)
        {
          if (cfg.a_max_axis[d] > 1e-12)
          {
            max_ratio = std::max(max_ratio, std::abs(ak[d]) / cfg.a_max_axis[d]);
          }
        }
        if (has_wrench)
        {
          for (Eigen::Index r = 0; r < H_eff.rows(); ++r)
          {
            if (h_eff[r] > 1e-12)
            {
              const double lhs = H_eff.row(r).dot(ak);
              if (lhs > 0.0)
              {
                max_ratio = std::max(max_ratio, lhs / h_eff[r]);
              }
            }
          }
        }
      }

      // Also enforce continuous-time velocity cap across all 3 Bezier segments
      // (allow current initial speed if v0 already slightly exceeds v_max).
      const double v_cap = std::max(cfg.v_max, v_norm * 1.02);
      const double inv_h = 1.0 / h;
      double v_ratio = 0.0;
      for (int seg = 0; seg < 3; ++seg)
      {
        for (int k = 0; k < 3; ++k)
        {
          const Eigen::Vector3d vk =
              (3.0 * inv_h) * (C[static_cast<std::size_t>(seg)].row(k + 1) -
                               C[static_cast<std::size_t>(seg)].row(k))
                                  .transpose();
          v_ratio = std::max(v_ratio, vk.norm() / v_cap);
        }
      }

      const double viol = std::max(0.0, max_ratio - cfg.envelope_safety_ratio) +
                          std::max(0.0, v_ratio - 1.0);
      if (viol < best_viol)
      {
        best_viol = viol;
        best_C = C;
        best_T_stop = T_stop;
      }

      if (max_ratio <= cfg.envelope_safety_ratio && v_ratio <= 1.0)
      {
        break;
      }
      if (iter == max_stretch_iters)
      {
        break;
      }

      // Guard against positive-feedback divergence: when v0 . a0 > 0, stretching T_stop
      // increases v_{0,1} = v0 + (T_stop/6) * a0. Also stop stretching if fixed-pf
      // overshooting causes max_ratio to worsen with larger T_stop.
      const bool v_worsened = (iter > 0 && v_ratio >= prev_v_ratio - 1e-6);
      const bool a_worsened = (iter > 0 && max_ratio >= prev_max_ratio - 1e-6);
      const bool accel_aligned = (v0.dot(a0_cand) > 1e-9);
      bool decayed_a0 = false;
      if (((v_ratio > 1.0 && (v_worsened || accel_aligned)) ||
           (max_ratio > cfg.envelope_safety_ratio && a_worsened)) &&
          a0_cand.norm() > 1e-9)
      {
        a0_cand *= 0.5;
        if (a0_cand.norm() < 1e-5)
        {
          a0_cand.setZero();
        }
        decayed_a0 = true;
      }
      prev_v_ratio = v_ratio;
      prev_max_ratio = max_ratio;

      double needed = 1.0;
      if (max_ratio > cfg.envelope_safety_ratio && !a_worsened)
      {
        needed = std::max(needed, std::sqrt(max_ratio / cfg.envelope_safety_ratio));
      }
      if (v_ratio > 1.0 && !decayed_a0 && !v_worsened)
      {
        needed = std::max(needed, v_ratio);
      }

      const double prev_T = T_stop;
      if (needed > 1.0)
      {
        T_stop = std::min(max_T_stop,
                          T_stop * std::max(cfg.time_stretch_factor, std::min(2.0, needed)));
      }
      if (!decayed_a0 && std::abs(T_stop - prev_T) < 1e-9)
      {
        if (a0_cand.norm() > 1e-9)
        {
          a0_cand *= 0.5;
          if (a0_cand.norm() < 1e-5)
          {
            a0_cand.setZero();
          }
        }
        else
        {
          break;
        }
      }
    }
    C = best_C;
    T_stop = best_T_stop;

    DynusSafeResult res;
    res.success = true;
    res.candidate_idx = cand_idx;
    res.is_contingency = (cand_idx > 0);
    res.T_stop = T_stop;
    res.stop_pos = pf;
    res.seg_times = {T_stop / 3.0, T_stop / 3.0, T_stop / 3.0};
    res.min_clearance_m = computeCurveMinClearance(C, obstacle_points);
    res.collision_free = (res.min_clearance_m >= cfg.clearance_m);
    res.bezier_cps_flat.resize(36);
    for (int seg = 0; seg < 3; ++seg)
    {
      for (int k = 0; k < 4; ++k)
      {
        for (int d = 0; d < 3; ++d)
        {
          res.bezier_cps_flat[static_cast<std::size_t>((seg * 4 + k) * 3 + d)] =
              C[static_cast<std::size_t>(seg)](k, d);
        }
      }
    }
    return res;
  };

  // Evaluate nominal straight stopping path (candidate 0).
  const Eigen::Vector3d pf_nom = p0 + d_stop * d_hat;
  DynusSafeResult best = buildCandidate(pf_nom, 0);
  if (best.collision_free || !cfg.evaluate_contingency || obstacle_points.rows() == 0)
  {
    return best;
  }

  // Evaluate 8-direction lateral contingency candidates across multi-radius rings.
  // Within the smallest ring that has any collision-free candidate, return the
  // candidate with the largest clearance rather than stopping at the first match.
  constexpr std::array<double, 3> kOffsetScales = {1.0, 2.0, 3.0};
  for (const double scale : kOffsetScales)
  {
    bool ring_found_free = false;
    DynusSafeResult ring_best_free;
    for (int m = 0; m < 8; ++m)
    {
      const double theta = static_cast<double>(m) * (kPi / 4.0);
      const Eigen::Vector3d lateral =
          (scale * cfg.contingency_offset_m) * (std::cos(theta) * u1 + std::sin(theta) * u2);
      const Eigen::Vector3d pf_cand = pf_nom + lateral;
      DynusSafeResult cand = buildCandidate(pf_cand, m + 1);
      if (cand.collision_free)
      {
        if (!ring_found_free || cand.min_clearance_m > ring_best_free.min_clearance_m)
        {
          ring_best_free = std::move(cand);
          ring_found_free = true;
        }
      }
      else if (cand.min_clearance_m > best.min_clearance_m)
      {
        best = std::move(cand);
      }
    }
    if (ring_found_free)
    {
      return ring_best_free;
    }
  }

  return best;
}

DynusYawResult solveDynusYaw(
    const std::vector<double>& times,
    const Eigen::MatrixXd& positions,
    const Eigen::MatrixXd& velocities,
    double psi0,
    const Eigen::MatrixXd& dynamic_centers,
    const DynusYawConfig& cfg)
{
  const std::size_t K = times.size();
  if (K < 2 || positions.rows() != static_cast<Eigen::Index>(K) || positions.cols() != 3 ||
      velocities.rows() != static_cast<Eigen::Index>(K) || velocities.cols() != 3)
  {
    throw std::invalid_argument("solveDynusYaw: times/positions/velocities shape mismatch");
  }
  if (dynamic_centers.rows() > 0 && dynamic_centers.cols() != 3)
  {
    throw std::invalid_argument("solveDynusYaw: dynamic_centers must have 3 columns");
  }
  if (cfg.w_max <= 0.0 || cfg.num_ctrl_pts < 4)
  {
    throw std::invalid_argument("solveDynusYaw: w_max must be > 0 and num_ctrl_pts >= 4");
  }
  if (cfg.mode != "face_travel" && cfg.mode != "look_at")
  {
    throw std::invalid_argument("solveDynusYaw: mode must be 'face_travel' or 'look_at'");
  }
  if (!std::isfinite(psi0) || !positions.allFinite() || !velocities.allFinite())
  {
    throw std::invalid_argument("solveDynusYaw: psi0, positions, velocities must be finite");
  }

  const double t_start = times.front();
  const double T_total = std::max(times.back() - t_start, 1e-3);
  const int L = std::max(2, cfg.n_yaw_layers);
  const int M = cfg.num_ctrl_pts;
  const double max_dev_rad = std::max(0.0, cfg.yaw_max_dev_deg) * (kPi / 180.0);

  // Build layer times and reference yaw angles (DOM or look_at).
  std::vector<double> layer_u(static_cast<std::size_t>(L));
  std::vector<Eigen::Vector3d> layer_pos(static_cast<std::size_t>(L));
  std::vector<double> layer_ref_yaw(static_cast<std::size_t>(L), psi0);

  double last_ref = psi0;
  for (int l = 0; l < L; ++l)
  {
    const double u = static_cast<double>(l) / static_cast<double>(L - 1);
    layer_u[static_cast<std::size_t>(l)] = u;
    const double t = t_start + u * T_total;
    const Eigen::Vector3d p = interpRows(times, positions, t);
    const Eigen::Vector3d v = interpRows(times, velocities, t);
    layer_pos[static_cast<std::size_t>(l)] = p;

    if (cfg.mode == "look_at")
    {
      const Eigen::Vector3d los = cfg.look_at_target - p;
      const double xy = std::hypot(los.x(), los.y());
      if (xy > 1e-4)
      {
        last_ref = unwrapNear(std::atan2(los.y(), los.x()), last_ref);
      }
    }
    else
    {
      const double vxy = std::hypot(v.x(), v.y());
      if (vxy >= cfg.speed_threshold)
      {
        last_ref = unwrapNear(std::atan2(v.y(), v.x()), last_ref);
      }
    }
    layer_ref_yaw[static_cast<std::size_t>(l)] = last_ref;
  }

  // Stage A: Discrete A* yaw search across layers 0..L-1.
  const int S = (cfg.mode == "look_at") ? 1 : std::max(3, cfg.n_yaw_samples);
  std::vector<std::vector<double>> candidates(static_cast<std::size_t>(L));
  candidates[0] = {psi0};

  const double dt_layer = T_total / static_cast<double>(L - 1);
  const double max_step = cfg.w_max * dt_layer;

  for (int l = 1; l < L; ++l)
  {
    const double ref = layer_ref_yaw[static_cast<std::size_t>(l)];
    if (cfg.mode == "look_at")
    {
      // Rate-clamped tracking toward look_at target.
      const double prev_c = candidates[static_cast<std::size_t>(l - 1)].front();
      const double step = std::clamp(ref - prev_c, -max_step, max_step);
      candidates[static_cast<std::size_t>(l)].push_back(prev_c + step);
    }
    else
    {
      // Candidates within [ref - max_dev_rad, ref + max_dev_rad].
      auto& cands = candidates[static_cast<std::size_t>(l)];
      cands.reserve(static_cast<std::size_t>(S + 1));
      for (int s = 0; s < S; ++s)
      {
        const double frac = (S == 1) ? 0.0 : (-1.0 + 2.0 * static_cast<double>(s) / static_cast<double>(S - 1));
        cands.push_back(ref + frac * max_dev_rad);
      }
      // If ref is beyond immediate w_max reach from psi0, add rate-feasible bridge candidate.
      const double reachable_lo = psi0 - cfg.w_max * (layer_u[static_cast<std::size_t>(l)] * T_total);
      const double reachable_hi = psi0 + cfg.w_max * (layer_u[static_cast<std::size_t>(l)] * T_total);
      if (ref - max_dev_rad > reachable_hi)
      {
        cands.push_back(reachable_hi);
      }
      else if (ref + max_dev_rad < reachable_lo)
      {
        cands.push_back(reachable_lo);
      }
    }
  }

  // Run A* (Dijkstra with admissible zero heuristic on DAG) over (layer, cand_idx).
  auto nodeCost = [&](int l, double psi) -> double {
    const double ref = layer_ref_yaw[static_cast<std::size_t>(l)];
    double cost = cfg.w_dom * (psi - ref) * (psi - ref);
    if (cfg.mode == "face_travel" && dynamic_centers.rows() > 0 && cfg.w_vis > 0.0)
    {
      const Eigen::Vector3d& p = layer_pos[static_cast<std::size_t>(l)];
      for (Eigen::Index j = 0; j < dynamic_centers.rows(); ++j)
      {
        const Eigen::Vector3d d = dynamic_centers.row(j).transpose() - p;
        const double dist = d.norm();
        if (dist <= cfg.cutoff_distance && dist > 1e-4)
        {
          const double obs_yaw = std::atan2(d.y(), d.x());
          const double err = wrapToPi(psi - obs_yaw);
          const double prox = 1.0 - dist / cfg.cutoff_distance;
          cost += cfg.w_vis * prox * err * err;
        }
      }
    }
    return cost;
  };

  struct State
  {
    double f;
    int l;
    int idx;
    bool operator>(const State& o) const { return f > o.f; }
  };

  const double kInf = std::numeric_limits<double>::infinity();
  std::vector<std::vector<double>> g_score(static_cast<std::size_t>(L));
  std::vector<std::vector<int>> parent(static_cast<std::size_t>(L));
  for (int l = 0; l < L; ++l)
  {
    const std::size_t nc = candidates[static_cast<std::size_t>(l)].size();
    g_score[static_cast<std::size_t>(l)].assign(nc, kInf);
    parent[static_cast<std::size_t>(l)].assign(nc, -1);
  }
  g_score[0][0] = 0.0;

  std::priority_queue<State, std::vector<State>, std::greater<State>> pq;
  pq.push({0.0, 0, 0});

  while (!pq.empty())
  {
    const State cur = pq.top();
    pq.pop();
    if (cur.f > g_score[static_cast<std::size_t>(cur.l)][static_cast<std::size_t>(cur.idx)] + 1e-12)
    {
      continue;
    }
    if (cur.l == L - 1) continue;

    const int nl = cur.l + 1;
    const double psi_cur = candidates[static_cast<std::size_t>(cur.l)][static_cast<std::size_t>(cur.idx)];
    const auto& next_cands = candidates[static_cast<std::size_t>(nl)];
    for (int nidx = 0; nidx < static_cast<int>(next_cands.size()); ++nidx)
    {
      const double psi_next = next_cands[static_cast<std::size_t>(nidx)];
      const double rate = (psi_next - psi_cur) / std::max(dt_layer, 1e-6);
      double edge = cfg.w_smooth * rate * rate * dt_layer;
      if (std::abs(rate) > cfg.w_max * 1.05)
      {
        const double excess = std::abs(rate) - cfg.w_max;
        edge += 1e4 * excess * excess;
      }
      const double cand_g = cur.f + edge + nodeCost(nl, psi_next);
      if (cand_g < g_score[static_cast<std::size_t>(nl)][static_cast<std::size_t>(nidx)])
      {
        g_score[static_cast<std::size_t>(nl)][static_cast<std::size_t>(nidx)] = cand_g;
        parent[static_cast<std::size_t>(nl)][static_cast<std::size_t>(nidx)] = cur.idx;
        pq.push({cand_g, nl, nidx});
      }
    }
  }

  // Backtrack best A* yaw path.
  int best_last = 0;
  double best_g = kInf;
  for (int idx = 0; idx < static_cast<int>(g_score.back().size()); ++idx)
  {
    if (g_score.back()[static_cast<std::size_t>(idx)] < best_g)
    {
      best_g = g_score.back()[static_cast<std::size_t>(idx)];
      best_last = idx;
    }
  }

  std::vector<double> astar_yaws(static_cast<std::size_t>(L), psi0);
  int cur_idx = best_last;
  for (int l = L - 1; l >= 0; --l)
  {
    astar_yaws[static_cast<std::size_t>(l)] =
        candidates[static_cast<std::size_t>(l)][static_cast<std::size_t>(cur_idx)];
    cur_idx = parent[static_cast<std::size_t>(l)][static_cast<std::size_t>(cur_idx)];
    if (cur_idx < 0) cur_idx = 0;
  }

  // Stage B: OSQP cubic clamped B-spline fit (M control points).
  const std::vector<double> knots = clampedCubicKnots(M);
  Eigen::MatrixXd P_dense = Eigen::MatrixXd::Zero(M, M);
  Eigen::VectorXd q_vec = Eigen::VectorXd::Zero(M);

  // Fitting term: sum_l (B(u_l)^T q - astar_yaws[l])^2
  for (int l = 0; l < L; ++l)
  {
    const Eigen::VectorXd B = evalBSplineBasis(M, 3, knots, layer_u[static_cast<std::size_t>(l)]);
    P_dense += 2.0 * (B * B.transpose());
    q_vec -= 2.0 * astar_yaws[static_cast<std::size_t>(l)] * B;
  }

  // Second-difference smoothing: w_bspline_smooth * sum_{j=0}^{M-3} (q_{j+2} - 2 q_{j+1} + q_j)^2
  if (cfg.w_bspline_smooth > 0.0)
  {
    for (int j = 0; j < M - 2; ++j)
    {
      Eigen::VectorXd d2 = Eigen::VectorXd::Zero(M);
      d2[j] = 1.0;
      d2[j + 1] = -2.0;
      d2[j + 2] = 1.0;
      P_dense += 2.0 * cfg.w_bspline_smooth * (d2 * d2.transpose());
    }
  }

  P_dense.diagonal().array() += 1e-8;

  // Strictly upper-triangular sparse P.
  std::vector<Eigen::Triplet<double>> P_trips;
  for (int r = 0; r < M; ++r)
  {
    for (int c = r; c < M; ++c)
    {
      if (std::abs(P_dense(r, c)) > 1e-15)
      {
        P_trips.emplace_back(r, c, P_dense(r, c));
      }
    }
  }
  Eigen::SparseMatrix<double, Eigen::ColMajor> P_sp(M, M);
  P_sp.setFromTriplets(P_trips.begin(), P_trips.end());
  P_sp.makeCompressed();

  // Constraints:
  //   Row 0: q_0 = psi0
  //   Rows 1..(M-1): |q_{j+1} - q_j| <= w_max * T_total * (knots[j+4] - knots[j+1]) / 3.0
  const int n_rows = M;
  std::vector<Eigen::Triplet<double>> A_trips;
  Eigen::VectorXd l_b(n_rows);
  Eigen::VectorXd u_b(n_rows);

  A_trips.emplace_back(0, 0, 1.0);
  l_b[0] = psi0;
  u_b[0] = psi0;

  const double w0_clamped = std::clamp(cfg.w0, -cfg.w_max, cfg.w_max);
  for (int j = 0; j < M - 1; ++j)
  {
    const double span = knots[static_cast<std::size_t>(j + 4)] -
                        knots[static_cast<std::size_t>(j + 1)];
    const double dq_bound = cfg.w_max * T_total * (span / 3.0);
    A_trips.emplace_back(j + 1, j + 1, 1.0);
    A_trips.emplace_back(j + 1, j, -1.0);
    if (j == 0 && cfg.enforce_w0)
    {
      const double dq0 = w0_clamped * T_total * (span / 3.0);
      l_b[j + 1] = dq0;
      u_b[j + 1] = dq0;
    }
    else
    {
      l_b[j + 1] = -dq_bound;
      u_b[j + 1] = dq_bound;
    }
  }

  Eigen::SparseMatrix<double, Eigen::ColMajor> A_sp(n_rows, M);
  A_sp.setFromTriplets(A_trips.begin(), A_trips.end());
  A_sp.makeCompressed();

  common::OsqpOptions opts;
  opts.eps_abs = cfg.eps;
  opts.eps_rel = cfg.eps;
  opts.max_iter = cfg.max_iter;
  opts.time_limit_s = cfg.time_limit_s;
  opts.polish = cfg.polish;
  opts.warm_start = false;

  const auto solved = common::solveOsqpOnce(P_sp, q_vec, A_sp, l_b, u_b, opts);

  DynusYawResult out;
  out.astar_yaws = std::move(astar_yaws);
  out.status = solved.status;

  Eigen::VectorXd q_sol;
  if (solved.success)
  {
    out.success = true;
    q_sol = solved.x;
  }
  else
  {
    // Safe fallback: constant psi0.
    out.success = false;
    q_sol = Eigen::VectorXd::Constant(M, psi0);
  }

  out.ctrl_pts.assign(q_sol.data(), q_sol.data() + q_sol.size());
  out.yaw_samples.resize(K);
  out.yaw_rate_samples.resize(K);
  for (std::size_t k = 0; k < K; ++k)
  {
    const double u = std::clamp((times[k] - t_start) / T_total, 0.0, 1.0);
    const Eigen::VectorXd B = evalBSplineBasis(M, 3, knots, u);
    out.yaw_samples[k] = B.dot(q_sol);
    out.yaw_rate_samples[k] = evalBSplineDerivU(q_sol, knots, u) / T_total;
  }

  return out;
}

}  // namespace sobits_intball2_gnc::guidance::dynus
