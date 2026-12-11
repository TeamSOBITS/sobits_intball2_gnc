#include "sobits_intball2_gnc_cpp/guidance/corridor_qp/corridor_qp_solver.hpp"
#include "sobits_intball2_gnc_cpp/guidance/common/osqp_helper.hpp"
#include "sobits_intball2_gnc_cpp/guidance/common/poly_qp_builder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sobits_intball2_gnc::guidance::corridor_qp
{
namespace
{

bool isFiniteVec3(const Eigen::Vector3d& v)
{
  return v.allFinite();
}

void validateInputs(const std::vector<Eigen::Vector3d>& waypoints,
                    const std::vector<double>& seg_times,
                    const std::vector<SegmentCorridor>& corridors,
                    const Eigen::MatrixXd& wrench_H_world,
                    const Eigen::VectorXd& wrench_h,
                    const CorridorQpConfig& cfg)
{
  const int n_seg = static_cast<int>(seg_times.size());
  if (n_seg <= 0 || static_cast<int>(waypoints.size()) != n_seg + 1 ||
      static_cast<int>(corridors.size()) != n_seg)
  {
    throw std::invalid_argument("solveCorridorQp: invalid waypoints/seg_times/corridors sizes");
  }
  for (const auto& wp : waypoints)
  {
    if (!isFiniteVec3(wp))
    {
      throw std::invalid_argument("solveCorridorQp: waypoints must be finite");
    }
  }
  for (double T : seg_times)
  {
    if (!std::isfinite(T) || T <= 0.0)
    {
      throw std::invalid_argument("solveCorridorQp: seg_times must be positive and finite");
    }
  }
  for (const auto& cor : corridors)
  {
    if (!isFiniteVec3(cor.lo) || !isFiniteVec3(cor.hi))
    {
      throw std::invalid_argument("solveCorridorQp: corridor lo/hi must be finite");
    }
    if ((cor.lo.array() > cor.hi.array()).any())
    {
      throw std::invalid_argument("solveCorridorQp: corridor lo must not exceed hi");
    }
    for (const auto& pl : cor.planes)
    {
      if (!isFiniteVec3(pl.point) || !isFiniteVec3(pl.normal))
      {
        throw std::invalid_argument("solveCorridorQp: corridor half-space must be finite");
      }
    }
  }
  if (!isFiniteVec3(cfg.v0) || !isFiniteVec3(cfg.a0) || !isFiniteVec3(cfg.v_tail))
  {
    throw std::invalid_argument("solveCorridorQp: v0/a0/v_tail must be finite");
  }
  if (!isFiniteVec3(cfg.a_max_axis) || (cfg.a_max_axis.array() <= 0.0).any())
  {
    throw std::invalid_argument("solveCorridorQp: a_max_axis must be positive and finite");
  }
  if (!std::isfinite(cfg.v_cap) || cfg.v_cap <= 0.0)
  {
    throw std::invalid_argument("solveCorridorQp: v_cap must be positive and finite");
  }
  if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0)
  {
    throw std::invalid_argument("solveCorridorQp: eps must be positive and finite");
  }
  if (!std::isfinite(cfg.time_limit_s) || cfg.time_limit_s < 0.0)
  {
    throw std::invalid_argument("solveCorridorQp: time_limit_s must be non-negative and finite");
  }
  if (cfg.max_iter <= 0)
  {
    throw std::invalid_argument("solveCorridorQp: max_iter must be positive");
  }
  if (wrench_H_world.rows() > 0)
  {
    if (wrench_H_world.cols() != 3)
    {
      throw std::invalid_argument("solveCorridorQp: wrench_H_world must have 3 columns");
    }
    if (wrench_h.size() != wrench_H_world.rows())
    {
      throw std::invalid_argument("solveCorridorQp: wrench_H_world rows and wrench_h size mismatch");
    }
    if (!wrench_H_world.allFinite() || !wrench_h.allFinite())
    {
      throw std::invalid_argument("solveCorridorQp: wrench_H_world and wrench_h must be finite");
    }
  }
  else if (wrench_h.size() != 0)
  {
    throw std::invalid_argument("solveCorridorQp: wrench_h must be empty when wrench_H_world is empty");
  }

  const bool has_wrench = (wrench_H_world.rows() > 0);
  if ((cfg.n_samp <= 0 && (!std::isfinite(cfg.constraint_dt) || cfg.constraint_dt <= 0.0)) ||
      (has_wrench && cfg.n_w <= 0 && (!std::isfinite(cfg.wrench_dt) || cfg.wrench_dt <= 0.0)))
  {
    throw std::invalid_argument(
        "solveCorridorQp: constraint_dt / wrench_dt must be positive when n_samp / n_w <= 0");
  }
}

}  // namespace

CorridorQpResult solveCorridorQp(
    const std::vector<Eigen::Vector3d>& waypoints,
    const std::vector<double>& seg_times,
    const std::vector<SegmentCorridor>& corridors,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const CorridorQpConfig& cfg)
{
  validateInputs(waypoints, seg_times, corridors, wrench_H_world, wrench_h, cfg);

  const int n_seg = static_cast<int>(seg_times.size());
  const bool has_wrench = (wrench_H_world.rows() > 0);

  constexpr int kNCoef = 6;
  common::PolyQpBuilder builder(seg_times, kNCoef);
  const auto P = builder.buildDerivativeHessian(/*deriv_order=*/3, /*normalize=*/true);

  builder.addWaypointAndContinuityEqualities(
      waypoints, cfg.v0, cfg.a0, cfg.v_tail,
      /*cont_order=*/2, /*pin_interior_waypoints=*/true);

  const double inf = std::numeric_limits<double>::infinity();
  for (int s = 0; s < n_seg; ++s)
  {
    const double T = seg_times[s];
    const double inv_T = 1.0 / T;
    const double inv_T2 = inv_T * inv_T;
    const auto& cor = corridors[s];
    const int n_s = (cfg.n_samp > 0)
                        ? std::max(2, cfg.n_samp)
                        : std::max(2, static_cast<int>(std::llround(T / cfg.constraint_dt)) + 1);
    for (int i = 0; i < n_s; ++i)
    {
      const double tau = static_cast<double>(i) / static_cast<double>(n_s - 1);
      const auto bp = common::PolyQpBuilder::basisRow(tau, 0, kNCoef);
      const auto bv = common::PolyQpBuilder::basisRow(tau, 1, kNCoef);
      const auto ba = common::PolyQpBuilder::basisRow(tau, 2, kNCoef);
      for (int ax = 0; ax < 3; ++ax)
      {
        builder.addAxisBasisRow(ax, s, bp, 1.0, cor.lo[ax], cor.hi[ax]);
        builder.addAxisBasisRow(ax, s, bv, inv_T, -cfg.v_cap, cfg.v_cap);
        builder.addAxisBasisRow(ax, s, ba, inv_T2, -cfg.a_max_axis[ax], cfg.a_max_axis[ax]);
      }
      for (const auto& pl : cor.planes)
      {
        if (pl.normal.norm() <= 1e-12) continue;
        builder.addCoupledBasisRow(s, bp, pl.normal, pl.normal.dot(pl.point), inf);
      }
    }
    if (has_wrench)
    {
      const int n_w_seg =
          (cfg.n_w > 0) ? std::max(2, cfg.n_w)
                        : std::max(2, static_cast<int>(std::llround(T / cfg.wrench_dt)) + 1);
      builder.addWrenchEnvelopeRows(s, wrench_H_world, wrench_h, n_w_seg);
    }
  }

  Eigen::SparseMatrix<double, Eigen::ColMajor> A;
  Eigen::VectorXd l, u;
  builder.finalizeConstraints(A, l, u);
  Eigen::VectorXd q = Eigen::VectorXd::Zero(builder.nVars());

  common::OsqpOptions opts;
  opts.eps_abs = cfg.eps;
  opts.eps_rel = cfg.eps;
  opts.max_iter = cfg.max_iter;
  opts.time_limit_s = cfg.time_limit_s;
  opts.polish = cfg.polish;
  opts.warm_start = true;

  auto solved = common::solveOsqpOnce(P, q, A, l, u, opts);
  CorridorQpResult out;
  out.success = solved.success;
  out.status = solved.status;
  if (solved.success)
  {
    out.coeffs_flat.assign(solved.x.data(), solved.x.data() + solved.x.size());
  }
  return out;
}

CorridorQpRetryResult solveCorridorQpWithRetry(
    const std::vector<Eigen::Vector3d>& waypoints,
    const std::vector<double>& seg_times,
    const std::vector<SegmentCorridor>& corridors,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const CorridorQpConfig& cfg,
    int max_retries,
    double time_stretch,
    bool decay_a0,
    double a0_decay,
    double total_time_budget_s)
{
  if (max_retries < 0)
  {
    throw std::invalid_argument("solveCorridorQpWithRetry: max_retries must be non-negative");
  }
  if (!std::isfinite(time_stretch) || time_stretch <= 0.0)
  {
    throw std::invalid_argument("solveCorridorQpWithRetry: time_stretch must be positive and finite");
  }
  if (!std::isfinite(a0_decay) || a0_decay < 0.0)
  {
    throw std::invalid_argument("solveCorridorQpWithRetry: a0_decay must be non-negative and finite");
  }
  if (!std::isfinite(total_time_budget_s) || total_time_budget_s < 0.0)
  {
    throw std::invalid_argument(
        "solveCorridorQpWithRetry: total_time_budget_s must be non-negative and finite");
  }

  using Clock = std::chrono::steady_clock;
  const auto t_start = Clock::now();

  CorridorQpRetryResult out;
  std::vector<double> cur_times = seg_times;
  CorridorQpConfig cur_cfg = cfg;
  int retries = 0;

  for (int attempt = 0; attempt <= max_retries; ++attempt)
  {
    if (total_time_budget_s > 0.0)
    {
      const double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
      const double rem = total_time_budget_s - elapsed;
      if (rem <= 1e-3)
      {
        out.status = "time_budget_exceeded";
        break;
      }
      cur_cfg.time_limit_s = (cfg.time_limit_s > 0.0) ? std::min(cfg.time_limit_s, rem) : rem;
    }

    auto res = solveCorridorQp(waypoints, cur_times, corridors, wrench_H_world, wrench_h, cur_cfg);
    out.status = res.status;
    if (res.success)
    {
      out.success = true;
      out.coeffs_flat = std::move(res.coeffs_flat);
      out.final_seg_times = std::move(cur_times);
      out.final_a0 = cur_cfg.a0;
      out.n_retries = retries;
      return out;
    }

    if (attempt < max_retries)
    {
      ++retries;
      for (double& t : cur_times) t *= time_stretch;
      if (decay_a0) cur_cfg.a0 *= a0_decay;
    }
  }

  out.final_seg_times = std::move(cur_times);
  out.final_a0 = cur_cfg.a0;
  out.n_retries = retries;
  return out;
}

}  // namespace sobits_intball2_gnc::guidance::corridor_qp
