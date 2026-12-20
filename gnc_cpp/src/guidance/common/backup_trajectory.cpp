#include "sobits_intball2_gnc_cpp/guidance/common/backup_trajectory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace sobits_intball2_gnc::guidance::common
{

namespace
{

constexpr double kEps = 1e-12;

struct CandidateEvaluation
{
  bool feasible = false;
  double max_wrench_usage = std::numeric_limits<double>::infinity();
  double min_static_clearance_m = std::numeric_limits<double>::infinity();
  double min_dynamic_clearance_m = std::numeric_limits<double>::infinity();
  double end_static_clearance_m = std::numeric_limits<double>::infinity();
  double end_dynamic_clearance_m = std::numeric_limits<double>::infinity();
  std::string failure_reason;
};

struct EvaluationContext
{
  Eigen::Matrix3d R_world_to_body = Eigen::Matrix3d::Identity();
  double mass = 1.0;
  Eigen::Matrix<double, Eigen::Dynamic, 3> H_f;
  Eigen::VectorXd inv_g;
  double rho_limit = 0.88;
  const mapping::OccupancyGrid* grid = nullptr;
  const mapping::EsdfView* esdf = nullptr;
  BackupTrajectoryConfig config;
  bool has_depth_layer = false;
  bool start_in_unknown = false;
  Eigen::Vector3i start_cell = Eigen::Vector3i::Zero();
  std::vector<Eigen::Vector3d> depth_occupied_centers;
};

Eigen::Vector3i cellIndexOf(const Eigen::Vector3d& p, double resolution) noexcept
{
  return (p / resolution).array().floor().cast<int>();
}

bool validateInputs(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::Matrix3d& R_body_to_world,
    double mass,
    const Eigen::MatrixXd& wrench_H,
    const Eigen::VectorXd& wrench_g,
    double rho_limit,
    const BackupTrajectoryConfig& config,
    std::string& error_out)
{
  if (!p0.allFinite() || !v0.allFinite() || !a0.allFinite() || !R_body_to_world.allFinite())
  {
    error_out = "non_finite_state";
    return false;
  }
  if (!std::isfinite(mass) || mass <= 0.0)
  {
    error_out = "invalid_mass";
    return false;
  }
  if (!std::isfinite(rho_limit) || rho_limit <= 0.0)
  {
    error_out = "invalid_rho";
    return false;
  }
  if (wrench_H.rows() == 0 || (wrench_H.cols() != 6 && wrench_H.cols() != 3) ||
      wrench_g.size() != wrench_H.rows() || !wrench_H.allFinite() || !wrench_g.allFinite() ||
      (wrench_g.array() <= 0.0).any())
  {
    error_out = "invalid_wrench_envelope";
    return false;
  }
  if (!std::isfinite(config.t_min_s) || !std::isfinite(config.t_max_s) ||
      config.t_min_s <= 0.0 || config.t_max_s < config.t_min_s ||
      config.num_duration_candidates < 1 || !std::isfinite(config.sample_dt_s) ||
      config.sample_dt_s <= 0.0 || config.min_samples < 2)
  {
    error_out = "invalid_config";
    return false;
  }
  return true;
}

EvaluationContext buildContext(
    const Eigen::Vector3d& p0,
    const Eigen::Matrix3d& R_body_to_world,
    double mass,
    const Eigen::MatrixXd& wrench_H,
    const Eigen::VectorXd& wrench_g,
    double rho_limit,
    const mapping::OccupancyGrid* grid,
    const mapping::EsdfView* esdf,
    const BackupTrajectoryConfig& config)
{
  EvaluationContext ctx;
  ctx.R_world_to_body = R_body_to_world.transpose();
  ctx.mass = mass;
  ctx.H_f = wrench_H.leftCols<3>();
  ctx.inv_g = wrench_g.cwiseInverse();
  ctx.rho_limit = rho_limit;
  ctx.grid = grid;
  ctx.esdf = (esdf != nullptr && esdf->valid()) ? esdf : nullptr;
  ctx.config = config;

  if (grid != nullptr && grid->depthLayerEnabled())
  {
    ctx.has_depth_layer = true;
    ctx.start_in_unknown = (grid->depthState(p0) == 1);
    ctx.start_cell = cellIndexOf(p0, grid->resolution());
    ctx.depth_occupied_centers = grid->depthOccupiedCellCenters();
  }
  return ctx;
}

std::vector<double> buildDurationGrid(const BackupTrajectoryConfig& config)
{
  std::vector<double> durations;
  const int n = std::max(1, config.num_duration_candidates);
  durations.reserve(static_cast<std::size_t>(n));
  if (n == 1 || std::abs(config.t_max_s - config.t_min_s) <= kEps)
  {
    durations.push_back(config.t_min_s);
    return durations;
  }
  // Geometric spacing gives finer resolution at short stopping times while covering up to t_max_s.
  const double ratio = config.t_max_s / config.t_min_s;
  for (int i = 0; i < n; ++i)
  {
    const double u = static_cast<double>(i) / static_cast<double>(n - 1);
    durations.push_back(config.t_min_s * std::pow(ratio, u));
  }
  durations.front() = config.t_min_s;
  durations.back() = config.t_max_s;
  return durations;
}

double computeMinDynamicDistance(
    const Eigen::Vector3d& p,
    const std::vector<Eigen::Vector3d>& centers) noexcept
{
  if (centers.empty())
  {
    return std::numeric_limits<double>::infinity();
  }
  double best_sq = std::numeric_limits<double>::infinity();
  for (const auto& c : centers)
  {
    const double d_sq = (p - c).squaredNorm();
    if (d_sq < best_sq)
    {
      best_sq = d_sq;
    }
  }
  return std::sqrt(best_sq);
}

CandidateEvaluation evaluateCandidate(
    const EvaluationContext& ctx,
    const Eigen::Matrix<double, 3, 6>& coeffs,
    double duration)
{
  CandidateEvaluation eval;
  eval.max_wrench_usage = 0.0;
  eval.min_static_clearance_m = std::numeric_limits<double>::infinity();
  eval.min_dynamic_clearance_m = std::numeric_limits<double>::infinity();
  eval.end_static_clearance_m = std::numeric_limits<double>::infinity();
  eval.end_dynamic_clearance_m = std::numeric_limits<double>::infinity();

  if (!std::isfinite(duration) || duration <= 0.0 || !coeffs.allFinite())
  {
    eval.failure_reason = "invalid_trajectory";
    return eval;
  }

  const int n_steps = std::max(
      ctx.config.min_samples,
      static_cast<int>(std::ceil(duration / ctx.config.sample_dt_s)));

  const Eigen::Vector3d c0 = coeffs.col(0);
  const Eigen::Vector3d c1 = coeffs.col(1);
  const Eigen::Vector3d c2 = coeffs.col(2);
  const Eigen::Vector3d c3 = coeffs.col(3);
  const Eigen::Vector3d c4 = coeffs.col(4);
  const Eigen::Vector3d c5 = coeffs.col(5);

  bool violated = false;
  std::string first_reason;
  bool seen_known_free_before = false;
  int pending_unknown_cells = 0;
  Eigen::Vector3i last_unknown_cell = Eigen::Vector3i::Zero();
  bool has_last_unknown_cell = false;
  Eigen::Vector3i last_scanned_cell = Eigen::Vector3i::Zero();
  bool has_last_scanned_cell = false;
  Eigen::Vector3d prev_pos = Eigen::Vector3d::Zero();
  bool has_prev_pos = false;

  for (int i = 0; i <= n_steps; ++i)
  {
    const double t = (i == n_steps)
                         ? duration
                         : (duration * static_cast<double>(i) / static_cast<double>(n_steps));
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double t4 = t3 * t;
    const double t5 = t4 * t;

    const Eigen::Vector3d pos = c0 + c1 * t + c2 * t2 + c3 * t3 + c4 * t4 + c5 * t5;
    const Eigen::Vector3d acc = 2.0 * c2 + 6.0 * c3 * t + 12.0 * c4 * t2 + 20.0 * c5 * t3;

    // 1. Physical wrench envelope check: H_f * (R^T * m * a(t)) <= rho * g
    const Eigen::Vector3d f_body = ctx.R_world_to_body * (ctx.mass * acc);
    const Eigen::VectorXd usages = (ctx.H_f * f_body).cwiseProduct(ctx.inv_g);
    const double usage_t = std::max(0.0, usages.maxCoeff());
    if (usage_t > eval.max_wrench_usage)
    {
      eval.max_wrench_usage = usage_t;
    }
    if (usage_t > ctx.rho_limit + 1e-9)
    {
      if (!violated)
      {
        violated = true;
        first_reason = "wrench_limit_exceeded";
      }
      break;
    }

    // 2. Static ESDF clearance & interior check
    if (ctx.esdf != nullptr)
    {
      if (ctx.esdf->hasInteriorMask() && !ctx.esdf->isInterior(pos))
      {
        eval.min_static_clearance_m = 0.0;
        if (!violated)
        {
          violated = true;
          first_reason = "outside_interior";
        }
        break;
      }
      const double d_static = ctx.esdf->queryTrilinear(pos);
      if (d_static < eval.min_static_clearance_m)
      {
        eval.min_static_clearance_m = d_static;
      }
      if (i == n_steps)
      {
        eval.end_static_clearance_m = d_static;
      }
      if (d_static < ctx.config.static_clearance_m - 1e-9)
      {
        if (!violated)
        {
          violated = true;
          first_reason = "static_clearance_violated";
        }
        break;
      }
    }

    // 3. OccupancyGrid check (inflated collision, dynamic clearance, Known-Free)
    if (ctx.grid != nullptr)
    {
      if (ctx.config.check_inflated_occupancy && ctx.grid->inflatedOccupied(pos))
      {
        if (!violated)
        {
          violated = true;
          first_reason = "occupancy_collision";
        }
        break;
      }

      if (ctx.has_depth_layer)
      {
        const int state = ctx.grid->depthState(pos);
        if (state == 2)
        {
          if (!violated)
          {
            violated = true;
            first_reason = "occupancy_collision";
          }
          break;
        }
        if (ctx.config.require_known_free)
        {
          const double res = ctx.grid->resolution();
          const double seg_dist = has_prev_pos ? (pos - prev_pos).norm() : 0.0;
          const int num_sub =
              (has_prev_pos && seg_dist > 1e-12 && res > 0.0)
                  ? std::max(1, static_cast<int>(std::ceil(seg_dist / (0.5 * res))))
                  : 1;
          for (int k = 1; k <= num_sub; ++k)
          {
            const double alpha = static_cast<double>(k) / static_cast<double>(num_sub);
            const Eigen::Vector3d sub_pos =
                has_prev_pos ? (prev_pos + alpha * (pos - prev_pos)) : pos;
            const Eigen::Vector3i cur_cell = cellIndexOf(sub_pos, res);
            if (has_last_scanned_cell && cur_cell == last_scanned_cell)
            {
              continue;
            }
            last_scanned_cell = cur_cell;
            has_last_scanned_cell = true;

            const int sub_state = (k == num_sub) ? state : ctx.grid->depthState(sub_pos);
            if (sub_state == 0)
            {
              seen_known_free_before = true;
              pending_unknown_cells = 0;
              has_last_unknown_cell = false;
            }
            else if (sub_state == 1)
            {
              const bool allowed_start_cell = ctx.start_in_unknown && (cur_cell == ctx.start_cell);
              if (!allowed_start_cell)
              {
                if (ctx.config.unknown_gap_tolerance_cells <= 0 || !seen_known_free_before)
                {
                  if (!violated)
                  {
                    violated = true;
                    first_reason = "unknown_space_entered";
                  }
                  break;
                }
                if (!has_last_unknown_cell || cur_cell != last_unknown_cell)
                {
                  ++pending_unknown_cells;
                  last_unknown_cell = cur_cell;
                  has_last_unknown_cell = true;
                }
                if (pending_unknown_cells > ctx.config.unknown_gap_tolerance_cells)
                {
                  if (!violated)
                  {
                    violated = true;
                    first_reason = "unknown_space_entered";
                  }
                  break;
                }
              }
            }
          }
          if (violated)
          {
            break;
          }
        }

        if (!ctx.depth_occupied_centers.empty())
        {
          const double d_dyn =
              computeMinDynamicDistance(pos, ctx.depth_occupied_centers)
              - std::max(0.0, ctx.config.voxel_half_res_m);
          if (d_dyn < eval.min_dynamic_clearance_m)
          {
            eval.min_dynamic_clearance_m = d_dyn;
          }
          if (i == n_steps)
          {
            eval.end_dynamic_clearance_m = d_dyn;
          }
          if (d_dyn < ctx.config.human_clearance_m - 1e-9)
          {
            if (!violated)
            {
              violated = true;
              first_reason = "dynamic_clearance_violated";
            }
            break;
          }
        }
      }
    }
    prev_pos = pos;
    has_prev_pos = true;
  }

  if (!violated && ctx.has_depth_layer && ctx.config.require_known_free && pending_unknown_cells > 0)
  {
    violated = true;
    first_reason = "unknown_space_entered";
  }

  eval.feasible = !violated;
  eval.failure_reason = violated ? first_reason : "ok";
  return eval;
}

BackupTrajectoryResult buildResult(
    const std::string& mode,
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::Vector3d& pf,
    const Eigen::Matrix<double, 3, 6>& coeffs,
    double duration,
    const CandidateEvaluation& eval)
{
  BackupTrajectoryResult res;
  res.ok = eval.feasible;
  res.mode = mode;
  res.duration = duration;
  res.p0 = p0;
  res.v0 = v0;
  res.a0 = a0;
  res.pf = pf;
  res.coeffs = coeffs;
  res.min_static_clearance_m = eval.min_static_clearance_m;
  res.min_dynamic_clearance_m = eval.min_dynamic_clearance_m;
  res.max_wrench_usage = eval.max_wrench_usage;
  res.reason = eval.failure_reason;
  return res;
}

struct ShortestSearchOutcome
{
  bool found = false;
  BackupTrajectoryResult result;
  CandidateEvaluation eval;
  std::string last_failure_reason = "no_feasible_duration";
  bool saw_unknown_failure = false;
  bool saw_non_wrench_non_unknown_failure = false;
};

// Find shortest feasible T in durations for a terminal position generator pf_fn(T).
template <typename PfFn>
ShortestSearchOutcome searchShortestFeasible(
    const EvaluationContext& ctx,
    const std::string& mode,
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const std::vector<double>& durations,
    const PfFn& pf_fn)
{
  ShortestSearchOutcome out;
  double prev_infeasible_t = -1.0;

  for (std::size_t idx = 0; idx < durations.size(); ++idx)
  {
    const double T = durations[idx];
    const Eigen::Vector3d pf = pf_fn(T);
    const auto coeffs = fitQuinticHermiteStop(p0, v0, a0, pf, T);
    const auto eval = evaluateCandidate(ctx, coeffs, T);
    if (eval.feasible)
    {
      double best_T = T;
      Eigen::Vector3d best_pf = pf;
      Eigen::Matrix<double, 3, 6> best_coeffs = coeffs;
      CandidateEvaluation best_eval = eval;

      if (prev_infeasible_t > 0.0 && ctx.config.binary_refine_iters > 0)
      {
        double lo = prev_infeasible_t;
        double hi = T;
        for (int iter = 0; iter < ctx.config.binary_refine_iters; ++iter)
        {
          const double mid = 0.5 * (lo + hi);
          const Eigen::Vector3d mid_pf = pf_fn(mid);
          const auto mid_coeffs = fitQuinticHermiteStop(p0, v0, a0, mid_pf, mid);
          const auto mid_eval = evaluateCandidate(ctx, mid_coeffs, mid);
          if (mid_eval.feasible)
          {
            hi = mid;
            best_T = mid;
            best_pf = mid_pf;
            best_coeffs = mid_coeffs;
            best_eval = mid_eval;
          }
          else
          {
            lo = mid;
          }
        }
      }

      out.found = true;
      out.eval = best_eval;
      out.result = buildResult(mode, p0, v0, a0, best_pf, best_coeffs, best_T, best_eval);
      return out;
    }

    prev_infeasible_t = T;
    out.last_failure_reason = eval.failure_reason;
    if (eval.failure_reason == "unknown_space_entered")
    {
      out.saw_unknown_failure = true;
    }
    else if (eval.failure_reason != "wrench_limit_exceeded")
    {
      out.saw_non_wrench_non_unknown_failure = true;
    }
  }

  return out;
}

}  // namespace

BackupTrajectoryState BackupTrajectoryResult::evaluate(double t) const noexcept
{
  BackupTrajectoryState st;
  if (duration <= 0.0 || !std::isfinite(t))
  {
    st.pos = pf;
    return st;
  }
  if (t >= duration)
  {
    st.pos = pf;
    st.vel = Eigen::Vector3d::Zero();
    st.acc = Eigen::Vector3d::Zero();
    st.jerk = Eigen::Vector3d::Zero();
    return st;
  }
  const double tc = std::max(0.0, t);
  const double t2 = tc * tc;
  const double t3 = t2 * tc;
  const double t4 = t3 * tc;
  const double t5 = t4 * tc;

  const Eigen::Vector3d c0 = coeffs.col(0);
  const Eigen::Vector3d c1 = coeffs.col(1);
  const Eigen::Vector3d c2 = coeffs.col(2);
  const Eigen::Vector3d c3 = coeffs.col(3);
  const Eigen::Vector3d c4 = coeffs.col(4);
  const Eigen::Vector3d c5 = coeffs.col(5);

  st.pos = c0 + c1 * tc + c2 * t2 + c3 * t3 + c4 * t4 + c5 * t5;
  st.vel = c1 + 2.0 * c2 * tc + 3.0 * c3 * t2 + 4.0 * c4 * t3 + 5.0 * c5 * t4;
  st.acc = 2.0 * c2 + 6.0 * c3 * tc + 12.0 * c4 * t2 + 20.0 * c5 * t3;
  st.jerk = 6.0 * c3 + 24.0 * c4 * tc + 60.0 * c5 * t2;
  return st;
}

Eigen::Matrix<double, 3, 6> fitQuinticHermiteStop(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::Vector3d& pf,
    double duration)
{
  Eigen::Matrix<double, 3, 6> coeffs = Eigen::Matrix<double, 3, 6>::Zero();
  coeffs.col(0) = p0;
  coeffs.col(1) = v0;
  coeffs.col(2) = 0.5 * a0;
  if (!std::isfinite(duration) || duration <= kEps)
  {
    return coeffs;
  }

  const double T = duration;
  const double T2 = T * T;
  const double T3 = T2 * T;
  const double T4 = T3 * T;
  const double T5 = T4 * T;

  const Eigen::Vector3d dp = pf - p0;
  coeffs.col(3) = (10.0 * dp - 6.0 * v0 * T - 1.5 * a0 * T2) / T3;
  coeffs.col(4) = (-15.0 * dp + 8.0 * v0 * T + 1.5 * a0 * T2) / T4;
  coeffs.col(5) = (6.0 * dp - 3.0 * v0 * T - 0.5 * a0 * T2) / T5;
  return coeffs;
}

Eigen::Matrix3d rotationFromQuatXyzw(const Eigen::Vector4d& quat_xyzw)
{
  if (!quat_xyzw.allFinite())
  {
    return Eigen::Matrix3d::Identity();
  }
  const double n = quat_xyzw.norm();
  if (!std::isfinite(n) || n <= kEps)
  {
    return Eigen::Matrix3d::Identity();
  }
  const Eigen::Vector4d qn = quat_xyzw / n;
  const Eigen::Quaterniond q(qn(3), qn(0), qn(1), qn(2));
  const Eigen::Matrix3d R = q.toRotationMatrix();
  if (!R.allFinite())
  {
    return Eigen::Matrix3d::Identity();
  }
  return R;
}

Eigen::Vector3d clampInitialAccelToEnvelope(
    const EvaluationContext& ctx,
    const Eigen::Vector3d& a0)
{
  if (!a0.allFinite())
  {
    return Eigen::Vector3d::Zero();
  }
  const Eigen::Vector3d f0 = ctx.R_world_to_body * (ctx.mass * a0);
  const double usage0 = (ctx.H_f * f0).cwiseProduct(ctx.inv_g).maxCoeff();
  if (!std::isfinite(usage0))
  {
    return Eigen::Vector3d::Zero();
  }
  if (usage0 > ctx.rho_limit && usage0 > kEps)
  {
    const double scale = (0.95 * ctx.rho_limit) / usage0;
    return a0 * scale;
  }
  return a0;
}

BackupTrajectoryResult generateStopTrajectory(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::Matrix3d& R_body_to_world,
    double mass,
    const Eigen::MatrixXd& wrench_H,
    const Eigen::VectorXd& wrench_g,
    double rho_stop,
    const mapping::OccupancyGrid* grid,
    const mapping::EsdfView* esdf,
    const BackupTrajectoryConfig& config)
{
  BackupTrajectoryResult fail;
  fail.mode = "stop";
  fail.p0 = p0;
  fail.v0 = v0;
  fail.a0 = a0;
  fail.pf = p0;

  if (!validateInputs(p0, v0, a0, R_body_to_world, mass, wrench_H, wrench_g, rho_stop, config, fail.reason))
  {
    return fail;
  }

  const EvaluationContext ctx = buildContext(
      p0, R_body_to_world, mass, wrench_H, wrench_g, rho_stop, grid, esdf, config);
  const Eigen::Vector3d a0_use = clampInitialAccelToEnvelope(ctx, a0);
  const std::vector<double> durations = buildDurationGrid(config);

  const auto nominal_pf = [&](double T) -> Eigen::Vector3d {
    return p0 + config.brake_vel_coeff * v0 * T + config.brake_acc_coeff * a0_use * (T * T);
  };

  // First try the nominal low-peak-acceleration endpoint formula.
  ShortestSearchOutcome best = searchShortestFeasible(ctx, "stop", p0, v0, a0_use, durations, nominal_pf);
  if (best.found)
  {
    return best.result;
  }

  // If blocked by an obstacle or unknown region ahead, optionally probe shorter braking distances.
  bool shorter_had_non_unknown_failure = false;
  if (config.allow_shorter_brake)
  {
    constexpr std::array<double, 4> kBrakeScales = {0.75, 0.5, 0.25, 0.0};
    for (const double scale : kBrakeScales)
    {
      const auto scaled_pf = [&](double T) -> Eigen::Vector3d {
        return p0 + scale * (config.brake_vel_coeff * v0 * T + config.brake_acc_coeff * a0_use * (T * T));
      };
      ShortestSearchOutcome cand = searchShortestFeasible(ctx, "stop", p0, v0, a0_use, durations, scaled_pf);
      if (cand.found)
      {
        return cand.result;
      }
      if (cand.saw_non_wrench_non_unknown_failure)
      {
        shorter_had_non_unknown_failure = true;
      }
    }
  }

  // Occupancy/ESDF fallback when require_known_free=true fails solely due to unknown_space_entered.
  if (config.require_known_free && config.allow_unknown_fallback &&
      best.saw_unknown_failure && !best.saw_non_wrench_non_unknown_failure &&
      !shorter_had_non_unknown_failure)
  {
    BackupTrajectoryConfig fallback_cfg = config;
    fallback_cfg.require_known_free = false;
    const EvaluationContext fallback_ctx = buildContext(
        p0, R_body_to_world, mass, wrench_H, wrench_g, rho_stop, grid, esdf, fallback_cfg);
    ShortestSearchOutcome fb =
        searchShortestFeasible(fallback_ctx, "stop", p0, v0, a0_use, durations, nominal_pf);
    if (fb.found)
    {
      fb.result.reason = "unknown_fallback";
      return fb.result;
    }
    if (config.allow_shorter_brake)
    {
      constexpr std::array<double, 4> kBrakeScales = {0.75, 0.5, 0.25, 0.0};
      for (const double scale : kBrakeScales)
      {
        const auto scaled_pf = [&](double T) -> Eigen::Vector3d {
          return p0 + scale * (config.brake_vel_coeff * v0 * T + config.brake_acc_coeff * a0_use * (T * T));
        };
        ShortestSearchOutcome cand =
            searchShortestFeasible(fallback_ctx, "stop", p0, v0, a0_use, durations, scaled_pf);
        if (cand.found)
        {
          cand.result.reason = "unknown_fallback";
          return cand.result;
        }
      }
    }
  }

  fail.reason = best.last_failure_reason;
  return fail;
}

BackupTrajectoryResult generateStopTrajectory(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::Vector4d& quat_xyzw,
    double mass,
    const Eigen::MatrixXd& wrench_H,
    const Eigen::VectorXd& wrench_g,
    double rho_stop,
    const mapping::OccupancyGrid* grid,
    const mapping::EsdfView* esdf,
    const BackupTrajectoryConfig& config)
{
  return generateStopTrajectory(
      p0, v0, a0, rotationFromQuatXyzw(quat_xyzw), mass, wrench_H, wrench_g, rho_stop, grid, esdf, config);
}

}  // namespace sobits_intball2_gnc::guidance::common
