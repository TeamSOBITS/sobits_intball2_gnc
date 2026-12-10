#include "sobits_intball2_gnc_cpp/guidance/gcopter_minco/gcopter_minco_solver.hpp"
#include "sobits_intball2_gnc_cpp/guidance/common/minco_utils.hpp"

#include "gcopter/lbfgs.hpp"
#include "gcopter/minco.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sobits_intball2_gnc::guidance::gcopter_minco
{
namespace
{

using common::backwardT;
using common::computeFaceTravelWrench6;
using common::dTdTau;
using common::forwardT;
using common::smoothedL1;

struct OptContext
{
  int n_seg = 0;
  int n_inner = 0;
  Eigen::Matrix3d head_pva;
  Eigen::Matrix3d tail_pva;
  const std::vector<PolyhedronH>* corridors = nullptr;
  const Eigen::MatrixXd* wrench_H_world = nullptr;
  const Eigen::VectorXd* wrench_h = nullptr;
  GcopterMincoConfig cfg;
  minco::MINCO_S3NU minco_solver;
};

double objectiveCallback(void* instance, const Eigen::VectorXd& x, Eigen::VectorXd& g)
{
  auto* ctx = static_cast<OptContext*>(instance);
  const int N = ctx->n_seg;
  const int n_in = ctx->n_inner;
  const auto& cfg = ctx->cfg;
  const double lam = cfg.weight_scale;

  Eigen::Matrix3Xd inPs(3, n_in);
  for (int j = 0; j < n_in; ++j)
  {
    inPs.col(j) = x.segment<3>(3 * j);
  }
  Eigen::VectorXd T(N);
  for (int s = 0; s < N; ++s)
  {
    T[s] = forwardT(x[3 * n_in + s], cfg.t_min);
  }

  ctx->minco_solver.setParameters(inPs, T);
  double energy = 0.0;
  ctx->minco_solver.getEnergy(energy);
  const Eigen::MatrixX3d& C = ctx->minco_solver.getCoeffs();

  Eigen::MatrixX3d gdC = Eigen::MatrixX3d::Zero(6 * N, 3);
  Eigen::VectorXd gdT = Eigen::VectorXd::Zero(N);
  ctx->minco_solver.getEnergyPartialGradByCoeffs(gdC);
  ctx->minco_solver.getEnergyPartialGradByTimes(gdT);

  double cost = energy + cfg.rho_time * T.sum();
  gdT.array() += cfg.rho_time;

  const int R = std::max(2, cfg.integral_res);
  const double w_pos = cfg.w_pos * lam;
  const double w_vel = cfg.w_vel * lam;
  const double w_acc = cfg.w_acc * lam;
  const double w_env = cfg.w_env * lam;
  const double v_cap2 = cfg.v_cap * cfg.v_cap;
  const bool has_env = (ctx->wrench_H_world && ctx->wrench_H_world->rows() > 0 &&
                        ctx->wrench_h && ctx->wrench_h->size() == ctx->wrench_H_world->rows());

  for (int s = 0; s < N; ++s)
  {
    const double Ts = T[s];
    const double step = Ts / static_cast<double>(R);
    const auto Cs = C.block<6, 3>(6 * s, 0);  // 6 x 3 (ascending powers of t)
    const auto& poly = (*ctx->corridors)[static_cast<std::size_t>(s)];

    for (int j = 0; j <= R; ++j)
    {
      const double tau_j = static_cast<double>(j) / static_cast<double>(R);
      const double t = tau_j * Ts;
      const double t2 = t * t;
      const double t3 = t2 * t;
      const double t4 = t3 * t;
      const double t5 = t4 * t;
      const double om = (j == 0 || j == R) ? 0.5 : 1.0;

      Eigen::Matrix<double, 6, 1> b0, b1, b2, b3, b4;
      b0 << 1.0, t, t2, t3, t4, t5;
      b1 << 0.0, 1.0, 2.0 * t, 3.0 * t2, 4.0 * t3, 5.0 * t4;
      b2 << 0.0, 0.0, 2.0, 6.0 * t, 12.0 * t2, 20.0 * t3;
      b3 << 0.0, 0.0, 0.0, 6.0, 24.0 * t, 60.0 * t2;
      b4 << 0.0, 0.0, 0.0, 0.0, 24.0, 120.0 * t;

      const Eigen::Vector3d pos = (Cs.transpose() * b0);
      const Eigen::Vector3d vel = (Cs.transpose() * b1);
      const Eigen::Vector3d acc = (Cs.transpose() * b2);
      const Eigen::Vector3d jrk = (Cs.transpose() * b3);
      const Eigen::Vector3d snp = (Cs.transpose() * b4);

      double pen = 0.0;
      Eigen::Vector3d gp = Eigen::Vector3d::Zero();
      Eigen::Vector3d gv = Eigen::Vector3d::Zero();
      Eigen::Vector3d ga = Eigen::Vector3d::Zero();
      Eigen::Vector3d gj = Eigen::Vector3d::Zero();

      // 1. Corridor half-space penalty: A_s * pos + b_s <= 0
      for (Eigen::Index r = 0; r < poly.rows(); ++r)
      {
        const Eigen::Vector3d a_row(poly(r, 0), poly(r, 1), poly(r, 2));
        const double v = a_row.dot(pos) + poly(r, 3);
        if (v > 0.0)
        {
          double f = 0.0, df = 0.0;
          smoothedL1(v, cfg.smooth_pos, f, df);
          pen += w_pos * f;
          gp += (w_pos * df) * a_row;
        }
      }

      // 2. Speed cap: ||vel||^2 - v_cap^2 <= 0
      const double vv = vel.squaredNorm() - v_cap2;
      if (vv > 0.0)
      {
        double f = 0.0, df = 0.0;
        smoothedL1(vv, cfg.smooth_vel, f, df);
        pen += w_vel * f;
        gv += (2.0 * w_vel * df) * vel;
      }

      // 3. Body-frame wrench envelope (always applied when provided;
      //    per-axis accel box is also applied when unify_body_envelope is false,
      //    matching the Python reference formulation).
      if (has_env)
      {
        const Eigen::MatrixXd& Hw = *ctx->wrench_H_world;
        const Eigen::VectorXd& he = *ctx->wrench_h;
        if (cfg.use_6dof_wrench && Hw.cols() == 6)
        {
          const Eigen::Matrix<double, 6, 1> w6 = computeFaceTravelWrench6(
              vel, acc, jrk, cfg.mass, cfg.inertia, cfg.v_eps);
          Eigen::Matrix<double, 6, 1> grad_w = Eigen::Matrix<double, 6, 1>::Zero();
          bool violated = false;
          for (Eigen::Index r = 0; r < Hw.rows(); ++r)
          {
            const double ve = Hw.row(r).dot(w6) - he[r];
            if (ve > 0.0)
            {
              double f = 0.0, df = 0.0;
              smoothedL1(ve, cfg.smooth_acc, f, df);
              pen += w_env * f;
              grad_w += (w_env * df) * Hw.row(r).transpose();
              violated = true;
            }
          }
          if (violated)
          {
            const double eps = 1e-6;
            for (int ax = 0; ax < 3; ++ax)
            {
              Eigen::Vector3d vp = vel, vm = vel;
              vp[ax] += eps; vm[ax] -= eps;
              gv[ax] += grad_w.dot(
                  computeFaceTravelWrench6(vp, acc, jrk, cfg.mass, cfg.inertia, cfg.v_eps) -
                  computeFaceTravelWrench6(vm, acc, jrk, cfg.mass, cfg.inertia, cfg.v_eps)) / (2.0 * eps);

              Eigen::Vector3d ap = acc, am = acc;
              ap[ax] += eps; am[ax] -= eps;
              ga[ax] += grad_w.dot(
                  computeFaceTravelWrench6(vel, ap, jrk, cfg.mass, cfg.inertia, cfg.v_eps) -
                  computeFaceTravelWrench6(vel, am, jrk, cfg.mass, cfg.inertia, cfg.v_eps)) / (2.0 * eps);

              Eigen::Vector3d jp = jrk, jm = jrk;
              jp[ax] += eps; jm[ax] -= eps;
              gj[ax] += grad_w.dot(
                  computeFaceTravelWrench6(vel, acc, jp, cfg.mass, cfg.inertia, cfg.v_eps) -
                  computeFaceTravelWrench6(vel, acc, jm, cfg.mass, cfg.inertia, cfg.v_eps)) / (2.0 * eps);
            }
          }
        }
        else
        {
          for (Eigen::Index r = 0; r < Hw.rows(); ++r)
          {
            const Eigen::Vector3d h_row(Hw(r, 0), Hw(r, 1), Hw(r, 2));
            const double ve = h_row.dot(acc) - he[r];
            if (ve > 0.0)
            {
              double f = 0.0, df = 0.0;
              smoothedL1(ve, cfg.smooth_acc, f, df);
              pen += w_env * f;
              ga += (w_env * df) * h_row;
            }
          }
        }
      }
      if (!cfg.unify_body_envelope || !has_env)
      {
        for (int ax = 0; ax < 3; ++ax)
        {
          const double lim = cfg.a_max_axis[ax];
          const double vp = acc[ax] - lim;
          if (vp > 0.0)
          {
            double f = 0.0, df = 0.0;
            smoothedL1(vp, cfg.smooth_acc, f, df);
            pen += w_acc * f;
            ga[ax] += w_acc * df;
          }
          const double vm = -acc[ax] - lim;
          if (vm > 0.0)
          {
            double f = 0.0, df = 0.0;
            smoothedL1(vm, cfg.smooth_acc, f, df);
            pen += w_acc * f;
            ga[ax] -= w_acc * df;
          }
        }
      }

      const double wt = om * step;
      cost += wt * pen;
      gdC.block<6, 3>(6 * s, 0) += wt * (
          b0 * gp.transpose() + b1 * gv.transpose() + b2 * ga.transpose() + b3 * gj.transpose());
      gdT[s] += (om / static_cast<double>(R)) * pen +
                wt * tau_j * (gp.dot(vel) + gv.dot(acc) + ga.dot(jrk) + gj.dot(snp));
    }
  }

  Eigen::Matrix3Xd gdP(3, n_in);
  Eigen::VectorXd gdT_total(N);
  ctx->minco_solver.propogateGrad(gdC, gdT, gdP, gdT_total);

  g.resize(3 * n_in + N);
  for (int j = 0; j < n_in; ++j)
  {
    g.segment<3>(3 * j) = gdP.col(j);
  }
  for (int s = 0; s < N; ++s)
  {
    g[3 * n_in + s] = gdT_total[s] * dTdTau(x[3 * n_in + s]);
  }
  if (!std::isfinite(cost) || !g.allFinite())
  {
    g.setZero();
    return 1e30;
  }
  return cost;
}

}  // namespace

GcopterMincoResult solveGcopterMincoStage(
    const Eigen::Matrix3d& head_pva,
    const Eigen::Matrix3d& tail_pva,
    const Eigen::Matrix3Xd& init_inner_pts,
    const Eigen::VectorXd& init_seg_times,
    const std::vector<PolyhedronH>& corridors,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const GcopterMincoConfig& cfg,
    const Eigen::VectorXd* warm_start_x)
{
  const int N = static_cast<int>(init_seg_times.size());
  if (N <= 0 || init_inner_pts.cols() != N - 1 || static_cast<int>(corridors.size()) != N)
  {
    throw std::invalid_argument("solveGcopterMincoStage: invalid N / inner_pts / corridors sizes");
  }
  for (int s = 0; s < N; ++s)
  {
    if (!std::isfinite(init_seg_times[s]) || init_seg_times[s] <= 0.0)
    {
      throw std::invalid_argument("solveGcopterMincoStage: init_seg_times must be positive");
    }
  }

  OptContext ctx;
  ctx.n_seg = N;
  ctx.n_inner = N - 1;
  ctx.head_pva = head_pva;
  ctx.tail_pva = tail_pva;
  ctx.corridors = &corridors;
  ctx.wrench_H_world = &wrench_H_world;
  ctx.wrench_h = &wrench_h;
  ctx.cfg = cfg;
  ctx.minco_solver.setConditions(head_pva, tail_pva, N);

  const int dim = 3 * (N - 1) + N;
  Eigen::VectorXd x(dim);
  if (warm_start_x && warm_start_x->size() == dim)
  {
    x = *warm_start_x;
  }
  else
  {
    for (int j = 0; j < N - 1; ++j)
    {
      x.segment<3>(3 * j) = init_inner_pts.col(j);
    }
    for (int s = 0; s < N; ++s)
    {
      x[3 * (N - 1) + s] = backwardT(init_seg_times[s], cfg.t_min);
    }
  }

  lbfgs::lbfgs_parameter_t param;
  param.mem_size = cfg.lbfgs_mem_size;
  param.past = 3;
  param.delta = cfg.lbfgs_delta;
  param.g_epsilon = cfg.lbfgs_g_epsilon;
  param.max_iterations = cfg.max_iter;
  param.max_linesearch = 40;

  double final_cost = 0.0;
  const int rc = lbfgs::lbfgs_optimize(x, final_cost, objectiveCallback, nullptr, nullptr, &ctx, param);

  GcopterMincoResult res;
  res.lbfgs_status = rc;
  res.status = lbfgs::lbfgs_strerror(rc);
  res.final_cost = final_cost;
  res.opt_x = x;
  res.opt_inner_pts.resize(3, N - 1);
  for (int j = 0; j < N - 1; ++j)
  {
    res.opt_inner_pts.col(j) = x.segment<3>(3 * j);
  }
  res.opt_seg_times.resize(N);
  for (int s = 0; s < N; ++s)
  {
    res.opt_seg_times[s] = std::clamp(forwardT(x[3 * (N - 1) + s], cfg.t_min), cfg.t_min, cfg.t_max);
  }
  ctx.minco_solver.setParameters(res.opt_inner_pts, res.opt_seg_times);
  res.coeffs = ctx.minco_solver.getCoeffs();
  // L-BFGS returns >= 0 on convergence / max_iterations / stop, and some negative codes
  // (like LBFGSERR_MAXIMUMLINESEARCH or LBFGSERR_MINIMUMSTEP) still yield a valid improved x.
  res.success = std::isfinite(final_cost) && res.opt_seg_times.allFinite() && res.coeffs.allFinite();
  return res;
}

}  // namespace sobits_intball2_gnc::guidance::gcopter_minco
