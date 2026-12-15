/*
 * GCOPTER-style MINCO_S3NU stage solver with exact barycentric unconstrained
 * intermediate waypoint mapping over intersection polytopes P_k ∩ P_{k+1}.
 *
 * Barycentric simplex parameterization, 3D dual vertex enumeration, and norm
 * restriction layer adapted from GCOPTER (MIT License):
 *   Copyright (c) 2021 Zhepei Wang (wangzhepei@live.com) and Fei Gao (fgaoaa@zju.edu.cn)
 *   See licenses/GCOPTER-MIT.txt for full license text.
 */

#include "sobits_intball2_gnc_cpp/guidance/gcopter_minco/gcopter_minco_solver.hpp"
#include "sobits_intball2_gnc_cpp/guidance/common/minco_utils.hpp"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include "sobits_intball2_gnc_cpp/guidance/common/sdlp.hpp"
#include "gcopter/lbfgs.hpp"
#include "gcopter/minco.hpp"
#include "gcopter/quickhull.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace sobits_intball2_gnc::guidance::gcopter_minco
{
namespace
{

using common::backwardT;
using common::computeFaceTravelWrench6;
using common::dTdTau;
using common::forwardT;
using common::smoothedL1;

struct Vector3dLexLess
{
  bool operator()(const Eigen::Vector3d& l, const Eigen::Vector3d& r) const
  {
    return l(0) < r(0) ||
           (l(0) == r(0) &&
            (l(1) < r(1) ||
             (l(1) == r(1) && l(2) < r(2))));
  }
};

void filterVertices(const Eigen::Matrix3Xd& raw_v, double epsilon, Eigen::Matrix3Xd& out_v)
{
  if (raw_v.cols() == 0)
  {
    out_v.resize(3, 0);
    return;
  }
  const double mag = std::max(std::fabs(raw_v.maxCoeff()), std::fabs(raw_v.minCoeff()));
  const double res = std::max(std::fabs(epsilon), std::max(mag, 1.0) * DBL_EPSILON);
  std::set<Eigen::Vector3d, Vector3dLexLess> seen;
  out_v.resize(3, raw_v.cols());
  int count = 0;
  for (Eigen::Index i = 0; i < raw_v.cols(); ++i)
  {
    const Eigen::Vector3d v = raw_v.col(i);
    if (!v.allFinite())
    {
      continue;
    }
    const Eigen::Vector3d key = (v / res).array().round();
    if (seen.insert(key).second)
    {
      out_v.col(count++) = v;
    }
  }
  out_v.conservativeResize(3, count);
}

// Find a strictly interior Chebyshev center of h_poly (rows: a^T x + b <= 0, unit normals).
bool findPolytopeInterior(const Eigen::MatrixX4d& h_poly, Eigen::Vector3d& interior)
{
  const Eigen::Index m = h_poly.rows();
  if (m < 4)
  {
    return false;
  }
  Eigen::MatrixX4d A(m, 4);
  Eigen::VectorXd b(m);
  A.leftCols<3>() = h_poly.leftCols<3>();
  A.col(3).setConstant(1.0);
  b = -h_poly.col(3);

  Eigen::Vector4d c(0.0, 0.0, 0.0, -1.0);
  Eigen::Vector4d sol = Eigen::Vector4d::Zero();
  const double minmaxsd = gnc_sdlp::linprog<4>(c, A, b, sol);
  if (!std::isfinite(minmaxsd) || minmaxsd >= -1.0e-6 || !sol.allFinite())
  {
    return false;
  }
  interior = sol.head<3>();
  // Verify strict interiority against all half-spaces.
  const Eigen::VectorXd signed_dists = h_poly.leftCols<3>() * interior + h_poly.col(3);
  if (signed_dists.maxCoeff() >= -1.0e-9)
  {
    return false;
  }
  return true;
}

// Enumerate 3D vertices of the intersection polytope P_a ∩ P_b via dual QuickHull.
// Returns true iff a bounded, full-dimensional 3D vertex set (>= 4 vertices) is found.
bool enumerateIntersectionVertices(
    const PolyhedronH& poly_a,
    const PolyhedronH& poly_b,
    Eigen::Matrix3Xd& out_verts,
    double epsilon = 1.0e-6)
{
  const Eigen::Index total_rows = poly_a.rows() + poly_b.rows();
  if (total_rows < 4)
  {
    return false;
  }

  // Stack finite, non-degenerate half-spaces with unit outward normals.
  std::vector<Eigen::RowVector4d> normalized_rows;
  normalized_rows.reserve(static_cast<std::size_t>(total_rows));
  auto append_poly = [&](const PolyhedronH& poly) {
    for (Eigen::Index r = 0; r < poly.rows(); ++r)
    {
      const Eigen::RowVector4d row = poly.row(r);
      if (!row.allFinite())
      {
        continue;
      }
      const double nrm = row.head<3>().norm();
      if (nrm <= 1.0e-12)
      {
        continue;
      }
      normalized_rows.push_back(row / nrm);
    }
  };
  append_poly(poly_a);
  append_poly(poly_b);

  if (normalized_rows.size() < 4)
  {
    return false;
  }

  Eigen::MatrixX4d h_poly(static_cast<Eigen::Index>(normalized_rows.size()), 4);
  for (std::size_t i = 0; i < normalized_rows.size(); ++i)
  {
    h_poly.row(static_cast<Eigen::Index>(i)) = normalized_rows[i];
  }

  Eigen::Vector3d inner = Eigen::Vector3d::Zero();
  if (!findPolytopeInterior(h_poly, inner))
  {
    return false;
  }

  const Eigen::VectorXd d_inner = -h_poly.col(3) - h_poly.leftCols<3>() * inner;
  if ((d_inner.array() <= 1.0e-12).any() || !d_inner.allFinite())
  {
    return false;
  }

  // Dual points D_i = a_i / d_inner_i; deduplicate near-identical dual points before QuickHull.
  Eigen::Matrix3Xd raw_dual =
      (h_poly.leftCols<3>().array().colwise() / d_inner.array()).transpose();
  Eigen::Matrix3Xd dual_pts;
  filterVertices(raw_dual, 1.0e-9, dual_pts);
  if (dual_pts.cols() < 4 || !dual_pts.allFinite())
  {
    return false;
  }

  quickhull::QuickHull<double> qh;
  const double qh_eps = std::min(epsilon, quickhull::defaultEps<double>());
  const auto cvx_hull = qh.getConvexHull(
      dual_pts.data(), static_cast<std::size_t>(dual_pts.cols()), false, true, qh_eps);
  const auto& id_buf = cvx_hull.getIndexBuffer();
  const Eigen::Index n_facets = static_cast<Eigen::Index>(id_buf.size() / 3);
  if (n_facets < 4)
  {
    return false;
  }

  Eigen::Matrix3Xd raw_verts(3, n_facets);
  Eigen::Index valid_verts = 0;
  for (Eigen::Index i = 0; i < n_facets; ++i)
  {
    const Eigen::Vector3d p0 = dual_pts.col(static_cast<Eigen::Index>(id_buf[3 * i]));
    const Eigen::Vector3d p1 = dual_pts.col(static_cast<Eigen::Index>(id_buf[3 * i + 1]));
    const Eigen::Vector3d p2 = dual_pts.col(static_cast<Eigen::Index>(id_buf[3 * i + 2]));
    const Eigen::Vector3d normal = (p1 - p0).cross(p2 - p1);
    const double denom = normal.dot(p1);
    if (!std::isfinite(denom) || std::fabs(denom) <= 1.0e-12)
    {
      continue;
    }
    const Eigen::Vector3d v_rel = normal / denom;
    if (!v_rel.allFinite())
    {
      continue;
    }
    raw_verts.col(valid_verts++) = v_rel;
  }
  if (valid_verts < 4)
  {
    return false;
  }
  raw_verts.conservativeResize(3, valid_verts);

  Eigen::Matrix3Xd filtered_rel;
  filterVertices(raw_verts, epsilon, filtered_rel);
  if (filtered_rel.cols() < 4)
  {
    return false;
  }

  Eigen::Matrix3Xd abs_verts = filtered_rel.colwise() + inner;
  if (!abs_verts.allFinite())
  {
    return false;
  }

  // Verify every enumerated vertex lies within the intersection polytope within tolerance.
  const Eigen::MatrixXd check =
      (h_poly.leftCols<3>() * abs_verts).colwise() + h_poly.col(3);
  if (!check.allFinite() || check.maxCoeff() > 1.0e-3)
  {
    return false;
  }

  out_verts = std::move(abs_verts);
  return true;
}

struct TinyNlsTarget
{
  const Eigen::Matrix3Xd* verts = nullptr;
  Eigen::Vector3d target = Eigen::Vector3d::Zero();
};

double costTinyBarycentricNls(void* ptr, const Eigen::VectorXd& xi, Eigen::VectorXd& grad_xi)
{
  const auto* data = static_cast<const TinyNlsTarget*>(ptr);
  const Eigen::Matrix3Xd& V = *data->verts;
  const double sqr_norm = xi.squaredNorm();
  const double norm = std::sqrt(std::max(sqr_norm, 1.0e-24));
  const double inv_norm = 1.0 / norm;
  const Eigen::VectorXd u = xi * inv_norm;
  const Eigen::VectorXd w = u.cwiseProduct(u);
  const Eigen::Vector3d delta = V * w - data->target;

  double cost = delta.squaredNorm();
  const Eigen::VectorXd vt_g = V.transpose() * (2.0 * delta);
  const Eigen::VectorXd grad_u = (2.0 * u.array() * vt_g.array()).matrix();
  grad_xi = (grad_u - u * u.dot(grad_u)) * inv_norm;

  const double sqr_viol = sqr_norm - 1.0;
  if (sqr_viol > 0.0)
  {
    const double c2 = sqr_viol * sqr_viol;
    cost += c2 * sqr_viol;
    grad_xi += (6.0 * c2) * xi;
  }
  return cost;
}

Eigen::VectorXd backwardBarycentricPoint(
    const Eigen::Matrix3Xd& verts,
    const Eigen::Vector3d& target)
{
  const Eigen::Index m = verts.cols();
  Eigen::VectorXd xi = Eigen::VectorXd::Constant(m, std::sqrt(1.0 / static_cast<double>(m)));

  TinyNlsTarget data;
  data.verts = &verts;
  data.target = target;

  lbfgs::lbfgs_parameter_t nls_params;
  nls_params.past = 0;
  nls_params.delta = 1.0e-5;
  nls_params.g_epsilon = FLT_EPSILON;
  nls_params.max_iterations = 64;

  double min_sqr_d = 0.0;
  lbfgs::lbfgs_optimize(xi, min_sqr_d, &costTinyBarycentricNls, nullptr, nullptr, &data, nls_params);
  if (!xi.allFinite() || xi.squaredNorm() <= 1.0e-12)
  {
    xi.setConstant(std::sqrt(1.0 / static_cast<double>(m)));
  }
  else
  {
    xi.normalize();
  }
  return xi;
}

struct InnerWaypointParam
{
  bool use_barycentric = false;
  int offset = 0;
  int dim = 3;
  Eigen::Matrix3Xd verts;  // 3 x m when use_barycentric == true
};

struct OptContext
{
  int n_seg = 0;
  int n_inner = 0;
  int total_p_dim = 0;
  Eigen::Matrix3d head_pva;
  Eigen::Matrix3d tail_pva;
  const std::vector<PolyhedronH>* corridors = nullptr;
  const Eigen::MatrixXd* wrench_H_world = nullptr;
  const Eigen::VectorXd* wrench_h = nullptr;
  std::vector<InnerWaypointParam> inner_params;
  GcopterMincoConfig cfg;
  minco::MINCO_S3NU minco_solver;
};

void forwardInnerPoints(
    const OptContext& ctx,
    const Eigen::VectorXd& x,
    Eigen::Matrix3Xd& in_ps)
{
  in_ps.resize(3, ctx.n_inner);
  for (int j = 0; j < ctx.n_inner; ++j)
  {
    const auto& p = ctx.inner_params[static_cast<std::size_t>(j)];
    if (p.use_barycentric)
    {
      const Eigen::VectorXd xi_j = x.segment(p.offset, p.dim);
      const double norm = std::sqrt(std::max(xi_j.squaredNorm(), 1.0e-24));
      const Eigen::VectorXd u = xi_j / norm;
      in_ps.col(j) = p.verts * u.cwiseProduct(u);
    }
    else
    {
      in_ps.col(j) = x.segment<3>(p.offset);
    }
  }
}

double objectiveCallback(void* instance, const Eigen::VectorXd& x, Eigen::VectorXd& g)
{
  auto* ctx = static_cast<OptContext*>(instance);
  const int N = ctx->n_seg;
  const int n_in = ctx->n_inner;
  const int p_dim = ctx->total_p_dim;
  const auto& cfg = ctx->cfg;
  const double lam = cfg.weight_scale;

  Eigen::Matrix3Xd inPs(3, n_in);
  forwardInnerPoints(*ctx, x, inPs);

  Eigen::VectorXd T(N);
  for (int s = 0; s < N; ++s)
  {
    T[s] = forwardT(x[p_dim + s], cfg.t_min);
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

  g.resize(p_dim + N);
  for (int j = 0; j < n_in; ++j)
  {
    const auto& p = ctx->inner_params[static_cast<std::size_t>(j)];
    if (p.use_barycentric)
    {
      const Eigen::VectorXd xi_j = x.segment(p.offset, p.dim);
      const double sqr_norm = xi_j.squaredNorm();
      const double norm = std::sqrt(std::max(sqr_norm, 1.0e-24));
      const double inv_norm = 1.0 / norm;
      const Eigen::VectorXd u = xi_j * inv_norm;
      const Eigen::VectorXd vt_g = p.verts.transpose() * gdP.col(j);
      const Eigen::VectorXd grad_u = (2.0 * u.array() * vt_g.array()).matrix();
      g.segment(p.offset, p.dim) = (grad_u - u * u.dot(grad_u)) * inv_norm;

      // GCOPTER norm restriction layer: keeps ||xi_j||_2 bounded near unit sphere.
      const double sqr_viol = sqr_norm - 1.0;
      if (sqr_viol > 0.0)
      {
        const double c2 = sqr_viol * sqr_viol;
        cost += c2 * sqr_viol;
        g.segment(p.offset, p.dim) += (6.0 * c2) * xi_j;
      }
    }
    else
    {
      g.segment<3>(p.offset) = gdP.col(j);
    }
  }
  for (int s = 0; s < N; ++s)
  {
    g[p_dim + s] = gdT_total[s] * dTdTau(x[p_dim + s]);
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

  // GC-02: Build exact barycentric parameterization over P_j ∩ P_{j+1} per intermediate waypoint,
  // with clean per-waypoint Euclidean fallback if an intersection polytope is degenerate.
  ctx.inner_params.resize(static_cast<std::size_t>(N - 1));
  int p_offset = 0;
  for (int j = 0; j < N - 1; ++j)
  {
    auto& param = ctx.inner_params[static_cast<std::size_t>(j)];
    param.offset = p_offset;
    Eigen::Matrix3Xd verts;
    if (cfg.use_barycentric &&
        enumerateIntersectionVertices(
            corridors[static_cast<std::size_t>(j)],
            corridors[static_cast<std::size_t>(j + 1)],
            verts))
    {
      param.use_barycentric = true;
      param.verts = std::move(verts);
      param.dim = static_cast<int>(param.verts.cols());
    }
    else
    {
      param.use_barycentric = false;
      param.dim = 3;
    }
    p_offset += param.dim;
  }
  ctx.total_p_dim = p_offset;

  const int dim = ctx.total_p_dim + N;
  Eigen::VectorXd x(dim);
  if (warm_start_x && warm_start_x->size() == dim && warm_start_x->allFinite())
  {
    x = *warm_start_x;
    for (int j = 0; j < N - 1; ++j)
    {
      const auto& p = ctx.inner_params[static_cast<std::size_t>(j)];
      if (p.use_barycentric && x.segment(p.offset, p.dim).squaredNorm() <= 1.0e-12)
      {
        x.segment(p.offset, p.dim).setConstant(std::sqrt(1.0 / static_cast<double>(p.dim)));
      }
    }
  }
  else
  {
    for (int j = 0; j < N - 1; ++j)
    {
      const auto& p = ctx.inner_params[static_cast<std::size_t>(j)];
      if (p.use_barycentric)
      {
        x.segment(p.offset, p.dim) = backwardBarycentricPoint(p.verts, init_inner_pts.col(j));
      }
      else
      {
        x.segment<3>(p.offset) = init_inner_pts.col(j);
      }
    }
    for (int s = 0; s < N; ++s)
    {
      x[ctx.total_p_dim + s] = backwardT(init_seg_times[s], cfg.t_min);
    }
  }

  Eigen::VectorXd init_grad(dim);
  const double init_cost = objectiveCallback(&ctx, x, init_grad);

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
  forwardInnerPoints(ctx, x, res.opt_inner_pts);
  res.opt_seg_times.resize(N);
  for (int s = 0; s < N; ++s)
  {
    res.opt_seg_times[s] = std::clamp(forwardT(x[ctx.total_p_dim + s], cfg.t_min), cfg.t_min, cfg.t_max);
  }
  ctx.minco_solver.setParameters(res.opt_inner_pts, res.opt_seg_times);
  res.coeffs = ctx.minco_solver.getCoeffs();

  // GC-03: Reject negative L-BFGS return codes properly; only accept benign
  // LBFGSERR_MAXIMUMITERATION / LBFGSERR_MAXIMUMLINESEARCH when cost decreased
  // and the resulting trajectory is finite and valid.
  const bool trajectory_valid =
      std::isfinite(final_cost) &&
      final_cost < 1.0e29 &&
      x.allFinite() &&
      res.opt_inner_pts.allFinite() &&
      res.opt_seg_times.allFinite() &&
      res.coeffs.allFinite();
  const bool rc_ok =
      (rc >= 0) ||
      ((rc == lbfgs::LBFGSERR_MAXIMUMITERATION || rc == lbfgs::LBFGSERR_MAXIMUMLINESEARCH) &&
       std::isfinite(init_cost) && final_cost < init_cost);

  res.success = trajectory_valid && rc_ok;
  if (res.success)
  {
    res.opt_x = x;
  }
  else
  {
    // Prevent invalid rc < 0 states from polluting warm_start_x in callers.
    res.opt_x.resize(0);
  }
  return res;
}

}  // namespace sobits_intball2_gnc::guidance::gcopter_minco
