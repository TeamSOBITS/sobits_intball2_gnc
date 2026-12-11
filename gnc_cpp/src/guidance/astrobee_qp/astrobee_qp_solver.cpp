#include "sobits_intball2_gnc_cpp/guidance/astrobee_qp/astrobee_qp_solver.hpp"
#include "sobits_intball2_gnc_cpp/guidance/common/osqp_helper.hpp"
#include "sobits_intball2_gnc_cpp/guidance/common/poly_qp_builder.hpp"

#include <Eigen/Sparse>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sobits_intball2_gnc::guidance::astrobee_qp
{
namespace
{

constexpr int kNCoef = 8;      // degree 7 polynomial
constexpr int kNKnotVals = 4;  // [p, v, a, j]

using Mat8 = Eigen::Matrix<double, kNCoef, kNCoef>;
using Row8 = Eigen::Matrix<double, 1, kNCoef>;

// Fixed Hermite inverse M: maps [p(0), p'(0), p''(0), p'''(0), p(1), p'(1), p''(1), p'''(1)]^T
// in normalized tau in [0, 1] to monomial coefficients [c0..c7]^T.
const Mat8& hermiteInverse()
{
  static const Mat8 M = []() {
    Mat8 A = Mat8::Zero();
    for (int ord = 0; ord < 4; ++ord)
    {
      const auto b0 = common::PolyQpBuilder::basisRow(0.0, ord, kNCoef);
      const auto b1 = common::PolyQpBuilder::basisRow(1.0, ord, kNCoef);
      for (int k = 0; k < kNCoef; ++k)
      {
        A(ord, k) = b0[static_cast<std::size_t>(k)];
        A(4 + ord, k) = b1[static_cast<std::size_t>(k)];
      }
    }
    return A.inverse();
  }();
  return M;
}

// Tau-domain jerk Gram matrix G (order 3, degree 7).
const Mat8& jerkGram7()
{
  static const Mat8 G = []() {
    Mat8 g = Mat8::Zero();
    for (int k = 3; k < kNCoef; ++k)
    {
      const double ck = static_cast<double>(k * (k - 1) * (k - 2));
      for (int l = 3; l < kNCoef; ++l)
      {
        const double cl = static_cast<double>(l * (l - 1) * (l - 2));
        g(k, l) = ck * cl / static_cast<double>(k + l - 5);
      }
    }
    return g;
  }();
  return G;
}

Mat8 segmentHermiteMap(double T)
{
  Eigen::Matrix<double, kNCoef, 1> d;
  const double T2 = T * T;
  const double T3 = T2 * T;
  d << 1.0, T, T2, T3, 1.0, T, T2, T3;
  return hermiteInverse() * d.asDiagonal();
}

void validateInputs(const std::vector<double>& seg_times,
                    const std::vector<SegmentCorridor>& corridors,
                    const Eigen::MatrixXd& wrench_H_world,
                    const Eigen::VectorXd& wrench_h,
                    const AstrobeeQpConfig& cfg,
                    const std::vector<double>& warm_knot_vals_flat)
{
  const int n_seg = static_cast<int>(seg_times.size());
  if (n_seg <= 0 || static_cast<int>(corridors.size()) != n_seg)
  {
    throw std::invalid_argument("solveAstrobeeQp: invalid seg_times/corridors sizes");
  }
  for (double T : seg_times)
  {
    if (!std::isfinite(T) || T <= 0.0)
    {
      throw std::invalid_argument("solveAstrobeeQp: seg_times must be positive and finite");
    }
  }
  for (const auto& cor : corridors)
  {
    if (!cor.lo.allFinite() || !cor.hi.allFinite())
    {
      throw std::invalid_argument("solveAstrobeeQp: corridor lo/hi must be finite");
    }
    if ((cor.lo.array() > cor.hi.array()).any())
    {
      throw std::invalid_argument("solveAstrobeeQp: corridor lo must not exceed hi");
    }
    for (const auto& pl : cor.planes)
    {
      if (!pl.point.allFinite() || !pl.normal.allFinite())
      {
        throw std::invalid_argument("solveAstrobeeQp: corridor half-space must be finite");
      }
    }
  }
  if (!cfg.p0.allFinite() || !cfg.v0.allFinite() || !cfg.a0.allFinite() ||
      !cfg.p_end.allFinite() || !cfg.v_tail.allFinite())
  {
    throw std::invalid_argument("solveAstrobeeQp: boundary states must be finite");
  }
  if (cfg.n_corridor_samples < 2)
  {
    throw std::invalid_argument("solveAstrobeeQp: n_corridor_samples must be >= 2");
  }
  if (!std::isfinite(cfg.eps) || cfg.eps <= 0.0)
  {
    throw std::invalid_argument("solveAstrobeeQp: eps must be positive and finite");
  }
  if (cfg.max_iter <= 0)
  {
    throw std::invalid_argument("solveAstrobeeQp: max_iter must be positive");
  }
  if (!std::isfinite(cfg.time_limit_s) || cfg.time_limit_s < 0.0)
  {
    throw std::invalid_argument("solveAstrobeeQp: time_limit_s must be non-negative and finite");
  }
  if (wrench_H_world.rows() > 0)
  {
    if (wrench_H_world.cols() != 3)
    {
      throw std::invalid_argument("solveAstrobeeQp: wrench_H_world must have 3 columns");
    }
    if (wrench_h.size() != wrench_H_world.rows())
    {
      throw std::invalid_argument("solveAstrobeeQp: wrench_H_world rows and wrench_h size mismatch");
    }
    if (!wrench_H_world.allFinite() || !wrench_h.allFinite())
    {
      throw std::invalid_argument("solveAstrobeeQp: wrench_H_world and wrench_h must be finite");
    }
  }
  else if (wrench_h.size() != 0)
  {
    throw std::invalid_argument("solveAstrobeeQp: wrench_h must be empty when wrench_H_world is empty");
  }
  for (double w : warm_knot_vals_flat)
  {
    if (!std::isfinite(w))
    {
      throw std::invalid_argument("solveAstrobeeQp: warm_knot_vals_flat must be finite");
    }
  }
}

}  // namespace

AstrobeeQpResult solveAstrobeeQp(
    const std::vector<double>& seg_times,
    const std::vector<SegmentCorridor>& corridors,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const AstrobeeQpConfig& cfg,
    const std::vector<double>& warm_knot_vals_flat)
{
  validateInputs(seg_times, corridors, wrench_H_world, wrench_h, cfg, warm_knot_vals_flat);

  const int n_seg = static_cast<int>(seg_times.size());
  const bool has_wrench = (wrench_H_world.rows() > 0);
  const int n_knot = n_seg + 1;
  const int n1 = n_knot * kNKnotVals;
  const int n_vars = 3 * n1;
  auto varIdx = [&](int ax, int knot, int d) { return ax * n1 + knot * kNKnotVals + d; };

  // Variable scaling: x = s .* y (time-normalized using median segment duration when enabled).
  std::array<double, kNKnotVals> knot_scale{};
  if (cfg.fix_var_scale)
  {
    std::vector<double> ts = seg_times;
    std::sort(ts.begin(), ts.end());
    const double med = (ts.size() % 2 == 1)
                           ? ts[ts.size() / 2]
                           : 0.5 * (ts[ts.size() / 2 - 1] + ts[ts.size() / 2]);
    const double t_ref = std::max(med, 1.0);
    knot_scale = {1.0, 1.0 / t_ref, 1.0 / (t_ref * t_ref), 1.0 / (t_ref * t_ref * t_ref)};
  }
  else
  {
    knot_scale = {1.0, 0.1, 0.01, 0.001};
  }
  std::vector<double> var_scale(static_cast<std::size_t>(n_vars), 1.0);
  for (int ax = 0; ax < 3; ++ax)
    for (int j = 0; j < n_knot; ++j)
      for (int d = 0; d < kNKnotVals; ++d)
        var_scale[static_cast<std::size_t>(varIdx(ax, j, d))] = knot_scale[static_cast<std::size_t>(d)];

  // Precompute per-segment Hermite map M_s and jerk Hessian H_s = M_s^T G M_s / T^5.
  std::vector<Mat8> Ms(static_cast<std::size_t>(n_seg));
  const Mat8& G = jerkGram7();
  std::vector<Eigen::Triplet<double>> p_triplets;
  p_triplets.reserve(static_cast<std::size_t>(3 * n_seg * 36));
  for (int s = 0; s < n_seg; ++s)
  {
    Ms[static_cast<std::size_t>(s)] = segmentHermiteMap(seg_times[s]);
    const double inv_t5 = 1.0 / std::pow(seg_times[s], 5);
    const Mat8 Hs = (Ms[static_cast<std::size_t>(s)].transpose() * G *
                     Ms[static_cast<std::size_t>(s)]) *
                    inv_t5;
    for (int ax = 0; ax < 3; ++ax)
    {
      for (int i = 0; i < kNCoef; ++i)
      {
        const int gi = varIdx(ax, s + (i / kNKnotVals), i % kNKnotVals);
        for (int j = 0; j < kNCoef; ++j)
        {
          const int gj = varIdx(ax, s + (j / kNKnotVals), j % kNKnotVals);
          if (gi <= gj)
          {
            const double val = Hs(i, j) * var_scale[static_cast<std::size_t>(gi)] *
                               var_scale[static_cast<std::size_t>(gj)];
            if (val != 0.0) p_triplets.emplace_back(gi, gj, val);
          }
        }
      }
    }
  }
  Eigen::SparseMatrix<double, Eigen::ColMajor> P(n_vars, n_vars);
  P.setFromTriplets(p_triplets.begin(), p_triplets.end());
  P.makeCompressed();

  // Build constraints A, l, u (in scaled variables y).
  std::vector<Eigen::Triplet<double>> a_triplets;
  std::vector<double> l_vec, u_vec;
  int row = 0;
  const double inf = std::numeric_limits<double>::infinity();

  // 24 boundary equalities: start [p0, v0, a0, 0], end [p_end, v_tail, 0, 0].
  for (int ax = 0; ax < 3; ++ax)
  {
    const std::array<double, 4> start_vals = {cfg.p0[ax], cfg.v0[ax], cfg.a0[ax], 0.0};
    const std::array<double, 4> end_vals = {cfg.p_end[ax], cfg.v_tail[ax], 0.0, 0.0};
    for (int d = 0; d < 4; ++d)
    {
      const int idx = varIdx(ax, 0, d);
      a_triplets.emplace_back(row, idx, var_scale[static_cast<std::size_t>(idx)]);
      l_vec.push_back(start_vals[static_cast<std::size_t>(d)]);
      u_vec.push_back(start_vals[static_cast<std::size_t>(d)]);
      ++row;
    }
    for (int d = 0; d < 4; ++d)
    {
      const int idx = varIdx(ax, n_knot - 1, d);
      a_triplets.emplace_back(row, idx, var_scale[static_cast<std::size_t>(idx)]);
      l_vec.push_back(end_vals[static_cast<std::size_t>(d)]);
      u_vec.push_back(end_vals[static_cast<std::size_t>(d)]);
      ++row;
    }
  }

  // Inequality constraints: corridor AABB + separating half-spaces + wrench envelope.
  const int n_s = cfg.n_corridor_samples;
  for (int s = 0; s < n_seg; ++s)
  {
    const double T = seg_times[s];
    const double inv_t2 = 1.0 / (T * T);
    const Mat8& M_s = Ms[static_cast<std::size_t>(s)];
    const auto& cor = corridors[static_cast<std::size_t>(s)];
    for (int i = 0; i < n_s; ++i)
    {
      const double tau = static_cast<double>(i) / static_cast<double>(n_s - 1);
      const auto bp_std = common::PolyQpBuilder::basisRow(tau, 0, kNCoef);
      const auto ba_std = common::PolyQpBuilder::basisRow(tau, 2, kNCoef);
      Row8 bp_v, ba_v;
      for (int k = 0; k < kNCoef; ++k)
      {
        bp_v[k] = bp_std[static_cast<std::size_t>(k)];
        ba_v[k] = ba_std[static_cast<std::size_t>(k)];
      }
      const Row8 wp = bp_v * M_s;
      const Row8 wa = (ba_v * M_s) * inv_t2;

      // Corridor box: lo <= p(tau) <= hi
      for (int ax = 0; ax < 3; ++ax)
      {
        for (int k = 0; k < kNCoef; ++k)
        {
          const int idx = varIdx(ax, s + (k / kNKnotVals), k % kNKnotVals);
          const double v = wp[k] * var_scale[static_cast<std::size_t>(idx)];
          if (v != 0.0) a_triplets.emplace_back(row, idx, v);
        }
        l_vec.push_back(cor.lo[ax]);
        u_vec.push_back(cor.hi[ax]);
        ++row;
      }

      // Corridor separating half-spaces: n . p(tau) >= n . q
      for (const auto& pl : cor.planes)
      {
        if (pl.normal.norm() <= 1e-12) continue;
        for (int ax = 0; ax < 3; ++ax)
        {
          if (pl.normal[ax] == 0.0) continue;
          for (int k = 0; k < kNCoef; ++k)
          {
            const int idx = varIdx(ax, s + (k / kNKnotVals), k % kNKnotVals);
            const double v = pl.normal[ax] * wp[k] * var_scale[static_cast<std::size_t>(idx)];
            if (v != 0.0) a_triplets.emplace_back(row, idx, v);
          }
        }
        l_vec.push_back(pl.normal.dot(pl.point));
        u_vec.push_back(inf);
        ++row;
      }

      // Wrench envelope half-spaces: H_world @ a(tau) <= h_env
      if (has_wrench)
      {
        for (Eigen::Index r = 0; r < wrench_H_world.rows(); ++r)
        {
          for (int ax = 0; ax < 3; ++ax)
          {
            const double hw = wrench_H_world(r, ax);
            if (hw == 0.0) continue;
            for (int k = 0; k < kNCoef; ++k)
            {
              const int idx = varIdx(ax, s + (k / kNKnotVals), k % kNKnotVals);
              const double v = hw * wa[k] * var_scale[static_cast<std::size_t>(idx)];
              if (v != 0.0) a_triplets.emplace_back(row, idx, v);
            }
          }
          l_vec.push_back(-inf);
          u_vec.push_back(wrench_h[r]);
          ++row;
        }
      }
    }
  }

  Eigen::SparseMatrix<double, Eigen::ColMajor> A(row, n_vars);
  A.setFromTriplets(a_triplets.begin(), a_triplets.end());
  A.makeCompressed();

  Eigen::VectorXd q = Eigen::VectorXd::Zero(n_vars);
  Eigen::VectorXd l = Eigen::Map<Eigen::VectorXd>(l_vec.data(), row);
  Eigen::VectorXd u = Eigen::Map<Eigen::VectorXd>(u_vec.data(), row);

  common::OsqpOptions opts;
  opts.eps_abs = cfg.eps;
  opts.eps_rel = cfg.eps;
  opts.max_iter = cfg.max_iter;
  opts.time_limit_s = cfg.time_limit_s;
  opts.polish = cfg.polish;
  opts.warm_start = true;

  common::OsqpWorkspace ws;
  common::OsqpSolveResult solved;
  if (!ws.setup(P, q, A, l, u, opts))
  {
    solved.status = "setup_failed";
  }
  else
  {
    if (static_cast<int>(warm_knot_vals_flat.size()) == n_vars)
    {
      std::vector<double> y0(static_cast<std::size_t>(n_vars));
      for (int i = 0; i < n_vars; ++i)
      {
        y0[static_cast<std::size_t>(i)] =
            warm_knot_vals_flat[static_cast<std::size_t>(i)] / var_scale[static_cast<std::size_t>(i)];
      }
      ws.warmStartX(y0);
    }
    solved = ws.solve();
  }
  AstrobeeQpResult out;
  out.success = solved.success;
  out.status = solved.status;
  if (solved.success)
  {
    out.knot_vals_flat.resize(static_cast<std::size_t>(n_vars));
    for (int i = 0; i < n_vars; ++i)
    {
      out.knot_vals_flat[static_cast<std::size_t>(i)] =
          solved.x[i] * var_scale[static_cast<std::size_t>(i)];
    }
    // Convert Hermite knot states to normalized monomial coeffs (3, n_seg, 8).
    out.coeffs_flat.resize(static_cast<std::size_t>(3 * n_seg * kNCoef));
    for (int ax = 0; ax < 3; ++ax)
    {
      for (int s = 0; s < n_seg; ++s)
      {
        Eigen::Matrix<double, kNCoef, 1> w_s;
        for (int d = 0; d < 4; ++d)
        {
          w_s[d] = out.knot_vals_flat[static_cast<std::size_t>(varIdx(ax, s, d))];
          w_s[4 + d] = out.knot_vals_flat[static_cast<std::size_t>(varIdx(ax, s + 1, d))];
        }
        const Eigen::Matrix<double, kNCoef, 1> c_s = Ms[static_cast<std::size_t>(s)] * w_s;
        const std::size_t base = static_cast<std::size_t>((ax * n_seg + s) * kNCoef);
        for (int k = 0; k < kNCoef; ++k) out.coeffs_flat[base + static_cast<std::size_t>(k)] = c_s[k];
      }
    }
  }
  return out;
}

}  // namespace sobits_intball2_gnc::guidance::astrobee_qp
