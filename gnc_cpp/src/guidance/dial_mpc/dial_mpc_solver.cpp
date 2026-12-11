#include "sobits_intball2_gnc_cpp/guidance/dial_mpc/dial_mpc_solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace sobits_intball2_gnc::guidance::dial_mpc
{

namespace
{

struct RolloutSummary
{
  double cost = 0.0;
  bool collided = false;
  double min_esdf = std::numeric_limits<double>::infinity();
  double min_obs_dist = std::numeric_limits<double>::infinity();
};

struct ObsAabb
{
  double min_x = 0.0;
  double max_x = 0.0;
  double min_y = 0.0;
  double max_y = 0.0;
  double min_z = 0.0;
  double max_z = 0.0;
};

inline double clampUnit(double x) noexcept
{
  if (!std::isfinite(x))
  {
    return 0.0;
  }
  if (x < -1.0)
  {
    return -1.0;
  }
  if (x > 1.0)
  {
    return 1.0;
  }
  return x;
}

inline void evalPointObstacles(const Eigen::Vector3d& pt,
                               const EsdfView& esdf,
                               const double* obs_x,
                               const double* obs_y,
                               const double* obs_z,
                               int n_obs,
                               const ObsAabb& obs_aabb,
                               const DialMpcConfig& cfg,
                               double obs_safe_sq,
                               double weight_mult,
                               double& cost,
                               bool& collided,
                               double& min_esdf,
                               double& min_obs_d2) noexcept
{
  if (esdf.valid())
  {
    const double d = queryEsdfTrilinear(esdf, pt);
    if (d < min_esdf)
    {
      min_esdf = d;
    }
    if (d < cfg.esdf_safe_dist)
    {
      const double pen = cfg.esdf_safe_dist - d;
      cost += weight_mult * cfg.w_obs_soft * pen * pen;
    }
    if (d < cfg.esdf_hard_dist)
    {
      collided = true;
      const double hpen = cfg.esdf_hard_dist - d;
      cost += weight_mult * cfg.w_obs_hard * (1.0 + 10.0 * hpen);
    }
  }

  if (n_obs > 0)
  {
    const double px = pt.x();
    const double py = pt.y();
    const double pz = pt.z();
    if (px >= obs_aabb.min_x && px <= obs_aabb.max_x &&
        py >= obs_aabb.min_y && py <= obs_aabb.max_y &&
        pz >= obs_aabb.min_z && pz <= obs_aabb.max_z)
    {
      double min_d2 = std::numeric_limits<double>::infinity();
      for (int m = 0; m < n_obs; ++m)
      {
        const double dx = px - obs_x[m];
        const double dy = py - obs_y[m];
        const double dz = pz - obs_z[m];
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < min_d2)
        {
          min_d2 = d2;
        }
      }
      if (min_d2 < min_obs_d2)
      {
        min_obs_d2 = min_d2;
      }
      if (min_d2 < obs_safe_sq)
      {
        const double d = std::sqrt(min_d2);
        const double pen = cfg.obs_safe_dist - d;
        cost += weight_mult * cfg.w_obs_soft * pen * pen;
        if (d < cfg.obs_hard_dist)
        {
          collided = true;
          const double hpen = cfg.obs_hard_dist - d;
          cost += weight_mult * cfg.w_obs_hard * (1.0 + 10.0 * hpen);
        }
      }
    }
  }
}

}  // namespace

Eigen::Vector3d projectAccelToEnvelope(const Eigen::Vector3d& a,
                                       double mass,
                                       const Eigen::MatrixXd& wrench_H_world,
                                       const Eigen::VectorXd& wrench_h)
{
  const Eigen::Index n_faces = wrench_H_world.rows();
  if (wrench_H_world.rows() != wrench_h.size() ||
      (n_faces > 0 && wrench_H_world.cols() != 3))
  {
    throw std::invalid_argument(
        "projectAccelToEnvelope: wrench_H_world must be (K, 3) matching wrench_h (K,)");
  }
  if (n_faces == 0)
  {
    return a;
  }
  const double fx = mass * a.x();
  const double fy = mass * a.y();
  const double fz = mass * a.z();

  // Radial projection assumes the wrench envelope contains the origin (h >= 0).
  // For any face with h_r <= 1e-12 and H_r * f > h_r, scaling toward zero
  // falls back to the origin.
  double max_ratio = 0.0;
  for (Eigen::Index r = 0; r < n_faces; ++r)
  {
    const double hr = wrench_h(r);
    const double dot =
        wrench_H_world(r, 0) * fx + wrench_H_world(r, 1) * fy + wrench_H_world(r, 2) * fz;
    if (hr > 1e-12)
    {
      const double ratio = dot / hr;
      if (ratio > max_ratio)
      {
        max_ratio = ratio;
      }
    }
    else if (dot > hr)
    {
      return Eigen::Vector3d::Zero();
    }
  }
  if (max_ratio > 1.0)
  {
    const double inv = 1.0 / (max_ratio * (1.0 + 1e-12));
    return a * inv;
  }
  return a;
}

double queryEsdfTrilinear(const EsdfView& esdf, const Eigen::Vector3d& p)
{
  if (!esdf.valid() || !p.allFinite())
  {
    return std::numeric_limits<double>::infinity();
  }

  const double inv_res = 1.0 / esdf.resolution;
  const double max_gx = static_cast<double>(esdf.nx - 1);
  const double max_gy = static_cast<double>(esdf.ny - 1);
  const double max_gz = static_cast<double>(esdf.nz - 1);

  const double gx = std::clamp((p.x() - esdf.origin.x()) * inv_res, 0.0, max_gx);
  const double gy = std::clamp((p.y() - esdf.origin.y()) * inv_res, 0.0, max_gy);
  const double gz = std::clamp((p.z() - esdf.origin.z()) * inv_res, 0.0, max_gz);
  if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz))
  {
    return std::numeric_limits<double>::infinity();
  }

  int ix0 = 0;
  int ix1 = 0;
  double fx = 0.0;
  if (esdf.nx > 1)
  {
    ix0 = std::clamp(static_cast<int>(std::floor(gx)), 0, esdf.nx - 2);
    ix1 = ix0 + 1;
    fx = std::clamp(gx - static_cast<double>(ix0), 0.0, 1.0);
  }

  int iy0 = 0;
  int iy1 = 0;
  double fy = 0.0;
  if (esdf.ny > 1)
  {
    iy0 = std::clamp(static_cast<int>(std::floor(gy)), 0, esdf.ny - 2);
    iy1 = iy0 + 1;
    fy = std::clamp(gy - static_cast<double>(iy0), 0.0, 1.0);
  }

  int iz0 = 0;
  int iz1 = 0;
  double fz = 0.0;
  if (esdf.nz > 1)
  {
    iz0 = std::clamp(static_cast<int>(std::floor(gz)), 0, esdf.nz - 2);
    iz1 = iz0 + 1;
    fz = std::clamp(gz - static_cast<double>(iz0), 0.0, 1.0);
  }

  const int ny = esdf.ny;
  const int nz = esdf.nz;
  const float* v = esdf.data;

  const auto idx = [ny, nz](int ix, int iy, int iz) noexcept -> std::size_t {
    return (static_cast<std::size_t>(ix) * static_cast<std::size_t>(ny) +
            static_cast<std::size_t>(iy)) *
               static_cast<std::size_t>(nz) +
           static_cast<std::size_t>(iz);
  };

  const double c000 = static_cast<double>(v[idx(ix0, iy0, iz0)]);
  const double c100 = static_cast<double>(v[idx(ix1, iy0, iz0)]);
  const double c010 = static_cast<double>(v[idx(ix0, iy1, iz0)]);
  const double c110 = static_cast<double>(v[idx(ix1, iy1, iz0)]);
  const double c001 = static_cast<double>(v[idx(ix0, iy0, iz1)]);
  const double c101 = static_cast<double>(v[idx(ix1, iy0, iz1)]);
  const double c011 = static_cast<double>(v[idx(ix0, iy1, iz1)]);
  const double c111 = static_cast<double>(v[idx(ix1, iy1, iz1)]);

  const double omx = 1.0 - fx;
  const double omy = 1.0 - fy;
  const double omz = 1.0 - fz;

  return c000 * omx * omy * omz + c100 * fx * omy * omz + c010 * omx * fy * omz +
         c110 * fx * fy * omz + c001 * omx * omy * fz + c101 * fx * omy * fz +
         c011 * omx * fy * fz + c111 * fx * fy * fz;
}

DialMpcResult solveDialMpc(const Eigen::Vector3d& p0,
                           const Eigen::Vector3d& v0,
                           const Eigen::Vector3d& a_prev,
                           const Eigen::MatrixXd& p_ref,
                           const Eigen::MatrixXd& v_ref,
                           const Eigen::MatrixXd& u_init,
                           const Eigen::MatrixXd& wrench_H_world,
                           const Eigen::VectorXd& wrench_h,
                           const Eigen::MatrixXd& obs_points,
                           const EsdfView& esdf,
                           const DialMpcConfig& cfg)
{
  const int H = cfg.horizon;
  const int M = cfg.h_node + 1;
  const int N_sample = cfg.n_sample;
  const int N_total = N_sample + 1;

  if (H < 1 || cfg.h_node < 1 || N_sample < 1 || cfg.n_diffuse < 1 ||
      !std::isfinite(cfg.dt) || cfg.dt <= 0.0 ||
      !std::isfinite(cfg.mass) || cfg.mass <= 0.0 ||
      !std::isfinite(cfg.temp_sample) || cfg.temp_sample <= 0.0 ||
      !cfg.a_max_axis.allFinite() || (cfg.a_max_axis.array() <= 0.0).any() ||
      !std::isfinite(cfg.v_max) || cfg.v_max < 0.0 ||
      !std::isfinite(cfg.beta1) || cfg.beta1 < 0.0 ||
      !std::isfinite(cfg.beta2) || cfg.beta2 < 0.0 ||
      !std::isfinite(cfg.sigma_scale) || cfg.sigma_scale < 0.0 ||
      !std::isfinite(cfg.w_pos) || cfg.w_pos < 0.0 ||
      !std::isfinite(cfg.w_vel) || cfg.w_vel < 0.0 ||
      !std::isfinite(cfg.w_term_pos) || cfg.w_term_pos < 0.0 ||
      !std::isfinite(cfg.w_term_vel) || cfg.w_term_vel < 0.0 ||
      !std::isfinite(cfg.w_vmax) || cfg.w_vmax < 0.0 ||
      !std::isfinite(cfg.w_acc) || cfg.w_acc < 0.0 ||
      !std::isfinite(cfg.w_da) || cfg.w_da < 0.0 ||
      !std::isfinite(cfg.esdf_safe_dist) || cfg.esdf_safe_dist < 0.0 ||
      !std::isfinite(cfg.esdf_hard_dist) || cfg.esdf_hard_dist < 0.0 ||
      !std::isfinite(cfg.obs_safe_dist) || cfg.obs_safe_dist < 0.0 ||
      !std::isfinite(cfg.obs_hard_dist) || cfg.obs_hard_dist < 0.0 ||
      !std::isfinite(cfg.w_obs_soft) || cfg.w_obs_soft < 0.0 ||
      !std::isfinite(cfg.w_obs_hard) || cfg.w_obs_hard < 0.0)
  {
    throw std::invalid_argument("Invalid DialMpcConfig scalar parameters");
  }
  if (esdf.data != nullptr && !esdf.valid())
  {
    throw std::invalid_argument("Invalid EsdfView");
  }
  if (!p0.allFinite() || !v0.allFinite() || !a_prev.allFinite())
  {
    throw std::invalid_argument("p0, v0, and a_prev must be finite");
  }
  if (p_ref.rows() != H + 1 || p_ref.cols() != 3 || !p_ref.allFinite() ||
      v_ref.rows() != H + 1 || v_ref.cols() != 3 || !v_ref.allFinite())
  {
    throw std::invalid_argument("p_ref and v_ref must have finite shape (horizon + 1, 3)");
  }
  if (u_init.rows() != M || u_init.cols() != 3 || !u_init.allFinite())
  {
    throw std::invalid_argument("u_init must have finite shape (h_node + 1, 3)");
  }
  if ((wrench_H_world.rows() > 0 && wrench_H_world.cols() != 3) ||
      wrench_H_world.rows() != wrench_h.size() ||
      !wrench_H_world.allFinite() || !wrench_h.allFinite())
  {
    throw std::invalid_argument("wrench_H_world must be finite (K, 3) matching finite wrench_h (K,)");
  }
  if ((obs_points.rows() > 0 && obs_points.cols() != 3) || !obs_points.allFinite())
  {
    throw std::invalid_argument("obs_points must have finite shape (N_obs, 3)");
  }

  // Precompute piecewise-linear knot interpolation indices & weights (convex hull -> no overshoot).
  std::vector<int> knot_j0(static_cast<std::size_t>(H));
  std::vector<double> knot_alpha(static_cast<std::size_t>(H));
  for (int k = 0; k < H; ++k)
  {
    const double s =
        (H > 1) ? (static_cast<double>(k) / static_cast<double>(H - 1)) *
                      static_cast<double>(cfg.h_node)
                : 0.0;
    const int j0 = std::min(static_cast<int>(std::floor(s)), cfg.h_node - 1);
    knot_j0[static_cast<std::size_t>(k)] = j0;
    knot_alpha[static_cast<std::size_t>(k)] = std::clamp(s - static_cast<double>(j0), 0.0, 1.0);
  }

  // Pack reference trajectories into contiguous arrays for fast inner loop.
  std::vector<Eigen::Vector3d> pref(static_cast<std::size_t>(H + 1));
  std::vector<Eigen::Vector3d> vref(static_cast<std::size_t>(H + 1));
  for (int k = 0; k <= H; ++k)
  {
    pref[static_cast<std::size_t>(k)] = p_ref.row(k).transpose();
    vref[static_cast<std::size_t>(k)] = v_ref.row(k).transpose();
  }

  // Pack obstacle points into Structure-of-Arrays + precompute expanded AABB for early skip.
  const int n_obs = static_cast<int>(obs_points.rows());
  std::vector<double> obs_x(static_cast<std::size_t>(n_obs));
  std::vector<double> obs_y(static_cast<std::size_t>(n_obs));
  std::vector<double> obs_z(static_cast<std::size_t>(n_obs));
  ObsAabb obs_aabb;
  if (n_obs > 0)
  {
    obs_aabb.min_x = std::numeric_limits<double>::infinity();
    obs_aabb.min_y = std::numeric_limits<double>::infinity();
    obs_aabb.min_z = std::numeric_limits<double>::infinity();
    obs_aabb.max_x = -std::numeric_limits<double>::infinity();
    obs_aabb.max_y = -std::numeric_limits<double>::infinity();
    obs_aabb.max_z = -std::numeric_limits<double>::infinity();
    for (int m = 0; m < n_obs; ++m)
    {
      const double ox = obs_points(m, 0);
      const double oy = obs_points(m, 1);
      const double oz = obs_points(m, 2);
      obs_x[static_cast<std::size_t>(m)] = ox;
      obs_y[static_cast<std::size_t>(m)] = oy;
      obs_z[static_cast<std::size_t>(m)] = oz;
      if (ox < obs_aabb.min_x) obs_aabb.min_x = ox;
      if (ox > obs_aabb.max_x) obs_aabb.max_x = ox;
      if (oy < obs_aabb.min_y) obs_aabb.min_y = oy;
      if (oy > obs_aabb.max_y) obs_aabb.max_y = oy;
      if (oz < obs_aabb.min_z) obs_aabb.min_z = oz;
      if (oz > obs_aabb.max_z) obs_aabb.max_z = oz;
    }
    const double aabb_pad = std::max({0.0, cfg.obs_safe_dist, cfg.obs_hard_dist});
    obs_aabb.min_x -= aabb_pad;
    obs_aabb.max_x += aabb_pad;
    obs_aabb.min_y -= aabb_pad;
    obs_aabb.max_y += aabb_pad;
    obs_aabb.min_z -= aabb_pad;
    obs_aabb.max_z += aabb_pad;
  }

  // Pack wrench envelope into contiguous row-major arrays.
  const int n_faces = static_cast<int>(wrench_H_world.rows());
  std::vector<double> Hx(static_cast<std::size_t>(n_faces));
  std::vector<double> Hy(static_cast<std::size_t>(n_faces));
  std::vector<double> Hz(static_cast<std::size_t>(n_faces));
  std::vector<double> h_inv(static_cast<std::size_t>(n_faces));
  std::vector<double> h_raw(static_cast<std::size_t>(n_faces));
  for (int r = 0; r < n_faces; ++r)
  {
    Hx[static_cast<std::size_t>(r)] = wrench_H_world(r, 0);
    Hy[static_cast<std::size_t>(r)] = wrench_H_world(r, 1);
    Hz[static_cast<std::size_t>(r)] = wrench_H_world(r, 2);
    h_raw[static_cast<std::size_t>(r)] = wrench_h(r);
    h_inv[static_cast<std::size_t>(r)] = (wrench_h(r) > 1e-12) ? (1.0 / wrench_h(r)) : 0.0;
  }

  const auto projectFast = [&](const Eigen::Vector3d& a) noexcept -> Eigen::Vector3d {
    if (n_faces == 0)
    {
      return a;
    }
    const double fx = cfg.mass * a.x();
    const double fy = cfg.mass * a.y();
    const double fz = cfg.mass * a.z();
    double max_ratio = 0.0;
    for (int r = 0; r < n_faces; ++r)
    {
      const std::size_t ur = static_cast<std::size_t>(r);
      const double dot = Hx[ur] * fx + Hy[ur] * fy + Hz[ur] * fz;
      if (h_inv[ur] > 0.0)
      {
        const double ratio = dot * h_inv[ur];
        if (ratio > max_ratio)
        {
          max_ratio = ratio;
        }
      }
      else if (dot > h_raw[ur])
      {
        return Eigen::Vector3d::Zero();
      }
    }
    if (max_ratio > 1.0)
    {
      return a * (1.0 / (max_ratio * (1.0 + 1e-12)));
    }
    return a;
  };

  const double dt = cfg.dt;
  const double half_dt2 = 0.5 * dt * dt;
  const double vmax_sq = (cfg.v_max > 0.0) ? (cfg.v_max * cfg.v_max) : 0.0;
  const double obs_safe_sq = cfg.obs_safe_dist * cfg.obs_safe_dist;
  const Eigen::Vector3d a_max = cfg.a_max_axis;

  const auto rolloutKnots = [&](const double* knots,
                                Eigen::MatrixXd* out_a,
                                Eigen::MatrixXd* out_p,
                                Eigen::MatrixXd* out_v) -> RolloutSummary {
    RolloutSummary sum;
    Eigen::Vector3d p = p0;
    Eigen::Vector3d v = v0;
    Eigen::Vector3d a_prev_step = a_prev;

    if (out_p != nullptr)
    {
      out_p->row(0) = p.transpose();
    }
    if (out_v != nullptr)
    {
      out_v->row(0) = v.transpose();
    }

    for (int k = 0; k < H; ++k)
    {
      const int j0 = knot_j0[static_cast<std::size_t>(k)];
      const int j1 = j0 + 1;
      const double alpha = knot_alpha[static_cast<std::size_t>(k)];
      const double oma = 1.0 - alpha;

      const double ux = oma * knots[j0 * 3 + 0] + alpha * knots[j1 * 3 + 0];
      const double uy = oma * knots[j0 * 3 + 1] + alpha * knots[j1 * 3 + 1];
      const double uz = oma * knots[j0 * 3 + 2] + alpha * knots[j1 * 3 + 2];

      const Eigen::Vector3d a_raw(ux * a_max.x(), uy * a_max.y(), uz * a_max.z());
      const Eigen::Vector3d a_k = projectFast(a_raw);

      const Eigen::Vector3d p_next = p + v * dt + a_k * half_dt2;
      const Eigen::Vector3d v_next = v + a_k * dt;

      if (out_a != nullptr)
      {
        out_a->row(k) = a_k.transpose();
      }
      if (out_p != nullptr)
      {
        out_p->row(k + 1) = p_next.transpose();
      }
      if (out_v != nullptr)
      {
        out_v->row(k + 1) = v_next.transpose();
      }

      const std::size_t uk1 = static_cast<std::size_t>(k + 1);
      sum.cost += cfg.w_pos * (p_next - pref[uk1]).squaredNorm() +
                  cfg.w_vel * (v_next - vref[uk1]).squaredNorm();

      if (vmax_sq > 0.0)
      {
        const double vn2 = v_next.squaredNorm();
        if (vn2 > vmax_sq)
        {
          const double exc = std::sqrt(vn2) - cfg.v_max;
          sum.cost += cfg.w_vmax * exc * exc;
        }
      }

      sum.cost += cfg.w_acc * a_k.squaredNorm() + cfg.w_da * (a_k - a_prev_step).squaredNorm();

      constexpr double kMidEvalSqThresh = 0.05 * 0.05;
      if ((p_next - p).squaredNorm() > kMidEvalSqThresh)
      {
        const Eigen::Vector3d p_mid = 0.5 * (p + p_next);
        evalPointObstacles(p_mid, esdf, obs_x.data(), obs_y.data(), obs_z.data(), n_obs, obs_aabb,
                           cfg, obs_safe_sq, 0.5, sum.cost, sum.collided, sum.min_esdf,
                           sum.min_obs_dist);
      }
      evalPointObstacles(p_next, esdf, obs_x.data(), obs_y.data(), obs_z.data(), n_obs, obs_aabb,
                         cfg, obs_safe_sq, 1.0, sum.cost, sum.collided, sum.min_esdf,
                         sum.min_obs_dist);

      p = p_next;
      v = v_next;
      a_prev_step = a_k;
    }

    if (std::isfinite(sum.min_obs_dist))
    {
      sum.min_obs_dist = std::sqrt(sum.min_obs_dist);
    }
    const std::size_t uH = static_cast<std::size_t>(H);
    sum.cost += cfg.w_term_pos * (p - pref[uH]).squaredNorm() +
                cfg.w_term_vel * (v - vref[uH]).squaredNorm();
    return sum;
  };

  // Precompute horizon noise factor beta2^(h_node - h).
  std::vector<double> beta2_pow(static_cast<std::size_t>(M));
  for (int h = 0; h < M; ++h)
  {
    beta2_pow[static_cast<std::size_t>(h)] =
        std::pow(cfg.beta2, static_cast<double>(cfg.h_node - h));
  }

  // Initialize mean knots Y_bar in [-1, 1].
  const std::size_t knot_stride = static_cast<std::size_t>(M * 3);
  std::vector<double> Y_bar(knot_stride, 0.0);
  for (int h = 0; h < M; ++h)
  {
    for (int d = 0; d < 3; ++d)
    {
      const double val = u_init(h, d);
      Y_bar[static_cast<std::size_t>(h * 3 + d)] = std::isfinite(val) ? clampUnit(val) : 0.0;
    }
  }

  // Pre-allocate all working buffers once per solve.
  std::vector<double> Y_samples(static_cast<std::size_t>(N_total) * knot_stride, 0.0);
  std::vector<double> costs(static_cast<std::size_t>(N_total), 0.0);
  std::vector<std::uint8_t> collided_flags(static_cast<std::size_t>(N_total), 0);
  std::vector<double> weights(static_cast<std::size_t>(N_total), 0.0);
  std::vector<double> sigma_h(static_cast<std::size_t>(M), 0.0);

  // Deterministic RNG seeded by seed + solve_idx.
  std::mt19937 rng(cfg.seed + cfg.solve_idx);
  std::normal_distribution<double> normal_dist(0.0, 1.0);

  for (int iter = 0; iter < cfg.n_diffuse; ++iter)
  {
    const double b1_pow = std::pow(cfg.beta1, static_cast<double>(iter));
    for (int h = 0; h < M; ++h)
    {
      sigma_h[static_cast<std::size_t>(h)] =
          cfg.sigma_scale * b1_pow * beta2_pow[static_cast<std::size_t>(h)];
    }

    // Sample N_sample perturbed knot sequences (first knot h=0 is NOT fixed).
    for (int n = 0; n < N_sample; ++n)
    {
      double* y_n = Y_samples.data() + static_cast<std::size_t>(n) * knot_stride;
      for (int h = 0; h < M; ++h)
      {
        const double sig = sigma_h[static_cast<std::size_t>(h)];
        for (int d = 0; d < 3; ++d)
        {
          const std::size_t off = static_cast<std::size_t>(h * 3 + d);
          y_n[off] = clampUnit(Y_bar[off] + sig * normal_dist(rng));
        }
      }
    }

    // Append elite candidate (current mean Y_bar) at index N_sample.
    double* y_elite = Y_samples.data() + static_cast<std::size_t>(N_sample) * knot_stride;
    std::copy(Y_bar.begin(), Y_bar.end(), y_elite);

    // Evaluate all N_total candidates.
    double sum_cost = 0.0;
    int n_finite = 0;
    for (int n = 0; n < N_total; ++n)
    {
      const double* y_n = Y_samples.data() + static_cast<std::size_t>(n) * knot_stride;
      const RolloutSummary rs = rolloutKnots(y_n, nullptr, nullptr, nullptr);
      costs[static_cast<std::size_t>(n)] = rs.cost;
      collided_flags[static_cast<std::size_t>(n)] = rs.collided ? 1 : 0;
      if (std::isfinite(rs.cost))
      {
        sum_cost += rs.cost;
        ++n_finite;
      }
    }

    if (n_finite == 0)
    {
      continue;
    }
    const double mean_cost = sum_cost / static_cast<double>(n_finite);
    double var_cost = 0.0;
    for (int n = 0; n < N_total; ++n)
    {
      const double c = costs[static_cast<std::size_t>(n)];
      if (std::isfinite(c))
      {
        const double diff = c - mean_cost;
        var_cost += diff * diff;
      }
    }
    const double std_cost = std::sqrt(var_cost / static_cast<double>(n_finite));

    // Zero-division guard: if std < 1e-8, keep Y_bar unchanged (no NaN).
    if (!std::isfinite(std_cost) || std_cost < 1e-8)
    {
      continue;
    }

    // Numerically stable log-sum-exp softmax (subtract max exponent).
    const double inv_denom = 1.0 / (std_cost * cfg.temp_sample);
    if (!std::isfinite(inv_denom))
    {
      continue;
    }
    double max_z = -std::numeric_limits<double>::infinity();
    for (int n = 0; n < N_total; ++n)
    {
      const double c = costs[static_cast<std::size_t>(n)];
      if (std::isfinite(c))
      {
        const double z = -(c - mean_cost) * inv_denom;
        weights[static_cast<std::size_t>(n)] = z;
        if (z > max_z)
        {
          max_z = z;
        }
      }
      else
      {
        weights[static_cast<std::size_t>(n)] = -std::numeric_limits<double>::infinity();
      }
    }

    double w_sum = 0.0;
    for (int n = 0; n < N_total; ++n)
    {
      const double z = weights[static_cast<std::size_t>(n)];
      if (std::isfinite(z))
      {
        const double w = std::exp(z - max_z);
        weights[static_cast<std::size_t>(n)] = w;
        w_sum += w;
      }
      else
      {
        weights[static_cast<std::size_t>(n)] = 0.0;
      }
    }

    if (!std::isfinite(w_sum) || w_sum <= 0.0)
    {
      continue;
    }

    const double inv_w_sum = 1.0 / w_sum;
    std::fill(Y_bar.begin(), Y_bar.end(), 0.0);
    for (int n = 0; n < N_total; ++n)
    {
      const double wn = weights[static_cast<std::size_t>(n)] * inv_w_sum;
      if (wn <= 0.0)
      {
        continue;
      }
      const double* y_n = Y_samples.data() + static_cast<std::size_t>(n) * knot_stride;
      for (std::size_t off = 0; off < knot_stride; ++off)
      {
        Y_bar[off] += wn * y_n[off];
      }
    }
    for (std::size_t off = 0; off < knot_stride; ++off)
    {
      Y_bar[off] = clampUnit(Y_bar[off]);
    }
  }

  // Final rollout of mean knots Y_bar + bimodal collision check.
  DialMpcResult result;
  result.u_knots.resize(M, 3);
  result.a_seq.resize(H, 3);
  result.p_seq.resize(H + 1, 3);
  result.v_seq.resize(H + 1, 3);

  int n_colliding = 0;
  for (int n = 0; n < N_total; ++n)
  {
    if (collided_flags[static_cast<std::size_t>(n)] != 0)
    {
      ++n_colliding;
    }
  }
  result.n_colliding_final = n_colliding;

  RolloutSummary final_sum =
      rolloutKnots(Y_bar.data(), &result.a_seq, &result.p_seq, &result.v_seq);
  const double* chosen_knots = Y_bar.data();
  result.used_best_sample = false;

  if (final_sum.collided)
  {
    // Bimodal mean penetration safeguard: pick minimum-cost non-colliding sample if any exists.
    int best_safe_idx = -1;
    double best_safe_cost = std::numeric_limits<double>::infinity();
    int best_any_idx = -1;
    double best_any_cost = std::numeric_limits<double>::infinity();
    for (int n = 0; n < N_total; ++n)
    {
      const double c = costs[static_cast<std::size_t>(n)];
      if (!std::isfinite(c))
      {
        continue;
      }
      if (c < best_any_cost)
      {
        best_any_cost = c;
        best_any_idx = n;
      }
      if (collided_flags[static_cast<std::size_t>(n)] == 0 && c < best_safe_cost)
      {
        best_safe_cost = c;
        best_safe_idx = n;
      }
    }

    int fallback_idx = -1;
    if (best_safe_idx >= 0)
    {
      fallback_idx = best_safe_idx;
    }
    else if (best_any_idx >= 0 && best_any_cost < final_sum.cost)
    {
      fallback_idx = best_any_idx;
    }

    if (fallback_idx >= 0)
    {
      chosen_knots = Y_samples.data() + static_cast<std::size_t>(fallback_idx) * knot_stride;
      final_sum = rolloutKnots(chosen_knots, &result.a_seq, &result.p_seq, &result.v_seq);
      result.used_best_sample = true;
    }
  }

  for (int h = 0; h < M; ++h)
  {
    for (int d = 0; d < 3; ++d)
    {
      result.u_knots(h, d) = chosen_knots[static_cast<std::size_t>(h * 3 + d)];
    }
  }
  result.cost = final_sum.cost;
  result.collided = final_sum.collided;
  result.min_esdf = final_sum.min_esdf;
  result.min_obs_dist = final_sum.min_obs_dist;
  return result;
}

}  // namespace sobits_intball2_gnc::guidance::dial_mpc
