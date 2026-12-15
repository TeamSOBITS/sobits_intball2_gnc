#include "sobits_intball2_gnc_cpp/guidance/scvx/scvx_solver.hpp"
#include "sobits_intball2_gnc_cpp/guidance/common/osqp_helper.hpp"

#include <Eigen/Sparse>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sobits_intball2_gnc::guidance::scvx
{
namespace
{

constexpr double kScalePos = 1.0;
constexpr double kScaleAcc = 0.031;
constexpr double kEpsP = 1e-6;
constexpr double kEpsPTau = 1e-4;
constexpr double kPlaceholderNz = 1e-9;
constexpr double kInactiveLower = -1e6;
constexpr std::array<double, 3> kInteriorAlphas = {0.25, 0.50, 0.75};

// 13 antipodal pairs = 26 faces of an inscribed rhombicuboctahedron (same as scp_gusto).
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

double nonZeroOrPlaceholder(double v)
{
  return (std::abs(v) > 1e-12) ? v : kPlaceholderNz;
}

c_int findCscIndex(const Eigen::SparseMatrix<double, Eigen::ColMajor>& A, int row, int col)
{
  const auto* outer = A.outerIndexPtr();
  const auto* inner = A.innerIndexPtr();
  const auto begin = outer[col];
  const auto end = outer[col + 1];
  const auto* it = std::lower_bound(inner + begin, inner + end, row);
  if (it != inner + end && *it == row)
  {
    return static_cast<c_int>(it - inner);
  }
  throw std::logic_error("scvx: expected CSC sparsity entry missing");
}

struct CellKey
{
  std::int64_t x;
  std::int64_t y;
  std::int64_t z;

  bool operator==(const CellKey& o) const noexcept
  {
    return x == o.x && y == o.y && z == o.z;
  }
};

struct CellKeyHash
{
  std::size_t operator()(const CellKey& k) const noexcept
  {
    std::uint64_t h = (static_cast<std::uint64_t>(k.x) * 73856093ULL) ^
                      (static_cast<std::uint64_t>(k.y) * 19349663ULL) ^
                      (static_cast<std::uint64_t>(k.z) * 83492791ULL);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return static_cast<std::size_t>(h);
  }
};

class SpatialHashGrid3D
{
public:
  SpatialHashGrid3D() = default;

  void build(const Eigen::MatrixXd& pts, double cell_size)
  {
    sorted_pts_.clear();
    sorted_idx_.clear();
    cells_.clear();
    cell_size_ = std::max(0.25, cell_size);
    inv_cell_size_ = 1.0 / cell_size_;

    const Eigen::Index n = pts.rows();
    if (n <= 0) return;

    struct Entry
    {
      std::int64_t cx;
      std::int64_t cy;
      std::int64_t cz;
      Eigen::Index idx;
    };

    std::vector<Entry> entries;
    entries.reserve(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i)
    {
      entries.push_back(Entry{
          cellCoord(pts(i, 0)), cellCoord(pts(i, 1)), cellCoord(pts(i, 2)), i});
    }

    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
      if (a.cx != b.cx) return a.cx < b.cx;
      if (a.cy != b.cy) return a.cy < b.cy;
      if (a.cz != b.cz) return a.cz < b.cz;
      return a.idx < b.idx;
    });

    sorted_pts_.reserve(static_cast<std::size_t>(n));
    sorted_idx_.reserve(static_cast<std::size_t>(n));

    std::size_t unique_cells = 1;
    for (std::size_t i = 1; i < entries.size(); ++i)
    {
      if (entries[i].cx != entries[i - 1].cx ||
          entries[i].cy != entries[i - 1].cy ||
          entries[i].cz != entries[i - 1].cz)
      {
        ++unique_cells;
      }
    }
    cells_.reserve(unique_cells);

    std::size_t span_begin = 0;
    for (std::size_t i = 0; i < entries.size(); ++i)
    {
      const Eigen::Index idx = entries[i].idx;
      sorted_pts_.emplace_back(pts(idx, 0), pts(idx, 1), pts(idx, 2));
      sorted_idx_.push_back(idx);

      const bool is_last = (i + 1 == entries.size());
      if (is_last ||
          entries[i + 1].cx != entries[i].cx ||
          entries[i + 1].cy != entries[i].cy ||
          entries[i + 1].cz != entries[i].cz)
      {
        cells_.emplace(
            CellKey{entries[i].cx, entries[i].cy, entries[i].cz},
            CellSpan{static_cast<std::uint32_t>(span_begin), static_cast<std::uint32_t>(i + 1)});
        span_begin = i + 1;
      }
    }
  }

  bool empty() const noexcept { return sorted_pts_.empty(); }

  void selectSeparatedNearestWithin(const Eigen::Vector3d& x,
                                    int k_slots,
                                    int knn_query,
                                    double min_spacing,
                                    double max_dist,
                                    std::vector<Eigen::Vector3d>& out,
                                    std::vector<std::pair<double, std::uint32_t>>& cand) const
  {
    out.clear();
    if (sorted_pts_.empty() || k_slots <= 0 || max_dist < 0.0) return;

    const double max_d2 = max_dist * max_dist;
    const std::int64_t cx = cellCoord(x.x());
    const std::int64_t cy = cellCoord(x.y());
    const std::int64_t cz = cellCoord(x.z());
    const std::int64_t r = (max_dist <= cell_size_ * (1.0 + 1e-12))
                               ? 1
                               : static_cast<std::int64_t>(std::ceil(max_dist * inv_cell_size_));

    cand.clear();
    for (std::int64_t dx = -r; dx <= r; ++dx)
    {
      for (std::int64_t dy = -r; dy <= r; ++dy)
      {
        for (std::int64_t dz = -r; dz <= r; ++dz)
        {
          const auto it = cells_.find(CellKey{cx + dx, cy + dy, cz + dz});
          if (it == cells_.end()) continue;
          const CellSpan span = it->second;
          for (std::uint32_t i = span.begin; i < span.end; ++i)
          {
            const Eigen::Vector3d& p = sorted_pts_[i];
            const double d2 = (p - x).squaredNorm();
            if (d2 <= max_d2)
            {
              cand.emplace_back(d2, i);
            }
          }
        }
      }
    }
    if (cand.empty()) return;

    const std::size_t k_q = std::min<std::size_t>(
        static_cast<std::size_t>(std::max(knn_query, 1)), cand.size());
    std::partial_sort(
        cand.begin(),
        cand.begin() + static_cast<std::ptrdiff_t>(k_q),
        cand.end(),
        [this](const auto& a, const auto& b) {
          if (a.first != b.first) return a.first < b.first;
          return sorted_idx_[a.second] < sorted_idx_[b.second];
        });

    const double sp2 = min_spacing * min_spacing;
    for (std::size_t i = 0; i < k_q; ++i)
    {
      const Eigen::Vector3d& p = sorted_pts_[cand[i].second];
      bool separated = true;
      for (const auto& q : out)
      {
        if ((p - q).squaredNorm() < sp2)
        {
          separated = false;
          break;
        }
      }
      if (separated)
      {
        out.push_back(p);
        if (static_cast<int>(out.size()) >= k_slots) break;
      }
    }
  }

  double minPointDistanceWithin(const Eigen::Vector3d& x, double max_dist) const
  {
    if (sorted_pts_.empty() || max_dist < 0.0) return std::numeric_limits<double>::infinity();

    const std::int64_t cx = cellCoord(x.x());
    const std::int64_t cy = cellCoord(x.y());
    const std::int64_t cz = cellCoord(x.z());
    const std::int64_t r = (max_dist <= cell_size_ * (1.0 + 1e-12))
                               ? 1
                               : static_cast<std::int64_t>(std::ceil(max_dist * inv_cell_size_));

    double min_d2 = std::numeric_limits<double>::infinity();
    for (std::int64_t dx = -r; dx <= r; ++dx)
    {
      for (std::int64_t dy = -r; dy <= r; ++dy)
      {
        for (std::int64_t dz = -r; dz <= r; ++dz)
        {
          const auto it = cells_.find(CellKey{cx + dx, cy + dy, cz + dz});
          if (it == cells_.end()) continue;
          const CellSpan span = it->second;
          for (std::uint32_t i = span.begin; i < span.end; ++i)
          {
            const double d2 = (sorted_pts_[i] - x).squaredNorm();
            if (d2 < min_d2) min_d2 = d2;
          }
        }
      }
    }
    return std::isfinite(min_d2) ? std::sqrt(min_d2) : std::numeric_limits<double>::infinity();
  }

private:
  struct CellSpan
  {
    std::uint32_t begin;
    std::uint32_t end;
  };

  std::int64_t cellCoord(double v) const noexcept
  {
    return static_cast<std::int64_t>(std::floor(v * inv_cell_size_));
  }

  double cell_size_ = 0.25;
  double inv_cell_size_ = 4.0;
  std::vector<Eigen::Vector3d> sorted_pts_;
  std::vector<Eigen::Index> sorted_idx_;
  std::unordered_map<CellKey, CellSpan, CellKeyHash> cells_;
};

Eigen::Vector3d evalFohPos(const Eigen::Vector3d& pk,
                           const Eigen::Vector3d& vk,
                           const Eigen::Vector3d& ak,
                           const Eigen::Vector3d& ak1,
                           double dt,
                           double alpha)
{
  const double a2 = alpha * alpha;
  const double a3 = a2 * alpha;
  const double c1 = 0.5 * a2 - a3 / 6.0;
  const double c2 = a3 / 6.0;
  return pk + (alpha * dt) * vk + (dt * dt) * (c1 * ak + c2 * ak1);
}

// Resolve obstacle halfspace normal without injecting an arbitrary +Z vector on
// degenerate zero-distance points (CT-M2). Returns false if the constraint should
// be skipped safely as inactive.
bool resolveObstacleNormal(const Eigen::Vector3d& x,
                           const Eigen::Vector3d& q_obs,
                           const Eigen::Vector3d& prev_normal,
                           const Eigen::Vector3d& neighbor_hint,
                           Eigen::Vector3d& n_out,
                           double& dist_out)
{
  const Eigen::Vector3d vec = x - q_obs;
  const double dist = vec.norm();
  if (dist >= 1e-9)
  {
    n_out = vec / dist;
    dist_out = dist;
    return true;
  }
  dist_out = 0.0;
  if (prev_normal.squaredNorm() > 0.5)
  {
    n_out = prev_normal.normalized();
    return true;
  }
  const Eigen::Vector3d hint_vec = neighbor_hint - q_obs;
  const double hint_norm = hint_vec.norm();
  if (hint_norm >= 1e-6)
  {
    n_out = hint_vec / hint_norm;
    return true;
  }
  return false;
}

double evalObjectiveCost(const Eigen::MatrixXd& V_hat,
                         const Eigen::MatrixXd& A_hat,
                         double tau,
                         double s_v,
                         const ScvxConfig& cfg)
{
  const int N = cfg.n_intervals;
  double cost = cfg.w_T * tau;
  cost += (cfg.w_a / static_cast<double>(N)) * A_hat.squaredNorm();
  if (N > 0)
  {
    const Eigen::MatrixXd dA = A_hat.bottomRows(N) - A_hat.topRows(N);
    cost += (cfg.w_da / static_cast<double>(N)) * dA.squaredNorm();
  }
  if (!cfg.is_final && cfg.w_vtail > 0.0)
  {
    const Eigen::Vector3d v_tail_hat = cfg.v_tail / s_v;
    const Eigen::Vector3d dv_tail = V_hat.row(N).transpose() - v_tail_hat;
    cost += cfg.w_vtail * dv_tail.squaredNorm();
  }
  return cost;
}

struct TrajectoryEval
{
  double dyn_l1 = 0.0;
  double dyn_max = 0.0;
  double merit_obs_sum = 0.0;
  double ctcs_max = 0.0;
  double merit = 0.0;
};

TrajectoryEval evaluateTrajectory(const Eigen::MatrixXd& P_hat,
                                  const Eigen::MatrixXd& V_hat,
                                  const Eigen::MatrixXd& A_hat,
                                  double tau,
                                  double s_v,
                                  double s_tau,
                                  const SpatialHashGrid3D& depth_grid,
                                  const SpatialHashGrid3D& static_grid,
                                  double half_res,
                                  const ScvxConfig& cfg)
{
  const int N = cfg.n_intervals;
  const double c_pv = s_tau * s_v / kScalePos;
  const double c_pa = s_tau * s_tau * kScaleAcc / kScalePos;
  const double c_va = s_tau * kScaleAcc / s_v;
  const double dt = s_tau * tau;

  TrajectoryEval ev;
  for (int k = 0; k < N; ++k)
  {
    const Eigen::Vector3d pk = P_hat.row(k).transpose();
    const Eigen::Vector3d pk1 = P_hat.row(k + 1).transpose();
    const Eigen::Vector3d vk = V_hat.row(k).transpose();
    const Eigen::Vector3d vk1 = V_hat.row(k + 1).transpose();
    const Eigen::Vector3d ak = A_hat.row(k).transpose();
    const Eigen::Vector3d ak1 = A_hat.row(k + 1).transpose();

    const Eigen::Vector3d dp =
        pk1 - pk - (c_pv * tau) * vk - (c_pa * tau * tau) * (ak / 3.0 + ak1 / 6.0);
    const Eigen::Vector3d dv = vk1 - vk - (c_va * tau) * (0.5 * (ak + ak1));

    ev.dyn_l1 += dp.lpNorm<1>() + dv.lpNorm<1>();
    ev.dyn_max = std::max(ev.dyn_max, std::max(dp.lpNorm<Eigen::Infinity>(),
                                               dv.lpNorm<Eigen::Infinity>()));
  }

  // CT-M4: Align merit obstacle buffer with QP obstacle constraints (inflation + buffer),
  // while measuring physical inflation violation in ctcs_max and exempting/softening
  // the fixed k=0 initial state intrusion so escape trajectories remain recoverable.
  const double req_d = cfg.inflation_depth_m + cfg.buffer_depth_m;
  const double req_s = cfg.inflation_wall_m + cfg.buffer_wall_m;
  const double depth_check_r = req_d + half_res;
  const double static_check_r = req_s + half_res;

  double v0_depth = 0.0;
  double v0_static = 0.0;
  if (!depth_grid.empty() || !static_grid.empty())
  {
    const Eigen::Vector3d p0_phys = kScalePos * P_hat.row(0).transpose();
    if (!depth_grid.empty())
    {
      const double surf0 = depth_grid.minPointDistanceWithin(p0_phys, depth_check_r) - half_res;
      if (surf0 < cfg.inflation_depth_m) v0_depth = cfg.inflation_depth_m - surf0;
    }
    if (!static_grid.empty())
    {
      const double surf0 = static_grid.minPointDistanceWithin(p0_phys, static_check_r) - half_res;
      if (surf0 < cfg.inflation_wall_m) v0_static = cfg.inflation_wall_m - surf0;
    }
  }

  auto accumPoint = [&](const Eigen::Vector3d& p_phys,
                        bool include_in_merit,
                        double soften_depth,
                        double soften_static) {
    if (!depth_grid.empty())
    {
      const double surf = depth_grid.minPointDistanceWithin(p_phys, depth_check_r) - half_res;
      if (include_in_merit && surf < req_d)
      {
        ev.merit_obs_sum += (req_d - surf);
      }
      if (surf < cfg.inflation_depth_m)
      {
        const double v = std::max(0.0, (cfg.inflation_depth_m - surf) - soften_depth);
        if (v > ev.ctcs_max) ev.ctcs_max = v;
      }
    }
    if (!static_grid.empty())
    {
      const double surf = static_grid.minPointDistanceWithin(p_phys, static_check_r) - half_res;
      if (include_in_merit && surf < req_s)
      {
        ev.merit_obs_sum += (req_s - surf);
      }
      if (surf < cfg.inflation_wall_m)
      {
        const double v = std::max(0.0, (cfg.inflation_wall_m - surf) - soften_static);
        if (v > ev.ctcs_max) ev.ctcs_max = v;
      }
    }
  };

  if (!depth_grid.empty() || !static_grid.empty())
  {
    // Exempt fixed initial knot k=0; include movable knots k=1..N-1 in both merit
    // and ctcs_max, and check fixed terminal knot k=N in ctcs_max only (no QP row).
    for (int k = 1; k <= N; ++k)
    {
      accumPoint(kScalePos * P_hat.row(k).transpose(), k < N, 0.0, 0.0);
    }
    for (int k = 0; k < N; ++k)
    {
      const Eigen::Vector3d pk = kScalePos * P_hat.row(k).transpose();
      const Eigen::Vector3d vk = s_v * V_hat.row(k).transpose();
      const Eigen::Vector3d ak = kScaleAcc * A_hat.row(k).transpose();
      const Eigen::Vector3d ak1 = kScaleAcc * A_hat.row(k + 1).transpose();
      const double sd = (k == 0) ? v0_depth : 0.0;
      const double ss = (k == 0) ? v0_static : 0.0;
      for (double alpha : kInteriorAlphas)
      {
        accumPoint(evalFohPos(pk, vk, ak, ak1, dt, alpha), true, sd, ss);
      }
    }
  }

  const double cost = evalObjectiveCost(V_hat, A_hat, tau, s_v, cfg);
  ev.merit = cost + cfg.w_nu * ev.dyn_l1 + cfg.w_s * ev.merit_obs_sum;
  return ev;
}

struct DynPRowSlots
{
  int row = -1;
  c_int v_idx = -1;
  c_int a0_idx = -1;
  c_int a1_idx = -1;
  c_int tau_idx = -1;
};

struct DynVRowSlots
{
  int row = -1;
  c_int a0_idx = -1;
  c_int a1_idx = -1;
  c_int tau_idx = -1;
};

struct VMidDefSlots
{
  int row = -1;
  c_int a0_idx = -1;
  c_int a1_idx = -1;
  c_int tau_idx = -1;
};

struct ObsKnotRowSlots
{
  int row = -1;
  std::array<c_int, 3> p_idx = {-1, -1, -1};
  Eigen::Vector3d last_normal = Eigen::Vector3d::Zero();
};

struct ObsIntRowSlots
{
  int row = -1;
  std::array<c_int, 3> p_idx = {-1, -1, -1};
  std::array<c_int, 3> v_idx = {-1, -1, -1};
  std::array<c_int, 3> a0_idx = {-1, -1, -1};
  std::array<c_int, 3> a1_idx = {-1, -1, -1};
  c_int tau_idx = -1;
  Eigen::Vector3d last_normal = Eigen::Vector3d::Zero();
};

}  // namespace

ScvxResult solveScvx(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& p_target,
    const Eigen::MatrixXd& ref_P,
    const Eigen::MatrixXd& ref_V,
    const Eigen::MatrixXd& ref_A,
    double T_init,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const Eigen::MatrixXd& depth_pts,
    const Eigen::MatrixXd& static_pts,
    double resolution,
    const ScvxConfig& cfg)
{
  const auto t_start = std::chrono::steady_clock::now();

  const int N = cfg.n_intervals;
  const int Np1 = N + 1;

  if (N <= 0)
  {
    throw std::invalid_argument("solveScvx: n_intervals must be positive");
  }
  if (cfg.mass <= 0.0 || !std::isfinite(cfg.mass))
  {
    throw std::invalid_argument("solveScvx: mass must be finite and positive");
  }
  if (cfg.v_cap <= 0.0 || !std::isfinite(cfg.v_cap))
  {
    throw std::invalid_argument("solveScvx: v_cap must be finite and positive");
  }
  if (cfg.t_min <= 0.0 || cfg.t_max < cfg.t_min || !std::isfinite(cfg.t_min) || !std::isfinite(cfg.t_max))
  {
    throw std::invalid_argument("solveScvx: invalid t_min / t_max");
  }
  if (T_init <= 0.0 || !std::isfinite(T_init))
  {
    throw std::invalid_argument("solveScvx: T_init must be finite and positive");
  }
  if (ref_P.rows() != Np1 || ref_P.cols() != 3 ||
      ref_V.rows() != Np1 || ref_V.cols() != 3 ||
      ref_A.rows() != Np1 || ref_A.cols() != 3)
  {
    throw std::invalid_argument("solveScvx: ref_P, ref_V, ref_A must have shape (N+1, 3)");
  }
  if (wrench_H_world.rows() != wrench_h.size() ||
      (wrench_H_world.rows() > 0 && wrench_H_world.cols() != 3))
  {
    throw std::invalid_argument("solveScvx: wrench_H_world / wrench_h dimension mismatch");
  }
  if ((depth_pts.rows() > 0 && depth_pts.cols() != 3) ||
      (static_pts.rows() > 0 && static_pts.cols() != 3))
  {
    throw std::invalid_argument("solveScvx: obstacle point clouds must have 3 columns");
  }
  if (resolution < 0.0 || !std::isfinite(resolution))
  {
    throw std::invalid_argument("solveScvx: resolution must be non-negative and finite");
  }
  if (cfg.k_depth < 0 || cfg.k_static < 0)
  {
    throw std::invalid_argument("solveScvx: k_depth and k_static must be non-negative");
  }

  // Dimensionless scaling factors
  const double s_v = std::max(cfg.v_cap, 0.05);
  const double T_ref0 = std::clamp(T_init, cfg.t_min, cfg.t_max);
  const double s_tau = T_ref0 / static_cast<double>(N);
  const double c_pv = s_tau * s_v / kScalePos;
  const double c_pa = s_tau * s_tau * kScaleAcc / kScalePos;
  const double c_va = s_tau * kScaleAcc / s_v;

  const double tau_min = cfg.t_min / (static_cast<double>(N) * s_tau);
  const double tau_max = cfg.t_max / (static_cast<double>(N) * s_tau);

  // Initial nondimensional reference
  Eigen::MatrixXd P_ref = ref_P / kScalePos;
  Eigen::MatrixXd V_ref = ref_V / s_v;
  Eigen::MatrixXd A_ref = ref_A / kScaleAcc;
  P_ref.row(0) = (p0 / kScalePos).transpose();
  P_ref.row(N) = (p_target / kScalePos).transpose();
  V_ref.row(0) = (v0 / s_v).transpose();
  if (cfg.is_final)
  {
    V_ref.row(N).setZero();
  }
  double tau_ref = 1.0;

  // Obstacle slot layout (skip empty point clouds to keep QP sparse & fast)
  const int k_knot_d = (depth_pts.rows() > 0) ? cfg.k_depth : 0;
  const int k_knot_s = (static_pts.rows() > 0) ? cfg.k_static : 0;
  const int n_knot_slots = k_knot_d + k_knot_s;
  const int k_int_d = (depth_pts.rows() > 0) ? std::min(cfg.k_depth, 1) : 0;
  const int k_int_s = (static_pts.rows() > 0) ? std::min(cfg.k_static, 1) : 0;
  const int n_int_slots = k_int_d + k_int_s;
  const int n_knot_obs_rows = std::max(0, N - 1) * n_knot_slots;
  const int n_int_obs_rows = N * static_cast<int>(kInteriorAlphas.size()) * n_int_slots;
  const int n_obs_rows = n_knot_obs_rows + n_int_obs_rows;

  // Variable offsets (includes 3*N auxiliary midpoint velocity variables v_mid so
  // all 260 midpoint polyhedron rows stay fixed and sparse without touching tau)
  const int offP = 0;
  const int offV = offP + 3 * Np1;
  const int offA = offV + 3 * Np1;
  const int offVMid = offA + 3 * Np1;
  const int idxTau = offVMid + 3 * N;
  const int offNuP_pos = idxTau + 1;
  const int offNuP_neg = offNuP_pos + 3 * N;
  const int offNuV_pos = offNuP_neg + 3 * N;
  const int offNuV_neg = offNuV_pos + 3 * N;
  const int offS = offNuV_neg + 3 * N;
  const int n_vars = offS + n_obs_rows;

  auto idxP = [&](int k, int ax) { return offP + 3 * k + ax; };
  auto idxV = [&](int k, int ax) { return offV + 3 * k + ax; };
  auto idxA = [&](int k, int ax) { return offA + 3 * k + ax; };
  auto idxVMid = [&](int k, int ax) { return offVMid + 3 * k + ax; };
  auto idxNuPPos = [&](int k, int ax) { return offNuP_pos + 3 * k + ax; };
  auto idxNuPNeg = [&](int k, int ax) { return offNuP_neg + 3 * k + ax; };
  auto idxNuVPos = [&](int k, int ax) { return offNuV_pos + 3 * k + ax; };
  auto idxNuVNeg = [&](int k, int ax) { return offNuV_neg + 3 * k + ax; };
  auto idxS = [&](int j) { return offS + j; };

  // Build strictly upper-triangular P (row <= col only)
  std::vector<Eigen::Triplet<double>> p_triplets;
  p_triplets.reserve(static_cast<std::size_t>(n_vars + 6 * Np1));
  for (int i = 0; i < n_vars; ++i)
  {
    const double reg = (i == idxTau) ? kEpsPTau : kEpsP;
    p_triplets.emplace_back(i, i, reg);
  }
  const double inv_N = 1.0 / static_cast<double>(N);
  for (int k = 0; k <= N; ++k)
  {
    double diag_a = 2.0 * cfg.w_a * inv_N;
    if (N > 0)
    {
      diag_a += (k == 0 || k == N) ? (2.0 * cfg.w_da * inv_N) : (4.0 * cfg.w_da * inv_N);
    }
    for (int ax = 0; ax < 3; ++ax)
    {
      p_triplets.emplace_back(idxA(k, ax), idxA(k, ax), diag_a);
      if (k < N)
      {
        p_triplets.emplace_back(idxA(k, ax), idxA(k + 1, ax), -2.0 * cfg.w_da * inv_N);
      }
    }
  }
  if (!cfg.is_final && cfg.w_vtail > 0.0)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      p_triplets.emplace_back(idxV(N, ax), idxV(N, ax), 2.0 * cfg.w_vtail);
    }
  }

  Eigen::SparseMatrix<double, Eigen::ColMajor> P(n_vars, n_vars);
  P.setFromTriplets(p_triplets.begin(), p_triplets.end());
  P.makeCompressed();

  // Build constant linear cost vector q
  Eigen::VectorXd q = Eigen::VectorXd::Zero(n_vars);
  q[idxTau] = cfg.w_T;
  if (!cfg.is_final && cfg.w_vtail > 0.0)
  {
    const Eigen::Vector3d v_tail_hat = cfg.v_tail / s_v;
    for (int ax = 0; ax < 3; ++ax)
    {
      q[idxV(N, ax)] = -2.0 * cfg.w_vtail * v_tail_hat[ax];
    }
  }
  for (int k = 0; k < N; ++k)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      q[idxNuPPos(k, ax)] = cfg.w_nu;
      q[idxNuPNeg(k, ax)] = cfg.w_nu;
      q[idxNuVPos(k, ax)] = cfg.w_nu;
      q[idxNuVNeg(k, ax)] = cfg.w_nu;
    }
  }
  for (int j = 0; j < n_obs_rows; ++j)
  {
    q[idxS(j)] = cfg.w_s;
  }

  // Build constraint matrix A with realistic initial values (fixed CSC sparsity pattern)
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<Eigen::Triplet<double>> a_triplets;
  a_triplets.reserve(static_cast<std::size_t>(160 * N + 24 * 3 * Np1 + 15 * n_obs_rows));
  std::vector<double> l_vec;
  std::vector<double> u_vec;
  int row = 0;

  // 1. Boundary conditions
  for (int ax = 0; ax < 3; ++ax)
  {
    a_triplets.emplace_back(row, idxP(0, ax), 1.0);
    l_vec.push_back(p0[ax] / kScalePos);
    u_vec.push_back(p0[ax] / kScalePos);
    ++row;
  }
  for (int ax = 0; ax < 3; ++ax)
  {
    a_triplets.emplace_back(row, idxV(0, ax), 1.0);
    l_vec.push_back(v0[ax] / s_v);
    u_vec.push_back(v0[ax] / s_v);
    ++row;
  }
  for (int ax = 0; ax < 3; ++ax)
  {
    a_triplets.emplace_back(row, idxP(N, ax), 1.0);
    l_vec.push_back(p_target[ax] / kScalePos);
    u_vec.push_back(p_target[ax] / kScalePos);
    ++row;
  }
  if (cfg.is_final)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      a_triplets.emplace_back(row, idxV(N, ax), 1.0);
      l_vec.push_back(0.0);
      u_vec.push_back(0.0);
      ++row;
    }
  }

  // 2. Linearized FOH dynamics initialized around initial reference
  std::vector<DynPRowSlots> dyn_p_slots(static_cast<std::size_t>(3 * N));
  std::vector<DynVRowSlots> dyn_v_slots(static_cast<std::size_t>(3 * N));
  for (int k = 0; k < N; ++k)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      const double vk = V_ref(k, ax);
      const double ak = A_ref(k, ax);
      const double ak1 = A_ref(k + 1, ax);
      const double a_blend_p = ak / 3.0 + ak1 / 6.0;
      const double a_blend_v = 0.5 * (ak + ak1);
      const double g_p_tau = c_pv * vk + 2.0 * c_pa * tau_ref * a_blend_p;
      const double r_p = -tau_ref * g_p_tau;
      const double g_v_tau = c_va * a_blend_v;
      const double r_v = -tau_ref * g_v_tau;

      const std::size_t flat = static_cast<std::size_t>(3 * k + ax);
      dyn_p_slots[flat].row = row;
      a_triplets.emplace_back(row, idxP(k + 1, ax), 1.0);
      a_triplets.emplace_back(row, idxP(k, ax), -1.0);
      a_triplets.emplace_back(row, idxV(k, ax), -c_pv * tau_ref);
      a_triplets.emplace_back(row, idxA(k, ax), -c_pa * tau_ref * tau_ref / 3.0);
      a_triplets.emplace_back(row, idxA(k + 1, ax), -c_pa * tau_ref * tau_ref / 6.0);
      a_triplets.emplace_back(row, idxTau, nonZeroOrPlaceholder(-g_p_tau));
      a_triplets.emplace_back(row, idxNuPPos(k, ax), 1.0);
      a_triplets.emplace_back(row, idxNuPNeg(k, ax), -1.0);
      l_vec.push_back(r_p);
      u_vec.push_back(r_p);
      ++row;

      dyn_v_slots[flat].row = row;
      a_triplets.emplace_back(row, idxV(k + 1, ax), 1.0);
      a_triplets.emplace_back(row, idxV(k, ax), -1.0);
      a_triplets.emplace_back(row, idxA(k, ax), -0.5 * c_va * tau_ref);
      a_triplets.emplace_back(row, idxA(k + 1, ax), -0.5 * c_va * tau_ref);
      a_triplets.emplace_back(row, idxTau, nonZeroOrPlaceholder(-g_v_tau));
      a_triplets.emplace_back(row, idxNuVPos(k, ax), 1.0);
      a_triplets.emplace_back(row, idxNuVNeg(k, ax), -1.0);
      l_vec.push_back(r_v);
      u_vec.push_back(r_v);
      ++row;
    }
  }

  // 3. Linearized midpoint velocity definitions:
  //    v_mid[k] - v[k] - 3/8 c_va tau_ref a[k] - 1/8 c_va tau_ref a[k+1] - g_vm_tau * tau = -tau_ref * g_vm_tau
  std::vector<VMidDefSlots> vmid_def_slots(static_cast<std::size_t>(3 * N));
  for (int k = 0; k < N; ++k)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      const double ak = A_ref(k, ax);
      const double ak1 = A_ref(k + 1, ax);
      const double g_vm_tau = c_va * (0.375 * ak + 0.125 * ak1);
      const double r_vm = -tau_ref * g_vm_tau;

      const std::size_t flat = static_cast<std::size_t>(3 * k + ax);
      vmid_def_slots[flat].row = row;
      a_triplets.emplace_back(row, idxVMid(k, ax), 1.0);
      a_triplets.emplace_back(row, idxV(k, ax), -1.0);
      a_triplets.emplace_back(row, idxA(k, ax), -0.375 * c_va * tau_ref);
      a_triplets.emplace_back(row, idxA(k + 1, ax), -0.125 * c_va * tau_ref);
      a_triplets.emplace_back(row, idxTau, nonZeroOrPlaceholder(-g_vm_tau));
      l_vec.push_back(r_vm);
      u_vec.push_back(r_vm);
      ++row;
    }
  }

  // 4. 24-face 6-DoF thrust envelope at all N+1 FOH control nodes
  const Eigen::Vector3d kFallbackAMax(0.056, 0.031, 0.038);
  for (int k = 0; k <= N; ++k)
  {
    if (wrench_H_world.rows() > 0)
    {
      for (Eigen::Index r = 0; r < wrench_H_world.rows(); ++r)
      {
        for (int ax = 0; ax < 3; ++ax)
        {
          const double coeff = cfg.mass * kScaleAcc * wrench_H_world(r, ax);
          if (coeff != 0.0)
          {
            a_triplets.emplace_back(row, idxA(k, ax), coeff);
          }
        }
        l_vec.push_back(-inf);
        u_vec.push_back(wrench_h[r]);
        ++row;
      }
    }
    else
    {
      for (int ax = 0; ax < 3; ++ax)
      {
        a_triplets.emplace_back(row, idxA(k, ax), 1.0);
        l_vec.push_back(-kFallbackAMax[ax] / kScaleAcc);
        u_vec.push_back(kFallbackAMax[ax] / kScaleAcc);
        ++row;
      }
    }
  }

  // 5. Fixed 26-face velocity polyhedron at knots k = 1..N and midpoints k = 0..N-1 (40 points)
  const auto v_dirs = velocityPolyhedronDirections();
  const int n_vdirs = static_cast<int>(v_dirs.size());
  const double v_poly_cap = 0.885 * cfg.v_cap;
  const double v0_norm = v0.norm();
  for (int k = 1; k <= N; ++k)
  {
    const double lim_phys = (k == 1 && v0_norm > v_poly_cap) ? v0_norm : v_poly_cap;
    const double lim_hat = lim_phys / s_v;
    for (int d_i = 0; d_i < n_vdirs; ++d_i)
    {
      const Eigen::Vector3d& d = v_dirs[static_cast<std::size_t>(d_i)];
      for (int ax = 0; ax < 3; ++ax)
      {
        if (d[ax] != 0.0)
        {
          a_triplets.emplace_back(row, idxV(k, ax), d[ax]);
        }
      }
      l_vec.push_back(-lim_hat);
      u_vec.push_back(lim_hat);
      ++row;
    }
  }
  for (int k = 0; k < N; ++k)
  {
    const double lim_phys = (k == 0 && v0_norm > v_poly_cap) ? (v0_norm + 1e-3) : v_poly_cap;
    const double lim_hat = lim_phys / s_v;
    for (int d_i = 0; d_i < n_vdirs; ++d_i)
    {
      const Eigen::Vector3d& d = v_dirs[static_cast<std::size_t>(d_i)];
      for (int ax = 0; ax < 3; ++ax)
      {
        if (d[ax] != 0.0)
        {
          a_triplets.emplace_back(row, idxVMid(k, ax), d[ax]);
        }
      }
      l_vec.push_back(-lim_hat);
      u_vec.push_back(lim_hat);
      ++row;
    }
  }

  // 6. Non-negativity of L1 virtual controls and obstacle slacks
  for (int i = offNuP_pos; i < n_vars; ++i)
  {
    a_triplets.emplace_back(row, i, 1.0);
    l_vec.push_back(0.0);
    u_vec.push_back(inf);
    ++row;
  }

  // 7. Hard-box trust regions on position and tau
  const int row_trust_p_start = row;
  for (int k = 0; k <= N; ++k)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      a_triplets.emplace_back(row, idxP(k, ax), 1.0);
      l_vec.push_back(P_ref(k, ax) - cfg.rho_p0 / kScalePos);
      u_vec.push_back(P_ref(k, ax) + cfg.rho_p0 / kScalePos);
      ++row;
    }
  }
  const int row_trust_tau = row;
  a_triplets.emplace_back(row, idxTau, 1.0);
  l_vec.push_back(std::max(tau_min, tau_ref * (1.0 - cfg.rho_t_rel0)));
  u_vec.push_back(std::min(tau_max, tau_ref * (1.0 + cfg.rho_t_rel0)));
  ++row;

  const double half_res = 0.5 * resolution;
  const double req_d = cfg.inflation_depth_m + cfg.buffer_depth_m;
  const double req_s = cfg.inflation_wall_m + cfg.buffer_wall_m;
  const double skip_d = req_d + cfg.obs_skip_margin_m + half_res;
  const double skip_s = req_s + cfg.obs_skip_margin_m + half_res;
  SpatialHashGrid3D depth_grid;
  SpatialHashGrid3D static_grid;
  depth_grid.build(depth_pts, std::max({0.25, skip_d, cfg.inflation_depth_m + half_res}));
  static_grid.build(static_pts, std::max({0.25, skip_s, cfg.inflation_wall_m + half_res}));
  std::vector<Eigen::Vector3d> d_sel;
  std::vector<Eigen::Vector3d> s_sel;
  std::vector<std::pair<double, std::uint32_t>> nn_cand;
  nn_cand.reserve(128);

  // 8. Continuous-time obstacle avoidance halfspaces (initialized at iter-0 reference)
  std::vector<ObsKnotRowSlots> obs_knot_slots;
  obs_knot_slots.reserve(static_cast<std::size_t>(n_knot_obs_rows));
  int slack_idx = 0;
  for (int k = 1; k < N; ++k)
  {
    const Eigen::Vector3d xk = kScalePos * P_ref.row(k).transpose();
    if (n_knot_slots > 0)
    {
      depth_grid.selectSeparatedNearestWithin(xk, k_knot_d, cfg.knn_query, cfg.point_spacing_m, skip_d, d_sel, nn_cand);
      static_grid.selectSeparatedNearestWithin(xk, k_knot_s, cfg.knn_query, cfg.point_spacing_m, skip_s, s_sel, nn_cand);
    }
    for (int c = 0; c < n_knot_slots; ++c)
    {
      ObsKnotRowSlots slot;
      slot.row = row;
      const Eigen::Vector3d* q_obs = nullptr;
      double req_c = req_d;
      if (c < k_knot_d)
      {
        if (static_cast<std::size_t>(c) < d_sel.size()) q_obs = &d_sel[static_cast<std::size_t>(c)];
      }
      else
      {
        req_c = req_s;
        const int si = c - k_knot_d;
        if (static_cast<std::size_t>(si) < s_sel.size()) q_obs = &s_sel[static_cast<std::size_t>(si)];
      }
      const Eigen::Vector3d neighbor_hint =
          0.5 * kScalePos * (P_ref.row(k - 1).transpose() + P_ref.row(k + 1).transpose());
      Eigen::Vector3d n;
      double dist = 0.0;
      const bool has_valid_normal =
          (q_obs != nullptr) &&
          resolveObstacleNormal(xk, *q_obs, slot.last_normal, neighbor_hint, n, dist);
      if (!has_valid_normal)
      {
        slot.last_normal.setZero();
        for (int ax = 0; ax < 3; ++ax) a_triplets.emplace_back(row, idxP(k, ax), kPlaceholderNz);
        l_vec.push_back(kInactiveLower);
      }
      else
      {
        slot.last_normal = n;
        const double d_surf = dist - half_res;
        for (int ax = 0; ax < 3; ++ax)
          a_triplets.emplace_back(row, idxP(k, ax), nonZeroOrPlaceholder(n[ax] * kScalePos));
        l_vec.push_back(req_c - d_surf + n.dot(xk));
      }
      a_triplets.emplace_back(row, idxS(slack_idx), 1.0);
      u_vec.push_back(inf);
      obs_knot_slots.push_back(slot);
      ++slack_idx;
      ++row;
    }
  }

  std::vector<ObsIntRowSlots> obs_int_slots;
  obs_int_slots.reserve(static_cast<std::size_t>(n_int_obs_rows));
  const double dt_ref0 = s_tau * tau_ref;
  for (int k = 0; k < N; ++k)
  {
    const Eigen::Vector3d pk_hat = P_ref.row(k).transpose();
    const Eigen::Vector3d vk_hat = V_ref.row(k).transpose();
    const Eigen::Vector3d ak_hat = A_ref.row(k).transpose();
    const Eigen::Vector3d ak1_hat = A_ref.row(k + 1).transpose();
    const Eigen::Vector3d pk_phys = kScalePos * pk_hat;
    const Eigen::Vector3d vk_phys = s_v * vk_hat;
    const Eigen::Vector3d ak_phys = kScaleAcc * ak_hat;
    const Eigen::Vector3d ak1_phys = kScaleAcc * ak1_hat;

    for (std::size_t m = 0; m < kInteriorAlphas.size(); ++m)
    {
      const double alpha = kInteriorAlphas[m];
      const double a2 = alpha * alpha;
      const double a3 = a2 * alpha;
      const double c1 = 0.5 * a2 - a3 / 6.0;
      const double c2 = a3 / 6.0;
      const Eigen::Vector3d p_int = evalFohPos(pk_phys, vk_phys, ak_phys, ak1_phys, dt_ref0, alpha);
      const Eigen::Vector3d g_tau =
          (alpha * c_pv) * vk_hat + (2.0 * c_pa * tau_ref) * (c1 * ak_hat + c2 * ak1_hat);
      const Eigen::Vector3d c_const =
          -(alpha * c_pv * tau_ref) * vk_hat -
          (2.0 * c_pa * tau_ref * tau_ref) * (c1 * ak_hat + c2 * ak1_hat);
      if (n_int_slots > 0)
      {
        depth_grid.selectSeparatedNearestWithin(p_int, k_int_d, cfg.knn_query, cfg.point_spacing_m, skip_d, d_sel, nn_cand);
        static_grid.selectSeparatedNearestWithin(p_int, k_int_s, cfg.knn_query, cfg.point_spacing_m, skip_s, s_sel, nn_cand);
      }
      for (int c = 0; c < n_int_slots; ++c)
      {
        ObsIntRowSlots slot;
        slot.row = row;
        const Eigen::Vector3d* q_obs = nullptr;
        double req_c = req_d;
        if (c < k_int_d)
        {
          if (static_cast<std::size_t>(c) < d_sel.size()) q_obs = &d_sel[static_cast<std::size_t>(c)];
        }
        else
        {
          req_c = req_s;
          const int si = c - k_int_d;
          if (static_cast<std::size_t>(si) < s_sel.size()) q_obs = &s_sel[static_cast<std::size_t>(si)];
        }
        const Eigen::Vector3d neighbor_hint =
            0.5 * (pk_phys + kScalePos * P_ref.row(k + 1).transpose());
        Eigen::Vector3d n;
        double dist = 0.0;
        const bool has_valid_normal =
            (q_obs != nullptr) &&
            resolveObstacleNormal(p_int, *q_obs, slot.last_normal, neighbor_hint, n, dist);
        if (!has_valid_normal)
        {
          slot.last_normal.setZero();
          for (int ax = 0; ax < 3; ++ax)
          {
            a_triplets.emplace_back(row, idxP(k, ax), kPlaceholderNz);
            a_triplets.emplace_back(row, idxV(k, ax), kPlaceholderNz);
            a_triplets.emplace_back(row, idxA(k, ax), kPlaceholderNz);
            a_triplets.emplace_back(row, idxA(k + 1, ax), kPlaceholderNz);
          }
          a_triplets.emplace_back(row, idxTau, kPlaceholderNz);
          l_vec.push_back(kInactiveLower);
        }
        else
        {
          slot.last_normal = n;
          const double d_surf = dist - half_res;
          const double coeff_v = alpha * c_pv * tau_ref * kScalePos;
          const double coeff_a0 = c1 * c_pa * tau_ref * tau_ref * kScalePos;
          const double coeff_a1 = c2 * c_pa * tau_ref * tau_ref * kScalePos;
          for (int ax = 0; ax < 3; ++ax)
          {
            a_triplets.emplace_back(row, idxP(k, ax), nonZeroOrPlaceholder(n[ax] * kScalePos));
            a_triplets.emplace_back(row, idxV(k, ax), nonZeroOrPlaceholder(n[ax] * coeff_v));
            a_triplets.emplace_back(row, idxA(k, ax), nonZeroOrPlaceholder(n[ax] * coeff_a0));
            a_triplets.emplace_back(row, idxA(k + 1, ax), nonZeroOrPlaceholder(n[ax] * coeff_a1));
          }
          a_triplets.emplace_back(row, idxTau, nonZeroOrPlaceholder(kScalePos * n.dot(g_tau)));
          l_vec.push_back(req_c - d_surf + n.dot(p_int) - kScalePos * n.dot(c_const));
        }
        a_triplets.emplace_back(row, idxS(slack_idx), 1.0);
        u_vec.push_back(inf);
        obs_int_slots.push_back(slot);
        ++slack_idx;
        ++row;
      }
    }
  }

  const int n_rows = row;
  Eigen::SparseMatrix<double, Eigen::ColMajor> A(n_rows, n_vars);
  A.setFromTriplets(a_triplets.begin(), a_triplets.end());
  A.makeCompressed();

  // Map mutable CSC value indices once
  for (int k = 0; k < N; ++k)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      const std::size_t flat = static_cast<std::size_t>(3 * k + ax);
      dyn_p_slots[flat].v_idx = findCscIndex(A, dyn_p_slots[flat].row, idxV(k, ax));
      dyn_p_slots[flat].a0_idx = findCscIndex(A, dyn_p_slots[flat].row, idxA(k, ax));
      dyn_p_slots[flat].a1_idx = findCscIndex(A, dyn_p_slots[flat].row, idxA(k + 1, ax));
      dyn_p_slots[flat].tau_idx = findCscIndex(A, dyn_p_slots[flat].row, idxTau);

      dyn_v_slots[flat].a0_idx = findCscIndex(A, dyn_v_slots[flat].row, idxA(k, ax));
      dyn_v_slots[flat].a1_idx = findCscIndex(A, dyn_v_slots[flat].row, idxA(k + 1, ax));
      dyn_v_slots[flat].tau_idx = findCscIndex(A, dyn_v_slots[flat].row, idxTau);

      vmid_def_slots[flat].a0_idx = findCscIndex(A, vmid_def_slots[flat].row, idxA(k, ax));
      vmid_def_slots[flat].a1_idx = findCscIndex(A, vmid_def_slots[flat].row, idxA(k + 1, ax));
      vmid_def_slots[flat].tau_idx = findCscIndex(A, vmid_def_slots[flat].row, idxTau);
    }
  }

  for (int k = 1; k < N; ++k)
  {
    for (int c = 0; c < n_knot_slots; ++c)
    {
      auto& slot = obs_knot_slots[static_cast<std::size_t>((k - 1) * n_knot_slots + c)];
      for (int ax = 0; ax < 3; ++ax)
      {
        slot.p_idx[static_cast<std::size_t>(ax)] = findCscIndex(A, slot.row, idxP(k, ax));
      }
    }
  }

  for (int k = 0; k < N; ++k)
  {
    for (std::size_t m = 0; m < kInteriorAlphas.size(); ++m)
    {
      for (int c = 0; c < n_int_slots; ++c)
      {
        const std::size_t idx =
            (static_cast<std::size_t>(k) * kInteriorAlphas.size() + m) *
                static_cast<std::size_t>(n_int_slots) +
            static_cast<std::size_t>(c);
        auto& slot = obs_int_slots[idx];
        for (int ax = 0; ax < 3; ++ax)
        {
          slot.p_idx[static_cast<std::size_t>(ax)] = findCscIndex(A, slot.row, idxP(k, ax));
          slot.v_idx[static_cast<std::size_t>(ax)] = findCscIndex(A, slot.row, idxV(k, ax));
          slot.a0_idx[static_cast<std::size_t>(ax)] = findCscIndex(A, slot.row, idxA(k, ax));
          slot.a1_idx[static_cast<std::size_t>(ax)] = findCscIndex(A, slot.row, idxA(k + 1, ax));
        }
        slot.tau_idx = findCscIndex(A, slot.row, idxTau);
      }
    }
  }

  // Setup persistent OSQP workspace
  Eigen::VectorXd l_init = Eigen::Map<Eigen::VectorXd>(l_vec.data(), n_rows);
  Eigen::VectorXd u_init = Eigen::Map<Eigen::VectorXd>(u_vec.data(), n_rows);

  common::OsqpOptions osqp_opts;
  osqp_opts.eps_abs = cfg.osqp_eps;
  osqp_opts.eps_rel = cfg.osqp_eps;
  osqp_opts.max_iter = cfg.osqp_max_iter;
  osqp_opts.time_limit_s = cfg.osqp_time_limit_s;
  osqp_opts.polish = cfg.osqp_polish;
  osqp_opts.warm_start = true;

  common::OsqpWorkspace workspace;
  if (!workspace.setup(P, q, A, l_init, u_init, osqp_opts))
  {
    ScvxResult fail;
    fail.status = "osqp_setup_failed";
    fail.solve_time_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return fail;
  }

  // Warm start primal vector with initial reference
  std::vector<double> x_warm(static_cast<std::size_t>(n_vars), 0.0);
  for (int k = 0; k <= N; ++k)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      x_warm[static_cast<std::size_t>(idxP(k, ax))] = P_ref(k, ax);
      x_warm[static_cast<std::size_t>(idxV(k, ax))] = V_ref(k, ax);
      x_warm[static_cast<std::size_t>(idxA(k, ax))] = A_ref(k, ax);
    }
  }
  for (int k = 0; k < N; ++k)
  {
    for (int ax = 0; ax < 3; ++ax)
    {
      x_warm[static_cast<std::size_t>(idxVMid(k, ax))] =
          V_ref(k, ax) + c_va * tau_ref * (0.375 * A_ref(k, ax) + 0.125 * A_ref(k + 1, ax));
    }
  }
  x_warm[static_cast<std::size_t>(idxTau)] = tau_ref;
  workspace.warmStartX(x_warm);



  ScvxResult best;
  double rho_p = cfg.rho_p0;
  double rho_t = cfg.rho_t_rel0;
  bool has_best = false;

  for (int it = 0; it < cfg.max_iter; ++it)
  {
    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (it > 0 && cfg.total_time_budget_s > 0.0 && elapsed_s >= cfg.total_time_budget_s)
    {
      break;
    }

    best.iters = it + 1;
    if (it > 0)
    {
    auto& a_x = workspace.mutableAValues();
    auto& l_v = workspace.mutableLower();
    auto& u_v = workspace.mutableUpper();

    // Update linearized FOH dynamics and midpoint velocity definitions
    for (int k = 0; k < N; ++k)
    {
      for (int ax = 0; ax < 3; ++ax)
      {
        const double vk = V_ref(k, ax);
        const double ak = A_ref(k, ax);
        const double ak1 = A_ref(k + 1, ax);
        const double a_blend_p = ak / 3.0 + ak1 / 6.0;
        const double a_blend_v = 0.5 * (ak + ak1);

        const double g_p_tau = c_pv * vk + 2.0 * c_pa * tau_ref * a_blend_p;
        const double r_p = -tau_ref * g_p_tau;

        const std::size_t flat = static_cast<std::size_t>(3 * k + ax);
        const auto& sp = dyn_p_slots[flat];
        a_x[static_cast<std::size_t>(sp.v_idx)] = static_cast<c_float>(-c_pv * tau_ref);
        a_x[static_cast<std::size_t>(sp.a0_idx)] = static_cast<c_float>(-c_pa * tau_ref * tau_ref / 3.0);
        a_x[static_cast<std::size_t>(sp.a1_idx)] = static_cast<c_float>(-c_pa * tau_ref * tau_ref / 6.0);
        a_x[static_cast<std::size_t>(sp.tau_idx)] = static_cast<c_float>(-g_p_tau);
        l_v[sp.row] = static_cast<c_float>(r_p);
        u_v[sp.row] = static_cast<c_float>(r_p);

        const double g_v_tau = c_va * a_blend_v;
        const double r_v = -tau_ref * g_v_tau;
        const auto& sv = dyn_v_slots[flat];
        a_x[static_cast<std::size_t>(sv.a0_idx)] = static_cast<c_float>(-0.5 * c_va * tau_ref);
        a_x[static_cast<std::size_t>(sv.a1_idx)] = static_cast<c_float>(-0.5 * c_va * tau_ref);
        a_x[static_cast<std::size_t>(sv.tau_idx)] = static_cast<c_float>(-g_v_tau);
        l_v[sv.row] = static_cast<c_float>(r_v);
        u_v[sv.row] = static_cast<c_float>(r_v);

        const double g_vm_tau = c_va * (0.375 * ak + 0.125 * ak1);
        const double r_vm = -tau_ref * g_vm_tau;
        const auto& svm = vmid_def_slots[flat];
        a_x[static_cast<std::size_t>(svm.a0_idx)] = static_cast<c_float>(-0.375 * c_va * tau_ref);
        a_x[static_cast<std::size_t>(svm.a1_idx)] = static_cast<c_float>(-0.125 * c_va * tau_ref);
        a_x[static_cast<std::size_t>(svm.tau_idx)] = static_cast<c_float>(-g_vm_tau);
        l_v[svm.row] = static_cast<c_float>(r_vm);
        u_v[svm.row] = static_cast<c_float>(r_vm);
      }
    }

    // Update hard-box trust regions
    const double rho_p_hat = rho_p / kScalePos;
    for (int k = 0; k <= N; ++k)
    {
      for (int ax = 0; ax < 3; ++ax)
      {
        const int r = row_trust_p_start + 3 * k + ax;
        l_v[r] = static_cast<c_float>(P_ref(k, ax) - rho_p_hat);
        u_v[r] = static_cast<c_float>(P_ref(k, ax) + rho_p_hat);
      }
    }
    double l_tau = std::max(tau_min, tau_ref * (1.0 - rho_t));
    double u_tau = std::min(tau_max, tau_ref * (1.0 + rho_t));
    if (l_tau > u_tau)
    {
      const double clamped = std::clamp(tau_ref, tau_min, tau_max);
      l_tau = clamped;
      u_tau = clamped;
    }
    l_v[row_trust_tau] = static_cast<c_float>(l_tau);
    u_v[row_trust_tau] = static_cast<c_float>(u_tau);

    // Update knot obstacle avoidance halfspaces
    if (n_knot_slots > 0)
    {
      for (int k = 1; k < N; ++k)
      {
        const Eigen::Vector3d xk = kScalePos * P_ref.row(k).transpose();
        depth_grid.selectSeparatedNearestWithin(xk, k_knot_d, cfg.knn_query, cfg.point_spacing_m, skip_d, d_sel, nn_cand);
        static_grid.selectSeparatedNearestWithin(xk, k_knot_s, cfg.knn_query, cfg.point_spacing_m, skip_s, s_sel, nn_cand);

        const Eigen::Vector3d knot_neighbor_hint =
            0.5 * kScalePos * (P_ref.row(k - 1).transpose() + P_ref.row(k + 1).transpose());
        auto fillKnotSlot = [&](int c, const Eigen::Vector3d* q_obs, double req_c) {
          auto& slot = obs_knot_slots[static_cast<std::size_t>((k - 1) * n_knot_slots + c)];
          Eigen::Vector3d n;
          double dist = 0.0;
          const bool has_valid_normal =
              (q_obs != nullptr) &&
              resolveObstacleNormal(xk, *q_obs, slot.last_normal, knot_neighbor_hint, n, dist);
          if (!has_valid_normal)
          {
            slot.last_normal.setZero();
            for (int ax = 0; ax < 3; ++ax)
            {
              a_x[static_cast<std::size_t>(slot.p_idx[static_cast<std::size_t>(ax)])] = 0.0;
            }
            l_v[slot.row] = static_cast<c_float>(kInactiveLower);
            return;
          }
          slot.last_normal = n;
          const double d_surf = dist - half_res;
          for (int ax = 0; ax < 3; ++ax)
          {
            a_x[static_cast<std::size_t>(slot.p_idx[static_cast<std::size_t>(ax)])] =
                static_cast<c_float>(n[ax] * kScalePos);
          }
          l_v[slot.row] = static_cast<c_float>(req_c - d_surf + n.dot(xk));
        };

        for (int i = 0; i < k_knot_d; ++i)
        {
          const Eigen::Vector3d* ptr =
              (static_cast<std::size_t>(i) < d_sel.size()) ? &d_sel[static_cast<std::size_t>(i)] : nullptr;
          fillKnotSlot(i, ptr, req_d);
        }
        for (int i = 0; i < k_knot_s; ++i)
        {
          const Eigen::Vector3d* ptr =
              (static_cast<std::size_t>(i) < s_sel.size()) ? &s_sel[static_cast<std::size_t>(i)] : nullptr;
          fillKnotSlot(k_knot_d + i, ptr, req_s);
        }
      }
    }

    // Update interior sub-sample obstacle avoidance halfspaces (alpha in {0.25, 0.5, 0.75})
    if (n_int_slots > 0)
    {
      const double dt_ref = s_tau * tau_ref;
      for (int k = 0; k < N; ++k)
      {
        const Eigen::Vector3d pk_hat = P_ref.row(k).transpose();
        const Eigen::Vector3d vk_hat = V_ref.row(k).transpose();
        const Eigen::Vector3d ak_hat = A_ref.row(k).transpose();
        const Eigen::Vector3d ak1_hat = A_ref.row(k + 1).transpose();

        const Eigen::Vector3d pk_phys = kScalePos * pk_hat;
        const Eigen::Vector3d vk_phys = s_v * vk_hat;
        const Eigen::Vector3d ak_phys = kScaleAcc * ak_hat;
        const Eigen::Vector3d ak1_phys = kScaleAcc * ak1_hat;

        for (std::size_t m = 0; m < kInteriorAlphas.size(); ++m)
        {
          const double alpha = kInteriorAlphas[m];
          const double a2 = alpha * alpha;
          const double a3 = a2 * alpha;
          const double c1 = 0.5 * a2 - a3 / 6.0;
          const double c2 = a3 / 6.0;

          const Eigen::Vector3d p_int = evalFohPos(pk_phys, vk_phys, ak_phys, ak1_phys, dt_ref, alpha);
          const Eigen::Vector3d g_tau =
              (alpha * c_pv) * vk_hat + (2.0 * c_pa * tau_ref) * (c1 * ak_hat + c2 * ak1_hat);
          const Eigen::Vector3d c_const =
              -(alpha * c_pv * tau_ref) * vk_hat -
              (2.0 * c_pa * tau_ref * tau_ref) * (c1 * ak_hat + c2 * ak1_hat);

          depth_grid.selectSeparatedNearestWithin(p_int, k_int_d, cfg.knn_query, cfg.point_spacing_m, skip_d, d_sel, nn_cand);
          static_grid.selectSeparatedNearestWithin(p_int, k_int_s, cfg.knn_query, cfg.point_spacing_m, skip_s, s_sel, nn_cand);

          const Eigen::Vector3d int_neighbor_hint =
              0.5 * (pk_phys + kScalePos * P_ref.row(k + 1).transpose());
          auto fillIntSlot = [&](int c, const Eigen::Vector3d* q_obs, double req_c) {
            const std::size_t idx =
                (static_cast<std::size_t>(k) * kInteriorAlphas.size() + m) *
                    static_cast<std::size_t>(n_int_slots) +
                static_cast<std::size_t>(c);
            auto& slot = obs_int_slots[idx];
            Eigen::Vector3d n;
            double dist = 0.0;
            const bool has_valid_normal =
                (q_obs != nullptr) &&
                resolveObstacleNormal(p_int, *q_obs, slot.last_normal, int_neighbor_hint, n, dist);
            if (!has_valid_normal)
            {
              slot.last_normal.setZero();
              for (int ax = 0; ax < 3; ++ax)
              {
                a_x[static_cast<std::size_t>(slot.p_idx[static_cast<std::size_t>(ax)])] = 0.0;
                a_x[static_cast<std::size_t>(slot.v_idx[static_cast<std::size_t>(ax)])] = 0.0;
                a_x[static_cast<std::size_t>(slot.a0_idx[static_cast<std::size_t>(ax)])] = 0.0;
                a_x[static_cast<std::size_t>(slot.a1_idx[static_cast<std::size_t>(ax)])] = 0.0;
              }
              a_x[static_cast<std::size_t>(slot.tau_idx)] = 0.0;
              l_v[slot.row] = static_cast<c_float>(kInactiveLower);
              return;
            }
            slot.last_normal = n;
            const double d_surf = dist - half_res;
            const double coeff_v = alpha * c_pv * tau_ref * kScalePos;
            const double coeff_a0 = c1 * c_pa * tau_ref * tau_ref * kScalePos;
            const double coeff_a1 = c2 * c_pa * tau_ref * tau_ref * kScalePos;
            for (int ax = 0; ax < 3; ++ax)
            {
              a_x[static_cast<std::size_t>(slot.p_idx[static_cast<std::size_t>(ax)])] =
                  static_cast<c_float>(n[ax] * kScalePos);
              a_x[static_cast<std::size_t>(slot.v_idx[static_cast<std::size_t>(ax)])] =
                  static_cast<c_float>(n[ax] * coeff_v);
              a_x[static_cast<std::size_t>(slot.a0_idx[static_cast<std::size_t>(ax)])] =
                  static_cast<c_float>(n[ax] * coeff_a0);
              a_x[static_cast<std::size_t>(slot.a1_idx[static_cast<std::size_t>(ax)])] =
                  static_cast<c_float>(n[ax] * coeff_a1);
            }
            a_x[static_cast<std::size_t>(slot.tau_idx)] =
                static_cast<c_float>(kScalePos * n.dot(g_tau));
            l_v[slot.row] =
                static_cast<c_float>(req_c - d_surf + n.dot(p_int) - kScalePos * n.dot(c_const));
          };

          for (int i = 0; i < k_int_d; ++i)
          {
            const Eigen::Vector3d* ptr =
                (static_cast<std::size_t>(i) < d_sel.size()) ? &d_sel[static_cast<std::size_t>(i)] : nullptr;
            fillIntSlot(i, ptr, req_d);
          }
          for (int i = 0; i < k_int_s; ++i)
          {
            const Eigen::Vector3d* ptr =
                (static_cast<std::size_t>(i) < s_sel.size()) ? &s_sel[static_cast<std::size_t>(i)] : nullptr;
            fillIntSlot(k_int_d + i, ptr, req_s);
          }
        }
      }
    }

      workspace.pushAValues();
      workspace.pushBounds();
    }
    const auto solved = workspace.solve();
    if (!has_best)
    {
      best.status = solved.status;
    }

    if (!solved.success)
    {
      if (!has_best && (solved.status == "primal infeasible" ||
                        solved.status == "primal infeasible inaccurate"))
      {
        break;
      }
      rho_p *= cfg.rho_shrink;
      rho_t *= cfg.rho_shrink;
      if (rho_p < cfg.rho_p_min && rho_t < cfg.rho_t_min) break;
      continue;
    }

    // Extract candidate nondimensional trajectory
    Eigen::MatrixXd P_cand(Np1, 3);
    Eigen::MatrixXd V_cand(Np1, 3);
    Eigen::MatrixXd A_cand(Np1, 3);
    for (int k = 0; k <= N; ++k)
    {
      for (int ax = 0; ax < 3; ++ax)
      {
        P_cand(k, ax) = solved.x[idxP(k, ax)];
        V_cand(k, ax) = solved.x[idxV(k, ax)];
        A_cand(k, ax) = solved.x[idxA(k, ax)];
      }
    }
    const double tau_cand = std::clamp(solved.x[idxTau], tau_min, tau_max);

    const TrajectoryEval ev = evaluateTrajectory(
        P_cand, V_cand, A_cand, tau_cand, s_v, s_tau, depth_grid, static_grid, half_res, cfg);

    const double step_p = has_best ? (P_cand - P_ref).cwiseAbs().maxCoeff() * kScalePos
                                   : std::numeric_limits<double>::infinity();
    const double step_tau = has_best ? std::abs(tau_cand - tau_ref)
                                     : std::numeric_limits<double>::infinity();

    // CT-02: Compute linearized QP model merit L(x_cand) directly from OSQP solution
    // (O(N) arithmetic, no extra QP solve) and apply classic 3-threshold SCvx rho-test.
    double lin_dyn_l1 = 0.0;
    for (int i = offNuP_pos; i < offS; ++i)
    {
      const double v = solved.x[i];
      if (v > 0.0) lin_dyn_l1 += v;
    }
    double lin_obs_sum = 0.0;
    int s_cursor = 0;
    for (int k = 1; k < N; ++k)
    {
      double max_d = 0.0;
      for (int i = 0; i < k_knot_d; ++i)
      {
        const double sv = solved.x[offS + s_cursor++];
        if (sv > max_d) max_d = sv;
      }
      double max_s = 0.0;
      for (int i = 0; i < k_knot_s; ++i)
      {
        const double sv = solved.x[offS + s_cursor++];
        if (sv > max_s) max_s = sv;
      }
      lin_obs_sum += max_d + max_s;
    }
    for (int k = 0; k < N; ++k)
    {
      for (std::size_t m = 0; m < kInteriorAlphas.size(); ++m)
      {
        double max_d = 0.0;
        for (int i = 0; i < k_int_d; ++i)
        {
          const double sv = solved.x[offS + s_cursor++];
          if (sv > max_d) max_d = sv;
        }
        double max_s = 0.0;
        for (int i = 0; i < k_int_s; ++i)
        {
          const double sv = solved.x[offS + s_cursor++];
          if (sv > max_s) max_s = sv;
        }
        lin_obs_sum += max_d + max_s;
      }
    }
    const double L_cand = evalObjectiveCost(V_cand, A_cand, tau_cand, s_v, cfg) +
                          cfg.w_nu * lin_dyn_l1 + cfg.w_s * lin_obs_sum;

    auto acceptCandidate = [&]() {
      best.success = true;
      best.status = solved.status;
      best.merit = ev.merit;
      best.dyn_defect = ev.dyn_max;
      best.ctcs_violation = ev.ctcs_max;
      best.P = P_cand * kScalePos;
      best.V = V_cand * s_v;
      best.A = A_cand * kScaleAcc;
      best.dt = s_tau * tau_cand;
      best.T_f = static_cast<double>(N) * best.dt;
      ++best.accepted_iters;

      has_best = true;
      P_ref = std::move(P_cand);
      V_ref = std::move(V_cand);
      A_ref = std::move(A_cand);
      tau_ref = tau_cand;
    };

    const bool stationary_converged =
        has_best && best.dyn_defect <= cfg.dyn_tol && best.ctcs_violation <= cfg.ctcs_tol &&
        ev.dyn_max <= cfg.dyn_tol && ev.ctcs_max <= cfg.ctcs_tol &&
        step_p <= cfg.step_tol && step_tau <= cfg.tau_tol &&
        ev.merit <= best.merit + 1e-6;

    if (!has_best)
    {
      acceptCandidate();
    }
    else
    {
      const double delta_J = best.merit - ev.merit;
      const double delta_L = best.merit - L_cand;
      bool accept = false;
      int tr_action = 0;  // -1: shrink, 0: keep, +1: expand

      if (delta_L <= 1e-12)
      {
        if (delta_J > 1e-9)
        {
          accept = true;
          tr_action = 0;
        }
        else if (stationary_converged)
        {
          best.converged = true;
          break;
        }
        else
        {
          accept = false;
          tr_action = -1;
        }
      }
      else
      {
        const double rho = delta_J / delta_L;
        if (rho < cfg.scvx_rho0)
        {
          if (stationary_converged)
          {
            best.converged = true;
            break;
          }
          accept = false;
          tr_action = -1;
        }
        else if (rho < cfg.scvx_rho1)
        {
          accept = true;
          tr_action = -1;
        }
        else if (rho < cfg.scvx_rho2)
        {
          accept = true;
          tr_action = 0;
        }
        else
        {
          accept = true;
          tr_action = 1;
        }
      }

      if (accept)
      {
        acceptCandidate();
        if (tr_action < 0)
        {
          rho_p = std::max(rho_p * cfg.rho_shrink, cfg.rho_p_min);
          rho_t = std::max(rho_t * cfg.rho_shrink, cfg.rho_t_min);
        }
        else if (tr_action > 0)
        {
          rho_p = std::min(rho_p * cfg.rho_grow, cfg.rho_p_max);
          rho_t = std::min(rho_t * cfg.rho_grow, cfg.rho_t_max);
        }
        if (ev.dyn_max <= cfg.dyn_tol && ev.ctcs_max <= cfg.ctcs_tol &&
            step_p <= cfg.step_tol && step_tau <= cfg.tau_tol)
        {
          best.converged = true;
          break;
        }
      }
      else
      {
        ++best.rejected_iters;
        rho_p *= cfg.rho_shrink;
        rho_t *= cfg.rho_shrink;
        if (rho_p < cfg.rho_p_min && rho_t < cfg.rho_t_min) break;
      }
    }
  }

  best.solve_time_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  return best;
}

}  // namespace sobits_intball2_gnc::guidance::scvx
