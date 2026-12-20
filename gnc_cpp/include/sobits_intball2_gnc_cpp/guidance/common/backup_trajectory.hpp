#pragma once

#include "sobits_intball2_gnc_cpp/mapping/esdf_view.hpp"
#include "sobits_intball2_gnc_cpp/mapping/occupancy_grid.hpp"

#include <Eigen/Dense>

#include <limits>
#include <string>

namespace sobits_intball2_gnc::guidance::common
{

struct BackupTrajectoryState
{
  Eigen::Vector3d pos = Eigen::Vector3d::Zero();
  Eigen::Vector3d vel = Eigen::Vector3d::Zero();
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();
  Eigen::Vector3d jerk = Eigen::Vector3d::Zero();
};

struct BackupTrajectoryConfig
{
  double t_min_s = 0.3;
  double t_max_s = 12.0;
  int num_duration_candidates = 40;
  double sample_dt_s = 0.02;
  int min_samples = 20;
  double static_clearance_m = 0.15;
  double human_clearance_m = 0.22;
  bool require_known_free = true;
  // Optimal low-peak-acceleration stopping endpoint: pf = p0 + 2/5 * v0 * T + 1/20 * a0 * T^2.
  double brake_vel_coeff = 0.4;
  double brake_acc_coeff = 0.05;
  // When the nominal stopping endpoint violates clearance/known-free, also probe shorter braking distances.
  bool allow_shorter_brake = true;
  // Binary-search refinement iterations between the last infeasible T and first feasible T.
  int binary_refine_iters = 4;
  double voxel_half_res_m = 0.0;
  bool check_inflated_occupancy = true;
  // Tolerate up to N distinct UNKNOWN cells ONLY when sandwiched between KNOWN_FREE before and after.
  int unknown_gap_tolerance_cells = 0;
  // For pi_stop: if require_known_free fails solely with unknown_space_entered, fall back to
  // occupancy/ESDF-only braking to prevent false deadlock on TTL-expired UNKNOWN cells.
  bool allow_unknown_fallback = false;
};

struct BackupTrajectoryResult
{
  bool ok = false;
  std::string mode;
  double duration = 0.0;
  Eigen::Vector3d p0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d v0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d a0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d pf = Eigen::Vector3d::Zero();
  // Column k holds c_k in p(t) = sum_{k=0}^5 c_k t^k.
  Eigen::Matrix<double, 3, 6> coeffs = Eigen::Matrix<double, 3, 6>::Zero();
  double min_static_clearance_m = std::numeric_limits<double>::infinity();
  double min_dynamic_clearance_m = std::numeric_limits<double>::infinity();
  double max_wrench_usage = 0.0;
  std::string reason;
  int candidates_evaluated = 0;

  // Evaluate (pos, vel, acc, jerk) at time t.
  // Clamps to (p0, v0, a0, jerk(0)) for t <= 0 and to (pf, 0, 0, 0) for t >= duration.
  BackupTrajectoryState evaluate(double t) const noexcept;
};

// Closed-form 5th-order Hermite polynomial satisfying:
//   p(0) = p0, v(0) = v0, a(0) = a0
//   p(T) = pf, v(T) = 0,  a(T) = 0
// Column k of the returned 3x6 matrix holds c_k in p(t) = sum_{k=0}^5 c_k t^k.
Eigen::Matrix<double, 3, 6> fitQuinticHermiteStop(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::Vector3d& pf,
    double duration);

// Convert quaternion [x, y, z, w] (body-to-world) to a 3x3 rotation matrix.
Eigen::Matrix3d rotationFromQuatXyzw(const Eigen::Vector4d& quat_xyzw);

// Generate the shortest-duration feasible closed-form 5th-order Hermite stop trajectory (pi_stop).
// Callers running concurrently with an OccupancyGrid writer must hold grid->readLock().
BackupTrajectoryResult generateStopTrajectory(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::Matrix3d& R_body_to_world,
    double mass,
    const Eigen::MatrixXd& wrench_H,
    const Eigen::VectorXd& wrench_g,
    double rho_stop = 0.88,
    const mapping::OccupancyGrid* grid = nullptr,
    const mapping::EsdfView* esdf = nullptr,
    const BackupTrajectoryConfig& config = BackupTrajectoryConfig{});

BackupTrajectoryResult generateStopTrajectory(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::Vector4d& quat_xyzw,
    double mass,
    const Eigen::MatrixXd& wrench_H,
    const Eigen::VectorXd& wrench_g,
    double rho_stop = 0.88,
    const mapping::OccupancyGrid* grid = nullptr,
    const mapping::EsdfView* esdf = nullptr,
    const BackupTrajectoryConfig& config = BackupTrajectoryConfig{});

}  // namespace sobits_intball2_gnc::guidance::common
