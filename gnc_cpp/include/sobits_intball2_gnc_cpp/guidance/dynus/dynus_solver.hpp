#pragma once

#include <Eigen/Dense>

#include <string>
#include <vector>

namespace sobits_intball2_gnc::guidance::dynus
{

struct HalfSpace
{
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();
};

// Corridor convention matches corridor_builder / corridor_qp:
//   lo <= q <= hi
//   normal.dot(q - point) >= 0   (i.e. -normal^T q <= -normal^T point)
struct SegmentCorridor
{
  Eigen::Vector3d lo = Eigen::Vector3d::Zero();
  Eigen::Vector3d hi = Eigen::Vector3d::Zero();
  std::vector<HalfSpace> planes;
};

struct DynusTrajConfig
{
  Eigen::Vector3d v0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d a0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d v_goal = Eigen::Vector3d::Zero();
  double v_max = 0.24;
  Eigen::Vector3d a_max_axis = Eigen::Vector3d(0.056, 0.031, 0.038);
  double j_max = 0.12;
  double mass = 3.216;
  double w_jerk = 1.0;
  double w_wp = 0.5;
  double w_goal_pos = 50.0;
  double w_goal_vel = 20.0;
  double a0_proj_ratio = 0.95;
  double a0_decay = 0.5;
  int max_a0_decays = 2;
  std::vector<double> time_factors = {0.85, 1.0, 1.2, 1.5, 2.0};
  double eps = 1e-4;
  int max_iter = 4000;
  double time_limit_s = 0.03;
  double total_time_budget_s = 0.25;
  bool polish = false;
  double feasibility_tol = 2e-3;
};

struct DynusTrajResult
{
  bool success = false;
  std::string status;
  double chosen_factor = 1.0;
  int a0_decay_steps = 0;
  Eigen::Vector3d a0_used = Eigen::Vector3d::Zero();
  std::vector<double> seg_times;
  // Row-major flat arrays: (N * 4 * 3), segment i, control point k in [0..3], axis d in [0..2].
  std::vector<double> bezier_cps_flat;
  std::vector<double> minvo_cps_flat;
};

struct DynusSafeConfig
{
  double a_brake = 0.020;
  double min_stop_dist_m = 0.20;
  double stop_margin_m = 0.15;
  double v_max = 0.24;
  Eigen::Vector3d a_max_axis = Eigen::Vector3d(0.056, 0.031, 0.038);
  double mass = 3.216;
  double contingency_offset_m = 0.25;
  double clearance_m = 0.20;
  bool evaluate_contingency = true;
  int max_time_stretch_iters = 25;
  double time_stretch_factor = 1.15;
  double envelope_safety_ratio = 0.98;
  double max_T_stop_s = 30.0;
};

struct DynusSafeResult
{
  bool success = false;
  bool collision_free = true;
  bool is_contingency = false;
  int candidate_idx = 0;  // 0 = nominal straight brake, 1..8 = 8-direction lateral contingency
  double min_clearance_m = 0.0;
  double T_stop = 0.0;
  Eigen::Vector3d stop_pos = Eigen::Vector3d::Zero();
  std::vector<double> seg_times;       // 3 elements, each T_stop / 3
  std::vector<double> bezier_cps_flat; // 3 * 4 * 3 = 36 elements
};

struct DynusYawConfig
{
  std::string mode = "face_travel";  // "face_travel" or "look_at"
  Eigen::Vector3d look_at_target = Eigen::Vector3d::Zero();
  double cutoff_distance = 3.0;
  double yaw_max_dev_deg = 15.0;
  double w_max = 0.18;
  double w0 = 0.0;
  bool enforce_w0 = false;
  int num_ctrl_pts = 9;
  int n_yaw_layers = 9;
  int n_yaw_samples = 15;
  double w_dom = 1.0;
  double w_vis = 2.0;
  double w_smooth = 0.5;
  double w_bspline_smooth = 1.0;
  double speed_threshold = 0.02;
  double eps = 1e-4;
  int max_iter = 10000;
  double time_limit_s = 0.05;
  bool polish = false;
};

struct DynusYawResult
{
  bool success = false;
  std::string status;
  std::vector<double> yaw_samples;       // size K
  std::vector<double> yaw_rate_samples;  // size K
  std::vector<double> ctrl_pts;          // size M
  std::vector<double> astar_yaws;        // size L
};

// Return the 4x4 cubic Bezier -> MINVO control-point transformation matrix M_be2mv
// such that q_mv (4x1 per axis) = M_be2mv * c_be (4x1 per axis).
Eigen::Matrix4d bezierToMinvoMatrix();

// 1) MINVO cubic Bezier OSQP + multi-factor time search.
//    wrench_H_world (R x 3) and wrench_h (R) specify H_w * (mass * a) <= h_w.
DynusTrajResult solveDynusTraj(
    const std::vector<Eigen::Vector3d>& waypoints,
    const std::vector<double>& base_seg_times,
    const std::vector<SegmentCorridor>& corridors,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const DynusTrajConfig& cfg);

// 2) N=3 analytic closed-form Safe Path + 8-direction lateral Contingency.
//    obstacle_points (K x 3) may have 0 rows if no collision checking is needed.
DynusSafeResult solveDynusSafeClosedForm(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::Vector3d& heading_dir,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const Eigen::MatrixXd& obstacle_points,
    const DynusSafeConfig& cfg);

// 3) A* visibility + DOM yaw search + OSQP cubic clamped B-spline fit.
DynusYawResult solveDynusYaw(
    const std::vector<double>& times,
    const Eigen::MatrixXd& positions,
    const Eigen::MatrixXd& velocities,
    double psi0,
    const Eigen::MatrixXd& dynamic_centers,
    const DynusYawConfig& cfg);

}  // namespace sobits_intball2_gnc::guidance::dynus
