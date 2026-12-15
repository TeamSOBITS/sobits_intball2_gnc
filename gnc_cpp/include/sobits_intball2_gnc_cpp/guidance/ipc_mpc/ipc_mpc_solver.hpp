#pragma once

#include <Eigen/Dense>
#include <string>
#include <vector>

namespace sobits_intball2_gnc::guidance::ipc_mpc
{

struct HalfSpace
{
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();
};

struct SegmentCorridor
{
  Eigen::Vector3d lo = Eigen::Vector3d::Zero();
  Eigen::Vector3d hi = Eigen::Vector3d::Zero();
  std::vector<HalfSpace> planes;
};

struct IpcMpcConfig
{
  double dt = 0.30;
  double mass = 3.216;
  double v_cap = 0.24;
  double j_max = 0.15;

  // Stage & terminal tracking/regularization weights
  double w_p = 12.0;
  double w_v = 4.0;
  double w_a = 1.0;
  double w_u = 0.5;
  double w_du = 0.2;
  double w_pN = 40.0;
  double w_vN = 15.0;
  double w_aN = 5.0;

  // Per-step non-negative SFC/AABB slack penalties: w_s1 * s_k + 0.5 * w_s2 * s_k^2
  double w_s1 = 1e3;
  double w_s2 = 5e3;

  // IP-01: Explicit SFC slack acceptance gate (m). Negative disables rejection in raw solver;
  // values >= 0 reject solved trajectories whose max_sfc_slack exceeds this threshold.
  double max_accept_sfc_slack_m = -1.0;

  // OSQP solver options
  double eps = 1e-4;
  int max_iter = 4000;
  double time_limit_s = 0.05;
  bool polish = false;
};

struct IpcMpcResult
{
  bool success = false;
  std::string status;
  Eigen::MatrixXd U;  // (N, 3) optimal jerk
  Eigen::MatrixXd P;  // (N+1, 3) predicted position
  Eigen::MatrixXd V;  // (N+1, 3) predicted velocity
  Eigen::MatrixXd A;  // (N+1, 3) predicted acceleration
  double max_slack = 0.0;
  double max_sfc_slack = 0.0;
  double solve_time_ms = 0.0;
};

// Solve sparse multiple-shooting linear triple-integrator MPC with multi-polytope SFC,
// per-step non-negative slack, inscribed 26-hedron velocity limits, and 6-DoF thrust envelope:
//   wrench_H_world * (mass * a_k) <= wrench_h
// warm_start_u: optional (N, 3) initial jerk sequence (nullptr if unused).
IpcMpcResult solveIpcMpc(
    const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0,
    const Eigen::MatrixXd& p_ref,
    const Eigen::MatrixXd& v_ref,
    const std::vector<SegmentCorridor>& corridors,
    const std::vector<int>& seg_indices,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const IpcMpcConfig& cfg = IpcMpcConfig{},
    const Eigen::MatrixXd* warm_start_u = nullptr);

}  // namespace sobits_intball2_gnc::guidance::ipc_mpc
