#pragma once

#include <Eigen/Dense>
#include <string>
#include <vector>

#include "sobits_intball2_gnc_cpp/guidance/common/corridor_builder.hpp"

namespace sobits_intball2_gnc::guidance::gcopter_minco
{

// Polyhedron half-spaces in A * p + b <= 0 form: rows [ax, ay, az, b].
using PolyhedronH = Eigen::Matrix<double, Eigen::Dynamic, 4>;

struct GcopterMincoConfig
{
  int integral_res = 8;
  int max_iter = 15;
  double lbfgs_delta = 1e-8;
  double lbfgs_g_epsilon = 1e-9;
  int lbfgs_mem_size = 8;

  double rho_time = 1e-3;
  double w_pos = 1e4;
  double w_vel = 1e2;
  double w_acc = 1e2;
  double w_env = 1e4;
  double smooth_pos = 1e-3;
  double smooth_vel = 1e-4;
  double smooth_acc = 1e-4;

  bool unify_body_envelope = true;
  bool use_6dof_wrench = false;
  bool use_barycentric = true;
  common::SfcBackend sfc_backend = common::SfcBackend::kBox;
  double mass = 3.216;
  double inertia = 0.0136;
  double v_eps = 0.05;
  double v_cap = 0.24;
  Eigen::Vector3d a_max_axis = Eigen::Vector3d(0.056, 0.031, 0.038);
  double weight_scale = 10.0;
  double t_min = 0.5;
  double t_max = 400.0;
};

struct GcopterMincoResult
{
  bool success = false;
  int lbfgs_status = 0;
  std::string status;
  double final_cost = 0.0;
  Eigen::Matrix3Xd opt_inner_pts;  // 3 x (N - 1)
  Eigen::VectorXd opt_seg_times;   // N
  Eigen::MatrixX3d coeffs;         // (6 * N) x 3, ascending local-time powers
  Eigen::VectorXd opt_x;           // [xi (barycentric or 3D fallback per inner waypoint), tau]
};

// Optimize one weight_scale stage of GCOPTER-style MINCO_S3NU via L-BFGS.
// head_pva / tail_pva: 3x3 columns [p, v, a].
// init_inner_pts: 3 x (N - 1), init_seg_times: length N.
// corridors: length N, each M_s x 4 with [ax, ay, az, b] for A*p + b <= 0.
GcopterMincoResult solveGcopterMincoStage(
    const Eigen::Matrix3d& head_pva,
    const Eigen::Matrix3d& tail_pva,
    const Eigen::Matrix3Xd& init_inner_pts,
    const Eigen::VectorXd& init_seg_times,
    const std::vector<PolyhedronH>& corridors,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const GcopterMincoConfig& cfg = GcopterMincoConfig{},
    const Eigen::VectorXd* warm_start_x = nullptr);

}  // namespace sobits_intball2_gnc::guidance::gcopter_minco
