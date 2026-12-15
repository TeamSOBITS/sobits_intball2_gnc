#pragma once

#include <Eigen/Dense>

#include <limits>
#include <string>

namespace sobits_intball2_gnc::guidance::scvx
{

struct ScvxConfig
{
  // Discretization & physical parameters
  int n_intervals = 20;  // N intervals, N+1 knots and N+1 FOH control nodes
  double mass = 3.216;
  double v_cap = 0.24;
  bool is_final = true;
  Eigen::Vector3d v_tail = Eigen::Vector3d::Zero();
  double t_min = 2.0;
  double t_max = 140.0;

  // Dimensionless objective weights
  double w_T = 1.0;
  double w_a = 0.1;
  double w_da = 1.0;
  double w_vtail = 2.0;
  double w_nu = 200.0;
  double w_s = 200.0;

  // Continuous-time obstacle avoidance parameters
  int k_depth = 2;
  int k_static = 2;
  int knn_query = 12;
  double point_spacing_m = 0.15;
  double inflation_depth_m = 0.20;
  double buffer_depth_m = 0.02;
  double inflation_wall_m = 0.15;
  double buffer_wall_m = 0.01;
  double obs_skip_margin_m = 0.50;

  // Hard-box trust region & SCP outer loop
  double rho_p0 = 0.30;
  double rho_p_min = 0.01;
  double rho_p_max = 1.0;
  double rho_t_rel0 = 0.25;
  double rho_t_min = 0.005;
  double rho_t_max = 0.50;
  double rho_grow = 1.5;
  double rho_shrink = 0.5;
  // Classic 3-threshold SCvx rho = delta_J / delta_L trust-region parameters (CT-02)
  double scvx_rho0 = 0.0;
  double scvx_rho1 = 0.25;
  double scvx_rho2 = 0.70;
  double dyn_tol = 1e-4;
  double ctcs_tol = 1e-4;
  double step_tol = 0.015;
  double tau_tol = 0.01;
  int max_iter = 15;
  double total_time_budget_s = 0.085;

  // Inner OSQP options
  double osqp_eps = 2.5e-4;
  int osqp_max_iter = 4000;
  double osqp_time_limit_s = 0.015;
  bool osqp_polish = false;
};

struct ScvxResult
{
  bool success = false;
  bool converged = false;
  int iters = 0;
  int accepted_iters = 0;
  int rejected_iters = 0;
  std::string status;
  Eigen::MatrixXd P;  // (N+1, 3) physical position [m]
  Eigen::MatrixXd V;  // (N+1, 3) physical velocity [m/s]
  Eigen::MatrixXd A;  // (N+1, 3) physical FOH acceleration [m/s^2]
  double T_f = 0.0;
  double dt = 0.0;
  double dyn_defect = std::numeric_limits<double>::infinity();
  double ctcs_violation = std::numeric_limits<double>::infinity();
  double merit = std::numeric_limits<double>::infinity();
  double solve_time_ms = 0.0;
};

// Solve free-final-time FOH-SCvx trajectory optimization problem (Malyuta et al., 2022, DOI 10.1109/MCS.2022.3187542) using
// persistent OSQP workspace with fixed CSC sparsity pattern and hard-box trust regions.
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
    const ScvxConfig& cfg = ScvxConfig{});

}  // namespace sobits_intball2_gnc::guidance::scvx
