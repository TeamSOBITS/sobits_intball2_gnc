#pragma once

#include "sobits_intball2_gnc_cpp/guidance/common/osqp_helper.hpp"

#include <Eigen/Dense>

#include <limits>
#include <string>
#include <vector>

namespace sobits_intball2_gnc::guidance::scp_gusto
{

struct ScpSubproblemConfig
{
  Eigen::Vector3d start = Eigen::Vector3d::Zero();
  Eigen::Vector3d target = Eigen::Vector3d::Zero();
  Eigen::Vector3d v0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d a_max_axis = Eigen::Vector3d(0.056, 0.031, 0.038);
  int n_knots = 20;
  int n_constr = 4;
  double dt = 0.5;
  double v_cap = 0.24;
  bool is_final = false;
  double rate_w = 5.0;
  double penalty_w = 1000.0;
  double eps = 1e-6;
  int max_iter = 20000;
  double time_limit_s = 0.25;
  bool polish = false;
};

struct ScpOuterLoopConfig
{
  int k_depth = 2;
  int k_static = 2;
  int knn_query = 12;
  double point_spacing_m = 0.15;
  double inflation_depth_m = 0.20;
  double buffer_depth_m = 0.02;
  double inflation_wall_m = 0.15;
  double buffer_wall_m = 0.01;
  double rho0 = 0.25;
  double rho_min = 0.008;
  double rho_max = 0.6;
  double rho_grow = 1.5;
  double rho_shrink = 0.5;
  double step_tol = 0.015;
  double viol_tol = 1e-9;
  double merit_eps = 1e-12;
  int max_iter = 15;
  // GuSTO (Bonalli et al., 2019) relative approximation error thresholds & omega escalation
  double gusto_rho_good = 0.1;
  double gusto_rho_accept = 0.9;
  double omega_grow = 2.0;
  double omega_max = 1e5;
};

struct ScpSubproblemResult
{
  bool success = false;
  std::string status;
  Eigen::MatrixXd X;  // (n_knots + 1, 3)
  Eigen::MatrixXd V;  // (n_knots + 1, 3)
  Eigen::MatrixXd A;  // (n_knots, 3)
};

struct ScpTrajectoryResult
{
  bool success = false;
  bool converged = false;
  int iters = 0;
  std::string status;
  double merit = std::numeric_limits<double>::infinity();
  double violation = std::numeric_limits<double>::infinity();
  Eigen::MatrixXd X;
  Eigen::MatrixXd V;
  Eigen::MatrixXd A;
};

// Persistent OSQP workspace for GuSTO SCP subproblems and full outer loop.
class ScpSubproblemSolver
{
public:
  ScpSubproblemSolver(const ScpSubproblemConfig& cfg,
                      const Eigen::MatrixXd& H_world,
                      const Eigen::VectorXd& h_env);
  ~ScpSubproblemSolver() = default;

  ScpSubproblemSolver(const ScpSubproblemSolver&) = delete;
  ScpSubproblemSolver& operator=(const ScpSubproblemSolver&) = delete;

  ScpSubproblemResult solve(const Eigen::MatrixXd& ref,
                            double rho,
                            const Eigen::MatrixXd& G_all,
                            const Eigen::VectorXd& H_all,
                            double penalty_weight = -1.0);

  // Full GuSTO SCP outer loop (nearest-point linearization + trust-region merit loop) in C++.
  ScpTrajectoryResult solveTrajectory(
      const Eigen::MatrixXd& ref_init,
      const Eigen::MatrixXd& depth_pts,
      const Eigen::MatrixXd& static_pts,
      double resolution,
      const ScpOuterLoopConfig& loop_cfg = ScpOuterLoopConfig{});

private:
  ScpSubproblemConfig cfg_;
  int n_vars_ = 0;
  int n_rows_ = 0;
  int row_trust_start_ = 0;
  int row_obs_start_ = 0;

  std::vector<c_int> obs_ax_indices_;
  std::vector<c_int> obs_s_indices_;
  common::OsqpWorkspace workspace_;
};

}  // namespace sobits_intball2_gnc::guidance::scp_gusto
