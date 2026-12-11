#pragma once

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sobits_intball2_gnc::guidance::dial_mpc
{

struct EsdfView
{
  const float* data = nullptr;
  int nx = 0;
  int ny = 0;
  int nz = 0;
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  double resolution = 0.05;

  bool valid() const noexcept
  {
    return data != nullptr && nx > 0 && ny > 0 && nz > 0 &&
           std::isfinite(resolution) && resolution > 0.0 &&
           std::isfinite(1.0 / resolution) && origin.allFinite();
  }
};

struct DialMpcConfig
{
  int horizon = 25;
  int h_node = 6;
  double dt = 0.30;
  double mass = 3.216;
  Eigen::Vector3d a_max_axis = Eigen::Vector3d(0.056, 0.031, 0.038);
  double v_max = 0.15;

  int n_sample = 512;
  int n_diffuse = 4;
  double beta1 = 0.5;
  double beta2 = 0.9;
  double sigma_scale = 0.65;
  double temp_sample = 0.05;

  double w_pos = 12.0;
  double w_vel = 6.0;
  double w_term_pos = 30.0;
  double w_term_vel = 15.0;
  double w_vmax = 80.0;
  double w_acc = 4.0;
  double w_da = 25.0;

  double esdf_safe_dist = 0.30;
  double esdf_hard_dist = 0.175;
  double obs_safe_dist = 0.38;
  double obs_hard_dist = 0.22;
  double w_obs_soft = 400.0;
  double w_obs_hard = 5000.0;

  std::uint32_t seed = 42;
  std::uint32_t solve_idx = 0;
};

struct DialMpcResult
{
  Eigen::MatrixXd u_knots;   // (h_node + 1, 3) dimensionless knots in [-1, 1]
  Eigen::MatrixXd a_seq;     // (horizon, 3) envelope-projected world accel [m/s^2]
  Eigen::MatrixXd p_seq;     // (horizon + 1, 3) predicted world positions [m]
  Eigen::MatrixXd v_seq;     // (horizon + 1, 3) predicted world velocities [m/s]
  double cost = 0.0;
  bool collided = false;
  bool used_best_sample = false;
  double min_esdf = 0.0;
  double min_obs_dist = 0.0;
  int n_colliding_final = 0;
};

// Radial projection of world acceleration a so that wrench_H_world * (mass * a) <= wrench_h.
Eigen::Vector3d projectAccelToEnvelope(const Eigen::Vector3d& a,
                                       double mass,
                                       const Eigen::MatrixXd& wrench_H_world,
                                       const Eigen::VectorXd& wrench_h);

// Trilinear ESDF query on a 3D float grid with boundary clamping.
double queryEsdfTrilinear(const EsdfView& esdf, const Eigen::Vector3d& p);

// Main DIAL-MPC solver (C++17, Eigen3-only, fully deterministic).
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
                           const DialMpcConfig& cfg);

}  // namespace sobits_intball2_gnc::guidance::dial_mpc
