#pragma once

#include <Eigen/Dense>
#include <string>
#include <vector>

namespace sobits_intball2_gnc::guidance::corridor_qp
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

struct CorridorQpConfig
{
  Eigen::Vector3d v0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d a0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d v_tail = Eigen::Vector3d::Zero();
  Eigen::Vector3d a_max_axis = Eigen::Vector3d(0.056, 0.031, 0.038);
  double v_cap = 0.24;
  double constraint_dt = 0.5;
  double wrench_dt = 1.0;
  int n_samp = -1;     // <= 0 -> derive from constraint_dt
  int n_w = -1;        // <= 0 -> derive from wrench_dt
  double eps = 1e-5;
  double time_limit_s = 0.30;
  bool polish = false;
  int max_iter = 400000;
};

struct CorridorQpResult
{
  bool success = false;
  std::string status;
  // Flat coefficients shaped (3, n_seg, 6) in row-major order (normalized tau in [0, 1]).
  std::vector<double> coeffs_flat;
};

CorridorQpResult solveCorridorQp(
    const std::vector<Eigen::Vector3d>& waypoints,
    const std::vector<double>& seg_times,
    const std::vector<SegmentCorridor>& corridors,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const CorridorQpConfig& cfg);

struct CorridorQpRetryResult
{
  bool success = false;
  std::string status;
  std::vector<double> coeffs_flat;
  std::vector<double> final_seg_times;
  Eigen::Vector3d final_a0 = Eigen::Vector3d::Zero();
  int n_retries = 0;
};

CorridorQpRetryResult solveCorridorQpWithRetry(
    const std::vector<Eigen::Vector3d>& waypoints,
    const std::vector<double>& seg_times,
    const std::vector<SegmentCorridor>& corridors,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const CorridorQpConfig& cfg,
    int max_retries = 2,
    double time_stretch = 1.5,
    bool decay_a0 = true,
    double a0_decay = 0.5,
    double total_time_budget_s = 0.75);

}  // namespace sobits_intball2_gnc::guidance::corridor_qp
