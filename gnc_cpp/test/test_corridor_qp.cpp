#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "sobits_intball2_gnc_cpp/guidance/corridor_qp/corridor_qp_solver.hpp"

namespace
{

using sobits_intball2_gnc::guidance::corridor_qp::CorridorQpConfig;
using sobits_intball2_gnc::guidance::corridor_qp::HalfSpace;
using sobits_intball2_gnc::guidance::corridor_qp::SegmentCorridor;
using sobits_intball2_gnc::guidance::corridor_qp::solveCorridorQp;
using sobits_intball2_gnc::guidance::corridor_qp::solveCorridorQpWithRetry;

double evalPoly(const std::vector<double>& coeffs_flat, int n_seg, int ax, int s, double tau,
                int deriv)
{
  const std::size_t base = static_cast<std::size_t>((ax * n_seg + s) * 6);
  double val = 0.0;
  for (int k = deriv; k < 6; ++k)
  {
    double c = 1.0;
    for (int m = 0; m < deriv; ++m) c *= static_cast<double>(k - m);
    val += coeffs_flat[base + static_cast<std::size_t>(k)] * c * std::pow(tau, k - deriv);
  }
  return val;
}

TEST(CorridorQpSolver, SolvesTwoSegmentCorridorWithWrenchAndHalfSpace)
{
  const std::vector<Eigen::Vector3d> waypoints = {
      Eigen::Vector3d(0.0, 0.0, 0.0),
      Eigen::Vector3d(0.5, 0.2, 0.1),
      Eigen::Vector3d(1.0, 0.0, 0.2),
  };
  const std::vector<double> seg_times = {6.0, 6.0};
  std::vector<SegmentCorridor> corridors(2);
  corridors[0].lo = Eigen::Vector3d(-0.2, -0.5, -0.5);
  corridors[0].hi = Eigen::Vector3d(0.8, 0.6, 0.6);
  corridors[0].planes.push_back(HalfSpace{Eigen::Vector3d(0.0, -0.3, 0.0), Eigen::Vector3d(0.0, 1.0, 0.0)});
  corridors[1].lo = Eigen::Vector3d(0.2, -0.5, -0.5);
  corridors[1].hi = Eigen::Vector3d(1.3, 0.6, 0.6);

  Eigen::MatrixXd H(6, 3);
  H << 1, 0, 0,
      -1, 0, 0,
       0, 1, 0,
       0, -1, 0,
       0, 0, 1,
       0, 0, -1;
  Eigen::VectorXd h(6);
  h << 0.05, 0.05, 0.03, 0.03, 0.035, 0.035;

  CorridorQpConfig cfg;
  cfg.v0 = Eigen::Vector3d(0.05, 0.0, 0.0);
  cfg.a0 = Eigen::Vector3d::Zero();
  cfg.v_tail = Eigen::Vector3d::Zero();
  cfg.v_cap = 0.20;
  cfg.a_max_axis = Eigen::Vector3d(0.05, 0.03, 0.035);

  const auto res = solveCorridorQp(waypoints, seg_times, corridors, H, h, cfg);
  ASSERT_TRUE(res.success) << "status=" << res.status;
  ASSERT_EQ(res.coeffs_flat.size(), static_cast<std::size_t>(3 * 2 * 6));

  for (int ax = 0; ax < 3; ++ax)
  {
    EXPECT_NEAR(evalPoly(res.coeffs_flat, 2, ax, 0, 0.0, 0), waypoints[0][ax], 1e-3);
    EXPECT_NEAR(evalPoly(res.coeffs_flat, 2, ax, 0, 1.0, 0), waypoints[1][ax], 1e-3);
    EXPECT_NEAR(evalPoly(res.coeffs_flat, 2, ax, 1, 1.0, 0), waypoints[2][ax], 1e-3);
    EXPECT_NEAR(evalPoly(res.coeffs_flat, 2, ax, 0, 0.0, 1) / seg_times[0], cfg.v0[ax], 1e-3);
    EXPECT_NEAR(evalPoly(res.coeffs_flat, 2, ax, 1, 1.0, 1) / seg_times[1], cfg.v_tail[ax], 1e-3);
  }
}

TEST(CorridorQpSolver, RetryStretchesTimeAndSucceeds)
{
  const std::vector<Eigen::Vector3d> waypoints = {
      Eigen::Vector3d(0.0, 0.0, 0.0),
      Eigen::Vector3d(1.0, 0.0, 0.0),
  };
  // Deliberately too short for v_cap=0.15 and a_max=0.04
  const std::vector<double> seg_times = {2.0};
  std::vector<SegmentCorridor> corridors(1);
  corridors[0].lo = Eigen::Vector3d(-0.5, -0.5, -0.5);
  corridors[0].hi = Eigen::Vector3d(1.5, 0.5, 0.5);

  CorridorQpConfig cfg;
  cfg.v_cap = 0.15;
  cfg.a_max_axis = Eigen::Vector3d(0.04, 0.03, 0.03);

  const auto res = solveCorridorQpWithRetry(
      waypoints, seg_times, corridors, Eigen::MatrixXd(0, 3), Eigen::VectorXd(0),
      cfg, /*max_retries=*/4, /*time_stretch=*/1.8, /*decay_a0=*/true, /*a0_decay=*/0.5,
      /*total_time_budget_s=*/2.0);
  ASSERT_TRUE(res.success) << "status=" << res.status;
  EXPECT_GT(res.n_retries, 0);
  EXPECT_GT(res.final_seg_times[0], seg_times[0]);
}

TEST(CorridorQpSolver, RejectsInvalidInputs)
{
  const std::vector<Eigen::Vector3d> wps = {Eigen::Vector3d::Zero(), Eigen::Vector3d(1.0, 0.0, 0.0)};
  std::vector<SegmentCorridor> cors(1);
  cors[0].lo = Eigen::Vector3d(-1.0, -1.0, -1.0);
  cors[0].hi = Eigen::Vector3d(2.0, 1.0, 1.0);
  CorridorQpConfig cfg;
  Eigen::MatrixXd empty_H(0, 3);
  Eigen::VectorXd empty_h(0);

  // Empty corridors / seg_times
  EXPECT_THROW(solveCorridorQp({}, {}, {}, empty_H, empty_h, cfg), std::invalid_argument);
  // Non-positive segment time
  EXPECT_THROW(solveCorridorQp(wps, {0.0}, cors, empty_H, empty_h, cfg), std::invalid_argument);
  EXPECT_THROW(solveCorridorQp(wps, {-1.0}, cors, empty_H, empty_h, cfg), std::invalid_argument);
  // NaN waypoint
  std::vector<Eigen::Vector3d> nan_wps = wps;
  nan_wps[0].x() = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(solveCorridorQp(nan_wps, {5.0}, cors, empty_H, empty_h, cfg), std::invalid_argument);
  // Inverted corridor bounds
  auto bad_cors = cors;
  bad_cors[0].lo.x() = 3.0;
  EXPECT_THROW(solveCorridorQp(wps, {5.0}, bad_cors, empty_H, empty_h, cfg), std::invalid_argument);
  // Non-positive constraint_dt
  CorridorQpConfig bad_cfg = cfg;
  bad_cfg.constraint_dt = 0.0;
  EXPECT_THROW(solveCorridorQp(wps, {5.0}, cors, empty_H, empty_h, bad_cfg), std::invalid_argument);
  // Invalid retry parameter
  EXPECT_THROW(
      solveCorridorQpWithRetry(wps, {5.0}, cors, empty_H, empty_h, cfg, 2, 0.0, true, 0.5, 1.0),
      std::invalid_argument);
}

}  // namespace
