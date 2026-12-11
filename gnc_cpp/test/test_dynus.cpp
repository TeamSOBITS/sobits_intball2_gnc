#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "sobits_intball2_gnc_cpp/guidance/dynus/dynus_solver.hpp"

namespace dyn = sobits_intball2_gnc::guidance::dynus;

namespace
{

Eigen::MatrixXd makeAxisWrenchH()
{
  Eigen::MatrixXd H(6, 3);
  H << 1.0, 0.0, 0.0,
      -1.0, 0.0, 0.0,
       0.0, 1.0, 0.0,
       0.0, -1.0, 0.0,
       0.0, 0.0, 1.0,
       0.0, 0.0, -1.0;
  return H;
}

Eigen::VectorXd makeAxisWrenchh(double scale = 0.70)
{
  Eigen::VectorXd h(6);
  h << 0.181, 0.181, 0.0996, 0.0996, 0.122, 0.122;
  return h * scale;
}

}  // namespace

TEST(DynusSolverTest, BezierToMinvoMatrixRowSumsAndInvertibility)
{
  const Eigen::Matrix4d M = dyn::bezierToMinvoMatrix();
  EXPECT_TRUE(M.allFinite());
  EXPECT_GT(std::abs(M.determinant()), 1e-3);
  for (int r = 0; r < 4; ++r)
  {
    EXPECT_NEAR(M.row(r).sum(), 1.0, 1e-12);
  }
}

TEST(DynusSolverTest, SolveTrajCorridorWrenchAndContinuity)
{
  const std::vector<Eigen::Vector3d> waypoints = {
      Eigen::Vector3d(0.0, 0.0, 0.0),
      Eigen::Vector3d(0.5, 0.05, 0.0),
      Eigen::Vector3d(1.0, 0.0, 0.05),
      Eigen::Vector3d(1.5, 0.0, 0.0),
  };
  const std::vector<double> base_times = {4.0, 4.0, 4.0};
  std::vector<dyn::SegmentCorridor> corridors(3);
  for (int i = 0; i < 3; ++i)
  {
    corridors[i].lo = waypoints[i].cwiseMin(waypoints[i + 1]) - Eigen::Vector3d(0.3, 0.4, 0.4);
    corridors[i].hi = waypoints[i].cwiseMax(waypoints[i + 1]) + Eigen::Vector3d(0.3, 0.4, 0.4);
    if (i == 1)
    {
      corridors[i].planes.push_back(
          dyn::HalfSpace{Eigen::Vector3d(0.75, -0.25, 0.0), Eigen::Vector3d(0.0, 1.0, 0.0)});
    }
  }

  dyn::DynusTrajConfig cfg;
  cfg.v0 = Eigen::Vector3d(0.05, 0.0, 0.0);
  cfg.a0 = Eigen::Vector3d(0.0, 0.0, 0.0);
  cfg.v_goal = Eigen::Vector3d::Zero();
  cfg.v_max = 0.20;
  cfg.w_goal_pos = 500.0;
  cfg.w_goal_vel = 2000.0;

  const auto res = dyn::solveDynusTraj(
      waypoints, base_times, corridors, makeAxisWrenchH(), makeAxisWrenchh(), cfg);
  ASSERT_TRUE(res.success) << "status=" << res.status;
  ASSERT_EQ(res.seg_times.size(), 3U);
  ASSERT_EQ(res.bezier_cps_flat.size(), 3U * 12U);
  ASSERT_EQ(res.minvo_cps_flat.size(), 3U * 12U);

  auto cp = [&](int seg, int k) -> Eigen::Vector3d {
    const std::size_t idx = static_cast<std::size_t>((seg * 4 + k) * 3);
    return Eigen::Vector3d(res.bezier_cps_flat[idx],
                           res.bezier_cps_flat[idx + 1],
                           res.bezier_cps_flat[idx + 2]);
  };

  // Start position and velocity match.
  EXPECT_NEAR((cp(0, 0) - waypoints.front()).norm(), 0.0, 1e-3);
  const Eigen::Vector3d v_start = (3.0 / res.seg_times[0]) * (cp(0, 1) - cp(0, 0));
  EXPECT_NEAR((v_start - cfg.v0).norm(), 0.0, 1e-3);

  // C^0 and C^1 continuity across segments.
  for (int i = 0; i < 2; ++i)
  {
    EXPECT_NEAR((cp(i, 3) - cp(i + 1, 0)).norm(), 0.0, 1e-3);
    const Eigen::Vector3d v_end_i = (3.0 / res.seg_times[i]) * (cp(i, 3) - cp(i, 2));
    const Eigen::Vector3d v_beg_n = (3.0 / res.seg_times[i + 1]) * (cp(i + 1, 1) - cp(i + 1, 0));
    EXPECT_NEAR((v_end_i - v_beg_n).norm(), 0.0, 1e-3);
  }

  // MINVO control points lie inside corridors.
  for (int i = 0; i < 3; ++i)
  {
    for (int k = 0; k < 4; ++k)
    {
      const std::size_t idx = static_cast<std::size_t>((i * 4 + k) * 3);
      const Eigen::Vector3d q(res.minvo_cps_flat[idx],
                              res.minvo_cps_flat[idx + 1],
                              res.minvo_cps_flat[idx + 2]);
      for (int d = 0; d < 3; ++d)
      {
        EXPECT_GE(q[d], corridors[i].lo[d] - 3e-3);
        EXPECT_LE(q[d], corridors[i].hi[d] + 3e-3);
      }
      for (const auto& pl : corridors[i].planes)
      {
        EXPECT_GE(pl.normal.dot(q - pl.point), -3e-3);
      }
    }
  }
}

TEST(DynusSolverTest, SolveSafeClosedFormNominalAndContingency)
{
  dyn::DynusSafeConfig cfg;
  cfg.v_max = 0.20;
  cfg.clearance_m = 0.25;
  cfg.min_stop_dist_m = 0.80;
  cfg.contingency_offset_m = 0.35;

  const Eigen::Vector3d p0(0.0, 0.0, 0.0);
  const Eigen::Vector3d v0(0.05, 0.0, 0.0);
  const Eigen::Vector3d a0(0.0, 0.0, 0.0);
  const Eigen::Vector3d heading(1.0, 0.0, 0.0);

  // Free space -> nominal straight braking (candidate 0).
  const auto nominal = dyn::solveDynusSafeClosedForm(
      p0, v0, a0, heading, makeAxisWrenchH(), makeAxisWrenchh(), Eigen::MatrixXd(0, 3), cfg);
  ASSERT_TRUE(nominal.success);
  EXPECT_TRUE(nominal.collision_free);
  EXPECT_FALSE(nominal.is_contingency);
  EXPECT_EQ(nominal.candidate_idx, 0);
  EXPECT_GT(nominal.T_stop, 0.0);
  ASSERT_EQ(nominal.seg_times.size(), 3U);
  ASSERT_EQ(nominal.bezier_cps_flat.size(), 36U);

  // Obstacle directly on nominal stop path -> selects lateral contingency candidate.
  Eigen::MatrixXd obs(1, 3);
  obs << nominal.stop_pos.x(), nominal.stop_pos.y(), nominal.stop_pos.z();
  const auto cont = dyn::solveDynusSafeClosedForm(
      p0, v0, a0, heading, makeAxisWrenchH(), makeAxisWrenchh(), obs, cfg);
  ASSERT_TRUE(cont.success);
  EXPECT_TRUE(cont.collision_free);
  EXPECT_TRUE(cont.is_contingency);
  EXPECT_GT(cont.candidate_idx, 0);
  EXPECT_GE(cont.min_clearance_m, cfg.clearance_m - 1e-6);
}

TEST(DynusSolverTest, SolveYawFaceTravelAndLookAt)
{
  const int K = 21;
  std::vector<double> times(K);
  Eigen::MatrixXd pos(K, 3);
  Eigen::MatrixXd vel(K, 3);
  for (int k = 0; k < K; ++k)
  {
    const double t = 0.25 * k;
    times[k] = t;
    pos.row(k) = Eigen::Vector3d(0.1 * t, 0.02 * t, 0.0);
    vel.row(k) = Eigen::Vector3d(0.1, 0.02, 0.0);
  }
  Eigen::MatrixXd dyn_obs(1, 3);
  dyn_obs << 0.8, 0.4, 0.0;

  dyn::DynusYawConfig cfg_ft;
  cfg_ft.mode = "face_travel";
  cfg_ft.w_max = 0.18;
  const auto res_ft = dyn::solveDynusYaw(times, pos, vel, 0.0, dyn_obs, cfg_ft);
  ASSERT_TRUE(res_ft.success) << "status=" << res_ft.status;
  ASSERT_EQ(res_ft.yaw_samples.size(), static_cast<std::size_t>(K));
  ASSERT_EQ(res_ft.yaw_rate_samples.size(), static_cast<std::size_t>(K));
  EXPECT_NEAR(res_ft.yaw_samples.front(), 0.0, 1e-3);
  for (double w : res_ft.yaw_rate_samples)
  {
    EXPECT_LE(std::abs(w), cfg_ft.w_max + 2e-3);
  }

  dyn::DynusYawConfig cfg_la;
  cfg_la.mode = "look_at";
  cfg_la.look_at_target = Eigen::Vector3d(1.0, 1.0, 0.0);
  cfg_la.w_max = 0.18;
  const auto res_la = dyn::solveDynusYaw(times, pos, vel, 0.0, Eigen::MatrixXd(0, 3), cfg_la);
  ASSERT_TRUE(res_la.success) << "status=" << res_la.status;
  EXPECT_GT(res_la.yaw_samples.back(), res_la.yaw_samples.front());
  for (double w : res_la.yaw_rate_samples)
  {
    EXPECT_LE(std::abs(w), cfg_la.w_max + 2e-3);
  }
}

TEST(DynusSolverTest, RejectsInvalidInputs)
{
  const std::vector<Eigen::Vector3d> wps = {Eigen::Vector3d::Zero(), Eigen::Vector3d(1.0, 0.0, 0.0)};
  const std::vector<dyn::SegmentCorridor> cors(1);
  dyn::DynusTrajConfig cfg;
  EXPECT_THROW(
      dyn::solveDynusTraj(wps, {0.0}, cors, Eigen::MatrixXd(0, 3), Eigen::VectorXd(0), cfg),
      std::invalid_argument);
  EXPECT_THROW(
      dyn::solveDynusTraj(
          {Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0),
           Eigen::Vector3d(1.0, 0.0, 0.0)},
          {2.0}, cors, Eigen::MatrixXd(0, 3), Eigen::VectorXd(0), cfg),
      std::invalid_argument);

  dyn::DynusYawConfig ycfg;
  ycfg.mode = "invalid_mode";
  EXPECT_THROW(
      dyn::solveDynusYaw({0.0, 1.0}, Eigen::MatrixXd::Zero(2, 3), Eigen::MatrixXd::Zero(2, 3),
                         0.0, Eigen::MatrixXd(0, 3), ycfg),
      std::invalid_argument);
}
