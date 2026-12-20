#include <gtest/gtest.h>

#include "sobits_intball2_gnc_cpp/guidance/common/backup_trajectory.hpp"
#include "sobits_intball2_gnc_cpp/mapping/esdf_view.hpp"
#include "sobits_intball2_gnc_cpp/mapping/occupancy_grid.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace
{

using sobits_intball2_gnc::guidance::common::BackupTrajectoryConfig;
using sobits_intball2_gnc::guidance::common::BackupTrajectoryResult;
using sobits_intball2_gnc::guidance::common::fitQuinticHermiteStop;
using sobits_intball2_gnc::guidance::common::generateStopTrajectory;
using sobits_intball2_gnc::mapping::DepthLayerParams;
using sobits_intball2_gnc::mapping::EsdfView;
using sobits_intball2_gnc::mapping::OccupancyGrid;

// Build an anisotropic axis-aligned 6-facet force envelope (m x 6) mimicking Int-Ball2:
// strong body X-axis (+/- fx_max), weaker Y/Z axes (+/- fy_max, +/- fz_max).
void makeAnisotropicWrenchEnvelope(
    double fx_max,
    double fy_max,
    double fz_max,
    Eigen::MatrixXd& H,
    Eigen::VectorXd& g)
{
  H = Eigen::MatrixXd::Zero(6, 6);
  g = Eigen::VectorXd(6);
  H(0, 0) = 1.0;   g(0) = fx_max;
  H(1, 0) = -1.0;  g(1) = fx_max;
  H(2, 1) = 1.0;   g(2) = fy_max;
  H(3, 1) = -1.0;  g(3) = fy_max;
  H(4, 2) = 1.0;   g(4) = fz_max;
  H(5, 2) = -1.0;  g(5) = fz_max;
}

// Synthetic planar wall ESDF at x = wall_x: d(p) = |p.x - wall_x|.
struct PlanarWallEsdf
{
  std::vector<float> values;
  EsdfView view;

  PlanarWallEsdf(int nx, int ny, int nz, const Eigen::Vector3d& origin, double res, double wall_x)
  {
    values.resize(static_cast<std::size_t>(nx) * ny * nz);
    view.data = values.data();
    view.nx = nx;
    view.ny = ny;
    view.nz = nz;
    view.origin = origin;
    view.resolution = res;
    for (int ix = 0; ix < nx; ++ix)
    {
      const double x = origin.x() + ix * res;
      const float d = static_cast<float>(std::abs(x - wall_x));
      for (int iy = 0; iy < ny; ++iy)
      {
        for (int iz = 0; iz < nz; ++iz)
        {
          values[view.linearIndex(ix, iy, iz)] = d;
        }
      }
    }
  }
};

// Optical z -> grid +x, optical x -> grid -y, optical y -> grid -z.
Eigen::Matrix3d lookXRotation()
{
  Eigen::Matrix3d r;
  r << 0.0, 0.0, 1.0,
      -1.0, 0.0, 0.0,
       0.0, -1.0, 0.0;
  return r;
}

TEST(BackupTrajectoryTest, QuinticHermiteBoundaryConditionsAndClamp)
{
  const Eigen::Vector3d p0(1.0, -2.0, 0.5);
  const Eigen::Vector3d v0(0.24, -0.10, 0.05);
  const Eigen::Vector3d a0(-0.02, 0.01, -0.015);
  const double T = 2.0;
  const Eigen::Vector3d pf = p0 + 0.4 * v0 * T + 0.05 * a0 * (T * T);

  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  makeAnisotropicWrenchEnvelope(0.20, 0.10, 0.10, H, g);

  const Eigen::Vector4d q_id(0.0, 0.0, 0.0, 1.0);
  const BackupTrajectoryResult res = generateStopTrajectory(
      p0, v0, a0, q_id, /*mass=*/3.0, H, g, /*rho_stop=*/0.88);
  ASSERT_TRUE(res.ok) << res.reason;
  EXPECT_EQ(res.mode, "stop");
  EXPECT_GT(res.duration, 0.0);

  // Check t = 0 boundary conditions.
  const auto s0 = res.evaluate(0.0);
  EXPECT_NEAR((s0.pos - p0).norm(), 0.0, 1e-12);
  EXPECT_NEAR((s0.vel - v0).norm(), 0.0, 1e-12);
  EXPECT_NEAR((s0.acc - a0).norm(), 0.0, 1e-12);

  // Check t = T - eps approaches (pf, 0, 0).
  const auto s_pre_end = res.evaluate(res.duration - 1e-9);
  EXPECT_NEAR((s_pre_end.pos - res.pf).norm(), 0.0, 1e-7);
  EXPECT_NEAR(s_pre_end.vel.norm(), 0.0, 1e-7);
  EXPECT_NEAR(s_pre_end.acc.norm(), 0.0, 1e-7);

  // Check t >= T clamps to (pf, 0, 0, 0).
  const auto s_end = res.evaluate(res.duration);
  EXPECT_NEAR((s_end.pos - res.pf).norm(), 0.0, 1e-12);
  EXPECT_NEAR(s_end.vel.norm(), 0.0, 1e-12);
  EXPECT_NEAR(s_end.acc.norm(), 0.0, 1e-12);
  EXPECT_NEAR(s_end.jerk.norm(), 0.0, 1e-12);

  const auto s_after = res.evaluate(res.duration + 5.0);
  EXPECT_NEAR((s_after.pos - res.pf).norm(), 0.0, 1e-12);
  EXPECT_NEAR(s_after.vel.norm(), 0.0, 1e-12);
  EXPECT_NEAR(s_after.acc.norm(), 0.0, 1e-12);
  EXPECT_NEAR(s_after.jerk.norm(), 0.0, 1e-12);

  // Direct fitQuinticHermiteStop check as well.
  const auto c = fitQuinticHermiteStop(p0, v0, a0, pf, T);
  const Eigen::Vector3d p_at_T =
      c.col(0) + c.col(1) * T + c.col(2) * T * T + c.col(3) * std::pow(T, 3) +
      c.col(4) * std::pow(T, 4) + c.col(5) * std::pow(T, 5);
  const Eigen::Vector3d v_at_T =
      c.col(1) + 2.0 * c.col(2) * T + 3.0 * c.col(3) * T * T +
      4.0 * c.col(4) * std::pow(T, 3) + 5.0 * c.col(5) * std::pow(T, 4);
  const Eigen::Vector3d a_at_T =
      2.0 * c.col(2) + 6.0 * c.col(3) * T + 12.0 * c.col(4) * T * T +
      20.0 * c.col(5) * std::pow(T, 3);
  EXPECT_NEAR((p_at_T - pf).norm(), 0.0, 1e-12);
  EXPECT_NEAR(v_at_T.norm(), 0.0, 1e-12);
  EXPECT_NEAR(a_at_T.norm(), 0.0, 1e-12);
}

TEST(BackupTrajectoryTest, StopRespectsPhysicalWrenchEnvelope)
{
  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  // Tight Y/Z force limits (0.08 N), stronger X force limit (0.20 N).
  makeAnisotropicWrenchEnvelope(0.20, 0.08, 0.08, H, g);

  const double mass = 3.1;
  const double rho_stop = 0.88;
  const Eigen::Vector3d p0(0.0, 0.0, 0.0);
  const Eigen::Vector3d v0(0.0, 0.08, 0.0);  // Moving along weak body Y-axis.
  const Eigen::Vector3d a0 = Eigen::Vector3d::Zero();
  const Eigen::Matrix3d R_id = Eigen::Matrix3d::Identity();

  const BackupTrajectoryResult res = generateStopTrajectory(
      p0, v0, a0, R_id, mass, H, g, rho_stop);
  ASSERT_TRUE(res.ok) << res.reason;
  EXPECT_LE(res.max_wrench_usage, rho_stop + 1e-6);

  // Independently verify along a dense time grid that H_f * (R^T * m * a(t)) <= rho_stop * g.
  const Eigen::Matrix<double, Eigen::Dynamic, 3> H_f = H.leftCols<3>();
  for (int i = 0; i <= 200; ++i)
  {
    const double t = res.duration * static_cast<double>(i) / 200.0;
    const auto st = res.evaluate(t);
    const Eigen::Vector3d f_body = R_id.transpose() * (mass * st.acc);
    const Eigen::VectorXd ratio = (H_f * f_body).cwiseQuotient(g);
    EXPECT_LE(ratio.maxCoeff(), rho_stop + 1e-5);
  }

  // With the same speed along the strong X-axis, stopping should be strictly faster.
  const BackupTrajectoryResult res_x = generateStopTrajectory(
      p0, Eigen::Vector3d(0.08, 0.0, 0.0), a0, R_id, mass, H, g, rho_stop);
  ASSERT_TRUE(res_x.ok) << res_x.reason;
  EXPECT_LT(res_x.duration, res.duration);
}

TEST(BackupTrajectoryTest, StopRespectsStaticEsdfClearanceAndFailsWhenBlocked)
{
  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  makeAnisotropicWrenchEnvelope(0.15, 0.08, 0.08, H, g);

  // Wall at x = 1.0 m; robot at x = 0.4 m moving toward wall at +0.12 m/s.
  PlanarWallEsdf esdf(31, 11, 11, Eigen::Vector3d(0.0, -0.5, -0.5), 0.05, /*wall_x=*/1.0);
  BackupTrajectoryConfig cfg;
  cfg.static_clearance_m = 0.15;

  const BackupTrajectoryResult res_ok = generateStopTrajectory(
      Eigen::Vector3d(0.4, 0.0, 0.0),
      Eigen::Vector3d(0.12, 0.0, 0.0),
      Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()),
      /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      /*grid=*/nullptr, &esdf.view, cfg);
  ASSERT_TRUE(res_ok.ok) << res_ok.reason;
  EXPECT_GE(res_ok.min_static_clearance_m, cfg.static_clearance_m - 1e-6);
  EXPECT_LE(res_ok.pf.x(), 1.0 - cfg.static_clearance_m + 1e-5);

  // Now start very close to the wall (x = 0.80 m, wall at 1.0 m) with high speed (+0.60 m/s)
  // so that stopping before x = 0.85 m is physically impossible within the wrench envelope.
  const BackupTrajectoryResult res_fail = generateStopTrajectory(
      Eigen::Vector3d(0.80, 0.0, 0.0),
      Eigen::Vector3d(0.60, 0.0, 0.0),
      Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()),
      /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      /*grid=*/nullptr, &esdf.view, cfg);
  EXPECT_FALSE(res_fail.ok);
}

TEST(BackupTrajectoryTest, StopRespectsKnownFreeAndRejectsUnknownEntry)
{
  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  makeAnisotropicWrenchEnvelope(0.20, 0.12, 0.12, H, g);

  // Create a depth-enabled OccupancyGrid initialized to UNKNOWN.
  OccupancyGrid grid(/*resolution=*/0.05, /*static_inflation=*/0.15, /*depth_inflation=*/0.22);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.10;
  dp.max_range = 2.0;
  grid.enableDepthLayer(Eigen::Vector3d(-1.0, -1.0, -1.0), Eigen::Vector3d(2.0, 1.0, 1.0), dp);

  // Carve a free corridor from x = -0.2 m to x = 0.55 m using +inf/far-range free rays.
  // Place camera at x = -0.2 looking +X with depth = 0.80 m (hit at x = 0.60 m, free prefix up to ~0.55 m).
  const int width = 32;
  const int height = 32;
  std::vector<float> depth(static_cast<std::size_t>(width * height), 0.80f);
  grid.integrateDepth(depth.data(), width, height, 40.0, 40.0, 16.0, 16.0,
                      lookXRotation(), Eigen::Vector3d(-0.2, 0.0, 0.0), /*stamp_s=*/1.0);

  // Point at (0.10, 0, 0) is Known-Free (depthState == 0); region at x > 0.70 is UNKNOWN (depthState == 1).
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(0.10, 0.0, 0.0)), 0);
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(1.20, 0.0, 0.0)), 1);

  // Moving rapidly into UNKNOWN space with require_known_free = true should either stop short
  // inside Known-Free or fail if wrench is insufficient.
  BackupTrajectoryConfig cfg;
  cfg.require_known_free = true;
  cfg.allow_shorter_brake = false;

  // High speed (+0.50 m/s) from x = 0.30 m: nominal stop overshoots past x = 0.55 m into UNKNOWN/occupied.
  const BackupTrajectoryResult res_blocked = generateStopTrajectory(
      Eigen::Vector3d(0.30, 0.0, 0.0),
      Eigen::Vector3d(0.50, 0.0, 0.0),
      Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()),
      /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, /*esdf=*/nullptr, cfg);
  EXPECT_FALSE(res_blocked.ok);

  // Gentle speed (+0.05 m/s) from x = 0.10 m stays entirely inside Known-Free.
  const BackupTrajectoryResult res_free = generateStopTrajectory(
      Eigen::Vector3d(0.10, 0.0, 0.0),
      Eigen::Vector3d(0.05, 0.0, 0.0),
      Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()),
      /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, /*esdf=*/nullptr, cfg);
  ASSERT_TRUE(res_free.ok) << res_free.reason;
  EXPECT_EQ(grid.depthState(res_free.pf), 0);
}

TEST(BackupTrajectoryTest, Pillar1_C2_StopFeasibleAt024MpsXAxis)
{
  // JAXA physical wrench envelope: f_max_x=0.181 N, f_max_y=0.0996 N, f_max_z=0.137 N, mass=3.216 kg
  Eigen::Matrix<double, 6, 3> H;
  H << 1, 0, 0,
       0, 1, 0,
       0, 0, 1,
      -1, 0, 0,
       0,-1, 0,
       0, 0,-1;
  Eigen::Matrix<double, 6, 1> g;
  g << 0.181, 0.0996, 0.137, 0.181, 0.0996, 0.137;

  BackupTrajectoryConfig cfg;
  EXPECT_DOUBLE_EQ(cfg.t_max_s, 12.0);
  cfg.require_known_free = false;
  cfg.check_inflated_occupancy = false;

  // T_min = (16/9) * 0.24 / (0.181 * 0.88 / 3.216) = 8.615 s <= 12.0 s
  const BackupTrajectoryResult res_ok = generateStopTrajectory(
      Eigen::Vector3d::Zero(), Eigen::Vector3d(0.24, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.216, H, g, /*rho_stop=*/0.88,
      nullptr, nullptr, cfg);
  EXPECT_TRUE(res_ok.ok) << res_ok.reason;
  EXPECT_GT(res_ok.duration, 8.5);
  EXPECT_LE(res_ok.duration, 12.0);

  // Old t_max_s=8.0 s fails wrench_limit_exceeded
  BackupTrajectoryConfig cfg_old = cfg;
  cfg_old.t_max_s = 8.0;
  const BackupTrajectoryResult res_old = generateStopTrajectory(
      Eigen::Vector3d::Zero(), Eigen::Vector3d(0.24, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.216, H, g, /*rho_stop=*/0.88,
      nullptr, nullptr, cfg_old);
  EXPECT_FALSE(res_old.ok);
  EXPECT_EQ(res_old.reason, "wrench_limit_exceeded");
}

TEST(BackupTrajectoryTest, Pillar1_VoxelHalfResSubtractsDynamicClearance)
{
  OccupancyGrid grid(0.05, 0.25);
  grid.enableDepthLayer(Eigen::Vector3d(-1.0, -1.0, -1.0), Eigen::Vector3d(2.0, 1.0, 1.0));
  // Camera at (0, 0, -0.775) looking +Z with z=1.0 m -> hits voxel centered at z=0.225 (cell center (0.025, 0.025, 0.225))
  const Eigen::Matrix3d rot = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d origin(0.0, 0.0, -0.775);
  const float z_val = 1.00f;
  for (int i = 0; i < 6; ++i) {
    grid.integrateDepth(&z_val, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 1.0 + 0.1 * i);
  }
  ASSERT_TRUE(grid.depthOccupied(Eigen::Vector3d(0.0, 0.0, 0.225)));

  Eigen::Matrix<double, 6, 3> H;
  H << 1, 0, 0,  0, 1, 0,  0, 0, 1,  -1, 0, 0,  0,-1, 0,  0, 0,-1;
  Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Constant(0.5);

  BackupTrajectoryConfig cfg;
  cfg.require_known_free = false;
  cfg.check_inflated_occupancy = false;
  cfg.human_clearance_m = 0.215;
  cfg.voxel_half_res_m = 0.0;
  const auto res_no_hr = generateStopTrajectory(
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), 3.0, H, g, 0.88, &grid, nullptr, cfg);
  EXPECT_TRUE(res_no_hr.ok) << res_no_hr.reason;

  // With voxel_half_res_m = 0.025, effective clearance 0.225 - 0.025 = 0.200 < 0.215 -> fails
  cfg.voxel_half_res_m = 0.025;
  const auto res_with_hr = generateStopTrajectory(
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), 3.0, H, g, 0.88, &grid, nullptr, cfg);
  EXPECT_FALSE(res_with_hr.ok);
  EXPECT_EQ(res_with_hr.reason, "dynamic_clearance_violated");
}

TEST(BackupTrajectoryTest, Pillar4a_InitUnknownC1TrapAndOccupiedRejection)
{
  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  makeAnisotropicWrenchEnvelope(0.18, 0.08, 0.08, H, g);

  OccupancyGrid grid(/*resolution=*/0.05, /*static_inflation=*/0.15, /*depth_inflation=*/0.15);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.10;
  dp.max_range = 2.0;
  grid.enableDepthLayer(Eigen::Vector3d(-1.0, -1.0, -1.0), Eigen::Vector3d(2.0, 1.0, 1.0), dp);

  // Unobserved space is UNKNOWN (depthState == 1), not OCCUPIED.
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(0.0, 0.0, 0.0)), 1);
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(0.4, 0.0, 0.0)), 1);
  EXPECT_TRUE(grid.depthOccupiedCellCenters().empty());
  EXPECT_FALSE(grid.inflatedOccupied(Eigen::Vector3d(0.4, 0.0, 0.0)));

  BackupTrajectoryConfig cfg;
  cfg.check_inflated_occupancy = false;
  cfg.human_clearance_m = 0.19;
  cfg.static_clearance_m = 0.14;

  // C1 trap verification: default require_known_free=true rejects UNKNOWN space.
  EXPECT_TRUE(cfg.require_known_free);
  const auto stop_req_known = generateStopTrajectory(
      Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(0.12, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg);
  EXPECT_FALSE(stop_req_known.ok);
  EXPECT_EQ(stop_req_known.reason, "unknown_space_entered");

  // Pillar 4a: explicit require_known_free=false allows pi_stop into UNKNOWN space.
  cfg.require_known_free = false;
  const auto stop_allow_unk = generateStopTrajectory(
      Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(0.12, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg);
  EXPECT_TRUE(stop_allow_unk.ok) << stop_allow_unk.reason;

  // An actual OCCUPIED obstacle along +X is still rejected even when require_known_free=false.
  const int w = 8, h = 8;
  std::vector<float> depth(static_cast<std::size_t>(w * h), 0.25f);
  for (int f = 0; f < 8; ++f) {
    grid.integrateDepth(depth.data(), w, h, 20.0, 20.0, 4.0, 4.0,
                        lookXRotation(), Eigen::Vector3d(0.0, 0.0, 0.0), 1.0 + 0.1 * f);
  }
  ASSERT_FALSE(grid.depthOccupiedCellCenters().empty());
  BackupTrajectoryConfig cfg_occ = cfg;
  cfg_occ.human_clearance_m = 0.0;
  const auto stop_occ = generateStopTrajectory(
      Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(0.25, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg_occ);
  EXPECT_FALSE(stop_occ.ok);
  EXPECT_EQ(stop_occ.reason, "occupancy_collision");
}

TEST(BackupTrajectoryTest, Pillar4a_AllowedStartCellBoundary)
{
  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  makeAnisotropicWrenchEnvelope(0.18, 0.08, 0.08, H, g);

  OccupancyGrid grid(/*resolution=*/0.05, /*static_inflation=*/0.15, /*depth_inflation=*/0.15);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.10;
  dp.max_range = 2.0;
  grid.enableDepthLayer(Eigen::Vector3d(-1.0, -1.0, -1.0), Eigen::Vector3d(2.0, 1.0, 1.0), dp);

  const Eigen::Vector3d p0(0.025, 0.025, 0.025);
  ASSERT_EQ(grid.depthState(p0), 1);

  BackupTrajectoryConfig cfg;
  cfg.check_inflated_occupancy = false;
  cfg.require_known_free = true;
  cfg.human_clearance_m = 0.19;
  cfg.static_clearance_m = 0.14;

  // Staying inside the UNKNOWN start cell is permitted by allowed_start_cell.
  const auto stop_stay_unk = generateStopTrajectory(
      p0, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg);
  EXPECT_TRUE(stop_stay_unk.ok) << stop_stay_unk.reason;

  // Leaving the UNKNOWN start cell into an adjacent UNKNOWN cell is rejected.
  const auto stop_leave_unk = generateStopTrajectory(
      p0, Eigen::Vector3d(0.12, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg);
  EXPECT_FALSE(stop_leave_unk.ok);
  EXPECT_EQ(stop_leave_unk.reason, "unknown_space_entered");
}

TEST(BackupTrajectoryTest, Pillar4b1_UnknownGapToleranceSandwichedOnly)
{
  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  makeAnisotropicWrenchEnvelope(0.20, 0.12, 0.12, H, g);

  OccupancyGrid grid(/*resolution=*/0.05, /*static_inflation=*/0.15, /*depth_inflation=*/0.15);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.10;
  dp.max_range = 2.0;
  grid.enableDepthLayer(Eigen::Vector3d(-1.0, -1.0, -1.0), Eigen::Vector3d(2.0, 1.0, 1.0), dp);

  // Create KNOWN_FREE from x = -0.2 to x = 0.8 via +inf, then manually clear a sphere,
  // or better: clear two disjoint KNOWN_FREE spheres separated by 1 UNKNOWN cell!
  // At res = 0.05 m:
  //   sphere 1 around x = 0.0..0.22 (cells x_idx <= 4)
  //   cell x = 0.25..0.30 (x_idx = 5) remains UNKNOWN
  //   sphere 2 around x = 0.30..0.80 (cells x_idx >= 6)
  grid.clearSphereKnownFree(Eigen::Vector3d(0.10, 0.025, 0.025), 0.14);
  grid.clearSphereKnownFree(Eigen::Vector3d(0.45, 0.025, 0.025), 0.14);
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(0.125, 0.025, 0.025)), 0);
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(0.275, 0.025, 0.025)), 1);
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(0.425, 0.025, 0.025)), 0);

  BackupTrajectoryConfig cfg;
  cfg.check_inflated_occupancy = false;
  cfg.require_known_free = true;
  cfg.allow_unknown_fallback = false;
  cfg.human_clearance_m = 0.19;
  cfg.static_clearance_m = 0.14;
  cfg.allow_shorter_brake = false;

  // GT default (unknown_gap_tolerance_cells = 0) rejects the 1-cell UNKNOWN gap.
  cfg.unknown_gap_tolerance_cells = 0;
  const auto res_gt = generateStopTrajectory(
      Eigen::Vector3d(0.125, 0.025, 0.025), Eigen::Vector3d(0.15, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg);
  EXPECT_FALSE(res_gt.ok);
  EXPECT_EQ(res_gt.reason, "unknown_space_entered");

  // Stereo (unknown_gap_tolerance_cells = 1) tolerates the 1-cell sandwiched UNKNOWN gap.
  cfg.unknown_gap_tolerance_cells = 1;
  const auto res_stereo = generateStopTrajectory(
      Eigen::Vector3d(0.125, 0.025, 0.025), Eigen::Vector3d(0.15, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg);
  EXPECT_TRUE(res_stereo.ok) << res_stereo.reason;

  // If the trajectory ends in UNKNOWN (not sandwiched by KNOWN_FREE after), even N=1 rejects.
  const auto res_end_unk = generateStopTrajectory(
      Eigen::Vector3d(0.45, 0.025, 0.025), Eigen::Vector3d(0.20, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg);
  EXPECT_FALSE(res_end_unk.ok);
  EXPECT_EQ(res_end_unk.reason, "unknown_space_entered");
}

TEST(BackupTrajectoryTest, Pillar4b1_PiStopOccupancyEsdfFallbackOnUnknown)
{
  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  makeAnisotropicWrenchEnvelope(0.20, 0.12, 0.12, H, g);

  OccupancyGrid grid(/*resolution=*/0.05, /*static_inflation=*/0.15, /*depth_inflation=*/0.15);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.10;
  dp.max_range = 2.0;
  grid.enableDepthLayer(Eigen::Vector3d(-1.0, -1.0, -1.0), Eigen::Vector3d(2.0, 1.0, 1.0), dp);

  BackupTrajectoryConfig cfg;
  cfg.check_inflated_occupancy = false;
  cfg.require_known_free = true;
  cfg.allow_unknown_fallback = true;
  cfg.human_clearance_m = 0.19;
  cfg.static_clearance_m = 0.14;

  // With allow_unknown_fallback = true, pi_stop falls back to occupancy/ESDF instead of deadlocking.
  const auto res_fb = generateStopTrajectory(
      Eigen::Vector3d(0.025, 0.025, 0.025), Eigen::Vector3d(0.20, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg);
  EXPECT_TRUE(res_fb.ok) << res_fb.reason;
  EXPECT_EQ(res_fb.reason, "unknown_fallback");

  // Occupancy collision is STILL rejected even with allow_unknown_fallback = true.
  const int w = 8, h = 8;
  std::vector<float> depth(w * h, 0.20f);
  for (int f = 0; f < 8; ++f)
  {
    grid.integrateDepth(depth.data(), w, h, 20.0, 20.0, 4.0, 4.0,
                        lookXRotation(), Eigen::Vector3d(0.0, 0.0, 0.0), 1.0 + 0.1 * f);
  }
  cfg.human_clearance_m = 0.0;
  const auto res_occ = generateStopTrajectory(
      Eigen::Vector3d(0.025, 0.025, 0.025), Eigen::Vector3d(0.25, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg);
  EXPECT_FALSE(res_occ.ok);
  EXPECT_EQ(res_occ.reason, "occupancy_collision");
}

TEST(BackupTrajectoryTest, Major5_TwoCellUnknownGapRejectedUnderCoarseSampling)
{
  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  makeAnisotropicWrenchEnvelope(0.20, 0.12, 0.12, H, g);

  OccupancyGrid grid(/*resolution=*/0.05, /*static_inflation=*/0.15, /*depth_inflation=*/0.15);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.10;
  dp.max_range = 2.0;
  grid.enableDepthLayer(Eigen::Vector3d(-1.0, -1.0, -1.0), Eigen::Vector3d(2.0, 1.0, 1.0), dp);

  // Two KNOWN_FREE spheres separated by a 2-cell (0.10 m) UNKNOWN gap:
  // sphere 1 covers x <= 0.18 (cells x <= 3),
  // cells x = 0.20..0.25 (x_idx=4) and x = 0.25..0.30 (x_idx=5) are UNKNOWN,
  // sphere 2 covers x >= 0.30 (cells x >= 6).
  grid.clearSphereKnownFree(Eigen::Vector3d(0.05, 0.025, 0.025), 0.13);
  grid.clearSphereKnownFree(Eigen::Vector3d(0.45, 0.025, 0.025), 0.14);
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(0.125, 0.025, 0.025)), 0);
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(0.225, 0.025, 0.025)), 1);
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(0.275, 0.025, 0.025)), 1);
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(0.425, 0.025, 0.025)), 0);

  BackupTrajectoryConfig cfg;
  cfg.check_inflated_occupancy = false;
  cfg.require_known_free = true;
  cfg.unknown_gap_tolerance_cells = 1;
  cfg.allow_unknown_fallback = false;
  cfg.allow_shorter_brake = false;
  cfg.human_clearance_m = 0.19;
  cfg.static_clearance_m = 0.14;
  // Use a very coarse sample_dt_s (0.5 s -> ~0.12 m step > 0.10 m 2-cell gap) so sample points
  // alone would jump over the 2-cell UNKNOWN gap without segment subdivision.
  cfg.sample_dt_s = 0.50;

  const auto res = generateStopTrajectory(
      Eigen::Vector3d(0.125, 0.025, 0.025), Eigen::Vector3d(0.25, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg);
  EXPECT_FALSE(res.ok);
  EXPECT_EQ(res.reason, "unknown_space_entered");
}

TEST(BackupTrajectoryTest, Minor4_FallbackSkipsWhenOccupancyCollisionSeenAcrossDurations)
{
  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  makeAnisotropicWrenchEnvelope(0.20, 0.12, 0.12, H, g);

  OccupancyGrid grid(/*resolution=*/0.05, /*static_inflation=*/0.15, /*depth_inflation=*/0.15);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.10;
  dp.max_range = 2.0;
  grid.enableDepthLayer(Eigen::Vector3d(-1.0, -1.0, -1.0), Eigen::Vector3d(2.0, 1.0, 1.0), dp);

  // Occupy a single cell at x=0.325 (short duration stops in it -> occupancy_collision,
  // while longer duration could reach UNKNOWN beyond it -> unknown_space_entered).
  const int w = 5, h = 5;
  std::vector<float> depth(w * h, 0.30f);
  for (int f = 0; f < 8; ++f)
  {
    grid.integrateDepth(depth.data(), w, h, 20.0, 20.0, 2.0, 2.0,
                        lookXRotation(), Eigen::Vector3d(0.025, 0.025, 0.025), 1.0 + 0.1 * f);
  }
  ASSERT_EQ(grid.depthState(Eigen::Vector3d(0.325, 0.025, 0.025)), 2);

  BackupTrajectoryConfig cfg;
  cfg.check_inflated_occupancy = false;
  cfg.require_known_free = true;
  cfg.allow_unknown_fallback = true;
  cfg.allow_shorter_brake = false;
  cfg.human_clearance_m = 0.0;
  cfg.static_clearance_m = 0.14;

  const auto res = generateStopTrajectory(
      Eigen::Vector3d(0.025, 0.025, 0.025), Eigen::Vector3d(0.25, 0.0, 0.0), Eigen::Vector3d::Zero(),
      Eigen::Matrix3d(Eigen::Matrix3d::Identity()), /*mass=*/3.0, H, g, /*rho_stop=*/0.88,
      &grid, nullptr, cfg);
  EXPECT_FALSE(res.ok);
  EXPECT_NE(res.reason, "unknown_fallback");
}

}  // namespace
