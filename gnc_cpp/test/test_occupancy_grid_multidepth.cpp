#include <gtest/gtest.h>

#include "sobits_intball2_gnc_cpp/mapping/esdf_view.hpp"
#include "sobits_intball2_gnc_cpp/mapping/occupancy_grid.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace
{

using sobits_intball2_gnc::mapping::DepthLayerParams;
using sobits_intball2_gnc::mapping::DepthSourceModel;
using sobits_intball2_gnc::mapping::DepthSourceProfile;
using sobits_intball2_gnc::mapping::EsdfView;
using sobits_intball2_gnc::mapping::OccupancyGrid;
using sobits_intball2_gnc::mapping::WallGateConfig;

// Optical z -> grid +x, optical x -> grid -y, optical y -> grid -z.
Eigen::Matrix3d lookXRotation()
{
  Eigen::Matrix3d r;
  r << 0.0, 0.0, 1.0,
      -1.0, 0.0, 0.0,
       0.0, -1.0, 0.0;
  return r;
}

TEST(OccupancyGridMultiDepth, LastSeenMsMonotonicUnderOutOfOrderStamps)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.10);
  DepthLayerParams params;
  params.init_unknown = true;
  params.depth_ttl_s = 1.0;
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.0, 1.0), params);

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.525, 0.525, 0.525);
  const Eigen::Vector3d p_obs(2.025, 0.525, 0.525);
  const float z_obs = 1.5f;

  // Occupy cell with hits up to t = 5.00 s.
  for (int i = 0; i < 6; ++i)
  {
    grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 4.50 + 0.10 * i);
  }
  ASSERT_TRUE(grid.depthOccupied(p_obs));

  // Late async frame from another camera arrives with an older stamp t = 3.00 s.
  // lastSeenMs_ MUST stay at 5.00 s (never rewind to 3.00 s).
  grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 3.00, /*allow_free_clear=*/false);

  // At t = 5.80 s (0.80 s after 5.00 s <= 1.0 s TTL, whereas 5.80 - 3.00 = 2.80 s > TTL),
  // cell must remain OCCUPIED because lastSeenMs_ did not rewind.
  const float z_inf = std::numeric_limits<float>::infinity();
  const Eigen::Vector3d origin_away(0.525, 0.825, 0.525);
  const auto s_keep = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_away, 5.80);
  EXPECT_EQ(s_keep.cells_expired, 0);
  EXPECT_TRUE(grid.depthOccupied(p_obs));

  // At t = 6.10 s (1.10 s after 5.00 s > 1.0 s TTL), cell expires cleanly to UNKNOWN.
  const auto s_exp = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_away, 6.10);
  EXPECT_GT(s_exp.cells_expired, 0);
  EXPECT_FALSE(grid.depthOccupied(p_obs));
  EXPECT_EQ(grid.depthState(p_obs), 1);
}

TEST(OccupancyGridMultiDepth, AllowFreeClearFalsePreservesOccupiedCellsAgainstBehindHitsAndInf)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.0);
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.0, 1.0));

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.525, 0.525, 0.525);
  const Eigen::Vector3d p_near(1.525, 0.525, 0.525);
  const Eigen::Vector3d p_far(2.525, 0.525, 0.525);

  // Primary camera occupies p_near (z = 1.0 m).
  const float z_near = 1.0f;
  for (int i = 0; i < 8; ++i)
  {
    grid.integrateDepth(&z_near, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 1.0 + 0.05 * i);
  }
  ASSERT_TRUE(grid.depthOccupied(p_near));
  const float near_log_before = grid.depthLogOdds(p_near);

  // Extra camera with allow_free_clear=false sees a hit behind p_near (z = 2.0 m) ->
  // must NOT clear p_near, and MUST mark p_far.
  const float z_far = 2.0f;
  for (int i = 0; i < 8; ++i)
  {
    grid.integrateDepth(&z_far, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 2.0 + 0.05 * i,
                        /*allow_free_clear=*/false);
  }
  EXPECT_TRUE(grid.depthOccupied(p_near));
  EXPECT_FLOAT_EQ(grid.depthLogOdds(p_near), near_log_before);
  EXPECT_TRUE(grid.depthOccupied(p_far));

  // Extra camera with allow_free_clear=false sees +inf -> must NOT clear p_near or p_far.
  const float z_inf = std::numeric_limits<float>::infinity();
  for (int i = 0; i < 8; ++i)
  {
    const auto stats = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 3.0 + 0.05 * i,
                                           /*allow_free_clear=*/false);
    EXPECT_EQ(stats.cells_updated, 0);
  }
  EXPECT_TRUE(grid.depthOccupied(p_near));
  EXPECT_FLOAT_EQ(grid.depthLogOdds(p_near), near_log_before);
  EXPECT_TRUE(grid.depthOccupied(p_far));
}

TEST(OccupancyGridMultiDepth, AllowFreeClearFalseMarksNewHitsAndRespectsWallGate)
{
  const double res = 0.1;
  OccupancyGrid grid(res, 0.0);
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.0, 1.0));

  // Planar wall ESDF at x = 2.05.
  const int nx = 31, ny = 11, nz = 11;
  std::vector<float> values(static_cast<std::size_t>(nx) * ny * nz, 0.0f);
  EsdfView view;
  view.data = values.data();
  view.nx = nx;
  view.ny = ny;
  view.nz = nz;
  view.origin = Eigen::Vector3d(0.05, 0.05, 0.05);
  view.resolution = res;
  for (int ix = 0; ix < nx; ++ix)
  {
    const double x = view.origin.x() + ix * res;
    const float d = static_cast<float>(std::abs(x - 2.05));
    for (int iy = 0; iy < ny; ++iy)
      for (int iz = 0; iz < nz; ++iz)
        values[view.linearIndex(ix, iy, iz)] = d;
  }
  grid.setWallGateEsdf(view);
  WallGateConfig cfg;
  cfg.enabled = true;
  cfg.tol_hard_m = 0.10;
  cfg.tol_soft_m = 0.18;
  cfg.keep_cell_m = 0.15;
  grid.setWallGateConfig(cfg);

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.05, 0.55, 0.55);
  const Eigen::Vector3d p_prefix(1.05, 0.55, 0.55);
  const Eigen::Vector3d p_wall(2.05, 0.55, 0.55);

  // Occupy p_prefix first using allow_free_clear=false (d = 1.0 m >= tol_soft -> direct hit).
  const float z_prefix = 1.0f;
  for (int i = 0; i < 8; ++i)
  {
    grid.integrateDepth(&z_prefix, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 1.0 + 0.05 * i,
                        /*allow_free_clear=*/false);
  }
  ASSERT_TRUE(grid.depthOccupied(p_prefix));
  const float prefix_log_before = grid.depthLogOdds(p_prefix);

  // Wall hit at x = 2.05 (d = 0 < tol_hard) with allow_free_clear=false:
  // wall cell must be blocked AND prefix cell must NOT receive free-space miss votes.
  const float z_wall = 2.0f;
  for (int i = 0; i < 8; ++i)
  {
    const auto stats = grid.integrateDepth(&z_wall, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 2.0 + 0.05 * i,
                                           /*allow_free_clear=*/false);
    EXPECT_EQ(stats.wall_gate_blocked, 1);
    EXPECT_EQ(stats.cells_updated, 0);
  }
  EXPECT_FALSE(grid.depthOccupied(p_wall));
  EXPECT_TRUE(grid.depthOccupied(p_prefix));
  EXPECT_FLOAT_EQ(grid.depthLogOdds(p_prefix), prefix_log_before);
}

TEST(OccupancyGridMultiDepth, PerCallRangeAndSkipOverridesAndValidation)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.0);
  DepthLayerParams params;
  params.min_range = 0.25;
  params.max_range = 3.0;
  params.skip_pixel = 1;
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 2.0, 1.0), params);

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.525, 1.025, 0.525);

  // 4x2 image: all pixels at z = 1.5 m.
  std::vector<float> depth(8, 1.5f);
  // skip_pixel=2 samples u in {0, 2}, v in {0} -> 2 points instead of 8.
  const auto s_skip = grid.integrateDepth(depth.data(), 4, 2, 10.0, 10.0, 1.5, 0.5, rot, origin,
                                          1.0, /*allow_free_clear=*/false, -1.0, -1.0, /*skip_pixel=*/2);
  EXPECT_EQ(s_skip.points, 2);

  // min_range=1.6 filters out z=1.5 -> 0 points.
  const auto s_min = grid.integrateDepth(depth.data(), 4, 2, 10.0, 10.0, 1.5, 0.5, rot, origin,
                                         1.1, /*allow_free_clear=*/false, /*min_range=*/1.6, -1.0, 0);
  EXPECT_EQ(s_min.points, 0);

  // max_range=1.2 treats z=1.5 as beyond max range; with allow_free_clear=false -> 0 cells updated.
  const auto s_max = grid.integrateDepth(depth.data(), 4, 2, 10.0, 10.0, 1.5, 0.5, rot, origin,
                                         1.2, /*allow_free_clear=*/false, -1.0, /*max_range=*/1.2, 0);
  EXPECT_EQ(s_max.points, 8);
  EXPECT_EQ(s_max.cells_updated, 0);

  // Invalid per-call override values must throw std::invalid_argument.
  EXPECT_THROW(
      grid.integrateDepth(depth.data(), 4, 2, 10.0, 10.0, 1.5, 0.5, rot, origin, 1.3, true, -1.0, -1.0, -1),
      std::invalid_argument);
  EXPECT_THROW(
      grid.integrateDepth(depth.data(), 4, 2, 10.0, 10.0, 1.5, 0.5, rot, origin, 1.3, true, 2.0, 1.5, 0),
      std::invalid_argument);
  EXPECT_THROW(
      grid.integrateDepth(depth.data(), 4, 2, 10.0, 10.0, 1.5, 0.5, rot, origin, 1.3, true, 5.0, -1.0, 0),
      std::invalid_argument);
  EXPECT_THROW(
      grid.integrateDepth(depth.data(), 4, 2, 10.0, 10.0, 1.5, 0.5, rot, origin, 1.3, true,
                          std::numeric_limits<double>::quiet_NaN(), -1.0, 0),
      std::invalid_argument);
  EXPECT_THROW(
      grid.integrateDepth(depth.data(), 4, 2, 10.0, 10.0, 1.5, 0.5, rot, origin, 1.3, true,
                          -1.0, std::numeric_limits<double>::infinity(), 0),
      std::invalid_argument);
}

TEST(OccupancyGridMultiDepth, DefaultArgumentsMatchBitForBit)
{
  const double res = 0.05;
  OccupancyGrid g_default(res, 0.20);
  OccupancyGrid g_explicit(res, 0.20);
  g_default.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.0, 1.0));
  g_explicit.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.0, 1.0));

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.05, 0.525, 0.525);
  std::vector<float> depth = {2.0f, 1.4f, std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN()};

  for (int frame = 0; frame < 8; ++frame)
  {
    const double t = 0.1 * frame;
    const auto s1 = g_default.integrateDepth(depth.data(), 4, 1, 10.0, 10.0, 1.5, 0.0, rot, origin, t);
    const auto s2 = g_explicit.integrateDepth(depth.data(), 4, 1, 10.0, 10.0, 1.5, 0.0, rot, origin, t,
                                              true, -1.0, -1.0, 0);
    EXPECT_EQ(s1.points, s2.points);
    EXPECT_EQ(s1.cells_updated, s2.cells_updated);
    EXPECT_EQ(s1.cells_flipped, s2.cells_flipped);
    EXPECT_EQ(s1.cells_expired, s2.cells_expired);
  }

  const auto c1 = g_default.depthOccupiedCellCenters();
  const auto c2 = g_explicit.depthOccupiedCellCenters();
  ASSERT_EQ(c1.size(), c2.size());
  for (std::size_t i = 0; i < c1.size(); ++i)
  {
    EXPECT_EQ(c1[i], c2[i]);
    EXPECT_FLOAT_EQ(g_default.depthLogOdds(c1[i]), g_explicit.depthLogOdds(c2[i]));
  }
}

TEST(OccupancyGridMultiDepth, HoldDepthTtlSkipsExpiryAllowsMissRayAndRefreshesOnResume)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.10);
  DepthLayerParams params;
  params.init_unknown = true;
  params.depth_ttl_s = 1.0;
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.5, 1.5, 1.0), params);

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin_a(0.525, 0.425, 0.525);
  const Eigen::Vector3d origin_b(0.525, 0.925, 0.525);
  const Eigen::Vector3d origin_away(0.525, 1.325, 0.525);
  const Eigen::Vector3d p_keep(2.025, 0.425, 0.525);
  const Eigen::Vector3d p_clear(2.025, 0.925, 0.525);
  const float z_obs = 1.5f;
  const float z_inf = std::numeric_limits<float>::infinity();

  // Occupy both cells around t = 1.0 s.
  for (int i = 0; i < 6; ++i)
  {
    const double t = 0.50 + 0.10 * i;
    grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_a, t);
    grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_b, t);
  }
  ASSERT_TRUE(grid.depthOccupied(p_keep));
  ASSERT_TRUE(grid.depthOccupied(p_clear));
  ASSERT_FALSE(grid.depthTtlHeld());

  // Hold TTL: advancing well past ttl_s (t = 10.0 s) must NOT expire p_keep or p_clear.
  grid.holdDepthTtl();
  EXPECT_TRUE(grid.depthTtlHeld());
  const auto s_held = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_away, 10.0);
  EXPECT_EQ(s_held.cells_expired, 0);
  EXPECT_TRUE(grid.depthOccupied(p_keep));
  EXPECT_TRUE(grid.depthOccupied(p_clear));

  // Even while TTL is held, direct miss rays through p_clear MUST still clear it.
  for (int i = 0; i < 10; ++i)
  {
    const auto s_miss = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_b, 10.5 + 0.1 * i);
    EXPECT_EQ(s_miss.cells_expired, 0);
  }
  EXPECT_FALSE(grid.depthOccupied(p_clear));
  EXPECT_EQ(grid.depthState(p_clear), 0);  // FREE via miss ray, not UNKNOWN
  EXPECT_TRUE(grid.depthOccupied(p_keep));

  // Resume TTL with explicit now_s = 12.0 s: p_keep gets a fresh ttl_s = 1.0 s grace period.
  grid.resumeDepthTtl(12.0);
  EXPECT_FALSE(grid.depthTtlHeld());

  const auto s_grace = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_away, 12.8);
  EXPECT_EQ(s_grace.cells_expired, 0);
  EXPECT_TRUE(grid.depthOccupied(p_keep));

  // Once stamp exceeds 12.0 + 1.0 s, p_keep expires cleanly to UNKNOWN.
  const auto s_exp = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_away, 13.1);
  EXPECT_GT(s_exp.cells_expired, 0);
  EXPECT_FALSE(grid.depthOccupied(p_keep));
  EXPECT_EQ(grid.depthState(p_keep), 1);
}

TEST(OccupancyGridMultiDepth, ResumeDepthTtlDefaultUsesLatestStampAndSupportsNesting)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.10);
  DepthLayerParams params;
  params.init_unknown = true;
  params.depth_ttl_s = 1.0;
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.5, 1.0), params);

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.525, 0.425, 0.525);
  const Eigen::Vector3d origin_away(0.525, 1.225, 0.525);
  const Eigen::Vector3d p_obs(2.025, 0.425, 0.525);
  const float z_obs = 1.5f;
  const float z_inf = std::numeric_limits<float>::infinity();

  for (int i = 0; i < 6; ++i)
  {
    grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 1.0 + 0.1 * i);
  }
  ASSERT_TRUE(grid.depthOccupied(p_obs));

  // Nested holds: first resume must keep TTL held.
  grid.holdDepthTtl();
  grid.holdDepthTtl();
  grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_away, 20.0);
  grid.resumeDepthTtl();
  EXPECT_TRUE(grid.depthTtlHeld());
  const auto s_still_held = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_away, 25.0);
  EXPECT_EQ(s_still_held.cells_expired, 0);
  EXPECT_TRUE(grid.depthOccupied(p_obs));

  // Final resume with default now_s (-1.0) refreshes lastSeenMs_ to latest stamp (25.0 s).
  grid.resumeDepthTtl();
  EXPECT_FALSE(grid.depthTtlHeld());

  const auto s_grace = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_away, 25.8);
  EXPECT_EQ(s_grace.cells_expired, 0);
  EXPECT_TRUE(grid.depthOccupied(p_obs));

  const auto s_exp = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_away, 26.2);
  EXPECT_GT(s_exp.cells_expired, 0);
  EXPECT_FALSE(grid.depthOccupied(p_obs));
}


TEST(OccupancyGridMultiDepth, Pillar1_SphereInflationEuclideanVsCube)
{
  // res = 0.05 m, depth_inflation = 0.25 m -> cube inflates corner (0.25, 0.25, 0.25) (dist 0.433 m),
  // whereas Euclidean sphere (r_sphere = 0.25 + 0.025 = 0.275 m) does NOT occupy the corner,
  // while still occupying axial point (0.25, 0, 0) (dist 0.25 <= 0.275).
  OccupancyGrid grid_cube(0.05, 0.18, 0.25, /*sphere_inflation=*/false);
  OccupancyGrid grid_sphere(0.05, 0.18, 0.25, /*sphere_inflation=*/true);
  EXPECT_FALSE(grid_cube.sphereInflation());
  EXPECT_TRUE(grid_sphere.sphereInflation());

  const Eigen::Vector3d bmin(-1.0, -1.0, -1.0);
  const Eigen::Vector3d bmax(1.0, 1.0, 1.0);
  grid_cube.enableDepthLayer(bmin, bmax);
  grid_sphere.enableDepthLayer(bmin, bmax);

  const float z = 1.00f;
  const Eigen::Matrix3d rot = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d origin(0.0, 0.0, -0.50);
  for (int i = 0; i < 6; ++i) {
    grid_cube.integrateDepth(&z, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 1.0 + 0.1 * i);
    grid_sphere.integrateDepth(&z, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 1.0 + 0.1 * i);
  }
  ASSERT_TRUE(grid_cube.depthOccupied(Eigen::Vector3d(0.0, 0.0, 0.50)));
  ASSERT_TRUE(grid_sphere.depthOccupied(Eigen::Vector3d(0.0, 0.0, 0.50)));

  // Axial offset from (0, 0, 0.50): (0.25, 0, 0.50) -> dist 0.25 <= 0.275 -> BOTH occupied
  const Eigen::Vector3d axial(0.25, 0.0, 0.50);
  EXPECT_TRUE(grid_cube.inflatedOccupied(axial));
  EXPECT_TRUE(grid_sphere.inflatedOccupied(axial));

  // Cube corner offset from (0, 0, 0.50): (0.25, 0.25, 0.75) -> dist 0.433 > 0.275 -> cube occupied, sphere FREE
  const Eigen::Vector3d corner(0.25, 0.25, 0.75);
  EXPECT_TRUE(grid_cube.inflatedOccupied(corner));
  EXPECT_FALSE(grid_sphere.inflatedOccupied(corner));
}

TEST(OccupancyGridMultiDepth, VisibleFreeDistanceStopsAtOccupiedAndUnknown)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.15, 0.25, /*sphere_inflation=*/true);
  DepthLayerParams params;
  params.init_unknown = true;
  grid.enableDepthLayer(Eigen::Vector3d(-1.0, -1.0, -1.0), Eigen::Vector3d(3.0, 1.0, 1.0), params);

  const Eigen::Vector3d origin(0.025, 0.025, 0.025);
  // Before any observation, every direction is UNKNOWN -> visibleFreeDistance == 0.0
  EXPECT_DOUBLE_EQ(grid.visibleFreeDistance(origin, Eigen::Vector3d(1.0, 0.0, 0.0), 2.5, true), 0.0);

  // Observe a single ray along +X hitting at z = 1.0 m (cell [1.00, 1.05))
  const Eigen::Matrix3d rot = lookXRotation();
  const float z_obs = 1.0f;
  for (int i = 0; i < 6; ++i)
  {
    grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 1.0 + 0.1 * i);
  }
  const double d_fwd = grid.visibleFreeDistance(origin, Eigen::Vector3d(1.0, 0.0, 0.0), 2.5, true);
  // Origin is at x=0.025, occupied cell starts at x=1.00 -> distance ~0.975 m
  EXPECT_NEAR(d_fwd, 0.975, 0.055);

  // Origin cell (0,0,0) is KNOWN_FREE after integrateDepth, so raycasting in -X or +Y
  // stops at the adjacent UNKNOWN cell face at exact distance 0.5 * res = 0.025 m.
  EXPECT_NEAR(grid.visibleFreeDistance(origin, Eigen::Vector3d(-1.0, 0.0, 0.0), 2.5, true), 0.5 * res, 1e-9);
  EXPECT_NEAR(grid.visibleFreeDistance(origin, Eigen::Vector3d(0.0, 1.0, 0.0), 2.5, true), 0.5 * res, 1e-9);
  // Starting from an unobserved UNKNOWN point returns 0.0.
  EXPECT_DOUBLE_EQ(
      grid.visibleFreeDistance(Eigen::Vector3d(-0.5, 0.0, 0.0), Eigen::Vector3d(1.0, 0.0, 0.0), 2.5, true), 0.0);
}

TEST(OccupancyGridMultiDepth, VisibleFreeDistanceStopsAtStaticOccupancy)
{
  const double res = 0.05;
  // Static inflation = 0.15 m (3 cells), depth inflation = 0.25 m (5 cells).
  OccupancyGrid grid(res, 0.15, 0.25, /*sphere_inflation=*/true);
  // Add a static wall at x in [1.0, 1.2], y in [-1.0, 1.0], z in [-1.0, 1.0].
  // With static_inflation=0.15, static layer covers x >= 0.85.
  grid.addBox(Eigen::Vector3d(1.1, 0.0, 0.0), Eigen::Vector3d(0.1, 1.0, 1.0));

  const Eigen::Vector3d origin(0.025, 0.025, 0.025);
  // Even without depth layer enabled, visibleFreeDistance must stop at the static wall.
  // check_inflated=false stops at the uninflated static wall (x = 1.0 -> 0.975 m);
  // check_inflated=true stops at the inflated static boundary (x = 0.85 -> 0.825 m).
  const double d_static_only =
      grid.visibleFreeDistance(origin, Eigen::Vector3d(1.0, 0.0, 0.0), 2.5, true, false);
  EXPECT_NEAR(d_static_only, 0.975, 0.055);
  const double d_static_inflated =
      grid.visibleFreeDistance(origin, Eigen::Vector3d(1.0, 0.0, 0.0), 2.5, true, true);
  EXPECT_NEAR(d_static_inflated, 0.825, 0.055);

  // With depth layer enabled and observed free past the wall (e.g. z_obs = 2.0 m),
  // visibleFreeDistance with check_inflated=false must still stop at the uninflated static wall.
  DepthLayerParams params;
  params.init_unknown = true;
  grid.enableDepthLayer(Eigen::Vector3d(-1.0, -1.0, -1.0), Eigen::Vector3d(3.0, 1.0, 1.0), params);
  const Eigen::Matrix3d rot = lookXRotation();
  const float z_obs = 2.0f;
  for (int i = 0; i < 6; ++i)
  {
    grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 1.0 + 0.1 * i);
  }
  const double d_with_depth =
      grid.visibleFreeDistance(origin, Eigen::Vector3d(1.0, 0.0, 0.0), 2.5, true, false);
  EXPECT_NEAR(d_with_depth, 0.975, 0.055);
}

TEST(OccupancyGridMultiDepth, ClearSphereKnownFreeBreaksBodyCamBlindSpotAndPreservesOccupied)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.10, 0.15, /*sphere_inflation=*/true);
  // Static wall behind body at x in [-0.25, -0.15] (inflated by 0.10 m -> x >= -0.35 to x <= -0.05).
  grid.addBox(Eigen::Vector3d(-0.20, 0.0, 0.0), Eigen::Vector3d(0.05, 0.5, 0.5));

  DepthLayerParams params;
  params.init_unknown = true;
  params.min_range = 0.25;
  params.max_range = 3.0;
  grid.enableDepthLayer(Eigen::Vector3d(-1.0, -1.0, -1.0), Eigen::Vector3d(3.5, 1.0, 1.0), params);

  const Eigen::Vector3d body_pos(0.025, 0.025, 0.025);
  const Eigen::Vector3d cam_origin(0.175, 0.025, 0.025);  // +0.15 m ahead of body center
  const Eigen::Matrix3d rot = lookXRotation();

  // Integrate depth hits at z = 1.85 m from cam_origin (obstacle at x = 2.025 m).
  // Rays start at cam_origin + min_range(0.25) = x = 0.425 m, leaving body_pos UNKNOWN.
  const float z_obs = 1.85f;
  for (int i = 0; i < 6; ++i)
  {
    grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, cam_origin, 1.0 + 0.1 * i);
  }
  ASSERT_EQ(grid.depthState(body_pos), 1);  // UNKNOWN
  EXPECT_DOUBLE_EQ(grid.visibleFreeDistance(body_pos, Eigen::Vector3d(1.0, 0.0, 0.0), 2.5, true), 0.0);
  ASSERT_TRUE(grid.depthOccupied(Eigen::Vector3d(2.025, 0.025, 0.025)));

  // Also place a depth-occupied cell inside the initial 0.30 m sphere around cam_origin (x = 0.325)
  // to verify preserve_occupied=true never overwrites it.
  const float z_near = 0.26f;
  for (int i = 0; i < 6; ++i)
  {
    grid.integrateDepth(&z_near, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, Eigen::Vector3d(0.065, 0.125, 0.025), 2.0 + 0.1 * i);
  }
  const Eigen::Vector3d near_occ(0.325, 0.125, 0.025);
  ASSERT_TRUE(grid.depthOccupied(near_occ));

  // Invalid / zero radius is a no-op.
  EXPECT_EQ(grid.clearSphereKnownFree(body_pos, 0.0, true), 0u);
  EXPECT_EQ(grid.clearSphereKnownFree(body_pos, -0.1, true), 0u);

  // Initial min_range sphere clear (max(0.25, 0.30) = 0.30 m) around body and camera.
  EXPECT_GT(grid.clearSphereKnownFree(body_pos, 0.30, true), 0u);
  grid.clearSphereKnownFree(cam_origin, 0.30, true);

  // Forward ray from body_pos now sees > 1.5 m and stops before the forward obstacle at x = 2.025.
  const double d_fwd = grid.visibleFreeDistance(body_pos, Eigen::Vector3d(1.0, 0.0, 0.0), 2.5, true);
  EXPECT_GT(d_fwd, 1.5);
  EXPECT_LT(d_fwd, 2.05);

  // Backward (-X) stops at the static wall (preserved, not overwritten).
  EXPECT_TRUE(grid.staticOccupied(Eigen::Vector3d(-0.10, 0.025, 0.025)));
  const double d_back = grid.visibleFreeDistance(body_pos, Eigen::Vector3d(-1.0, 0.0, 0.0), 2.5, true);
  EXPECT_LE(d_back, 0.15);

  // Unobserved -Y stops at the initial 0.30 m sphere boundary (UNKNOWN outside).
  const double d_side = grid.visibleFreeDistance(body_pos, Eigen::Vector3d(0.0, -1.0, 0.0), 2.5, true);
  EXPECT_GT(d_side, 0.20);
  EXPECT_LE(d_side, 0.35);

  // Depth-occupied cell inside cam_origin's 0.30 m sphere was preserved.
  EXPECT_TRUE(grid.depthOccupied(near_occ));
}

TEST(OccupancyGridMultiDepth, VisibleFreeDistanceRespectsCheckInflatedForStaticWalls)
{
  // Static wall at x in [0.95, 1.00) with static_inflation = 0.18 m (4 cells = 0.20 m at res = 0.05 m).
  const double res = 0.05;
  OccupancyGrid grid(res, /*static_inflation=*/0.18, /*depth_inflation=*/0.18);
  grid.addPoint(Eigen::Vector3d(0.975, 0.525, 0.525));

  // Query from 0.21 m in front of the uninflated wall surface (x = 0.95 - 0.21 = 0.74).
  const Eigen::Vector3d origin(0.74, 0.525, 0.525);
  const Eigen::Vector3d dir(1.0, 0.0, 0.0);

  const double d_raw = grid.visibleFreeDistance(origin, dir, 2.5, /*stop_at_unknown=*/false, /*check_inflated=*/false);
  const double d_inf = grid.visibleFreeDistance(origin, dir, 2.5, /*stop_at_unknown=*/false, /*check_inflated=*/true);

  EXPECT_GT(d_raw, 0.15);
  EXPECT_NEAR(d_raw, 0.21, 1e-6);
  EXPECT_LT(d_inf, 0.05);
  EXPECT_LT(d_inf, d_raw);

  // Snapshot shares staticRaw_ and inflated_ consistently.
  auto snap = grid.snapshot();
  EXPECT_NEAR(snap->visibleFreeDistance(origin, dir, 2.5, false, false), d_raw, 1e-9);
  EXPECT_NEAR(snap->visibleFreeDistance(origin, dir, 2.5, false, true), d_inf, 1e-9);
}

TEST(OccupancyGridMultiDepth, Pillar4b1_SpatialFilterAndRatioVotingAndConfirmationCounts)
{
  // Verify 3x3 spatial filter (Stereo/DA3 ON vs GT OFF), 1-frame 1-step cap, and N=4/5/6.
  const double res = 0.05;
  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.525, 0.525, 0.525);
  const Eigen::Vector3d p_target(1.525, 0.525, 0.525);  // z = 1.0 m

  auto runProfile = [&](const std::string &profile, int expected_n) {
    OccupancyGrid grid(res, 0.05);
    DepthLayerParams dp;
    dp.init_unknown = true;
    dp.min_range = 0.25;
    dp.max_range = 3.0;
    grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.5, 1.5), dp);
    grid.setDepthSourceProfile("cam", profile);

    // 5x5 patch of 1.0 m depth so interior pixels have 8/8 valid neighbors.
    std::vector<float> img(25, 1.0f);
    for (int f = 1; f < expected_n; ++f)
    {
      grid.integrateDepth(img.data(), 5, 5, 10.0, 10.0, 2.0, 2.0, rot, origin,
                          1.0 + 0.1 * f, true, -1.0, -1.0, 1, "cam");
      EXPECT_FALSE(grid.depthOccupied(p_target)) << "profile=" << profile << " frame=" << f;
    }
    grid.integrateDepth(img.data(), 5, 5, 10.0, 10.0, 2.0, 2.0, rot, origin,
                        1.0 + 0.1 * expected_n, true, -1.0, -1.0, 1, "cam");
    EXPECT_TRUE(grid.depthOccupied(p_target)) << "profile=" << profile << " N=" << expected_n;
  };

  runProfile("stereo", 4);
  runProfile("da3", 5);
  runProfile("gt", 6);

  // Isolated speckle (<5 valid neighbors) is excluded on Stereo, accepted on GT.
  OccupancyGrid g_stereo(res, 0.05);
  g_stereo.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.5, 1.5));
  g_stereo.setDepthSourceProfile("stereo_cam", "stereo");
  std::vector<float> speckle(9, std::numeric_limits<float>::quiet_NaN());
  speckle[4] = 1.0f;  // 0 valid neighbors
  for (int f = 0; f < 6; ++f)
  {
    g_stereo.integrateDepth(speckle.data(), 3, 3, 10.0, 10.0, 1.0, 1.0, rot, origin,
                            1.0 + 0.1 * f, true, -1.0, -1.0, 1, "stereo_cam");
  }
  EXPECT_FALSE(g_stereo.depthOccupied(p_target));

  // Outlier pixel |d - med| > max(0.15, 0.15*z) is replaced with median (1.0 m) on Stereo.
  OccupancyGrid g_med(res, 0.05);
  g_med.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.5, 1.5));
  g_med.setDepthSourceProfile("stereo_cam", "stereo");
  std::vector<float> spike(25, 1.0f);
  spike[12] = 1.8f;  // center pixel spike: |1.8 - 1.0| = 0.8 > max(0.15, 0.27)
  for (int f = 0; f < 5; ++f)
  {
    g_med.integrateDepth(spike.data(), 5, 5, 10.0, 10.0, 2.0, 2.0, rot, origin,
                         1.0 + 0.1 * f, true, -1.0, -1.0, 1, "stereo_cam");
  }
  EXPECT_FALSE(g_med.depthOccupied(Eigen::Vector3d(2.325, 0.525, 0.525)));
  EXPECT_TRUE(g_med.depthOccupied(p_target));
}

TEST(OccupancyGridMultiDepth, Pillar4b1_FarValidFreeRayClampAndDa3FrontalSkipAndAutoStride)
{
  const double res = 0.05;
  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.525, 0.525, 0.525);

  // Far valid point (> max_range = 2.0 m on Stereo) clears free ray without marking hit,
  // while NaN is ignored.
  OccupancyGrid g_far(res, 0.05);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.25;
  dp.max_range = 3.0;
  g_far.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.5, 1.5), dp);
  g_far.setDepthSourceProfile("stereo", "stereo");  // max_range = 2.0 m
  std::vector<float> far_img(9, 2.8f);
  for (int f = 0; f < 5; ++f)
  {
    g_far.integrateDepth(far_img.data(), 3, 3, 10.0, 10.0, 1.0, 1.0, rot, origin,
                         1.0 + 0.1 * f, true, -1.0, -1.0, 1, "stereo");
  }
  EXPECT_EQ(g_far.depthState(Eigen::Vector3d(1.525, 0.525, 0.525)), 0);  // KNOWN_FREE
  EXPECT_FALSE(g_far.depthOccupied(Eigen::Vector3d(3.325, 0.525, 0.525)));  // no hit past max_range

  // DA3 frontal close-wall skip (incidence <= 45 deg & d_wall < 0.45 m) + auto stride on 800x800.
  OccupancyGrid g_da3(res, 0.05);
  g_da3.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.5, 1.5), dp);
  g_da3.setDepthSourceProfile("da3", "da3");
  // Static wall at x = 0.85 m (0.325 m in front of origin 0.525 m, < 0.45 m).
  g_da3.addBox(Eigen::Vector3d(0.875, 0.525, 0.525), Eigen::Vector3d(0.025, 0.4, 0.4));
  std::vector<float> overest(25, 1.5f);  // monocular overestimation at 1.5 m
  for (int f = 0; f < 6; ++f)
  {
    const auto st = g_da3.integrateDepth(overest.data(), 5, 5, 10.0, 10.0, 2.0, 2.0, rot, origin,
                                         1.0 + 0.1 * f, true, -1.0, -1.0, 1, "da3");
    EXPECT_EQ(st.points, 0);
  }
  EXPECT_FALSE(g_da3.depthOccupied(Eigen::Vector3d(2.025, 0.525, 0.525)));

  // Auto stride on 800x800 yields ~100x100 points when skip_pixel == 0.
  OccupancyGrid g_stride(res, 0.05);
  g_stride.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.5, 1.5), dp);
  g_stride.setDepthSourceProfile("da3", "da3");
  std::vector<float> hd(800 * 800, 1.2f);
  const auto st_hd = g_stride.integrateDepth(hd.data(), 800, 800, 400.0, 400.0, 400.0, 400.0,
                                             rot, origin, 1.0, true, -1.0, -1.0, 0, "da3");
  // Corner pixel (0, 0) has only 3 neighbors (< 5) in the 3x3 spatial filter, so 100*100 - 1 = 9999.
  EXPECT_EQ(st_hd.points, 9999);
}

TEST(OccupancyGridMultiDepth, Pillar4b1_CoarseZBufferTtlAndExpireDepthAndResumeCap)
{
  const double res = 0.05;
  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.525, 0.525, 0.525);

  OccupancyGrid grid(res, 0.05);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.25;
  dp.max_range = 3.0;
  dp.depth_ttl_s = 4.5;
  dp.near_out_of_fov_keep_radius_m = 1.2;
  dp.near_out_of_fov_max_ttl_s = 12.0;
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 2.0, 2.0), dp);

  // Occupy two cells:
  // - p_vis at x=1.525, y=0.525 (center of image, u=20)
  // - p_left at x=1.525, y=0.675 (left interior of image, u=5 < 10)
  const Eigen::Vector3d p_vis(1.525, 0.525, 0.525);
  const Eigen::Vector3d p_left(1.525, 0.675, 0.525);
  std::vector<float> img_both(40 * 40, 1.0f);
  for (int f = 0; f < 6; ++f)
  {
    grid.integrateDepth(img_both.data(), 40, 40, 100.0, 100.0, 20.0, 20.0, rot, origin, 10.0);
  }
  ASSERT_TRUE(grid.depthOccupied(p_vis));
  ASSERT_TRUE(grid.depthOccupied(p_left));

  // New frame at t=14.0s:
  // - center block (u=20, v=20) sees +inf (visible unoccluded)
  // - left block (u=0, v=20) is all NaN (<50% valid -> NaN block)
  std::vector<float> img_nan_left(40 * 40, std::numeric_limits<float>::infinity());
  for (int v = 0; v < 40; ++v)
  {
    for (int u = 0; u < 10; ++u)
    {
      img_nan_left[v * 40 + u] = std::numeric_limits<float>::quiet_NaN();
    }
  }
  // At t=14.6s (> 4.5s after 10.0s), expireDepth runs independently of integrateDepth:
  // Update coarse z-buffer at t=14.0s first (before 4.5s).
  grid.integrateDepth(img_nan_left.data(), 40, 40, 100.0, 100.0, 20.0, 20.0, rot, origin, 14.0,
                      /*allow_free_clear=*/false);
  ASSERT_TRUE(grid.depthOccupied(p_vis));
  // Only p_vis (visible unoccluded) is expired at t=14.6s; p_left (NaN block) is retained!
  const int exp1 = grid.expireDepth(14.6);
  EXPECT_GE(exp1, 1);
  EXPECT_FALSE(grid.depthOccupied(p_vis));
  EXPECT_TRUE(grid.depthOccupied(p_left));

  // At t=21.9s (< 12.0s), p_left is still retained; at t=22.1s (> 12.0s), p_left expires.
  EXPECT_EQ(grid.expireDepth(21.9), 0);
  EXPECT_TRUE(grid.depthOccupied(p_left));
  EXPECT_GE(grid.expireDepth(22.1), 1);
  EXPECT_FALSE(grid.depthOccupied(p_left));

  // Test resumeDepthTtl() cap: repeated hold/resume without real observation cannot extend past 12.0s.
  for (int f = 0; f < 6; ++f)
  {
    grid.integrateDepth(img_both.data(), 40, 40, 100.0, 100.0, 20.0, 20.0, rot, origin, 30.0);
  }
  ASSERT_TRUE(grid.depthOccupied(p_vis));
  for (double t = 32.0; t <= 42.0; t += 2.0)
  {
    grid.holdDepthTtl(t - 1.0);
    grid.resumeDepthTtl(t);
  }
  // At t=42.5s (12.5s after real observation at t=30.0s), cell MUST expire despite repeated hold/resume.
  EXPECT_GE(grid.expireDepth(42.5), 1);
  EXPECT_FALSE(grid.depthOccupied(p_vis));
}

TEST(OccupancyGridMultiDepth, Pillar4b1_Da3EsdfSkipAndNonSkipAndMajor4NoExpire)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.05);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.25;
  dp.max_range = 2.5;
  dp.depth_max_range_m = 2.5;
  dp.depth_ttl_s = 4.5;
  dp.near_out_of_fov_keep_radius_m = 1.2;
  dp.near_out_of_fov_max_ttl_s = 12.0;
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 2.0, 2.0), dp);
  grid.setDepthSourceProfile("da3", "da3");

  // Build ESDF with a static wall at x = 0.85 m.
  const int nx = 80, ny = 40, nz = 40;
  std::vector<float> values(static_cast<std::size_t>(nx) * ny * nz, 0.0f);
  EsdfView view;
  view.data = values.data();
  view.nx = nx;
  view.ny = ny;
  view.nz = nz;
  view.origin = Eigen::Vector3d(0.025, 0.025, 0.025);
  view.resolution = res;
  for (int ix = 0; ix < nx; ++ix)
  {
    const double x = view.origin.x() + ix * res;
    const float d = static_cast<float>(std::abs(x - 0.85));
    for (int iy = 0; iy < ny; ++iy)
      for (int iz = 0; iz < nz; ++iz)
        values[view.linearIndex(ix, iy, iz)] = d;
  }
  grid.setWallGateEsdf(view);

  const Eigen::Matrix3d rot_x = lookXRotation();
  // First occupy a visible dynamic cell at t=1.0s from x=0.225 (dist to wall 0.625 m > 0.45 m -> not skipped).
  // Use fx=fy=100 so multiple pixels of the 5x5 patch hit the same 0.05 m voxel (required by ratio_voting).
  const Eigen::Vector3d origin_far(0.225, 0.525, 0.525);
  std::vector<float> patch(25, 1.0f);
  for (int f = 0; f < 5; ++f)
  {
    const auto st = grid.integrateDepth(patch.data(), 5, 5, 100.0, 100.0, 2.0, 2.0,
                                        rot_x, origin_far, 1.0, true, -1.0, -1.0, 1, "da3");
    EXPECT_GT(st.points, 0);
  }
  const Eigen::Vector3d p_dyn(1.225, 0.525, 0.525);
  ASSERT_TRUE(grid.depthOccupied(p_dyn));

  // Move to x=0.525 (0.325 m < 0.45 m from wall at x=0.85 m, 0 deg <= 45 deg) at t=10.0s (> 4.5s TTL).
  // Major 4: DA3 frontal close-wall skip must return early WITHOUT updating coarse z-buffer or expiring p_dyn!
  const Eigen::Vector3d origin_close(0.525, 0.525, 0.525);
  const auto st_skip = grid.integrateDepth(patch.data(), 5, 5, 100.0, 100.0, 2.0, 2.0,
                                           rot_x, origin_close, 10.0, true, -1.0, -1.0, 1, "da3");
  EXPECT_EQ(st_skip.points, 0);
  EXPECT_EQ(st_skip.cells_expired, 0);
  EXPECT_TRUE(grid.depthOccupied(p_dyn));

  // Incidence > 45 deg (60 deg yaw around Z) at the same close origin MUST NOT skip.
  const double yaw = 60.0 * 3.14159265358979323846 / 180.0;
  const Eigen::Matrix3d rot_yaw60 =
      Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() * rot_x;
  const auto st_oblique = grid.integrateDepth(patch.data(), 5, 5, 100.0, 100.0, 2.0, 2.0,
                                              rot_yaw60, origin_close, 10.5, true, -1.0, -1.0, 1, "da3");
  EXPECT_GT(st_oblique.points, 0);
}

TEST(OccupancyGridMultiDepth, Pillar4b1_SourceModelMechanicsAndMinor6Filter)
{
  const double res = 0.05;
  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.525, 0.525, 0.525);

  // 1. Major 1: GT profile respects depth_max_range_m = 2.5 m (not 3.0 m).
  {
    OccupancyGrid g_gt(res, 0.05);
    DepthLayerParams dp;
    dp.init_unknown = true;
    dp.min_range = 0.25;
    dp.max_range = 2.5;
    dp.depth_max_range_m = 2.5;
    dp.depth_ttl_s = 4.5;
    g_gt.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.5, 1.5), dp);
    g_gt.setDepthSourceProfile("primary", "gt");
    EXPECT_DOUBLE_EQ(g_gt.depthSourceModel("primary").max_range, 2.5);

    // A 2.8 m return (> 2.5 m) is clamped as free ray up to 2.5 m and MUST NOT occupy 2.8 m or 2.5 m.
    std::vector<float> img_28(9, 2.8f);
    for (int f = 0; f < 6; ++f)
    {
      g_gt.integrateDepth(img_28.data(), 3, 3, 10.0, 10.0, 1.0, 1.0, rot, origin,
                          1.0 + 0.1 * f, true, -1.0, -1.0, 1, "primary");
    }
    EXPECT_EQ(g_gt.depthState(Eigen::Vector3d(2.025, 0.525, 0.525)), 0);  // KNOWN_FREE
    EXPECT_FALSE(g_gt.depthOccupied(Eigen::Vector3d(3.025, 0.525, 0.525)));  // 0.525 + 2.5
    EXPECT_FALSE(g_gt.depthOccupied(Eigen::Vector3d(3.325, 0.525, 0.525)));  // 0.525 + 2.8

    // Occupy a cell to logMax_ at t=2.0s (8 frames from logMin_), then send a miss-only ray through it at t=5.0s:
    // it stays occupied after the single miss ray, and lastSeenMs_ must NOT be refreshed, so it expires at t=6.6s.
    std::vector<float> img_10(9, 1.0f);
    for (int f = 0; f < 8; ++f)
    {
      g_gt.integrateDepth(img_10.data(), 3, 3, 10.0, 10.0, 1.0, 1.0, rot, origin, 2.0,
                          true, -1.0, -1.0, 1, "primary");
    }
    const Eigen::Vector3d p_hit(1.525, 0.525, 0.525);
    ASSERT_TRUE(g_gt.depthOccupied(p_hit));
    std::vector<float> img_20(9, 2.0f);
    g_gt.integrateDepth(img_20.data(), 3, 3, 10.0, 10.0, 1.0, 1.0, rot, origin, 5.0,
                        true, -1.0, -1.0, 1, "primary");
    ASSERT_TRUE(g_gt.depthOccupied(p_hit));
    EXPECT_GE(g_gt.expireDepth(6.6), 1);
    EXPECT_FALSE(g_gt.depthOccupied(p_hit));
  }

  // 2. pre_miss_exempt_m, far_clear_m, and back_thickness_m on a custom DepthSourceModel.
  {
    OccupancyGrid g_m(res, 0.05);
    DepthLayerParams dp;
    dp.init_unknown = true;
    dp.min_range = 0.25;
    dp.max_range = 3.0;
    g_m.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.5, 1.5), dp);
    DepthSourceModel m = DepthSourceModel::fromProfile(DepthSourceProfile::Gt);
    m.pre_miss_exempt_m = 0.15;
    m.far_clear_m = 0.50;
    m.back_thickness_m = 0.10;
    g_m.setDepthSourceModel("custom", m);

    std::vector<float> img(9, 1.5f);
    for (int f = 0; f < 6; ++f)
    {
      g_m.integrateDepth(img.data(), 3, 3, 10.0, 10.0, 1.0, 1.0, rot, origin,
                          1.0 + 0.1 * f, true, -1.0, -1.0, 1, "custom");
    }
    // Hit at x=2.025 + back_thickness_m=0.10 -> x=2.125 is also occupied.
    EXPECT_TRUE(g_m.depthOccupied(Eigen::Vector3d(2.025, 0.525, 0.525)));
    EXPECT_TRUE(g_m.depthOccupied(Eigen::Vector3d(2.125, 0.525, 0.525)));
    // Previously UNKNOWN cell well in front of hit (x=1.225, 0.80 m from hit) becomes KNOWN_FREE.
    EXPECT_EQ(g_m.depthState(Eigen::Vector3d(1.225, 0.525, 0.525)), 0);  // KNOWN_FREE
    // Pre-miss-exempt band (1.925 is 0.10 m in front of hit 2.025, <= 0.15 m) stays UNKNOWN.
    EXPECT_EQ(g_m.depthState(Eigen::Vector3d(1.925, 0.525, 0.525)), 1);  // UNKNOWN

    // far_clear_m = 0.50: miss rays ending at x=2.325 (z=1.8 m, distToEnd=0.30 < 0.50 m from x=2.025)
    // must NOT clear already-occupied x=2.025; rays ending at x=2.725 (z=2.2 m, distToEnd=0.70 >= 0.50 m) DO clear it.
    std::vector<float> img_near_miss(9, 1.8f);
    for (int f = 0; f < 6; ++f)
    {
      g_m.integrateDepth(img_near_miss.data(), 3, 3, 10.0, 10.0, 1.0, 1.0, rot, origin,
                         2.0 + 0.1 * f, true, -1.0, -1.0, 1, "custom");
    }
    EXPECT_TRUE(g_m.depthOccupied(Eigen::Vector3d(2.025, 0.525, 0.525)));

    std::vector<float> img_far_miss(9, 2.2f);
    for (int f = 0; f < 6; ++f)
    {
      g_m.integrateDepth(img_far_miss.data(), 3, 3, 10.0, 10.0, 1.0, 1.0, rot, origin,
                         3.0 + 0.1 * f, true, -1.0, -1.0, 1, "custom");
    }
    EXPECT_FALSE(g_m.depthOccupied(Eigen::Vector3d(2.025, 0.525, 0.525)));
  }

  // 3. Minor 6: single outlier spike pixel in spatial-filtered source does not occlude coarse z-buffer.
  {
    OccupancyGrid g_f(res, 0.05);
    DepthLayerParams dp;
    dp.init_unknown = true;
    dp.min_range = 0.25;
    dp.max_range = 2.0;
    dp.depth_ttl_s = 4.5;
    dp.near_out_of_fov_keep_radius_m = 1.2;
    dp.near_out_of_fov_max_ttl_s = 12.0;
    g_f.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 2.0, 2.0), dp);
    g_f.setDepthSourceProfile("stereo", "stereo");

    // Occupy cell at x=1.525 (1.0 m in front of origin) at t=10.0s.
    std::vector<float> img_occ(80 * 80, 1.0f);
    for (int f = 0; f < 4; ++f)
    {
      g_f.integrateDepth(img_occ.data(), 80, 80, 100.0, 100.0, 40.0, 40.0, rot, origin, 10.0,
                         true, -1.0, -1.0, 1, "stereo");
    }
    const Eigen::Vector3d p_target(1.525, 0.525, 0.525);
    ASSERT_TRUE(g_f.depthOccupied(p_target));

    // At t=14.0s, background is 1.9 m (behind 1.0 m), but a single spike pixel at (40, 40) is 0.4 m.
    // Spatial filter replaces the spike with 1.9 m, so coarse z-buffer sees 1.9 m (not 0.4 m occlusion).
    std::vector<float> img_spike(80 * 80, 1.9f);
    img_spike[40 * 80 + 40] = 0.4f;
    g_f.integrateDepth(img_spike.data(), 80, 80, 100.0, 100.0, 40.0, 40.0, rot, origin, 14.0,
                       false, -1.0, -1.0, 1, "stereo");
    EXPECT_GE(g_f.expireDepth(14.6), 1);
    EXPECT_FALSE(g_f.depthOccupied(p_target));
  }
}

TEST(OccupancyGridMultiDepth, T1_1_OutOfFov230cmRetentionByKeepRadius)
{
  const double res = 0.05;
  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Matrix3d rot_away =
      Eigen::AngleAxisd(M_PI, Eigen::Vector3d::UnitZ()).toRotationMatrix() * rot;
  const Eigen::Vector3d origin(0.525, 0.525, 0.525);
  const Eigen::Vector3d p_far(2.825, 0.525, 0.525);  // 2.3 m from origin
  std::vector<float> img_occ(40 * 40, 2.3f);
  std::vector<float> img_inf(40 * 40, std::numeric_limits<float>::infinity());

  // R = 2.5 m: out-of-FOV cell at 2.3 m is retained up to near_out_of_fov_max_ttl_s (30 s).
  {
    OccupancyGrid grid(res, 0.05);
    DepthLayerParams dp;
    dp.init_unknown = true;
    dp.min_range = 0.25;
    dp.max_range = 3.0;
    dp.depth_ttl_s = 4.5;
    dp.near_out_of_fov_keep_radius_m = 2.5;
    dp.near_out_of_fov_max_ttl_s = 30.0;
    grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 2.0, 2.0), dp);

    for (int f = 0; f < 6; ++f)
    {
      grid.integrateDepth(img_occ.data(), 40, 40, 100.0, 100.0, 20.0, 20.0, rot, origin, 10.0);
    }
    ASSERT_TRUE(grid.depthOccupied(p_far));

    grid.integrateDepth(img_inf.data(), 40, 40, 100.0, 100.0, 20.0, 20.0, rot_away, origin, 14.0,
                        /*allow_free_clear=*/false);
    EXPECT_EQ(grid.expireDepth(14.6), 0);
    EXPECT_TRUE(grid.depthOccupied(p_far));
    EXPECT_EQ(grid.expireDepth(39.9), 0);
    EXPECT_TRUE(grid.depthOccupied(p_far));
    EXPECT_GE(grid.expireDepth(40.1), 1);
    EXPECT_FALSE(grid.depthOccupied(p_far));
  }

  // R = 1.5 m: out-of-FOV cell at 2.3 m expires after depth_ttl_s (4.5 s).
  {
    OccupancyGrid grid(res, 0.05);
    DepthLayerParams dp;
    dp.init_unknown = true;
    dp.min_range = 0.25;
    dp.max_range = 3.0;
    dp.depth_ttl_s = 4.5;
    dp.near_out_of_fov_keep_radius_m = 1.5;
    dp.near_out_of_fov_max_ttl_s = 30.0;
    grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 2.0, 2.0), dp);

    for (int f = 0; f < 6; ++f)
    {
      grid.integrateDepth(img_occ.data(), 40, 40, 100.0, 100.0, 20.0, 20.0, rot, origin, 10.0);
    }
    ASSERT_TRUE(grid.depthOccupied(p_far));

    grid.integrateDepth(img_inf.data(), 40, 40, 100.0, 100.0, 20.0, 20.0, rot_away, origin, 14.0,
                        /*allow_free_clear=*/false);
    EXPECT_GE(grid.expireDepth(14.6), 1);
    EXPECT_FALSE(grid.depthOccupied(p_far));
  }
}

TEST(OccupancyGridMultiDepth, LockFreePrepMatchesOccupiedCentersAndSortedOrder)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.05);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.25;
  dp.max_range = 3.0;
  dp.skip_pixel = 2;
  grid.enableDepthLayer(Eigen::Vector3d(0.0, -1.0, -1.0), Eigen::Vector3d(3.0, 1.0, 1.0), dp);

  DepthSourceModel stereo = DepthSourceModel::fromProfile(DepthSourceProfile::Stereo);
  stereo.spatial_filter = true;
  grid.setDepthSourceModel("stereo", stereo);

  const int w = 48;
  const int h = 48;
  std::vector<float> img(static_cast<std::size_t>(w) * h, 1.5f);
  // Inject NaN, +inf, and an isolated spike to exercise filterPixel 1-pass + coarse z-buffer.
  img[0] = std::numeric_limits<float>::quiet_NaN();
  img[1] = std::numeric_limits<float>::infinity();
  img[static_cast<std::size_t>(24) * w + 24] = 2.8f;

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.1, 0.0, 0.0);

  double last_prep = -1.0;
  for (int f = 0; f < 4; ++f)
  {
    const auto stats = grid.integrateDepth(
        img.data(), w, h, 40.0, 40.0, 24.0, 24.0, rot, origin,
        1.0 + 0.1 * f, /*allow_free_clear=*/true, -1.0, -1.0, 0, "stereo");
    EXPECT_GE(stats.prep_s, 0.0);
    EXPECT_GE(stats.lock_wait_s, 0.0);
    EXPECT_GE(stats.integrate_s, 0.0);
    last_prep = stats.prep_s;
  }
  EXPECT_DOUBLE_EQ(grid.lastIntegrationPrepS(), last_prep);

  const auto centers = grid.depthOccupiedCellCenters();
  const auto with_masks = grid.depthOccupiedCellsWithSourceMasks();
  ASSERT_FALSE(centers.empty());
  ASSERT_EQ(centers.size(), with_masks.first.size());
  ASSERT_EQ(centers.size(), with_masks.second.size());
  for (std::size_t i = 0; i < centers.size(); ++i)
  {
    EXPECT_TRUE(centers[i].isApprox(with_masks.first[i], 1e-12));
    EXPECT_TRUE(grid.depthOccupied(centers[i]));
    EXPECT_NE(with_masks.second[i] & sobits_intball2_gnc::mapping::kSourceMaskStereo, 0u);
  }

  // Snapshot preserves lastIntegrationPrepS and produces identical sorted centers.
  const auto snap = grid.snapshot();
  EXPECT_DOUBLE_EQ(snap->lastIntegrationPrepS(), last_prep);
  const auto snap_centers = snap->depthOccupiedCellCenters();
  ASSERT_EQ(snap_centers.size(), centers.size());
  for (std::size_t i = 0; i < centers.size(); ++i)
  {
    EXPECT_TRUE(snap_centers[i].isApprox(centers[i], 1e-12));
  }
}

TEST(OccupancyGridMultiDepth, ConcurrentIntegrateReadAndConfigStress)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.05);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.25;
  dp.max_range = 3.0;
  dp.depth_ttl_s = 0.5;
  grid.enableDepthLayer(Eigen::Vector3d(0.0, -1.0, -1.0), Eigen::Vector3d(3.0, 1.0, 1.0), dp);

  const int w = 40;
  const int h = 40;
  std::vector<float> img(static_cast<std::size_t>(w) * h, 1.2f);
  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.1, 0.0, 0.0);

  constexpr int kIters = 200;
  std::atomic<bool> failed{false};

  std::thread t_writer([&]() {
    try
    {
      for (int i = 0; i < kIters; ++i)
      {
        const auto s = grid.integrateDepth(
            img.data(), w, h, 40.0, 40.0, 20.0, 20.0, rot, origin,
            1.0 + 0.01 * i, /*allow_free_clear=*/true, -1.0, -1.0, 2,
            (i % 2 == 0) ? "primary" : "stereo");
        if (s.prep_s < 0.0 || s.lock_wait_s < 0.0 || s.integrate_s < 0.0)
        {
          failed.store(true);
        }
      }
    }
    catch (...)
    {
      failed.store(true);
    }
  });

  std::thread t_reader([&]() {
    try
    {
      for (int i = 0; i < kIters; ++i)
      {
        const auto lock = grid.readLock();
        const auto centers = grid.depthOccupiedCellCenters();
        const auto with_masks = grid.depthOccupiedCellsWithSourceMasks();
        if (centers.size() != with_masks.first.size() || centers.size() != with_masks.second.size())
        {
          failed.store(true);
        }
      }
    }
    catch (...)
    {
      failed.store(true);
    }
  });

  std::thread t_config([&]() {
    try
    {
      DepthSourceModel m = DepthSourceModel::fromProfile(DepthSourceProfile::Stereo);
      for (int i = 0; i < kIters; ++i)
      {
        m.spatial_filter = (i % 2 == 0);
        grid.setDepthSourceModel("stereo", m);
        grid.expireDepth(1.0 + 0.01 * i);
      }
    }
    catch (...)
    {
      failed.store(true);
    }
  });

  t_writer.join();
  t_reader.join();
  t_config.join();

  EXPECT_FALSE(failed.load());
  {
    const auto lock = grid.readLock();
    EXPECT_GE(grid.lastIntegrationPrepS(), 0.0);
  }
}

TEST(OccupancyGridMultiDepth, Pr1cSpatialFilterSkipAlignsCoarseZForExpiryAndOcclusion)
{
  // Verify that when spatial_filter=true and skip > 1 (skip=2, skip=4), the 40x40
  // coarseZ buffer is NOT dropped to NaN:
  //   (a) an occupied cell that is now unoccluded (visible free / deeper surface)
  //       expires cleanly after depth_ttl_s (fails if coarseZ were all-NaN), and
  //   (b) an occupied cell occluded by a foreground surface is retained up to
  //       near_out_of_fov_max_ttl_s.
  // Also cover the small-frame edge case (80x60 with skip=4) where coarse cell size < skip.
  for (const int skip : {1, 2, 4})
  {
    for (const auto& [w, h] : std::vector<std::pair<int, int>>{{160, 120}, {80, 60}})
    {
      SCOPED_TRACE("skip=" + std::to_string(skip) + " frame=" + std::to_string(w) + "x" + std::to_string(h));
      const double res = 0.05;
      OccupancyGrid grid(res, 0.0);
      DepthLayerParams dp;
      dp.init_unknown = true;
      dp.min_range = 0.20;
      dp.max_range = 3.5;
      dp.depth_ttl_s = 0.5;
      dp.near_out_of_fov_keep_radius_m = 3.0;
      dp.near_out_of_fov_max_ttl_s = 5.0;
      grid.enableDepthLayer(Eigen::Vector3d(0.0, -1.5, -1.5), Eigen::Vector3d(4.0, 1.5, 1.5), dp);

      DepthSourceModel da3 = DepthSourceModel::fromProfile(DepthSourceProfile::Da3);
      da3.spatial_filter = true;
      da3.ratio_voting = false;
      da3.max_range = 3.5;
      da3.allow_free_clear = true;
      grid.setDepthSourceModel("da3", da3);

      const double fx = static_cast<double>(w);
      const double fy = static_cast<double>(w);
      const double cx = 0.5 * w;
      const double cy = 0.5 * h;
      const Eigen::Matrix3d rot = lookXRotation();
      const Eigen::Vector3d origin(0.225, 0.0, 0.0);

      // Step 1: place an obstacle at z = 1.5 m (world x = 1.7 m) across the frame center.
      std::vector<float> img_mid(static_cast<std::size_t>(w) * h, 1.5f);
      const Eigen::Vector3d p_mid(1.725, 0.0, 0.0);
      for (int i = 0; i < 6; ++i)
      {
        grid.integrateDepth(img_mid.data(), w, h, fx, fy, cx, cy, rot, origin,
                            1.0 + 0.05 * i, /*allow_free_clear=*/true, -1.0, -1.0, skip, "da3");
      }
      ASSERT_TRUE(grid.depthOccupied(p_mid));

      // Step 2: occlude p_mid with a closer foreground surface at z = 0.8 m (world x = 1.0 m).
      // Because coarseZ should record ~0.8 m (< 1.5 m - res), p_mid must be RETAINED past ttl=0.5 s.
      std::vector<float> img_fg(static_cast<std::size_t>(w) * h, 0.8f);
      for (int i = 0; i < 6; ++i)
      {
        grid.integrateDepth(img_fg.data(), w, h, fx, fy, cx, cy, rot, origin,
                            2.0 + 0.05 * i, /*allow_free_clear=*/true, -1.0, -1.0, skip, "da3");
      }
      EXPECT_TRUE(grid.depthOccupied(p_mid));
      EXPECT_TRUE(grid.depthOccupied(Eigen::Vector3d(1.025, 0.0, 0.0)));

      // Step 3: show a deeper background wall at z = 2.6 m (unoccluding both p_mid and p_fg).
      // If coarseZ were NaN, p_mid would be retained indefinitely; with aligned coarseZ = 2.6 m,
      // p_mid MUST expire cleanly after depth_ttl_s (0.5 s).
      std::vector<float> img_bg(static_cast<std::size_t>(w) * h, 2.6f);
      for (int i = 0; i < 4; ++i)
      {
        grid.integrateDepth(img_bg.data(), w, h, fx, fy, cx, cy, rot, origin,
                            3.0 + 0.05 * i, /*allow_free_clear=*/false, -1.0, -1.0, skip, "da3");
      }
      EXPECT_FALSE(grid.depthOccupied(p_mid));
    }
  }
}

TEST(OccupancyGridMultiDepth, Pr1cSpatialFilterSkipPreservesForegroundAndWallGate)
{
  // With ESDF wall gate enabled and spatial_filter=true (DA3), skip=2 and skip=4 must:
  //   - block wall-grazing hits (d < tol_hard_m),
  //   - keep foreground obstacle hits (d >= tol_soft_m), matching skip=1 occupancy.
  const double res = 0.05;
  const int nx = 80, ny = 40, nz = 40;
  std::vector<float> esdf_vals(static_cast<std::size_t>(nx) * ny * nz);
  std::vector<uint8_t> interior(static_cast<std::size_t>(nx) * ny * nz, 1);
  EsdfView esdf;
  esdf.data = esdf_vals.data();
  esdf.interior_mask = interior.data();
  esdf.nx = nx;
  esdf.ny = ny;
  esdf.nz = nz;
  esdf.origin = Eigen::Vector3d(0.0, -1.0, -1.0);
  esdf.resolution = res;
  const double wall_x = 2.5;
  for (int ix = 0; ix < nx; ++ix)
  {
    const double x = esdf.origin.x() + ix * res;
    const float d = static_cast<float>(std::abs(x - wall_x));
    for (int iy = 0; iy < ny; ++iy)
      for (int iz = 0; iz < nz; ++iz)
        esdf_vals[esdf.linearIndex(ix, iy, iz)] = d;
  }

  for (const int skip : {1, 2, 4})
  {
    SCOPED_TRACE("skip=" + std::to_string(skip));
    OccupancyGrid grid(res, 0.0);
    DepthLayerParams dp;
    dp.init_unknown = true;
    dp.min_range = 0.25;
    dp.max_range = 3.5;
    grid.enableDepthLayer(Eigen::Vector3d(0.0, -1.0, -1.0), Eigen::Vector3d(3.5, 1.0, 1.0), dp);

    WallGateConfig wg;
    wg.enabled = true;
    wg.tol_hard_m = 0.12;
    wg.tol_soft_m = 0.20;
    wg.keep_cell_m = 0.15;
    grid.setWallGateEsdf(esdf);
    grid.setWallGateConfig(wg);

    DepthSourceModel da3 = DepthSourceModel::fromProfile(DepthSourceProfile::Da3);
    da3.spatial_filter = true;
    da3.ratio_voting = false;
    da3.max_range = 3.5;
    da3.wall_gate = wg;
    grid.setDepthSourceModel("da3", da3);

    const int w = 160, h = 120;
    const double fx = 160.0, fy = 160.0, cx = 80.0, cy = 60.0;
    const Eigen::Matrix3d rot = lookXRotation();
    const Eigen::Vector3d origin(0.2, 0.0, 0.0);

    // Background at wall (z = 2.3 -> x = 2.5, d = 0.0 < tol_hard_m -> blocked by wall gate).
    // Foreground box in the center (z = 1.2 -> x = 1.4, d = 1.1 >= tol_soft_m -> occupied).
    std::vector<float> img(static_cast<std::size_t>(w) * h, 2.3f);
    for (int v = 40; v < 80; ++v)
      for (int u = 60; u < 100; ++u)
        img[static_cast<std::size_t>(v) * w + u] = 1.2f;

    int blocked = 0;
    int total = 0;
    for (int i = 0; i < 6; ++i)
    {
      const auto s = grid.integrateDepth(img.data(), w, h, fx, fy, cx, cy, rot, origin,
                                         1.0 + 0.05 * i, /*allow_free_clear=*/true, -1.0, -1.0, skip, "da3");
      blocked += s.wall_gate_blocked;
      total += s.wall_gate_total_rays;
    }
    EXPECT_GT(total, 0);
    EXPECT_GT(blocked, 0);
    EXPECT_TRUE(grid.depthOccupied(Eigen::Vector3d(1.425, 0.0, 0.0)));
    EXPECT_FALSE(grid.depthOccupied(Eigen::Vector3d(2.525, 0.4, 0.0)));
  }
}

TEST(OccupancyGridMultiDepth, Pr1cSpatialFilterSkipReducesPrepTime)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.0);
  DepthLayerParams dp;
  dp.init_unknown = true;
  dp.min_range = 0.25;
  dp.max_range = 3.5;
  grid.enableDepthLayer(Eigen::Vector3d(0.0, -2.0, -2.0), Eigen::Vector3d(4.0, 2.0, 2.0), dp);

  DepthSourceModel da3 = DepthSourceModel::fromProfile(DepthSourceProfile::Da3);
  da3.spatial_filter = true;
  da3.max_range = 3.5;
  grid.setDepthSourceModel("da3", da3);

  const int w = 640, h = 480;
  std::vector<float> img(static_cast<std::size_t>(w) * h, 1.5f);
  // Sprinkle outliers so the 3x3 median branch is fully exercised.
  for (int v = 1; v < h - 1; v += 7)
    for (int u = 1; u < w - 1; u += 7)
      img[static_cast<std::size_t>(v) * w + u] = 2.8f;

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.2, 0.0, 0.0);

  auto measurePrepMedian = [&](int skip, int runs) {
    // Warmup
    grid.integrateDepth(img.data(), w, h, 400.0, 400.0, 320.0, 240.0, rot, origin,
                        1.0, /*allow_free_clear=*/true, -1.0, -1.0, skip, "da3");
    std::vector<double> samples;
    samples.reserve(runs);
    for (int i = 0; i < runs; ++i)
    {
      const auto s = grid.integrateDepth(img.data(), w, h, 400.0, 400.0, 320.0, 240.0, rot, origin,
                                         1.1 + 0.01 * i, /*allow_free_clear=*/true, -1.0, -1.0, skip, "da3");
      samples.push_back(s.prep_s);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };

  const double prep_s1 = measurePrepMedian(1, 5);
  const double prep_s2 = measurePrepMedian(2, 5);
  const double prep_s4 = measurePrepMedian(4, 5);

  std::cout << "[PR-1c bench] 640x480 spatial_filter=true prep_s median: "
            << "skip=1: " << (prep_s1 * 1e3) << " ms, "
            << "skip=2: " << (prep_s2 * 1e3) << " ms (" << (prep_s1 / prep_s2) << "x), "
            << "skip=4: " << (prep_s4 * 1e3) << " ms (" << (prep_s1 / prep_s4) << "x)"
            << std::endl;

  EXPECT_LT(prep_s2, prep_s1);
  EXPECT_LT(prep_s4, prep_s2);
}

}  // namespace
