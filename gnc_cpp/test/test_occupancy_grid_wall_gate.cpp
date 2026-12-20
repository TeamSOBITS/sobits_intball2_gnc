#include <gtest/gtest.h>

#include "sobits_intball2_gnc_cpp/mapping/esdf_view.hpp"
#include "sobits_intball2_gnc_cpp/mapping/occupancy_grid.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace
{

using sobits_intball2_gnc::mapping::buildInteriorMask;
using sobits_intball2_gnc::mapping::DepthLayerParams;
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

// Build a synthetic 1D-varying ESDF along +x: wall at x = wall_x (d = |x - wall_x|).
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

TEST(EsdfViewTest, TrilinearAndInteriorFloodFillExcludesExteriorPadding)
{
  // Build a closed hollow box room inside a padded grid:
  // Grid indices 0..11 in each axis (res = 0.1 m, origin = 0).
  // Exterior padding: indices 0..1 and 10..11 (free, d > 0).
  // Closed wall shell: indices at boundary of [2..9]^3 (d = 0).
  // Interior free room: indices [3..8]^3 (d > 0).
  const int n = 12;
  const double res = 0.1;
  std::vector<float> values(static_cast<std::size_t>(n) * n * n, 0.5f);
  EsdfView view;
  view.data = values.data();
  view.nx = view.ny = view.nz = n;
  view.origin = Eigen::Vector3d::Zero();
  view.resolution = res;

  for (int ix = 0; ix < n; ++ix)
  {
    for (int iy = 0; iy < n; ++iy)
    {
      for (int iz = 0; iz < n; ++iz)
      {
        const bool in_box = (ix >= 2 && ix <= 9 && iy >= 2 && iy <= 9 && iz >= 2 && iz <= 9);
        const bool on_wall =
            in_box && (ix == 2 || ix == 9 || iy == 2 || iy == 9 || iz == 2 || iz == 9);
        const bool in_ext = !in_box;
        if (on_wall)
        {
          values[view.linearIndex(ix, iy, iz)] = 0.0f;
        }
        else if (in_ext)
        {
          // Simulate large exterior padding ESDF value (like 1.761 m in jem_esdf.npy).
          values[view.linearIndex(ix, iy, iz)] = 1.76f;
        }
        else
        {
          const int dist_vox = std::min({ix - 2, 9 - ix, iy - 2, 9 - iy, iz - 2, 9 - iz});
          values[view.linearIndex(ix, iy, iz)] = static_cast<float>(dist_vox * res);
        }
      }
    }
  }

  const Eigen::Vector3d seed(0.5, 0.5, 0.5);
  const auto mask = buildInteriorMask(view, seed, /*clamp_to_occupied_aabb=*/true,
                                      /*wall_shell_voxels=*/1, /*wall_eps=*/1e-6f);
  ASSERT_EQ(mask.size(), view.size());
  view.interior_mask = mask.data();

  // Interior room center is inside mask.
  EXPECT_TRUE(view.inBounds(seed));
  EXPECT_TRUE(view.isInterior(seed));
  EXPECT_NEAR(view.queryTrilinear(seed), 0.3, 1e-5);

  // Wall voxel adjacent to interior is included in wall shell (mask == 1).
  EXPECT_TRUE(view.isInterior(Eigen::Vector3d(0.2, 0.5, 0.5)));

  // Exterior padding is strictly excluded (mask == 0).
  EXPECT_TRUE(view.inBounds(Eigen::Vector3d(0.0, 0.0, 0.0)));
  EXPECT_FALSE(view.isInterior(Eigen::Vector3d(0.0, 0.0, 0.0)));
  EXPECT_FALSE(view.isInterior(Eigen::Vector3d(1.1, 1.1, 1.1)));

  // Out-of-bounds point is neither inBounds nor isInterior.
  EXPECT_FALSE(view.inBounds(Eigen::Vector3d(-0.5, 0.5, 0.5)));
  EXPECT_FALSE(view.isInterior(Eigen::Vector3d(-0.5, 0.5, 0.5)));
}

TEST(OccupancyGridWallGate, EndVoteNoneLeavesEndpointUntouchedAndCastsMissOnPrefix)
{
  const double res = 0.1;
  OccupancyGrid grid(res, 0.0);
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.0, 1.0));

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.05, 0.55, 0.55);
  const Eigen::Vector3d prefix_pt(1.05, 0.55, 0.55);
  const Eigen::Vector3d wall_pt(2.05, 0.55, 0.55);

  // First occupy both prefix_pt (z=1.0) and wall_pt (z=2.0) with wall gate OFF.
  const float d_prefix = 1.0f;
  const float d_wall = 2.0f;
  for (int i = 0; i < 8; ++i)
  {
    grid.integrateDepth(&d_wall, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin);
  }
  for (int i = 0; i < 8; ++i)
  {
    grid.integrateDepth(&d_prefix, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin);
  }
  ASSERT_TRUE(grid.depthOccupied(prefix_pt));
  ASSERT_TRUE(grid.depthOccupied(wall_pt));

  const float wall_log_before = grid.depthLogOdds(wall_pt);
  const float prefix_log_before = grid.depthLogOdds(prefix_pt);

  // Attach ESDF with wall at x = 2.05 (d = 0 < tol_hard) and enable wall gate.
  PlanarWallEsdf esdf(31, 11, 11, Eigen::Vector3d(0.05, 0.05, 0.05), res, 2.05);
  grid.setWallGateEsdf(esdf.view);
  WallGateConfig cfg;
  cfg.enabled = true;
  cfg.tol_hard_m = 0.10;
  cfg.tol_soft_m = 0.18;
  cfg.keep_cell_m = 0.15;
  grid.setWallGateConfig(cfg);

  // Cast ray ending at wall_pt (d = 0 -> EndVote::None).
  const auto stats = grid.integrateDepth(&d_wall, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin);
  EXPECT_EQ(stats.wall_gate_total_rays, 1);
  EXPECT_EQ(stats.wall_gate_blocked, 1);
  EXPECT_EQ(stats.wall_gate_anchor_kept, 0);

  // Endpoint log-odds MUST be completely untouched (neither hit nor miss).
  EXPECT_FLOAT_EQ(grid.depthLogOdds(wall_pt), wall_log_before);
  EXPECT_TRUE(grid.depthOccupied(wall_pt));

  // Prefix cell along the free ray MUST receive a miss vote (log-odds strictly decreases).
  EXPECT_LT(grid.depthLogOdds(prefix_pt), prefix_log_before);
}

TEST(OccupancyGridWallGate, WallHitBelowHardTolIsBlocked)
{
  const double res = 0.1;
  OccupancyGrid grid(res, 0.0);
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.0, 1.0));

  PlanarWallEsdf esdf(31, 11, 11, Eigen::Vector3d(0.05, 0.05, 0.05), res, 2.05);
  grid.setWallGateEsdf(esdf.view);
  WallGateConfig cfg;
  cfg.enabled = true;
  cfg.tol_hard_m = 0.10;
  cfg.tol_soft_m = 0.18;
  cfg.keep_cell_m = 0.15;
  grid.setWallGateConfig(cfg);

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.05, 0.55, 0.55);
  const float z_wall = 2.0f;  // pHit = (2.05, 0.55, 0.55), d = 0.0 < 0.10
  for (int i = 0; i < 10; ++i)
  {
    grid.integrateDepth(&z_wall, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin);
  }

  EXPECT_FALSE(grid.depthOccupied(Eigen::Vector3d(2.05, 0.55, 0.55)));
  const auto total_stats = grid.wallGateStats();
  EXPECT_EQ(total_stats.total_rays, 10u);
  EXPECT_EQ(total_stats.blocked_wall_hits, 10u);
  EXPECT_EQ(total_stats.anchor_kept_hits, 0u);
  EXPECT_EQ(total_stats.direct_hits, 0u);
}

TEST(OccupancyGridWallGate, HandrailAdjacentHumanHandPreservedByAnchorWhileIsolatedMidBandBlocked)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.0);
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 2.0, 1.0));

  // Wall at x = 2.05.
  // Camera at origin = (0.05, 1.025, 0.525) looking along +x.
  // 3-pixel horizontal row (width=3, height=1), fx=10.0, cx=1.0:
  //   u=0 -> optical x = -0.1 -> grid y = 1.025 + 0.1 * z
  //   u=1 -> optical x =  0.0 -> grid y = 1.025
  //   u=2 -> optical x = +0.1 -> grid y = 1.025 - 0.1 * z
  // Let's place:
  //   u=1 (torso): z = 1.75 -> x = 1.80 -> d = 0.25 m >= tol_soft (0.18), y = 1.025
  //   u=0 (hand near torso): z = 1.86 -> x = 1.91 -> d = 0.14 m in [0.10, 0.18), y = 1.211
  //     (dx = 0.11 m, dy = 0.186 m -> within 27-neighbor of keep_cell_m = 0.20 m? Let's use fx=20 so dy = 0.093 m!)
  //   With fx = 20.0, cx = 0.0, width = 10:
  //     u=0 (torso): optical x = 0.0, z = 1.75 -> p = (1.80, 1.025, 0.525), d = 0.25 m (direct hit + anchor)
  //     u=1 (hand):  optical x = 0.05, z = 1.86 -> p = (1.91, 0.932, 0.525), d = 0.14 m (mid-band, near torso anchor!)
  //     u=9 (isolated wall noise): optical x = 0.45, z = 1.86 -> p = (1.91, 0.188, 0.525), d = 0.14 m (mid-band, far from anchor!)
  PlanarWallEsdf esdf(61, 41, 21, Eigen::Vector3d(0.05, 0.05, 0.05), res, 2.05);
  grid.setWallGateEsdf(esdf.view);
  WallGateConfig cfg;
  cfg.enabled = true;
  cfg.tol_hard_m = 0.10;
  cfg.tol_soft_m = 0.18;
  cfg.keep_cell_m = 0.15;
  grid.setWallGateConfig(cfg);

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.05, 1.025, 0.525);
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> depth(10, nan_v);
  depth[0] = 1.75f;  // torso: d = 0.25 >= 0.18
  depth[1] = 1.86f;  // hand:  d = 0.14 in [0.10, 0.18), adjacent to torso coarse cell
  depth[9] = 1.86f;  // isolated mid-band: d = 0.14 in [0.10, 0.18), ~0.84 m away from torso

  for (int i = 0; i < 8; ++i)
  {
    grid.integrateDepth(depth.data(), 10, 1, 20.0, 20.0, 0.0, 0.0, rot, origin);
  }

  const Eigen::Vector3d p_torso(1.80, 1.025, 0.525);
  const Eigen::Vector3d p_hand(1.91, 1.025 - 0.05 * 1.86, 0.525);
  const Eigen::Vector3d p_isolated(1.91, 1.025 - 0.45 * 1.86, 0.525);

  EXPECT_TRUE(grid.depthOccupied(p_torso));
  EXPECT_TRUE(grid.depthOccupied(p_hand));
  EXPECT_FALSE(grid.depthOccupied(p_isolated));

  const auto s = grid.wallGateStats();
  EXPECT_EQ(s.total_rays, 24u);
  EXPECT_EQ(s.direct_hits, 8u);
  EXPECT_EQ(s.anchor_kept_hits, 8u);
  EXPECT_EQ(s.blocked_wall_hits, 8u);
}

TEST(OccupancyGridWallGate, OutOfEsdfAndOutsideInteriorMaskNeverBlocked)
{
  const double res = 0.1;
  OccupancyGrid grid(res, 0.0);
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.0, 1.0));

  // Small ESDF covering x in [0.05, 1.55] only, with d = 0.0 everywhere,
  // and interior_mask = 0 everywhere except x in [0.05, 0.85].
  const int nx = 16, ny = 11, nz = 11;
  std::vector<float> values(static_cast<std::size_t>(nx) * ny * nz, 0.0f);
  std::vector<std::uint8_t> mask(static_cast<std::size_t>(nx) * ny * nz, 0);
  EsdfView view;
  view.data = values.data();
  view.nx = nx;
  view.ny = ny;
  view.nz = nz;
  view.origin = Eigen::Vector3d(0.05, 0.05, 0.05);
  view.resolution = res;
  view.interior_mask = mask.data();
  for (int ix = 0; ix <= 8; ++ix)
    for (int iy = 0; iy < ny; ++iy)
      for (int iz = 0; iz < nz; ++iz)
        mask[view.linearIndex(ix, iy, iz)] = 1;

  grid.setWallGateEsdf(view);
  WallGateConfig cfg;
  cfg.enabled = true;
  cfg.tol_hard_m = 0.10;
  cfg.tol_soft_m = 0.18;
  cfg.keep_cell_m = 0.15;
  grid.setWallGateConfig(cfg);

  const Eigen::Matrix3d rot = lookXRotation();
  // Separate y rows so the longer ray does not cast free-space misses through the nearer hit.
  const Eigen::Vector3d origin_mask(0.05, 0.35, 0.55);
  const Eigen::Vector3d origin_esdf(0.05, 0.75, 0.55);

  // Case 1: Inside ESDF bounds (x = 1.25) but interior_mask == 0 -> NEVER blocked.
  const float z_outside_mask = 1.20f;
  // Case 2: Completely outside ESDF bounds (x = 2.55) -> NEVER blocked.
  const float z_outside_esdf = 2.50f;
  for (int i = 0; i < 8; ++i)
  {
    grid.integrateDepth(&z_outside_mask, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_mask);
    grid.integrateDepth(&z_outside_esdf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_esdf);
  }

  EXPECT_TRUE(grid.depthOccupied(Eigen::Vector3d(1.25, 0.35, 0.55)));
  EXPECT_TRUE(grid.depthOccupied(Eigen::Vector3d(2.55, 0.75, 0.55)));
  const auto s = grid.wallGateStats();
  EXPECT_EQ(s.unmasked_hits, 16u);
  EXPECT_EQ(s.blocked_wall_hits, 0u);
}

TEST(OccupancyGridWallGate, SeparateStaticAndDepthInflation)
{
  const double res = 0.05;
  // static_inflation = 0.15 m (3 cells), depth_inflation = 0.25 m (5 cells).
  OccupancyGrid grid(res, 0.15, 0.25);
  EXPECT_DOUBLE_EQ(grid.staticInflation(), 0.15);
  EXPECT_DOUBLE_EQ(grid.depthInflation(), 0.25);
  EXPECT_EQ(grid.staticInflationCells(), 3);
  EXPECT_EQ(grid.depthInflationCells(), 5);

  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.0, 1.0));

  // Static point at (0.525, 0.525, 0.525).
  const Eigen::Vector3d p_static(0.525, 0.525, 0.525);
  grid.addPoint(p_static);
  EXPECT_TRUE(grid.inflatedOccupied(p_static + Eigen::Vector3d(0.15, 0.0, 0.0)));   // +3 cells
  EXPECT_FALSE(grid.inflatedOccupied(p_static + Eigen::Vector3d(0.20, 0.0, 0.0)));  // +4 cells

  // Depth cell occupied at (2.025, 0.525, 0.525).
  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(1.025, 0.525, 0.525);
  const float z_obs = 1.0f;
  for (int i = 0; i < 8; ++i)
  {
    grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin);
  }
  const Eigen::Vector3d p_depth(2.025, 0.525, 0.525);
  ASSERT_TRUE(grid.depthOccupied(p_depth));
  EXPECT_TRUE(grid.inflatedOccupied(p_depth + Eigen::Vector3d(0.25, 0.0, 0.0)));   // +5 cells
  EXPECT_FALSE(grid.inflatedOccupied(p_depth + Eigen::Vector3d(0.30, 0.0, 0.0)));  // +6 cells
}

TEST(OccupancyGridWallGate, DefaultOffMatchesV1BitForBit)
{
  const double res = 0.05;
  OccupancyGrid grid_v1(res, 0.20);
  OccupancyGrid grid_off(res, 0.20);
  grid_v1.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.0, 1.0));
  grid_off.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.0, 1.0));

  // Attach ESDF to grid_off, but leave WallGateConfig default (enabled = false).
  PlanarWallEsdf esdf(61, 21, 21, Eigen::Vector3d(0.05, 0.05, 0.05), res, 2.05);
  grid_off.setWallGateEsdf(esdf.view);
  EXPECT_FALSE(grid_off.wallGateConfig().enabled);

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.05, 0.525, 0.525);
  std::vector<float> depth = {2.0f, 1.91f, 1.70f, std::numeric_limits<float>::infinity()};

  for (int frame = 0; frame < 8; ++frame)
  {
    const auto s1 = grid_v1.integrateDepth(depth.data(), 4, 1, 10.0, 10.0, 1.5, 0.0, rot, origin);
    const auto s2 = grid_off.integrateDepth(depth.data(), 4, 1, 10.0, 10.0, 1.5, 0.0, rot, origin);
    EXPECT_EQ(s1.points, s2.points);
    EXPECT_EQ(s1.cells_updated, s2.cells_updated);
    EXPECT_EQ(s1.cells_flipped, s2.cells_flipped);
  }

  const auto c1 = grid_v1.depthOccupiedCellCenters();
  const auto c2 = grid_off.depthOccupiedCellCenters();
  ASSERT_EQ(c1.size(), c2.size());
  for (std::size_t i = 0; i < c1.size(); ++i)
  {
    EXPECT_EQ(c1[i], c2[i]);
    EXPECT_FLOAT_EQ(grid_v1.depthLogOdds(c1[i]), grid_off.depthLogOdds(c2[i]));
  }
  EXPECT_EQ(grid_off.wallGateStats().total_rays, 0u);
}

TEST(OccupancyGridPhase2A, TtlExpiresOccupiedToUnknownUsingSimTime)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.15, 0.20);
  DepthLayerParams params;
  params.init_unknown = true;
  params.depth_ttl_s = 1.0;
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.0, 1.0), params);

  const Eigen::Vector3d p_obs(2.025, 0.525, 0.525);
  EXPECT_EQ(grid.depthState(p_obs), 1);  // UNKNOWN initially

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.525, 0.525, 0.525);
  const float z_obs = 1.5f;  // 0.525 + 1.5 = 2.025

  // 6 hits at t=1.00s make the cell OCCUPIED.
  for (int i = 0; i < 6; ++i)
  {
    grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 1.00 + 0.05 * i);
  }
  ASSERT_EQ(grid.depthState(p_obs), 2);  // OCCUPIED
  ASSERT_TRUE(grid.depthOccupied(p_obs));
  ASSERT_TRUE(grid.inflatedOccupied(p_obs));
  EXPECT_GT(grid.occupiedSetSize(), 0u);

  // At t=2.00s (0.75s after last hit at 1.25s <= 1.0s TTL), still OCCUPIED even if unseen.
  const float z_inf = std::numeric_limits<float>::infinity();
  const Eigen::Vector3d origin_away(0.525, 0.825, 0.525);
  const auto s_keep = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_away, 2.00);
  EXPECT_EQ(s_keep.cells_expired, 0);
  EXPECT_EQ(grid.depthState(p_obs), 2);

  // At t=2.30s (1.05s after last hit at 1.25s > 1.0s TTL), expires to UNKNOWN (1), NOT FREE (0).
  const auto s_exp = grid.integrateDepth(&z_inf, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin_away, 2.30);
  EXPECT_GT(s_exp.cells_expired, 0);
  EXPECT_EQ(grid.depthState(p_obs), 1);  // UNKNOWN
  EXPECT_FALSE(grid.depthOccupied(p_obs));
  EXPECT_FALSE(grid.inflatedOccupied(p_obs));
  EXPECT_EQ(grid.occupiedSetSize(), 0u);
}

TEST(OccupancyGridPhase2A, MissRayTransitionsUnknownToFreeAndSixHitsRequiredFromUnknown)
{
  const double res = 0.05;
  OccupancyGrid grid(res, 0.10);
  DepthLayerParams params;
  params.init_unknown = true;
  grid.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(3.0, 1.0, 1.0), params);

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.525, 0.525, 0.525);
  const Eigen::Vector3d p_mid(1.025, 0.525, 0.525);
  const Eigen::Vector3d p_end(2.025, 0.525, 0.525);

  EXPECT_EQ(grid.depthState(p_mid), 1);  // UNKNOWN
  EXPECT_EQ(grid.depthState(p_end), 1);  // UNKNOWN

  // Single hit ray to p_end: p_mid receives miss -> FREE (0); p_end receives 1 hit -> FREE (0, not OCCUPIED).
  const float z_obs = 1.5f;
  grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 0.1);
  EXPECT_EQ(grid.depthState(p_mid), 0);  // FREE
  EXPECT_EQ(grid.depthState(p_end), 0);  // FREE (1 hit < 6 hits)

  // Hits 2..5 still keep p_end below logOcc_ (FREE, not OCCUPIED).
  for (int i = 2; i <= 5; ++i)
  {
    grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 0.1 * i);
    EXPECT_EQ(grid.depthState(p_end), 0);
    EXPECT_FALSE(grid.depthOccupied(p_end));
  }

  // 6th hit flips p_end to OCCUPIED (2).
  grid.integrateDepth(&z_obs, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 0.6);
  EXPECT_EQ(grid.depthState(p_end), 2);
  EXPECT_TRUE(grid.depthOccupied(p_end));
}

TEST(OccupancyGridPhase2A, FarRangeCutAndSnapshotAndDefaultOffV1Match)
{
  const double res = 0.05;
  // 1) Far-range cut at 2.5 m ignores hit at 2.8 m and votes miss up to 2.5 m.
  OccupancyGrid grid_cut(res, 0.10);
  DepthLayerParams p_cut;
  p_cut.init_unknown = true;
  p_cut.depth_max_range_m = 2.5;
  grid_cut.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.0, 1.0), p_cut);

  const Eigen::Matrix3d rot = lookXRotation();
  const Eigen::Vector3d origin(0.525, 0.525, 0.525);
  const float z_far = 2.8f;
  for (int i = 0; i < 8; ++i)
  {
    grid_cut.integrateDepth(&z_far, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, 0.1 * i);
  }
  EXPECT_EQ(grid_cut.depthState(Eigen::Vector3d(2.025, 0.525, 0.525)), 0);  // FREE along truncated miss ray
  EXPECT_EQ(grid_cut.depthState(Eigen::Vector3d(3.325, 0.525, 0.525)), 1);  // UNKNOWN beyond 2.5 m cut
  EXPECT_FALSE(grid_cut.depthOccupied(Eigen::Vector3d(3.325, 0.525, 0.525)));

  // 2) Snapshot stays clean (zero occupiedSet_/lastSeenMs_ copy, preserves depthState) and OFF matches v1.0.
  auto snap = grid_cut.snapshot();
  EXPECT_EQ(snap->occupiedSetSize(), 0u);
  EXPECT_EQ(snap->depthState(Eigen::Vector3d(2.025, 0.525, 0.525)), 0);
  EXPECT_EQ(snap->depthState(Eigen::Vector3d(3.325, 0.525, 0.525)), 1);

  OccupancyGrid g_v1(res, 0.15);
  OccupancyGrid g_off(res, 0.15);
  g_v1.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.0, 1.0));
  g_off.enableDepthLayer(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(4.0, 1.0, 1.0));
  const float z_near = 1.5f;
  for (int i = 0; i < 6; ++i)
  {
    const auto s1 = g_v1.integrateDepth(&z_near, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin);
    const auto s2 = g_off.integrateDepth(&z_near, 1, 1, 1.0, 1.0, 0.0, 0.0, rot, origin, -1.0);
    EXPECT_EQ(s1.points, s2.points);
    EXPECT_EQ(s1.cells_updated, s2.cells_updated);
    EXPECT_EQ(s1.cells_flipped, s2.cells_flipped);
  }
  EXPECT_EQ(g_v1.depthState(Eigen::Vector3d(2.025, 0.525, 0.525)), 2);
  EXPECT_EQ(g_off.depthState(Eigen::Vector3d(2.025, 0.525, 0.525)), 2);
  EXPECT_EQ(g_off.depthState(Eigen::Vector3d(0.225, 0.225, 0.225)), 0);  // init_unknown=false -> FREE
}

}  // namespace
