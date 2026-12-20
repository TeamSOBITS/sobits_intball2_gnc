#ifdef STANDALONE_CORRIDOR_TEST
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace standalone_test
{
struct TestCase
{
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry()
{
  static std::vector<TestCase> r;
  return r;
}

struct Registrar
{
  Registrar(const char* name, std::function<void()> fn)
  {
    registry().push_back({name, std::move(fn)});
  }
};

inline int g_failures = 0;

inline void recordFailure(const char* file, int line, const std::string& msg)
{
  ++g_failures;
  std::cerr << "[FAIL] " << file << ":" << line << ": " << msg << "\n";
}
}  // namespace standalone_test

#define TEST(suite, name)                                                                     \
  static void suite##_##name();                                                               \
  static standalone_test::Registrar reg_##suite##_##name(#suite "." #name, suite##_##name);   \
  static void suite##_##name()

#define EXPECT_TRUE(cond)                                                                     \
  do                                                                                          \
  {                                                                                           \
    if (!(cond))                                                                              \
    {                                                                                         \
      standalone_test::recordFailure(__FILE__, __LINE__, "EXPECT_TRUE failed: " #cond);       \
    }                                                                                         \
  } while (0)

#define EXPECT_FALSE(cond) EXPECT_TRUE(!(cond))

#define ASSERT_TRUE(cond)                                                                     \
  do                                                                                          \
  {                                                                                           \
    if (!(cond))                                                                              \
    {                                                                                         \
      standalone_test::recordFailure(__FILE__, __LINE__, "ASSERT_TRUE failed: " #cond);       \
      return;                                                                                 \
    }                                                                                         \
  } while (0)

#define EXPECT_EQ(a, b)                                                                       \
  do                                                                                          \
  {                                                                                           \
    const auto _va = (a);                                                                     \
    const auto _vb = (b);                                                                     \
    if (!(_va == _vb))                                                                        \
    {                                                                                         \
      std::ostringstream _oss;                                                                \
      _oss << "EXPECT_EQ failed: " #a " (" << _va << ") != " #b " (" << _vb << ")";           \
      standalone_test::recordFailure(__FILE__, __LINE__, _oss.str());                         \
    }                                                                                         \
  } while (0)

#define ASSERT_EQ(a, b)                                                                       \
  do                                                                                          \
  {                                                                                           \
    const auto _va = (a);                                                                     \
    const auto _vb = (b);                                                                     \
    if (!(_va == _vb))                                                                        \
    {                                                                                         \
      std::ostringstream _oss;                                                                \
      _oss << "ASSERT_EQ failed: " #a " (" << _va << ") != " #b " (" << _vb << ")";           \
      standalone_test::recordFailure(__FILE__, __LINE__, _oss.str());                         \
      return;                                                                                 \
    }                                                                                         \
  } while (0)

#define EXPECT_GT(a, b)                                                                       \
  do                                                                                          \
  {                                                                                           \
    const auto _va = (a);                                                                     \
    const auto _vb = (b);                                                                     \
    if (!(_va > _vb))                                                                         \
    {                                                                                         \
      std::ostringstream _oss;                                                                \
      _oss << "EXPECT_GT failed: " #a " (" << _va << ") <= " #b " (" << _vb << ")";           \
      standalone_test::recordFailure(__FILE__, __LINE__, _oss.str());                         \
    }                                                                                         \
  } while (0)

#define EXPECT_GE(a, b)                                                                       \
  do                                                                                          \
  {                                                                                           \
    const auto _va = (a);                                                                     \
    const auto _vb = (b);                                                                     \
    if (!(_va >= _vb))                                                                        \
    {                                                                                         \
      std::ostringstream _oss;                                                                \
      _oss << "EXPECT_GE failed: " #a " (" << _va << ") < " #b " (" << _vb << ")";            \
      standalone_test::recordFailure(__FILE__, __LINE__, _oss.str());                         \
    }                                                                                         \
  } while (0)

#define EXPECT_LE(a, b)                                                                       \
  do                                                                                          \
  {                                                                                           \
    const auto _va = (a);                                                                     \
    const auto _vb = (b);                                                                     \
    if (!(_va <= _vb))                                                                        \
    {                                                                                         \
      std::ostringstream _oss;                                                                \
      _oss << "EXPECT_LE failed: " #a " (" << _va << ") > " #b " (" << _vb << ")";            \
      standalone_test::recordFailure(__FILE__, __LINE__, _oss.str());                         \
    }                                                                                         \
  } while (0)

#define EXPECT_LT(a, b)                                                                       \
  do                                                                                          \
  {                                                                                           \
    const auto _va = (a);                                                                     \
    const auto _vb = (b);                                                                     \
    if (!(_va < _vb))                                                                         \
    {                                                                                         \
      std::ostringstream _oss;                                                                \
      _oss << "EXPECT_LT failed: " #a " (" << _va << ") >= " #b " (" << _vb << ")";           \
      standalone_test::recordFailure(__FILE__, __LINE__, _oss.str());                         \
    }                                                                                         \
  } while (0)

#define EXPECT_NEAR(a, b, tol)                                                                \
  do                                                                                          \
  {                                                                                           \
    const double _va = static_cast<double>(a);                                                \
    const double _vb = static_cast<double>(b);                                                \
    if (std::abs(_va - _vb) > (tol))                                                          \
    {                                                                                         \
      std::ostringstream _oss;                                                                \
      _oss << "EXPECT_NEAR failed: |" << _va << " - " << _vb << "| > " << (tol);              \
      standalone_test::recordFailure(__FILE__, __LINE__, _oss.str());                         \
    }                                                                                         \
  } while (0)

#define EXPECT_THROW(stmt, exc_type)                                                          \
  do                                                                                          \
  {                                                                                           \
    bool _caught = false;                                                                     \
    try                                                                                       \
    {                                                                                         \
      stmt;                                                                                   \
    }                                                                                         \
    catch (const exc_type&)                                                                   \
    {                                                                                         \
      _caught = true;                                                                         \
    }                                                                                         \
    if (!_caught)                                                                             \
    {                                                                                         \
      standalone_test::recordFailure(__FILE__, __LINE__, "EXPECT_THROW did not throw");       \
    }                                                                                         \
  } while (0)
#else
#include <gtest/gtest.h>
#endif

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sobits_intball2_gnc_cpp/guidance/common/corridor_builder.hpp"

namespace
{

using sobits_intball2_gnc::guidance::common::buildCorridorPlanesFromPoints;
using sobits_intball2_gnc::guidance::common::computeOverlapChebyshevRadius;
using sobits_intball2_gnc::guidance::common::computeSegmentChebyshevRadius;
using sobits_intball2_gnc::guidance::common::CorridorBuildConfig;
using sobits_intball2_gnc::guidance::common::CorridorBuildResult;
using sobits_intball2_gnc::guidance::common::CorridorSegment;
using sobits_intball2_gnc::guidance::common::InsidePointPolicy;
using sobits_intball2_gnc::guidance::common::parseSfcBackend;
using sobits_intball2_gnc::guidance::common::SfcBackend;
using sobits_intball2_gnc::guidance::common::sfcBackendName;

bool pointInsideSegment(const CorridorSegment& seg, const Eigen::Vector3d& x, double tol = 1.0e-5)
{
  if ((x.array() < seg.lo.array() - tol).any() || (x.array() > seg.hi.array() + tol).any())
  {
    return false;
  }
  for (const auto& pl : seg.planes)
  {
    if (pl.normal.dot(x - pl.point) < -tol)
    {
      return false;
    }
  }
  return true;
}

// Lower bound on Euclidean distance from point p to convex polytope seg:
// max_k (n_out_k . p + d_k) <= dist(p, seg).
double signedClearanceLowerBound(const CorridorSegment& seg, const Eigen::Vector3d& p)
{
  double lb = -1.0e9;
  lb = std::max(lb, p.x() - seg.hi.x());
  lb = std::max(lb, seg.lo.x() - p.x());
  lb = std::max(lb, p.y() - seg.hi.y());
  lb = std::max(lb, seg.lo.y() - p.y());
  lb = std::max(lb, p.z() - seg.hi.z());
  lb = std::max(lb, seg.lo.z() - p.z());
  for (const auto& pl : seg.planes)
  {
    // pl.normal is unit inward normal; outward signed distance is -pl.normal.dot(p - pl.point).
    lb = std::max(lb, -pl.normal.dot(p - pl.point));
  }
  return lb;
}

double pointRouteDist(const Eigen::Vector3d& p, const Eigen::MatrixXd& wps)
{
  double best = 1.0e9;
  for (Eigen::Index s = 0; s + 1 < wps.rows(); ++s)
  {
    const Eigen::Vector3d a = wps.row(s).transpose();
    const Eigen::Vector3d b = wps.row(s + 1).transpose();
    const Eigen::Vector3d ab = b - a;
    const double len2 = ab.squaredNorm();
    const double t = (len2 > 1.0e-18) ? std::clamp((p - a).dot(ab) / len2, 0.0, 1.0) : 0.0;
    best = std::min(best, (p - (a + t * ab)).norm());
  }
  return best;
}

struct ClutteredScene
{
  Eigen::MatrixXd waypoints;
  Eigen::MatrixXd depth_pts;
  Eigen::MatrixXd wall_pts;
  Eigen::Vector3d world_lo;
  Eigen::Vector3d world_hi;
};

ClutteredScene makeClutteredJemScene(int n_total_pts, uint32_t seed)
{
  ClutteredScene sc;
  sc.world_lo = Eigen::Vector3d(0.0, -1.0, -1.0);
  sc.world_hi = Eigen::Vector3d(5.0, 1.0, 1.0);

  sc.waypoints.resize(7, 3);
  sc.waypoints << 0.4, 0.00, 0.00,
                  1.1, 0.25, 0.10,
                  1.8, -0.15, 0.20,
                  2.5, 0.20, -0.10,
                  3.2, -0.20, 0.15,
                  3.9, 0.10, -0.05,
                  4.5, 0.00, 0.00;

  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  auto quantize = [](double v) { return std::round(v / 0.05) * 0.05; };

  const int n_wall = n_total_pts / 2;
  const int n_depth = n_total_pts - n_wall;

  std::vector<Eigen::Vector3d> wall_vec;
  wall_vec.reserve(static_cast<std::size_t>(n_wall));
  int guard = 0;
  while (static_cast<int>(wall_vec.size()) < n_wall && guard < n_wall * 10)
  {
    ++guard;
    const int face = static_cast<int>(u01(rng) * 4.0) % 4;
    Eigen::Vector3d p;
    p.x() = quantize(0.0 + u01(rng) * 5.0);
    if (face == 0)
    {
      p.y() = quantize(-0.95);
      p.z() = quantize(-0.95 + u01(rng) * 1.9);
    }
    else if (face == 1)
    {
      p.y() = quantize(0.95);
      p.z() = quantize(-0.95 + u01(rng) * 1.9);
    }
    else if (face == 2)
    {
      p.y() = quantize(-0.95 + u01(rng) * 1.9);
      p.z() = quantize(-0.95);
    }
    else
    {
      p.y() = quantize(-0.95 + u01(rng) * 1.9);
      p.z() = quantize(0.95);
    }
    if (pointRouteDist(p, sc.waypoints) >= 0.25)
    {
      wall_vec.push_back(p);
    }
  }

  std::vector<Eigen::Vector3d> depth_vec;
  depth_vec.reserve(static_cast<std::size_t>(n_depth));
  std::vector<Eigen::Vector3d> centers;
  for (int c = 0; c < 14; ++c)
  {
    Eigen::Vector3d ctr(0.6 + u01(rng) * 3.8, -0.75 + u01(rng) * 1.5, -0.75 + u01(rng) * 1.5);
    if (pointRouteDist(ctr, sc.waypoints) >= 0.40)
    {
      centers.push_back(ctr);
    }
  }
  guard = 0;
  while (static_cast<int>(depth_vec.size()) < n_depth && guard < n_depth * 20)
  {
    ++guard;
    const auto& ctr = centers[static_cast<std::size_t>(guard) % centers.size()];
    Eigen::Vector3d p(quantize(ctr.x() + (u01(rng) - 0.5) * 0.30),
                      quantize(ctr.y() + (u01(rng) - 0.5) * 0.30),
                      quantize(ctr.z() + (u01(rng) - 0.5) * 0.30));
    if (pointRouteDist(p, sc.waypoints) >= 0.28)
    {
      depth_vec.push_back(p);
    }
  }

  sc.wall_pts.resize(static_cast<Eigen::Index>(wall_vec.size()), 3);
  for (std::size_t i = 0; i < wall_vec.size(); ++i)
  {
    sc.wall_pts.row(static_cast<Eigen::Index>(i)) = wall_vec[i].transpose();
  }
  sc.depth_pts.resize(static_cast<Eigen::Index>(depth_vec.size()), 3);
  for (std::size_t i = 0; i < depth_vec.size(); ++i)
  {
    sc.depth_pts.row(static_cast<Eigen::Index>(i)) = depth_vec[i].transpose();
  }
  return sc;
}

TEST(CorridorBuilderTest, BackendNameParsing)
{
  EXPECT_EQ(static_cast<int>(parseSfcBackend("box")), static_cast<int>(SfcBackend::kBox));
  EXPECT_EQ(static_cast<int>(parseSfcBackend("emvp")), static_cast<int>(SfcBackend::kEmvp));
  EXPECT_EQ(static_cast<int>(parseSfcBackend("firi")), static_cast<int>(SfcBackend::kFiri));
  EXPECT_EQ(std::string(sfcBackendName(SfcBackend::kBox)), std::string("box"));
  EXPECT_EQ(std::string(sfcBackendName(SfcBackend::kEmvp)), std::string("emvp"));
  EXPECT_EQ(std::string(sfcBackendName(SfcBackend::kFiri)), std::string("firi"));
  EXPECT_THROW(parseSfcBackend("invalid_backend"), std::invalid_argument);
}

TEST(CorridorBuilderTest, BackwardCompatibilityDefaultBox)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         1.0, 0.0, 0.0;

  CorridorBuildConfig cfg;
  EXPECT_EQ(static_cast<int>(cfg.sfc_backend), static_cast<int>(SfcBackend::kBox));

  // Empty point cloud
  std::vector<std::pair<Eigen::MatrixXd, double>> empty_sets;
  CorridorBuildResult res = buildCorridorPlanesFromPoints(wps, empty_sets, cfg);
  ASSERT_TRUE(res.ok);
  EXPECT_EQ(res.segments.size(), 1u);
  EXPECT_EQ(res.n_planes, 0);
  EXPECT_NEAR(res.segments[0].lo.x(), -0.35, 1e-12);
  EXPECT_NEAR(res.segments[0].hi.x(), 1.35, 1e-12);
  EXPECT_GT(computeSegmentChebyshevRadius(res.segments[0]), 0.34);
}

TEST(CorridorBuilderTest, Cb02_RelaxKeepNoBogusPlusZ)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         1.0, 0.0, 0.0;

  // Obstacle lies directly on the segment (dist == 0 < degenerate_eps)
  Eigen::MatrixXd pts(1, 3);
  pts << 0.5, 0.0, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> sets = {{pts, 0.20}};

  // RelaxKeepDegenerate must return structured failure, NOT inject a bogus +Z normal
  CorridorBuildConfig cfg_keep;
  cfg_keep.sfc_backend = SfcBackend::kBox;
  cfg_keep.inside_policy = InsidePointPolicy::RelaxKeepDegenerate;
  CorridorBuildResult res_keep = buildCorridorPlanesFromPoints(wps, sets, cfg_keep);
  EXPECT_FALSE(res_keep.ok);
  EXPECT_FALSE(res_keep.error.empty());
  EXPECT_TRUE(res_keep.segments.empty());
  for (const auto& seg : res_keep.segments)
  {
    for (const auto& pl : seg.planes)
    {
      EXPECT_FALSE(pl.normal.isApprox(Eigen::Vector3d(0.0, 0.0, 1.0), 1e-9));
    }
  }

  // RelaxSkipDegenerate skips degenerate point cleanly without injecting +Z
  CorridorBuildConfig cfg_skip;
  cfg_skip.sfc_backend = SfcBackend::kBox;
  cfg_skip.inside_policy = InsidePointPolicy::RelaxSkipDegenerate;
  CorridorBuildResult res_skip = buildCorridorPlanesFromPoints(wps, sets, cfg_skip);
  ASSERT_TRUE(res_skip.ok);
  EXPECT_EQ(res_skip.n_planes, 0);
  EXPECT_EQ(res_skip.n_relaxed, 0);
  EXPECT_EQ(res_skip.n_degenerate_skipped, 1);
}

TEST(CorridorBuilderTest, Cb02_HardClearanceSafetyFloor)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         1.0, 0.0, 0.0;
  const Eigen::Vector3d a(0.0, 0.0, 0.0);
  const Eigen::Vector3d b(1.0, 0.0, 0.0);

  // Case 1 (B3): Obstacle at dist = 0.06 m (<= 0.125 m hard floor) -> structured failure
  // for both relax policies instead of pushing the plane past waypoints a, b.
  Eigen::MatrixXd pts_infeasible(1, 3);
  pts_infeasible << 0.5, 0.06, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> sets_infeasible = {{pts_infeasible, 0.20}};

  for (InsidePointPolicy policy :
       {InsidePointPolicy::RelaxKeepDegenerate, InsidePointPolicy::RelaxSkipDegenerate})
  {
    CorridorBuildConfig cfg;
    cfg.sfc_backend = SfcBackend::kBox;
    cfg.inside_policy = policy;
    cfg.min_safe_clearance_m = 0.125;

    CorridorBuildResult res = buildCorridorPlanesFromPoints(wps, sets_infeasible, cfg);
    EXPECT_FALSE(res.ok);
    EXPECT_FALSE(res.error.empty());
  }

  // Case 2 (B3): Feasible floor-clamped obstacle at dist = 0.128 m (raw_offset = 0.123 m < 0.125 m
  // clamped to 0.125 m, leaving 0.003 m margin to segment) -> succeeds with >= 0.125 m clearance
  // and both waypoints a, b strictly inside the corridor segment.
  Eigen::MatrixXd pts_clamped(1, 3);
  pts_clamped << 0.5, 0.128, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> sets_clamped = {{pts_clamped, 0.20}};

  for (InsidePointPolicy policy :
       {InsidePointPolicy::RelaxKeepDegenerate, InsidePointPolicy::RelaxSkipDegenerate})
  {
    CorridorBuildConfig cfg;
    cfg.sfc_backend = SfcBackend::kBox;
    cfg.inside_policy = policy;
    cfg.min_safe_clearance_m = 0.125;

    CorridorBuildResult res = buildCorridorPlanesFromPoints(wps, sets_clamped, cfg);
    ASSERT_TRUE(res.ok);
    ASSERT_TRUE(res.segments.size() == 1u);
    ASSERT_TRUE(res.segments[0].planes.size() == 1u);

    const auto& pl = res.segments[0].planes[0];
    const Eigen::Vector3d occ(0.5, 0.128, 0.0);
    const double geom_clearance = pl.normal.dot(pl.point - occ);
    EXPECT_GE(pl.applied_offset_m, 0.125 - 1e-9);
    EXPECT_GE(geom_clearance, 0.125 - 1e-9);
    EXPECT_GE(res.n_floor_clamped, 1);
    EXPECT_TRUE(pointInsideSegment(res.segments[0], a, 1e-9));
    EXPECT_TRUE(pointInsideSegment(res.segments[0], b, 1e-9));
  }

  // Case 3: Obstacle at dist = 0.16 m (>= 0.125 + 0.005 m) relaxes smoothly to 0.155 m
  Eigen::MatrixXd pts_mid(1, 3);
  pts_mid << 0.5, 0.16, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> sets_mid = {{pts_mid, 0.20}};
  CorridorBuildConfig cfg_mid;
  cfg_mid.sfc_backend = SfcBackend::kBox;
  cfg_mid.inside_policy = InsidePointPolicy::RelaxSkipDegenerate;
  cfg_mid.min_safe_clearance_m = 0.125;
  CorridorBuildResult res_mid = buildCorridorPlanesFromPoints(wps, sets_mid, cfg_mid);
  ASSERT_TRUE(res_mid.ok);
  ASSERT_TRUE(res_mid.segments[0].planes.size() == 1u);
  EXPECT_NEAR(res_mid.segments[0].planes[0].applied_offset_m, 0.155, 1e-9);
  EXPECT_EQ(res_mid.n_floor_clamped, 0);
  EXPECT_TRUE(pointInsideSegment(res_mid.segments[0], a, 1e-9));
  EXPECT_TRUE(pointInsideSegment(res_mid.segments[0], b, 1e-9));
}

TEST(CorridorBuilderTest, CbM1_NormalAwareSingleWallDedup)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         1.5, 0.0, 0.0;

  // 100 points on a single flat wall at y = +0.30 m (normal = (0, -1, 0))
  // PLUS 1 obstacle point on the opposite side at y = -0.35 m (normal = (0, +1, 0))
  Eigen::MatrixXd pts(101, 3);
  int row = 0;
  for (int ix = 0; ix < 20; ++ix)
  {
    for (int iz = 0; iz < 5; ++iz)
    {
      pts.row(row++) << 0.05 + 0.075 * ix, 0.30, -0.20 + 0.10 * iz;
    }
  }
  pts.row(row++) << 0.75, -0.35, 0.0;

  std::vector<std::pair<Eigen::MatrixXd, double>> sets = {{pts, 0.20}};
  CorridorBuildConfig cfg;
  cfg.sfc_backend = SfcBackend::kBox;
  cfg.max_planes = 16;
  cfg.plane_spacing_m = 0.15;
  cfg.plane_normal_cos_thresh = 0.95;
  cfg.plane_parallel_offset_m = 0.05;

  CorridorBuildResult res = buildCorridorPlanesFromPoints(wps, sets, cfg);
  ASSERT_TRUE(res.ok);
  ASSERT_TRUE(res.segments.size() == 1u);

  int pos_y_wall_planes = 0;
  int neg_y_wall_planes = 0;
  for (const auto& pl : res.segments[0].planes)
  {
    if (pl.normal.y() < -0.95) ++pos_y_wall_planes;
    if (pl.normal.y() > 0.95) ++neg_y_wall_planes;
  }
  // Flat wall of 100 points must deduplicate cleanly instead of consuming all 16 slots
  EXPECT_EQ(pos_y_wall_planes, 1);
  EXPECT_EQ(neg_y_wall_planes, 1);
  EXPECT_LT(static_cast<int>(res.segments[0].planes.size()), 16);
}

TEST(CorridorBuilderTest, CbM1_NearParallelTighterPlaneSurvivesDedup)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         1.5, 0.0, 0.0;

  // Layer 1 (dist = 0.30 m, infl = 0.15 m) -> plane at y = 0.15 m, normal = (0, -1, 0), accepted first.
  // Layer 2 (dist = 0.35 m, infl = 0.30 m) -> plane at y = 0.05 m, normal = (0, -1, 0), 0.10 m tighter
  // along accepted.normal while plane points are only 0.10 m apart (< plane_spacing_m = 0.15 m).
  // Both planes must survive deduplication (B4: no ungated spatial OR).
  Eigen::MatrixXd pts_looser(1, 3);
  pts_looser << 0.75, 0.30, 0.0;
  Eigen::MatrixXd pts_tighter(1, 3);
  pts_tighter << 0.75, 0.35, 0.0;

  std::vector<std::pair<Eigen::MatrixXd, double>> sets = {
      {pts_looser, 0.15},
      {pts_tighter, 0.30},
  };
  CorridorBuildConfig cfg;
  cfg.sfc_backend = SfcBackend::kBox;
  cfg.max_planes = 16;
  cfg.plane_spacing_m = 0.15;
  cfg.plane_normal_cos_thresh = 0.95;
  cfg.plane_parallel_offset_m = 0.05;

  CorridorBuildResult res = buildCorridorPlanesFromPoints(wps, sets, cfg);
  ASSERT_TRUE(res.ok);
  ASSERT_TRUE(res.segments.size() == 1u);
  EXPECT_EQ(res.segments[0].planes.size(), 2u);

  // Verify the tighter plane (y <= 0.05) is present and protects pts_tighter by >= 0.30 m.
  const double clearance_tighter =
      signedClearanceLowerBound(res.segments[0], Eigen::Vector3d(0.75, 0.35, 0.0));
  EXPECT_GE(clearance_tighter, 0.30 - 1e-6);
}

TEST(CorridorBuilderTest, CbM1_TwentyDegCornerWallsSurviveDedup)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         1.5, 0.0, 0.0;

  // Two flat walls meeting at a ~20 deg dihedral angle in the YZ plane (cos(20 deg) ~= 0.9397 < 0.95).
  // Wall 1: normal (0, -1, 0), Wall 2: normal (0, -cos(20 deg), -sin(20 deg)), both at dist = 0.30 m.
  // Even though adjacent plane points are only ~0.035 m apart (< plane_spacing_m = 0.15 m),
  // both distinct-normal walls must survive CB-M1 dedup (each collapsing its 10 coplanar points to 1 plane).
  constexpr double kAngleRad = 20.0 * 3.14159265358979323846 / 180.0;
  const double c20 = std::cos(kAngleRad);
  const double s20 = std::sin(kAngleRad);

  constexpr int kPtsPerWall = 10;
  Eigen::MatrixXd pts(2 * kPtsPerWall, 3);
  for (int i = 0; i < kPtsPerWall; ++i)
  {
    const double x = 0.25 + 0.10 * static_cast<double>(i);
    pts.row(i) << x, 0.30, 0.0;
    pts.row(kPtsPerWall + i) << x, 0.30 * c20, 0.30 * s20;
  }

  std::vector<std::pair<Eigen::MatrixXd, double>> sets = {{pts, 0.20}};
  CorridorBuildConfig cfg;
  cfg.sfc_backend = SfcBackend::kBox;
  cfg.max_planes = 16;
  cfg.plane_spacing_m = 0.15;
  cfg.plane_normal_cos_thresh = 0.95;
  cfg.plane_parallel_offset_m = 0.05;

  CorridorBuildResult res = buildCorridorPlanesFromPoints(wps, sets, cfg);
  ASSERT_TRUE(res.ok);
  ASSERT_TRUE(res.segments.size() == 1u);
  EXPECT_EQ(res.segments[0].planes.size(), 2u);

  const Eigen::Vector3d n1(0.0, -1.0, 0.0);
  const Eigen::Vector3d n2(0.0, -c20, -s20);
  int match_n1 = 0;
  int match_n2 = 0;
  for (const auto& pl : res.segments[0].planes)
  {
    if (pl.normal.dot(n1) > 0.999) ++match_n1;
    if (pl.normal.dot(n2) > 0.999) ++match_n2;
  }
  EXPECT_EQ(match_n1, 1);
  EXPECT_EQ(match_n2, 1);
  EXPECT_GE(signedClearanceLowerBound(res.segments[0], Eigen::Vector3d(0.75, 0.30, 0.0)), 0.20 - 1e-6);
  EXPECT_GE(signedClearanceLowerBound(res.segments[0], Eigen::Vector3d(0.75, 0.30 * c20, 0.30 * s20)),
            0.20 - 1e-6);
}

TEST(CorridorBuilderTest, Cb01_AllThreeBackendsMultiSegmentNominal)
{
  const ClutteredScene sc = makeClutteredJemScene(2000, 42);
  std::vector<std::pair<Eigen::MatrixXd, double>> sets = {
      {sc.depth_pts, 0.20},
      {sc.wall_pts, 0.15},
  };

  for (SfcBackend backend : {SfcBackend::kBox, SfcBackend::kEmvp, SfcBackend::kFiri})
  {
    CorridorBuildConfig cfg;
    cfg.sfc_backend = backend;
    cfg.influence_m = 0.90;
    cfg.corridor_expand_m = 0.35;
    cfg.max_planes = (backend == SfcBackend::kBox) ? 16 : 64;
    cfg.voxel_half_res_m = 0.025;
    cfg.min_safe_clearance_m = 0.125;
    cfg.use_world_bounds = true;
    cfg.world_lo = sc.world_lo;
    cfg.world_hi = sc.world_hi;

    CorridorBuildResult res = buildCorridorPlanesFromPoints(sc.waypoints, sets, cfg);
    ASSERT_TRUE(res.ok);
    ASSERT_TRUE(res.segments.size() == 6u);

    for (std::size_t s = 0; s < res.segments.size(); ++s)
    {
      const auto& seg = res.segments[s];
      const Eigen::Vector3d a = sc.waypoints.row(static_cast<Eigen::Index>(s)).transpose();
      const Eigen::Vector3d b = sc.waypoints.row(static_cast<Eigen::Index>(s + 1)).transpose();
      EXPECT_TRUE(pointInsideSegment(seg, a, 1e-4));
      EXPECT_TRUE(pointInsideSegment(seg, b, 1e-4));

      const double cheb_r = computeSegmentChebyshevRadius(seg);
      EXPECT_GT(cheb_r, 0.05);

      if (s + 1 < res.segments.size())
      {
        const double ovlp_r = computeOverlapChebyshevRadius(seg, res.segments[s + 1]);
        EXPECT_GT(ovlp_r, 0.01);
      }

      // Verify full-cloud clearance across all three backends:
      // - kEmvp/kFiri enforce exact infl + half_res (0.225 / 0.175 m) via 2-layer shift + repair.
      // - kBox enforces layer infl (0.20 / 0.15 m) subject to CB-M1 parallel_offset_m (0.05 m) dedup.
      double min_depth_lb = 1.0e9;
      for (Eigen::Index i = 0; i < sc.depth_pts.rows(); ++i)
      {
        min_depth_lb = std::min(min_depth_lb,
                                signedClearanceLowerBound(seg, sc.depth_pts.row(i).transpose()));
      }
      double min_wall_lb = 1.0e9;
      for (Eigen::Index i = 0; i < sc.wall_pts.rows(); ++i)
      {
        min_wall_lb = std::min(min_wall_lb,
                               signedClearanceLowerBound(seg, sc.wall_pts.row(i).transpose()));
      }
      if (backend == SfcBackend::kBox)
      {
        // Legacy kBox caps at max_planes=16 without residual repair; verify strictly positive clearance.
        EXPECT_GT(min_depth_lb, 0.0);
        EXPECT_GT(min_wall_lb, 0.0);
      }
      else
      {
        EXPECT_GE(min_depth_lb, 0.225 - 1e-3);
        EXPECT_GE(min_wall_lb, 0.175 - 1e-3);
      }
    }
  }
}

TEST(CorridorBuilderTest, Cb01_EmvpAndFiriSingularStructuredFailure)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         1.0, 0.0, 0.0;

  // Obstacle at 0.4 mm from segment (< singular_dist_m = 1e-3)
  Eigen::MatrixXd pts(1, 3);
  pts << 0.5, 0.0004, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> sets = {{pts, 0.20}};

  for (SfcBackend backend : {SfcBackend::kEmvp, SfcBackend::kFiri})
  {
    CorridorBuildConfig cfg;
    cfg.sfc_backend = backend;
    cfg.singular_dist_m = 1.0e-3;
    CorridorBuildResult res = buildCorridorPlanesFromPoints(wps, sets, cfg);
    EXPECT_FALSE(res.ok);
    EXPECT_FALSE(res.error.empty());
  }
}

TEST(CorridorBuilderTest, Cb01_EmvpAndFiriHardFloorEnforced)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         1.0, 0.0, 0.0;

  // Case 1: Obstacle at 0.09 m (< 0.125 m hard floor) -> structured failure (no unsafe erosion)
  Eigen::MatrixXd pts_bad(1, 3);
  pts_bad << 0.5, 0.09, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> sets_bad = {{pts_bad, 0.20}};

  // Case 2: Obstacle at 0.15 m (>= 0.125 + 0.005 m) -> succeeds with clearance >= 0.125 m
  Eigen::MatrixXd pts_ok(1, 3);
  pts_ok << 0.5, 0.15, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> sets_ok = {{pts_ok, 0.20}};

  for (SfcBackend backend : {SfcBackend::kEmvp, SfcBackend::kFiri})
  {
    CorridorBuildConfig cfg;
    cfg.sfc_backend = backend;
    cfg.min_safe_clearance_m = 0.125;
    cfg.voxel_half_res_m = 0.025;

    CorridorBuildResult res_bad = buildCorridorPlanesFromPoints(wps, sets_bad, cfg);
    EXPECT_FALSE(res_bad.ok);

    CorridorBuildResult res_ok = buildCorridorPlanesFromPoints(wps, sets_ok, cfg);
    ASSERT_TRUE(res_ok.ok);
    ASSERT_TRUE(res_ok.segments.size() == 1u);
    const double lb = signedClearanceLowerBound(res_ok.segments[0], Eigen::Vector3d(0.5, 0.15, 0.0));
    EXPECT_GE(lb, 0.125 - 1e-4);
    EXPECT_GT(computeSegmentChebyshevRadius(res_ok.segments[0]), 0.05);
  }
}

TEST(CorridorBuilderTest, Cb01_OuterBoxExemptFromGrazingDeletion)
{
  // Waypoint within 2 mm of world_lo.y = 0.0, with an obstacle outside world_lo.y
  Eigen::MatrixXd wps(2, 3);
  wps << 0.5, 0.002, 0.0,
         1.5, 0.002, 0.0;

  Eigen::MatrixXd pts(2, 3);
  pts << 1.0, -0.05, 0.0,   // outside world_lo.y = 0.0
         1.0,  0.60, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> sets = {{pts, 0.20}};

  for (SfcBackend backend : {SfcBackend::kEmvp, SfcBackend::kFiri})
  {
    CorridorBuildConfig cfg;
    cfg.sfc_backend = backend;
    cfg.use_world_bounds = true;
    cfg.world_lo = Eigen::Vector3d(0.0, 0.0, -1.0);
    cfg.world_hi = Eigen::Vector3d(2.5, 1.0, 1.0);
    cfg.min_safe_clearance_m = 0.125;

    CorridorBuildResult res = buildCorridorPlanesFromPoints(wps, sets, cfg);
    ASSERT_TRUE(res.ok);
    ASSERT_TRUE(res.segments.size() == 1u);
    EXPECT_NEAR(res.segments[0].lo.y(), 0.0, 1e-12);
    EXPECT_GT(computeSegmentChebyshevRadius(res.segments[0]), 0.05);
  }
}

TEST(CorridorBuilderTest, Cb01_RepairPlanePriorityUnderMaxPlanes)
{
  const ClutteredScene sc = makeClutteredJemScene(2000, 101);
  std::vector<std::pair<Eigen::MatrixXd, double>> sets = {
      {sc.depth_pts, 0.20},
      {sc.wall_pts, 0.15},
  };

  for (SfcBackend backend : {SfcBackend::kEmvp, SfcBackend::kFiri})
  {
    CorridorBuildConfig cfg;
    cfg.sfc_backend = backend;
    cfg.influence_m = 0.90;
    cfg.max_planes = 24;
    cfg.voxel_half_res_m = 0.025;
    cfg.min_safe_clearance_m = 0.125;
    cfg.use_world_bounds = true;
    cfg.world_lo = sc.world_lo;
    cfg.world_hi = sc.world_hi;

    CorridorBuildResult res = buildCorridorPlanesFromPoints(sc.waypoints, sets, cfg);
    ASSERT_TRUE(res.ok);
    for (const auto& seg : res.segments)
    {
      EXPECT_LE(static_cast<int>(seg.planes.size()), 24);
      EXPECT_GT(computeSegmentChebyshevRadius(seg), 0.05);
      // Verify post-cap hard clearance floor (>= 0.125 m) holds for every cloud point.
      double min_lb = 1.0e9;
      for (Eigen::Index i = 0; i < sc.depth_pts.rows(); ++i)
      {
        min_lb = std::min(min_lb, signedClearanceLowerBound(seg, sc.depth_pts.row(i).transpose()));
      }
      for (Eigen::Index i = 0; i < sc.wall_pts.rows(); ++i)
      {
        min_lb = std::min(min_lb, signedClearanceLowerBound(seg, sc.wall_pts.row(i).transpose()));
      }
      EXPECT_GE(min_lb, 0.125 - 1e-4);
    }
  }
}

TEST(CorridorBuilderTest, Cb01_MaxPlanesCapReverifiesHardClearance)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         1.0, 0.0, 0.0;

  // 8 obstacle points forming a tight ring around the segment at radius 0.25 m in the YZ plane.
  // Outer box is at +-0.90 m, so at least 3+ obstacle planes are required to separate all 8 points.
  constexpr int kRingPts = 8;
  Eigen::MatrixXd pts(kRingPts, 3);
  for (int i = 0; i < kRingPts; ++i)
  {
    const double ang = 2.0 * 3.14159265358979323846 * static_cast<double>(i) / kRingPts;
    pts.row(i) << 0.5, 0.25 * std::cos(ang), 0.25 * std::sin(ang);
  }
  std::vector<std::pair<Eigen::MatrixXd, double>> sets = {{pts, 0.20}};

  for (SfcBackend backend : {SfcBackend::kEmvp, SfcBackend::kFiri})
  {
    // Sufficient plane budget succeeds and preserves hard clearance >= 0.125 m for all ring points.
    CorridorBuildConfig cfg_ok;
    cfg_ok.sfc_backend = backend;
    cfg_ok.influence_m = 0.90;
    cfg_ok.max_planes = 32;
    cfg_ok.voxel_half_res_m = 0.025;
    cfg_ok.min_safe_clearance_m = 0.125;

    CorridorBuildResult res_ok = buildCorridorPlanesFromPoints(wps, sets, cfg_ok);
    ASSERT_TRUE(res_ok.ok);
    ASSERT_TRUE(res_ok.segments.size() == 1u);
    for (int i = 0; i < kRingPts; ++i)
    {
      const double lb = signedClearanceLowerBound(res_ok.segments[0], pts.row(i).transpose());
      EXPECT_GE(lb, 0.125 - 1e-4);
    }

    // max_planes = 2 cannot separate an 8-point 360-degree ring -> MUST return structured failure (!ok)
    // instead of silently leaking < 0.125 m clearance (B2).
    CorridorBuildConfig cfg_cap = cfg_ok;
    cfg_cap.max_planes = 2;
    CorridorBuildResult res_cap = buildCorridorPlanesFromPoints(wps, sets, cfg_cap);
    EXPECT_FALSE(res_cap.ok);
    EXPECT_FALSE(res_cap.error.empty());
  }
}

TEST(CorridorBuilderTest, Cb01_GreedySetCoverPreservesOppositeWallsUnderMaxPlanes16)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         1.0, 0.0, 0.0;

  // Build an obstacle cloud with:
  // (1) A dense curved cluster on the +y side close to the midpoint (generates >16 raw facets with small dist_mid),
  // (2) Essential walls on the -y, +z, and -z sides further from the midpoint (still inside outer box +-0.90 m).
  // Midpoint-distance-only truncation under max_planes=16 would drop the opposite walls and fail hard-clearance
  // verification; Greedy Set-Cover must retain separating facets for all sides within <= 16 non-box planes.
  std::vector<Eigen::Vector3d> cloud;
  // Dense strictly-convex Fibonacci-sampled ellipsoidal shell around midpoint (0.5, 0, 0)
  // covering +y, +z, -z, and axial caps (leaving > 0.20 m interior margin after 0.225 m inward shift),
  // so every point is an extreme point in both EMVP and FIRI ellipsoid frames (> 16 uncapped facets).
  constexpr int kShellPts = 48;
  constexpr double kGoldenAngle = 2.39996322972865332;
  for (int i = 0; i < kShellPts; ++i)
  {
    const double u = 1.0 - 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(kShellPts);
    const double r_perp = std::sqrt(std::max(0.0, 1.0 - u * u));
    const double theta = kGoldenAngle * static_cast<double>(i);
    const double x = 0.5 + 0.82 * u;
    const double y = 0.48 * r_perp * std::cos(theta);
    const double z = 0.48 * r_perp * std::sin(theta);
    // Keep the -y side open for the further opposite wall below.
    if (y > -0.25)
    {
      cloud.emplace_back(x, y, z);
    }
  }
  // Essential opposite wall on -y side (strictly further from midpoint than the 0.48 m shell,
  // still inside the +-0.90 m outer box).
  for (double x : {0.25, 0.50, 0.75})
  {
    cloud.emplace_back(x, -0.58, 0.0);
    cloud.emplace_back(x, -0.58, 0.15);
    cloud.emplace_back(x, -0.58, -0.15);
  }

  Eigen::MatrixXd pts(static_cast<Eigen::Index>(cloud.size()), 3);
  for (std::size_t i = 0; i < cloud.size(); ++i)
  {
    pts.row(static_cast<Eigen::Index>(i)) = cloud[i].transpose();
  }
  std::vector<std::pair<Eigen::MatrixXd, double>> sets = {{pts, 0.20}};

  for (SfcBackend backend : {SfcBackend::kEmvp, SfcBackend::kFiri})
  {
    // Confirm the uncapped raw facet count exceeds 16 on both backends so Step 4 Greedy Set-Cover fires.
    CorridorBuildConfig cfg_uncapped;
    cfg_uncapped.sfc_backend = backend;
    cfg_uncapped.influence_m = 0.90;
    cfg_uncapped.max_planes = 64;
    cfg_uncapped.voxel_half_res_m = 0.025;
    cfg_uncapped.min_safe_clearance_m = 0.125;

    CorridorBuildResult res_uncapped = buildCorridorPlanesFromPoints(wps, sets, cfg_uncapped);
    ASSERT_TRUE(res_uncapped.ok);
    ASSERT_TRUE(res_uncapped.segments.size() == 1u);
    EXPECT_GT(res_uncapped.segments[0].planes.size(), 16u);

    CorridorBuildConfig cfg_16 = cfg_uncapped;
    cfg_16.max_planes = 16;
    CorridorBuildResult res_16 = buildCorridorPlanesFromPoints(wps, sets, cfg_16);
    ASSERT_TRUE(res_16.ok);
    ASSERT_TRUE(res_16.segments.size() == 1u);
    EXPECT_LE(res_16.segments[0].planes.size(), 16u);
    std::cout << "[GREEDY_SET_COVER] backend=" << sfcBackendName(backend)
              << " uncapped_planes=" << res_uncapped.segments[0].planes.size()
              << " capped_planes=" << res_16.segments[0].planes.size() << "\n";
    for (Eigen::Index i = 0; i < pts.rows(); ++i)
    {
      const double lb = signedClearanceLowerBound(res_16.segments[0], pts.row(i).transpose());
      EXPECT_GE(lb, 0.125 - 1e-4);
    }
  }

  // Verify max_planes = 2 on an 8-point 360-degree ring still returns ok == false.
  constexpr int kRingPts = 8;
  Eigen::MatrixXd ring_pts(kRingPts, 3);
  for (int i = 0; i < kRingPts; ++i)
  {
    const double ang = 2.0 * 3.14159265358979323846 * static_cast<double>(i) / kRingPts;
    ring_pts.row(i) << 0.5, 0.25 * std::cos(ang), 0.25 * std::sin(ang);
  }
  std::vector<std::pair<Eigen::MatrixXd, double>> ring_sets = {{ring_pts, 0.20}};
  for (SfcBackend backend : {SfcBackend::kEmvp, SfcBackend::kFiri})
  {
    CorridorBuildConfig cfg_2;
    cfg_2.sfc_backend = backend;
    cfg_2.influence_m = 0.90;
    cfg_2.max_planes = 2;
    cfg_2.voxel_half_res_m = 0.025;
    cfg_2.min_safe_clearance_m = 0.125;
    CorridorBuildResult res_2 = buildCorridorPlanesFromPoints(wps, ring_sets, cfg_2);
    EXPECT_FALSE(res_2.ok);
  }
}

TEST(CorridorBuilderTest, Cb01_TimingSanity5000Points)
{
  const ClutteredScene sc = makeClutteredJemScene(5000, 7);
  std::vector<std::pair<Eigen::MatrixXd, double>> sets = {
      {sc.depth_pts, 0.20},
      {sc.wall_pts, 0.15},
  };

  const std::vector<std::pair<SfcBackend, int>> cases = {
      {SfcBackend::kBox, 16},
      {SfcBackend::kEmvp, 64},
      {SfcBackend::kFiri, 64},
      {SfcBackend::kEmvp, 32},
      {SfcBackend::kFiri, 32},
  };

  for (const auto& [backend, max_planes] : cases)
  {
    CorridorBuildConfig cfg;
    cfg.sfc_backend = backend;
    cfg.influence_m = 0.90;
    cfg.max_planes = max_planes;
    cfg.voxel_half_res_m = 0.025;
    cfg.min_safe_clearance_m = 0.125;
    cfg.use_world_bounds = true;
    cfg.world_lo = sc.world_lo;
    cfg.world_hi = sc.world_hi;

    // Warm-up
    CorridorBuildResult warm = buildCorridorPlanesFromPoints(sc.waypoints, sets, cfg);
    ASSERT_TRUE(warm.ok);

    constexpr int kRuns = 5;
    double sum_ms = 0.0;
    int total_planes = 0;
    double min_ovlp = 1.0e9;
    for (int r = 0; r < kRuns; ++r)
    {
      const auto t0 = std::chrono::steady_clock::now();
      CorridorBuildResult res = buildCorridorPlanesFromPoints(sc.waypoints, sets, cfg);
      const auto t1 = std::chrono::steady_clock::now();
      ASSERT_TRUE(res.ok);
      sum_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
      total_planes = res.n_planes;
      for (const auto& seg : res.segments)
      {
        EXPECT_LE(static_cast<int>(seg.planes.size()), max_planes);
      }
      for (std::size_t s = 0; s + 1 < res.segments.size(); ++s)
      {
        min_ovlp = std::min(min_ovlp, computeOverlapChebyshevRadius(res.segments[s], res.segments[s + 1]));
      }
    }
    const double avg_ms = sum_ms / kRuns;
    std::cout << "[TIMING] backend=" << sfcBackendName(backend)
              << " max_planes=" << max_planes
              << " avg_ms=" << std::fixed << std::setprecision(2) << avg_ms
              << " total_planes=" << total_planes
              << " min_overlap_cheb_r=" << std::setprecision(4) << min_ovlp << "\n";
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
    double max_avg_ms = 500.0;
#else
    double max_avg_ms = 250.0;
#endif
    if (const char* env_max_ms = std::getenv("CORRIDOR_TIMING_MAX_MS"))
    {
      char* end_ptr = nullptr;
      const double parsed = std::strtod(env_max_ms, &end_ptr);
      if (end_ptr != env_max_ms && std::isfinite(parsed) && parsed > 0.0)
      {
        max_avg_ms = parsed;
      }
    }
    EXPECT_LT(avg_ms, max_avg_ms);
    EXPECT_GT(min_ovlp, 0.01);
  }
}

TEST(CorridorBuilderPhase2A, PerLayerRelaxedAndHumanHardFloorRejection)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         2.0, 0.0, 0.0;

  // Layer 0 (human/dynamic, infl=0.40 m): point at y=0.19 m -> raw_offset = 0.185 m (< 0.22 m).
  // Layer 1 (static wall, infl=0.20 m): point at y=-0.19 m -> raw_offset = 0.185 m (allowed down to 0.125 m).
  Eigen::MatrixXd human_close(1, 3);
  human_close << 1.0, 0.19, 0.0;
  Eigen::MatrixXd wall_close(1, 3);
  wall_close << 1.0, -0.19, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> layers = {
      {human_close, 0.40},
      {wall_close, 0.20},
  };

  // 1) Default OFF (human_hard_floor_m = 0.0): v1.0 behavior succeeds and tracks n_relaxed_by_layer.
  for (const SfcBackend backend : {SfcBackend::kBox, SfcBackend::kFiri})
  {
    CorridorBuildConfig cfg_off;
    cfg_off.sfc_backend = backend;
    cfg_off.min_safe_clearance_m = 0.125;
    cfg_off.human_hard_floor_m = 0.0;
    const CorridorBuildResult res_off = buildCorridorPlanesFromPoints(wps, layers, cfg_off);
    ASSERT_TRUE(res_off.ok);
    ASSERT_EQ(res_off.n_relaxed_by_layer.size(), 2u);
    EXPECT_GT(res_off.n_relaxed, 0);
    EXPECT_EQ(res_off.n_relaxed_by_layer[0] + res_off.n_relaxed_by_layer[1], res_off.n_relaxed);

    // 2) Enabled (human_hard_floor_m = 0.22 m): rejects when human layer breaches 0.22 m.
    CorridorBuildConfig cfg_on = cfg_off;
    cfg_on.human_hard_floor_m = 0.22;
    cfg_on.human_layer_index = 0;
    const CorridorBuildResult res_reject = buildCorridorPlanesFromPoints(wps, layers, cfg_on);
    EXPECT_FALSE(res_reject.ok);
  }

  // 3) Human at y=0.30 m (raw_offset = 0.295 m >= 0.22 m) + static wall at y=-0.19 m:
  //    both relax safely, human_hard_floor_m = 0.22 m succeeds, and both layers increment n_relaxed_by_layer.
  Eigen::MatrixXd human_ok(1, 3);
  human_ok << 1.0, 0.30, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> layers_ok = {
      {human_ok, 0.40},
      {wall_close, 0.20},
  };
  for (const SfcBackend backend : {SfcBackend::kBox, SfcBackend::kFiri})
  {
    CorridorBuildConfig cfg_ok;
    cfg_ok.sfc_backend = backend;
    cfg_ok.min_safe_clearance_m = 0.125;
    cfg_ok.human_hard_floor_m = 0.22;
    cfg_ok.human_layer_index = 0;
    const CorridorBuildResult res_ok = buildCorridorPlanesFromPoints(wps, layers_ok, cfg_ok);
    ASSERT_TRUE(res_ok.ok);
    ASSERT_EQ(res_ok.n_relaxed_by_layer.size(), 2u);
    EXPECT_GE(res_ok.n_relaxed_by_layer[0], 1);
    EXPECT_EQ(res_ok.n_relaxed_by_layer[0] + res_ok.n_relaxed_by_layer[1], res_ok.n_relaxed);
  }
}


TEST(CorridorBuilderTest, Pillar1_LayerHardFloorHalfResAndStaticLayerIndex)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         2.0, 0.0, 0.0;
  // Static wall at y = -0.185 m (continuous ESDF distance >= 0.180 m, but 0.185 - 0.025 = 0.160 < 0.180)
  Eigen::MatrixXd wall_pts(1, 3);
  wall_pts << 1.0, -0.185, 0.0;
  // Human point at y = 0.265 m -> with human_hard_floor_m=0.25 + half_res=0.025 = 0.275 m,
  // distance 0.265 m is strictly below 0.275 m -> must be rejected when relaxation is needed.
  Eigen::MatrixXd human_too_close(1, 3);
  human_too_close << 1.0, 0.265, 0.0;

  std::vector<std::pair<Eigen::MatrixXd, double>> layers = {
      {human_too_close, 0.35},
      {wall_pts, 0.18},
  };
  CorridorBuildConfig cfg;
  cfg.sfc_backend = SfcBackend::kBox;
  cfg.min_safe_clearance_m = 0.15;
  cfg.human_hard_floor_m = 0.25;
  cfg.human_layer_index = 0;
  cfg.static_layer_index = 1;
  cfg.voxel_half_res_m = 0.025;
  const CorridorBuildResult res_fail = buildCorridorPlanesFromPoints(wps, layers, cfg);
  EXPECT_FALSE(res_fail.ok);

  // Move human to y = 0.29 m (> 0.25 + 0.025 = 0.275 m); static wall stays at -0.185 m (static_layer_index=1 has no +half_res)
  Eigen::MatrixXd human_ok(1, 3);
  human_ok << 1.0, 0.29, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> layers_ok = {
      {human_ok, 0.35},
      {wall_pts, 0.18},
  };
  const CorridorBuildResult res_ok = buildCorridorPlanesFromPoints(wps, layers_ok, cfg);
  EXPECT_TRUE(res_ok.ok);
}

TEST(CorridorBuilderTest, BoxAddsHalfResWhenHumanHardFloorZeroExceptStaticLayerIndex)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         2.0, 0.0, 0.0;

  CorridorBuildConfig cfg;
  cfg.sfc_backend = SfcBackend::kBox;
  cfg.inside_policy = InsidePointPolicy::StrictFail;
  cfg.human_hard_floor_m = 0.0;
  cfg.static_layer_index = 1;
  cfg.voxel_half_res_m = 0.025;

  // Static layer (index 1, infl=0.20) at y=-0.21 does not add +half_res -> 0.21 > 0.20 succeeds;
  // non-static layer (index 0, infl=0.20) at y=+0.26 adds +half_res=0.025 -> >= 0.225 clearance.
  Eigen::MatrixXd depth_ok(1, 3);
  depth_ok << 1.0, 0.26, 0.0;
  Eigen::MatrixXd wall_boundary(1, 3);
  wall_boundary << 1.0, -0.21, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> layers_ok = {
      {depth_ok, 0.20},
      {wall_boundary, 0.20},
  };
  const CorridorBuildResult res_ok = buildCorridorPlanesFromPoints(wps, layers_ok, cfg);
  ASSERT_TRUE(res_ok.ok) << res_ok.error;
  ASSERT_EQ(res_ok.segments.size(), 1u);
  EXPECT_GE(signedClearanceLowerBound(res_ok.segments[0], Eigen::Vector3d(1.0, 0.26, 0.0)),
            0.225 - 1.0e-6);

  // Non-static layer (index 0, infl=0.20) at y=+0.21 adds +half_res=0.025 (target 0.225 >= 0.21) -> fails.
  Eigen::MatrixXd depth_too_close(1, 3);
  depth_too_close << 1.0, 0.21, 0.0;
  Eigen::MatrixXd wall_far(1, 3);
  wall_far << 1.0, -0.26, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> layers_fail = {
      {depth_too_close, 0.20},
      {wall_far, 0.20},
  };
  const CorridorBuildResult res_fail = buildCorridorPlanesFromPoints(wps, layers_fail, cfg);
  EXPECT_FALSE(res_fail.ok);
}

TEST(CorridorBuilderTest, FiriStaticLayerIndexSuppressesHalfResOnlyForStaticLayer)
{
  Eigen::MatrixXd wps(2, 3);
  wps << 0.0, 0.0, 0.0,
         2.0, 0.0, 0.0;

  CorridorBuildConfig cfg;
  cfg.sfc_backend = SfcBackend::kFiri;
  cfg.inside_policy = InsidePointPolicy::StrictFail;
  cfg.human_hard_floor_m = 0.0;
  cfg.static_layer_index = 1;
  cfg.voxel_half_res_m = 0.025;

  // Static layer (index 1, infl=0.20) at y=-0.21 has +half_res suppressed (target 0.20 < 0.21) -> succeeds;
  // non-static layer (index 0, infl=0.20) at y=+0.26 adds +half_res=0.025 -> >= 0.225 clearance.
  Eigen::MatrixXd depth_ok(1, 3);
  depth_ok << 1.0, 0.26, 0.0;
  Eigen::MatrixXd wall_boundary(1, 3);
  wall_boundary << 1.0, -0.21, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> layers_ok = {
      {depth_ok, 0.20},
      {wall_boundary, 0.20},
  };
  const CorridorBuildResult res_ok = buildCorridorPlanesFromPoints(wps, layers_ok, cfg);
  ASSERT_TRUE(res_ok.ok) << res_ok.error;
  ASSERT_EQ(res_ok.segments.size(), 1u);
  EXPECT_GE(signedClearanceLowerBound(res_ok.segments[0], Eigen::Vector3d(1.0, 0.26, 0.0)),
            0.225 - 1.0e-4);

  // Non-static layer (index 0, infl=0.20) at y=+0.21 still adds +half_res=0.025 (target 0.225 >= 0.21) -> fails.
  Eigen::MatrixXd depth_too_close(1, 3);
  depth_too_close << 1.0, 0.21, 0.0;
  Eigen::MatrixXd wall_far(1, 3);
  wall_far << 1.0, -0.26, 0.0;
  std::vector<std::pair<Eigen::MatrixXd, double>> layers_fail = {
      {depth_too_close, 0.20},
      {wall_far, 0.20},
  };
  const CorridorBuildResult res_fail = buildCorridorPlanesFromPoints(wps, layers_fail, cfg);
  EXPECT_FALSE(res_fail.ok);
}

TEST(CorridorBuilder, StartEscapeStaticFloorAlignmentBoxAndFiri)
{
  Eigen::MatrixXd wps(3, 3);
  wps << 0.0, 0.0, 0.0,
         1.0, 0.0, 0.0,
         2.0, 0.0, 0.0;

  // Static wall at y = +0.11 m near start (0.10 < dist <= 0.125 m)
  Eigen::MatrixXd wall_start(1, 3);
  wall_start << 0.05, 0.11, 0.0;
  Eigen::MatrixXd empty_depth(0, 3);
  std::vector<std::pair<Eigen::MatrixXd, double>> layers_start = {
      {empty_depth, 0.25},
      {wall_start, 0.20},
  };

  for (SfcBackend backend : {SfcBackend::kBox, SfcBackend::kFiri})
  {
    CorridorBuildConfig cfg;
    cfg.sfc_backend = backend;
    cfg.min_safe_clearance_m = 0.125;
    cfg.static_layer_index = 1;
    cfg.human_layer_index = 0;
    cfg.human_hard_floor_m = 0.25;
    cfg.voxel_half_res_m = 0.025;

    // Without start-escape floor, 0.11 m fails (< 0.125 m)
    const CorridorBuildResult res_default = buildCorridorPlanesFromPoints(wps, layers_start, cfg);
    EXPECT_FALSE(res_default.ok);

    // With start_escape_static_floor_m = 0.10, segment 0 static wall at 0.11 m passes
    cfg.start_escape_static_floor_m = 0.10;
    cfg.start_escape_max_m = 0.25;
    const CorridorBuildResult res_escape = buildCorridorPlanesFromPoints(wps, layers_start, cfg);
    EXPECT_TRUE(res_escape.ok);

    // Static wall < 0.10 m still fails safely
    Eigen::MatrixXd wall_too_close(1, 3);
    wall_too_close << 0.05, 0.09, 0.0;
    std::vector<std::pair<Eigen::MatrixXd, double>> layers_too_close = {
        {empty_depth, 0.25},
        {wall_too_close, 0.20},
    };
    EXPECT_FALSE(buildCorridorPlanesFromPoints(wps, layers_too_close, cfg).ok);

    // Normal segment (segment 1) at 0.11 m still fails (never relaxed outside start escape)
    Eigen::MatrixXd wall_seg1(1, 3);
    wall_seg1 << 1.5, 0.11, 0.0;
    std::vector<std::pair<Eigen::MatrixXd, double>> layers_seg1 = {
        {empty_depth, 0.25},
        {wall_seg1, 0.20},
    };
    EXPECT_FALSE(buildCorridorPlanesFromPoints(wps, layers_seg1, cfg).ok);

    // Dynamic/human layer near start at 0.11 m still fails (never relaxed)
    Eigen::MatrixXd dyn_start(1, 3);
    dyn_start << 0.05, 0.11, 0.0;
    Eigen::MatrixXd empty_wall(0, 3);
    std::vector<std::pair<Eigen::MatrixXd, double>> layers_dyn = {
        {dyn_start, 0.25},
        {empty_wall, 0.20},
    };
    EXPECT_FALSE(buildCorridorPlanesFromPoints(wps, layers_dyn, cfg).ok);
  }
}

}  // namespace

#ifdef STANDALONE_CORRIDOR_TEST
int main()
{
  int passed = 0;
  for (const auto& tc : standalone_test::registry())
  {
    const int before = standalone_test::g_failures;
    std::cout << "[ RUN      ] " << tc.name << "\n";
    try
    {
      tc.fn();
    }
    catch (const std::exception& e)
    {
      standalone_test::recordFailure(__FILE__, __LINE__, std::string("Unhandled exception: ") + e.what());
    }
    if (standalone_test::g_failures == before)
    {
      std::cout << "[       OK ] " << tc.name << "\n";
      ++passed;
    }
    else
    {
      std::cout << "[  FAILED  ] " << tc.name << "\n";
    }
  }
  const int total = static_cast<int>(standalone_test::registry().size());
  std::cout << "[==========] " << passed << "/" << total << " tests passed ("
            << standalone_test::g_failures << " assertion failures).\n";
  return standalone_test::g_failures == 0 ? 0 : 1;
}
#endif
