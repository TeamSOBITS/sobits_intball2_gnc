// CBF velocity filter: the cases of the Python version's tests (flat wall at x = 0), properties, and the
// Python version's output on the real JEM map (test/data/shared_control_cbf_golden.csv).
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "sobits_intball2_teleop/shared_control/cbf_filter.hpp"

using namespace sobits_intball2_teleop;  // NOLINT

namespace
{
const std::string kData = TELEOP_TEST_DATA_DIR;
const std::string kMaps = TELEOP_MAPS_DIR;

// Flat wall at x = 0, free space x > 0: d = x. Grid x in [0, 10], y and z in [-5, 5].
class WallX : public DistanceField
{
public:
  bool inside(const Vec3 & p) const override
  {
    return p.x() >= 0.0 && p.x() <= 10.0 && std::abs(p.y()) <= 5.0 && std::abs(p.z()) <= 5.0;
  }
  double distance(const Vec3 & p) const override {return p.x();}
  Vec3 gradient(const Vec3 &) const override {return Vec3(1.0, 0.0, 0.0);}
};

class NoGradient : public WallX
{
public:
  Vec3 gradient(const Vec3 &) const override {return Vec3::Zero();}
};

// radius 0.15 + margin 0.05: the boundary is at x = 0.2. a = 0.5 * 0.05 = 0.025 m/s^2.
const CbfParams P{0.5, 0.15, 0.05, 0.0};
constexpr double kCap = 0.05;
constexpr double kA = 0.025;
const Quat I = quat_identity();
const Quat RZ90(0.0, 0.0, std::sqrt(0.5), std::sqrt(0.5));   // body x -> reference y

CbfResult run(double x, const Vec3 & u, const Quat & q = I, const CbfParams & params = P,
  const DistanceField & field = WallX())
{
  return filter_linear(field, Vec3(x, 0.0, 0.0), q, u, kCap, kA, params);
}

std::vector<std::string> split(const std::string & line)
{
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string cell;
  while (std::getline(ss, cell, ',')) {out.push_back(cell);}
  if (!line.empty() && line.back() == ',') {out.emplace_back();}
  return out;
}

double num(const std::string & s) {return s == "nan" ? std::nan("") : std::stod(s);}

void expect_same(double got, double want, double tol, const std::string & what)
{
  if (std::isnan(want)) {
    EXPECT_TRUE(std::isnan(got)) << what;
  } else {
    EXPECT_NEAR(got, want, tol) << what;
  }
}
}  // namespace

// ---------------------------------------------------------------- the speed limit itself
TEST(CbfFilter, AllowedSpeedMatchesTheWorkedTable)
{
  const double a = 0.0155;
  const std::vector<std::pair<double, double>> table{{0.5, 0.1245}, {0.2, 0.0787}, {0.1, 0.05}, {0.05, 0.025},
    {0.0, 0.0}, {-0.05, -0.025}};
  for (const auto & [h, want] : table) {EXPECT_NEAR(allowed_approach_speed(h, 0.5, a), want, 1e-4) << h;}
}

TEST(CbfFilter, AllowedSpeedIsContinuousAndNeverExceedsEitherTerm)
{
  const double alpha = 0.5, a = 0.0155, h_star = 2 * a / (alpha * alpha);
  EXPECT_NEAR(allowed_approach_speed(h_star - 1e-9, alpha, a), allowed_approach_speed(h_star + 1e-9, alpha, a), 1e-6);
  for (int i = 0; i <= 40; ++i) {
    const double h = 0.05 * i;
    EXPECT_LE(allowed_approach_speed(h, alpha, a), alpha * h + 1e-12);
    EXPECT_LE(allowed_approach_speed(h, alpha, a), std::sqrt(2 * a * h) + 1e-12);
  }
}

// ---------------------------------------------------------------- when it must not intervene
TEST(CbfFilter, FarFromTheWallNothingChanges)
{
  const auto r = run(3.0, Vec3(-1, 0, 0));
  EXPECT_FALSE(r.intervened);
  EXPECT_EQ(r.assist, 0.0);
  EXPECT_EQ(r.linear, Vec3(-1, 0, 0));
}

TEST(CbfFilter, MovingAwayOrAlongTheWallIsUntouchedEvenNearIt)
{
  auto r = run(0.21, Vec3(1, 0, 0));
  EXPECT_FALSE(r.intervened);
  EXPECT_EQ(r.linear, Vec3(1, 0, 0));
  r = run(0.21, Vec3(0, 1, 0.5));
  EXPECT_FALSE(r.intervened);
  EXPECT_EQ(r.linear, Vec3(0, 1, 0.5));
}

TEST(CbfFilter, SlowApproachBelowTheLimitIsUntouched)
{
  EXPECT_FALSE(run(0.5, Vec3(-1, 0, 0)).intervened);   // h = 0.3: s_max = 0.122 > 0.05
}

// ---------------------------------------------------------------- when it intervenes
TEST(CbfFilter, HeadOnApproachIsLimitedToTheAllowedSpeed)
{
  const auto r = run(0.25, Vec3(-1, 0, 0));   // h = 0.05: s_max = min(0.025, 0.05) = 0.025
  EXPECT_TRUE(r.intervened);
  EXPECT_NEAR(r.h, 0.05, 1e-12);
  EXPECT_NEAR(r.allowed_speed, 0.025, 1e-12);
  EXPECT_NEAR(r.linear.x(), -0.5, 1e-12);
  EXPECT_NEAR(r.assist, 0.5, 1e-12);
}

TEST(CbfFilter, OnTheBoundaryTheApproachIsStopped)
{
  const auto r = run(0.2, Vec3(-1, 0, 0));
  EXPECT_NEAR(r.linear.x(), 0.0, 1e-12);
  EXPECT_NEAR(r.assist, 1.0, 1e-12);
}

TEST(CbfFilter, OnlyTheWallComponentIsCutInADiagonalMove)
{
  const auto r = run(0.22, Vec3(-0.7, 0.7, 0.3));
  EXPECT_TRUE(r.intervened);
  EXPECT_GT(r.linear.x(), -0.7);
  EXPECT_NEAR(r.linear.y(), 0.7, 1e-12);
  EXPECT_NEAR(r.linear.z(), 0.3, 1e-12);
}

TEST(CbfFilter, InsideTheBoundaryAnApproachIsTurnedAwayFromTheWall)
{
  const auto r = run(0.15, Vec3(-1, 0, 0));   // h = -0.05: s_max = -0.025
  EXPECT_TRUE(r.intervened);
  EXPECT_NEAR(r.linear.x(), 0.5, 1e-12);
  EXPECT_EQ(r.assist, 1.0);
}

TEST(CbfFilter, ANeutralStickNeverMovesTheVehicle)
{
  for (double x : {0.0, 0.05, 0.15, 0.2, 0.5}) {
    const auto r = run(x, Vec3::Zero());
    EXPECT_FALSE(r.intervened);
    EXPECT_EQ(r.assist, 0.0);
    EXPECT_EQ(r.linear, Vec3::Zero());
  }
}

TEST(CbfFilter, TheWallDirectionFollowsTheBodyRotation)
{
  // Rotated by +90 deg about z, body +y points to reference -x, i.e. at the wall.
  auto r = run(0.22, Vec3(0, 1, 0), RZ90);
  EXPECT_TRUE(r.intervened);
  EXPECT_LT(r.linear.y(), 1.0);
  r = run(0.22, Vec3(1, 0, 0), RZ90);   // body +x = along the wall
  EXPECT_FALSE(r.intervened);
}

TEST(CbfFilter, LagTimeMakesItStartEarlierAndLargerAlphaLetsItGetCloser)
{
  const auto late = run(0.30, Vec3(-1, 0, 0));
  const auto early = run(0.30, Vec3(-1, 0, 0), I, CbfParams{0.5, 0.15, 0.05, 1.0});
  EXPECT_LT(early.h, late.h);
  EXPECT_LE(std::abs(early.linear.x()), std::abs(late.linear.x()));
  const auto lo = run(0.22, Vec3(-1, 0, 0), I, CbfParams{0.2, 0.15, 0.05, 0.0});
  const auto hi = run(0.22, Vec3(-1, 0, 0), I, CbfParams{1.0, 0.15, 0.05, 0.0});
  EXPECT_GE(std::abs(hi.linear.x()), std::abs(lo.linear.x()));
}

// ---------------------------------------------------------------- properties
TEST(CbfFilter, OutputStaysInRangeAndMeetsTheLimit)
{
  std::mt19937 rng(0);
  std::uniform_real_distribution<double> x01(0.0, 1.0), pm1(-1.0, 1.0), ang(0.0, 2 * M_PI);
  for (int i = 0; i < 2000; ++i) {
    const double x = x01(rng);
    const Vec3 u(pm1(rng), pm1(rng), pm1(rng));
    const Quat q = quat_exp(Vec3(0, 0, ang(rng)));
    const auto r = run(x, u, q);
    EXPECT_LE(r.linear.cwiseAbs().maxCoeff(), 1.0 + 1e-9);
    const Vec3 n_body = quat_rotate(quat_conj(q), Vec3(1, 0, 0));
    const double s_out = -n_body.dot(r.linear * kCap);
    if (r.linear.cwiseAbs().maxCoeff() <= 1.0 - 1e-9) {EXPECT_LE(s_out, r.allowed_speed + 1e-9);}
    EXPECT_GE(r.assist, 0.0);
    EXPECT_LE(r.assist, 1.0);
  }
}

TEST(CbfFilter, SimulatedApproachNeverPassesTheBoundary)
{
  // Ideal vehicle that follows the command with the acceleration the filter assumes.
  for (double cap : {0.05, 0.10, 0.15}) {
    double x = 1.5, v = 0.0, lo = 1.5;
    const double dt = 0.01;
    for (int i = 0; i < 20000; ++i) {
      const auto r = filter_linear(WallX(), Vec3(x, 0, 0), I, Vec3(-1, 0, 0), cap, kA, P);
      v += std::clamp(r.linear.x() * cap - v, -kA * dt, kA * dt);
      x += v * dt;
      lo = std::min(lo, x);
    }
    EXPECT_GT(lo, 0.2 - 0.005) << cap;
    EXPECT_LT(x, 0.25) << cap;
  }
}

// ---------------------------------------------------------------- bad input: stop the translation
TEST(CbfFilter, InvalidInputStopsTheTranslation)
{
  const double nan = std::nan("");
  const WallX w;
  const std::vector<CbfResult> results{
    filter_linear(w, Vec3(1, 0, 0), I, Vec3(nan, 0, 0), kCap, kA, P),
    filter_linear(w, Vec3(1, 0, 0), I, Vec3(1, 0, 0), 0.0, kA, P),
    filter_linear(w, Vec3(1, 0, 0), I, Vec3(1, 0, 0), nan, kA, P),
    filter_linear(w, Vec3(1, 0, 0), I, Vec3(1, 0, 0), kCap, 0.0, P),
    filter_linear(w, Vec3(1, 0, 0), I, Vec3(1, 0, 0), kCap, nan, P),
    filter_linear(w, Vec3(nan, 0, 0), I, Vec3(1, 0, 0), kCap, kA, P),
    filter_linear(w, Vec3(1, 0, 0), Quat::Zero(), Vec3(1, 0, 0), kCap, kA, P),
  };
  for (const auto & r : results) {
    EXPECT_EQ(r.reason, CbfReason::InvalidInput);
    EXPECT_EQ(r.linear, Vec3::Zero());
  }
}

TEST(CbfFilter, OutsideTheMapOrWithoutAWallDirectionTheTranslationStops)
{
  auto r = run(20.0, Vec3(1, 0, 0));
  EXPECT_EQ(r.reason, CbfReason::OutOfMap);
  EXPECT_EQ(r.linear, Vec3::Zero());
  r = run(1.0, Vec3(1, 0, 0), I, P, NoGradient());
  EXPECT_EQ(r.reason, CbfReason::NoGradient);
  EXPECT_EQ(r.linear, Vec3::Zero());
  EXPECT_NEAR(r.distance, 1.0, 1e-12);
  EXPECT_STREQ(cbf_reason_name(CbfReason::OutOfMap), "out_of_map");
  EXPECT_STREQ(cbf_reason_name(CbfReason::None), "");
}

TEST(CbfFilter, ParamsAreValidated)
{
  EXPECT_NO_THROW(P.validate());
  EXPECT_THROW((CbfParams{0.0, 0.15, 0.05, 0.0}.validate()), std::invalid_argument);
  EXPECT_THROW((CbfParams{0.5, -0.1, 0.05, 0.0}.validate()), std::invalid_argument);
  EXPECT_THROW((CbfParams{0.5, 0.15, std::nan(""), 0.0}.validate()), std::invalid_argument);
  EXPECT_THROW((CbfParams{0.5, 0.15, 0.05, -1.0}.validate()), std::invalid_argument);
}

// ---------------------------------------------------------------- the Python version on the real map
TEST(CbfFilter, RealMapMatchesThePythonVersion)
{
  const auto m = EsdfMap::load(kMaps + "/jem_esdf.json");
  std::ifstream f(kData + "/shared_control_cbf_golden.csv");
  ASSERT_TRUE(f.good());
  std::string line;
  std::getline(f, line);
  int rows = 0, intervened = 0;
  while (std::getline(f, line)) {
    const auto c = split(line);
    ASSERT_EQ(c.size(), 26u) << line;
    const CbfParams prm{num(c[0]), num(c[1]), num(c[2]), num(c[3])};
    const Vec3 p(num(c[4]), num(c[5]), num(c[6]));
    const Quat q(num(c[7]), num(c[8]), num(c[9]), num(c[10]));
    const Vec3 u(num(c[11]), num(c[12]), num(c[13]));
    const auto r = filter_linear(m, p, q, u, num(c[14]), num(c[15]), prm);
    const std::string at = "row " + std::to_string(rows);
    // The Python version rotates with a matrix from scipy, this one with the quaternion: ~1e-15 apart,
    // so a case right at s_op == s_max could flip; none of the generated cases is that close.
    for (int a = 0; a < 3; ++a) {EXPECT_NEAR(r.linear[a], num(c[16 + a]), 1e-9) << at;}
    EXPECT_NEAR(r.assist, num(c[19]), 1e-9) << at;
    EXPECT_EQ(r.intervened, c[20] == "1") << at;
    EXPECT_EQ(std::string(cbf_reason_name(r.reason)), c[21]) << at;
    expect_same(r.distance, num(c[22]), 1e-9, at + " d");
    expect_same(r.h, num(c[23]), 1e-9, at + " h");
    expect_same(r.approach_speed, num(c[24]), 1e-9, at + " s_op");
    expect_same(r.allowed_speed, num(c[25]), 1e-9, at + " s_max");
    ++rows;
    intervened += r.intervened;
  }
  EXPECT_EQ(rows, 3000);
  EXPECT_GT(intervened, 300);
}
