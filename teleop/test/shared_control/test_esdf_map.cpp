// ESDF map: .npy / .json loading, interpolation, gradient, and the Python version's output on the real
// JEM map (test/data/shared_control_esdf_golden.csv).
#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "sobits_intball2_teleop/shared_control/esdf_map.hpp"

using namespace sobits_intball2_teleop;  // NOLINT

namespace
{
const std::string kData = TELEOP_TEST_DATA_DIR;
const std::string kMaps = TELEOP_MAPS_DIR;

std::vector<std::string> split(const std::string & line)
{
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string cell;
  while (std::getline(ss, cell, ',')) {out.push_back(cell);}
  return out;
}

double num(const std::string & s) {return s == "nan" ? std::nan("") : std::stod(s);}

std::string temp_dir()
{
  char tmpl[] = "/tmp/teleop_esdf_XXXXXX";
  const char * dir = mkdtemp(tmpl);
  if (!dir) {throw std::runtime_error("mkdtemp failed");}
  return dir;
}

void write_npy(const std::string & path, const std::vector<float> & v, const std::string & shape,
  const std::string & descr = "<f4")
{
  std::string header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
  while ((10 + header.size() + 1) % 64 != 0) {header += ' ';}
  header += '\n';
  std::ofstream f(path, std::ios::binary);
  f.write("\x93NUMPY\x01\x00", 8);
  const uint16_t n = static_cast<uint16_t>(header.size());
  f.put(static_cast<char>(n & 0xff));
  f.put(static_cast<char>(n >> 8));
  f << header;
  f.write(reinterpret_cast<const char *>(v.data()), static_cast<std::streamsize>(v.size() * 4));
}

void write_json(const std::string & path, const std::string & shape_xyz, double res = 0.05)
{
  std::ofstream f(path);
  f << "{\"format_version\": 1, \"resolution_m\": " << res
    << ", \"origin_voxel0_center_xyz_m\": [0.0, 0.0, 0.0], \"shape_xyz\": " << shape_xyz << "}\n";
}

// Plane wall: value = distance to the plane x = 0 (node values only depend on ix).
EsdfMap plane(int nx = 20, int ny = 6, int nz = 5, double res = 0.05)
{
  std::vector<float> v(static_cast<size_t>(nx) * ny * nz);
  for (int i = 0; i < nx; ++i) {
    for (int j = 0; j < ny; ++j) {
      for (int k = 0; k < nz; ++k) {v[(static_cast<size_t>(i) * ny + j) * nz + k] = static_cast<float>(i * res);}
    }
  }
  return EsdfMap(v, {nx, ny, nz}, Vec3::Zero(), res);
}

// Point obstacle at node (10, 10, 10): value = Euclidean distance between node centres.
EsdfMap point_map()
{
  const int n = 21;
  std::vector<float> v(n * n * n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      for (int k = 0; k < n; ++k) {
        v[(i * n + j) * n + k] = static_cast<float>(0.05 * std::sqrt((i - 10) * (i - 10) + (j - 10) * (j - 10) +
          (k - 10) * (k - 10)));
      }
    }
  }
  return EsdfMap(v, {n, n, n}, Vec3(-0.5, -0.5, -0.5), 0.05);
}
}  // namespace

TEST(EsdfMap, NodesReproduceTheirValuesAndThePlaneIsLinear)
{
  const auto m = plane();
  EXPECT_NEAR(m.distance(Vec3(0.35, 0.1, 0.1)), 0.35, 1e-6);
  EXPECT_NEAR(m.distance(Vec3(0.3712, 0.123, 0.077)), 0.3712, 1e-6);   // between nodes: linear in x
  const Vec3 g = m.gradient(Vec3(0.3712, 0.123, 0.077));
  EXPECT_NEAR(g.x(), 1.0, 1e-6);
  EXPECT_NEAR(g.y(), 0.0, 1e-9);
  EXPECT_NEAR(g.z(), 0.0, 1e-9);
}

TEST(EsdfMap, InsideIsTheNodeBox)
{
  const auto m = plane(10, 10, 10);
  EXPECT_TRUE(m.inside(Vec3(0.1, 0.1, 0.1)));
  EXPECT_TRUE(m.inside(Vec3(0.45, 0.45, 0.45)));   // the last node
  EXPECT_FALSE(m.inside(Vec3(-0.01, 0.1, 0.1)));
  EXPECT_FALSE(m.inside(Vec3(0.0, 99.0, 0.0)));
  EXPECT_FALSE(m.inside(Vec3(0.4501, 0.1, 0.1)));
}

TEST(EsdfMap, OutsideTheGridTheDistanceGrowsWithTheGapAndTheGradientPointsAway)
{
  const auto m = plane(10, 10, 10);
  const Vec3 edge(0.2, 0.0, 0.2), far(0.2, -1.0, 0.2);
  EXPECT_NEAR(m.distance(far), m.distance(edge) + 1.0, 1e-9);
  EXPECT_LT(m.gradient(far).y(), -0.9);
}

TEST(EsdfMap, GradientMatchesFiniteDifferencesAndPointsAwayFromTheObstacle)
{
  const auto m = point_map();
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> uni(-0.4, 0.4);
  int checked = 0;
  for (int n = 0; n < 200; ++n) {
    const Vec3 p(uni(rng) + 0.0123, uni(rng) + 0.0071, uni(rng) + 0.0033);
    // The gradient jumps across cell faces (piecewise trilinear): skip points next to one.
    const Vec3 u = (p - m.origin()) / m.resolution();
    if (((u.array() - u.array().round()).abs() < 1e-3).any()) {continue;}
    const double e = 1e-6;
    Vec3 fd;
    for (int a = 0; a < 3; ++a) {
      Vec3 dp = Vec3::Zero();
      dp[a] = e;
      fd[a] = (m.distance(p + dp) - m.distance(p - dp)) / (2 * e);
    }
    EXPECT_LT((m.gradient(p) - fd).norm(), 1e-3) << p.transpose();
    ++checked;
    if (p.norm() > 0.2) {
      const Vec3 g = m.gradient(p);
      EXPECT_GT(g.normalized().dot(p.normalized()), 0.95);
      EXPECT_NEAR(g.norm(), 1.0, 0.2);
    }
  }
  EXPECT_GT(checked, 150);
}

TEST(EsdfMap, DistanceIsContinuous)
{
  const auto m = point_map();
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> uni(-0.4, 0.4);
  for (int n = 0; n < 300; ++n) {
    const Vec3 p(uni(rng), uni(rng), uni(rng));
    const Vec3 dir = Vec3(uni(rng), uni(rng), uni(rng)).normalized();
    EXPECT_LT(std::abs(m.distance(p + 1e-6 * dir) - m.distance(p)), 1e-4);
  }
}

TEST(EsdfMap, RejectsBadArrays)
{
  EXPECT_THROW(EsdfMap(std::vector<float>(8), {2, 2, 3}, Vec3::Zero(), 0.05), std::invalid_argument);
  EXPECT_THROW(EsdfMap(std::vector<float>(4), {1, 2, 2}, Vec3::Zero(), 0.05), std::invalid_argument);
  EXPECT_THROW(EsdfMap(std::vector<float>(8), {2, 2, 2}, Vec3::Zero(), 0.0), std::invalid_argument);
  std::vector<float> nan(8, 0.0f);
  nan[3] = std::nanf("");
  EXPECT_THROW(EsdfMap(nan, {2, 2, 2}, Vec3::Zero(), 0.05), std::invalid_argument);
}

TEST(EsdfMap, LoadsNpyAndJsonAndRejectsMismatches)
{
  const auto dir = temp_dir();
  std::vector<float> v(2 * 3 * 4);
  for (size_t i = 0; i < v.size(); ++i) {v[i] = static_cast<float>(i) * 0.01f;}
  write_npy(dir + "/m.npy", v, "(2, 3, 4)");
  write_json(dir + "/m.json", "[2, 3, 4]");
  const auto m = EsdfMap::load(dir + "/m.json");
  EXPECT_EQ(m.shape(), (std::array<int, 3>{2, 3, 4}));
  EXPECT_DOUBLE_EQ(m.value(1, 2, 3), v[23]);
  EXPECT_DOUBLE_EQ(m.value(0, 1, 2), v[6]);   // C order: (ix * ny + iy) * nz + iz

  write_json(dir + "/bad_shape.json", "[2, 4, 3]");
  write_npy(dir + "/bad_shape.npy", v, "(2, 3, 4)");
  EXPECT_THROW(EsdfMap::load(dir + "/bad_shape.json"), std::runtime_error);
  write_json(dir + "/f8.json", "[2, 3, 4]");
  write_npy(dir + "/f8.npy", v, "(2, 3, 4)", "<f8");
  EXPECT_THROW(EsdfMap::load(dir + "/f8.json"), std::runtime_error);
  write_json(dir + "/short.json", "[2, 3, 4]");
  write_npy(dir + "/short.npy", std::vector<float>(10), "(2, 3, 4)");
  EXPECT_THROW(EsdfMap::load(dir + "/short.json"), std::runtime_error);
  EXPECT_THROW(EsdfMap::load(dir + "/missing.json"), std::runtime_error);
  std::ofstream(dir + "/broken.json") << "{not json";
  EXPECT_THROW(EsdfMap::load(dir + "/broken.json"), std::runtime_error);
}

TEST(EsdfMap, RealMapMatchesThePythonVersion)
{
  const auto m = EsdfMap::load(kMaps + "/jem_esdf.json");
  EXPECT_EQ(m.shape(), (std::array<int, 3>{74, 213, 78}));
  std::ifstream f(kData + "/shared_control_esdf_golden.csv");
  ASSERT_TRUE(f.good());
  std::string line;
  std::getline(f, line);
  int rows = 0, inside = 0;
  while (std::getline(f, line)) {
    const auto c = split(line);
    ASSERT_EQ(c.size(), 8u);
    const Vec3 p(num(c[0]), num(c[1]), num(c[2]));
    const bool want_inside = c[3] == "1";
    EXPECT_EQ(m.inside(p), want_inside) << "row " << rows;
    EXPECT_NEAR(m.distance(p), num(c[4]), 1e-9) << "row " << rows;
    const Vec3 g = m.gradient(p);
    // Outside the grid the gradient is a 1 mm central difference: cancellation in the last digits.
    const double tol = want_inside ? 1e-9 : 1e-6;
    for (int a = 0; a < 3; ++a) {EXPECT_NEAR(g[a], num(c[5 + a]), tol) << "row " << rows << " axis " << a;}
    ++rows;
    inside += want_inside;
  }
  EXPECT_EQ(rows, 1700);
  EXPECT_GT(inside, 1400);
}
