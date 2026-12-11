#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "sobits_intball2_gnc_cpp/guidance/astrobee_qp/astrobee_qp_solver.hpp"

namespace
{

using sobits_intball2_gnc::guidance::astrobee_qp::AstrobeeQpConfig;
using sobits_intball2_gnc::guidance::astrobee_qp::HalfSpace;
using sobits_intball2_gnc::guidance::astrobee_qp::SegmentCorridor;
using sobits_intball2_gnc::guidance::astrobee_qp::solveAstrobeeQp;

double evalPoly7(const std::vector<double>& coeffs_flat, int n_seg, int ax, int s, double tau,
                 int deriv)
{
  const std::size_t base = static_cast<std::size_t>((ax * n_seg + s) * 8);
  double val = 0.0;
  for (int k = deriv; k < 8; ++k)
  {
    double c = 1.0;
    for (int m = 0; m < deriv; ++m) c *= static_cast<double>(k - m);
    val += coeffs_flat[base + static_cast<std::size_t>(k)] * c * std::pow(tau, k - deriv);
  }
  return val;
}

TEST(AstrobeeQpSolver, SolvesTwoSegmentHermiteQpWithWrenchAndWarmStart)
{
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

  AstrobeeQpConfig cfg;
  cfg.p0 = Eigen::Vector3d(0.0, 0.0, 0.0);
  cfg.v0 = Eigen::Vector3d(0.04, 0.0, 0.0);
  cfg.a0 = Eigen::Vector3d::Zero();
  cfg.p_end = Eigen::Vector3d(1.0, 0.0, 0.2);
  cfg.v_tail = Eigen::Vector3d::Zero();
  cfg.n_corridor_samples = 9;
  cfg.fix_var_scale = true;

  const auto res = solveAstrobeeQp(seg_times, corridors, H, h, cfg);
  ASSERT_TRUE(res.success) << "status=" << res.status;
  ASSERT_EQ(res.knot_vals_flat.size(), static_cast<std::size_t>(3 * 3 * 4));
  ASSERT_EQ(res.coeffs_flat.size(), static_cast<std::size_t>(3 * 2 * 8));

  for (int ax = 0; ax < 3; ++ax)
  {
    EXPECT_NEAR(evalPoly7(res.coeffs_flat, 2, ax, 0, 0.0, 0), cfg.p0[ax], 1e-3);
    EXPECT_NEAR(evalPoly7(res.coeffs_flat, 2, ax, 1, 1.0, 0), cfg.p_end[ax], 1e-3);
    EXPECT_NEAR(evalPoly7(res.coeffs_flat, 2, ax, 0, 0.0, 1) / seg_times[0], cfg.v0[ax], 1e-3);
    EXPECT_NEAR(evalPoly7(res.coeffs_flat, 2, ax, 1, 1.0, 1) / seg_times[1], cfg.v_tail[ax], 1e-3);
    // C2 continuity across interior junction
    EXPECT_NEAR(evalPoly7(res.coeffs_flat, 2, ax, 0, 1.0, 0),
                evalPoly7(res.coeffs_flat, 2, ax, 1, 0.0, 0), 1e-4);
    EXPECT_NEAR(evalPoly7(res.coeffs_flat, 2, ax, 0, 1.0, 1) / seg_times[0],
                evalPoly7(res.coeffs_flat, 2, ax, 1, 0.0, 1) / seg_times[1], 1e-4);
    EXPECT_NEAR(evalPoly7(res.coeffs_flat, 2, ax, 0, 1.0, 2) / (seg_times[0] * seg_times[0]),
                evalPoly7(res.coeffs_flat, 2, ax, 1, 0.0, 2) / (seg_times[1] * seg_times[1]), 1e-4);
  }

  // Warm-started re-solve must also succeed.
  const auto res_warm = solveAstrobeeQp(seg_times, corridors, H, h, cfg, res.knot_vals_flat);
  ASSERT_TRUE(res_warm.success) << "warm status=" << res_warm.status;
}

TEST(AstrobeeQpSolver, RejectsInvalidInputs)
{
  std::vector<SegmentCorridor> cors(1);
  cors[0].lo = Eigen::Vector3d(-1.0, -1.0, -1.0);
  cors[0].hi = Eigen::Vector3d(2.0, 1.0, 1.0);
  AstrobeeQpConfig cfg;
  cfg.p0 = Eigen::Vector3d::Zero();
  cfg.p_end = Eigen::Vector3d(1.0, 0.0, 0.0);
  Eigen::MatrixXd empty_H(0, 3);
  Eigen::VectorXd empty_h(0);

  EXPECT_THROW(solveAstrobeeQp({}, {}, empty_H, empty_h, cfg), std::invalid_argument);
  EXPECT_THROW(solveAstrobeeQp({0.0}, cors, empty_H, empty_h, cfg), std::invalid_argument);

  AstrobeeQpConfig nan_cfg = cfg;
  nan_cfg.p0.y() = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(solveAstrobeeQp({5.0}, cors, empty_H, empty_h, nan_cfg), std::invalid_argument);

  auto bad_cors = cors;
  bad_cors[0].lo.z() = 5.0;
  EXPECT_THROW(solveAstrobeeQp({5.0}, bad_cors, empty_H, empty_h, cfg), std::invalid_argument);

  AstrobeeQpConfig bad_samp = cfg;
  bad_samp.n_corridor_samples = 1;
  EXPECT_THROW(solveAstrobeeQp({5.0}, cors, empty_H, empty_h, bad_samp), std::invalid_argument);

  std::vector<double> nan_warm(3 * 2 * 4, std::numeric_limits<double>::quiet_NaN());
  EXPECT_THROW(solveAstrobeeQp({5.0}, cors, empty_H, empty_h, cfg, nan_warm), std::invalid_argument);
}

}  // namespace
