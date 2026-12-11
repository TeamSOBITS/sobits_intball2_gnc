#include <gtest/gtest.h>

#include "sobits_intball2_gnc_cpp/guidance/dial_mpc/dial_mpc_solver.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{

using namespace sobits_intball2_gnc::guidance::dial_mpc;

void makeStraightRef(const Eigen::Vector3d& p0,
                     const Eigen::Vector3d& goal,
                     int horizon,
                     double dt,
                     double v_max,
                     Eigen::MatrixXd& p_ref,
                     Eigen::MatrixXd& v_ref)
{
  const Eigen::Vector3d diff = goal - p0;
  const double dist = diff.norm();
  const Eigen::Vector3d dir = (dist > 1e-9) ? Eigen::Vector3d(diff / dist) : Eigen::Vector3d::Zero();
  p_ref.resize(horizon + 1, 3);
  v_ref.resize(horizon + 1, 3);
  double s = 0.0;
  for (int k = 0; k <= horizon; ++k)
  {
    const double rem = std::max(0.0, dist - s);
    const double v_mag = std::min(v_max, std::sqrt(2.0 * 0.015 * rem));
    p_ref.row(k) = (p0 + dir * std::min(s, dist)).transpose();
    v_ref.row(k) = (rem > 1e-3) ? Eigen::RowVector3d((dir * v_mag).transpose()) : Eigen::RowVector3d::Zero();
    s = std::min(dist, s + v_mag * dt);
  }
}

void makeBoxEnvelope(const Eigen::Vector3d& f_max, Eigen::MatrixXd& H, Eigen::VectorXd& h)
{
  H.resize(6, 3);
  h.resize(6);
  H << 1.0, 0.0, 0.0,
      -1.0, 0.0, 0.0,
       0.0, 1.0, 0.0,
       0.0, -1.0, 0.0,
       0.0, 0.0, 1.0,
       0.0, 0.0, -1.0;
  h << f_max.x(), f_max.x(), f_max.y(), f_max.y(), f_max.z(), f_max.z();
}

}  // namespace

TEST(DialMpcSolver, ProjectAccelToEnvelopeRadialScaling)
{
  Eigen::MatrixXd H;
  Eigen::VectorXd h;
  makeBoxEnvelope(Eigen::Vector3d(0.10, 0.05, 0.06), H, h);
  const double mass = 2.0;

  // Inside envelope: unchanged.
  const Eigen::Vector3d a_in(0.02, -0.01, 0.015);
  EXPECT_TRUE(projectAccelToEnvelope(a_in, mass, H, h).isApprox(a_in, 1e-12));

  // Outside envelope: radially scaled to satisfy H * (m * a) <= h.
  const Eigen::Vector3d a_out(0.20, 0.10, -0.10);
  const Eigen::Vector3d a_proj = projectAccelToEnvelope(a_out, mass, H, h);
  const Eigen::VectorXd viol = H * (mass * a_proj) - h;
  EXPECT_LE(viol.maxCoeff(), 1e-9);
  EXPECT_GT(a_proj.norm(), 0.0);
  // Preserves direction.
  EXPECT_NEAR(a_proj.normalized().dot(a_out.normalized()), 1.0, 1e-12);

  // Empty envelope: unchanged.
  Eigen::MatrixXd empty_H(0, 3);
  Eigen::VectorXd empty_h(0);
  EXPECT_TRUE(projectAccelToEnvelope(a_out, mass, empty_H, empty_h).isApprox(a_out, 1e-12));
}

TEST(DialMpcSolver, QueryEsdfTrilinearInterpolationAndClamping)
{
  // 2x2x2 grid where f(x, y, z) = x + 2*y + 3*z on [0, 1]^3 with resolution 1.0.
  std::vector<float> grid(8, 0.0f);
  for (int ix = 0; ix < 2; ++ix)
  {
    for (int iy = 0; iy < 2; ++iy)
    {
      for (int iz = 0; iz < 2; ++iz)
      {
        const std::size_t idx = (static_cast<std::size_t>(ix) * 2 + static_cast<std::size_t>(iy)) * 2 +
                                static_cast<std::size_t>(iz);
        grid[idx] = static_cast<float>(ix + 2 * iy + 3 * iz);
      }
    }
  }
  EsdfView esdf;
  esdf.data = grid.data();
  esdf.nx = 2;
  esdf.ny = 2;
  esdf.nz = 2;
  esdf.origin = Eigen::Vector3d::Zero();
  esdf.resolution = 1.0;

  EXPECT_NEAR(queryEsdfTrilinear(esdf, Eigen::Vector3d(0.25, 0.5, 0.75)),
              0.25 + 2.0 * 0.5 + 3.0 * 0.75, 1e-6);
  // Clamping outside bounds.
  EXPECT_NEAR(queryEsdfTrilinear(esdf, Eigen::Vector3d(-5.0, -5.0, -5.0)), 0.0, 1e-6);
  EXPECT_NEAR(queryEsdfTrilinear(esdf, Eigen::Vector3d(5.0, 5.0, 5.0)), 6.0, 1e-6);
}

TEST(DialMpcSolver, DeterminismBySeedAndSolveIdx)
{
  DialMpcConfig cfg;
  cfg.horizon = 15;
  cfg.h_node = 5;
  cfg.n_sample = 64;
  cfg.n_diffuse = 3;
  cfg.seed = 77;
  cfg.solve_idx = 4;

  Eigen::MatrixXd p_ref, v_ref;
  makeStraightRef(Eigen::Vector3d::Zero(), Eigen::Vector3d(1.0, 0.2, -0.1),
                  cfg.horizon, cfg.dt, cfg.v_max, p_ref, v_ref);
  Eigen::MatrixXd u_init = Eigen::MatrixXd::Zero(cfg.h_node + 1, 3);
  Eigen::MatrixXd H;
  Eigen::VectorXd h;
  makeBoxEnvelope(cfg.mass * cfg.a_max_axis, H, h);
  Eigen::MatrixXd obs(0, 3);
  EsdfView esdf;

  const DialMpcResult r1 = solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                                        Eigen::Vector3d::Zero(), p_ref, v_ref, u_init,
                                        H, h, obs, esdf, cfg);
  const DialMpcResult r2 = solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                                        Eigen::Vector3d::Zero(), p_ref, v_ref, u_init,
                                        H, h, obs, esdf, cfg);

  EXPECT_EQ(r1.u_knots, r2.u_knots);
  EXPECT_EQ(r1.a_seq, r2.a_seq);
  EXPECT_EQ(r1.p_seq, r2.p_seq);
  EXPECT_DOUBLE_EQ(r1.cost, r2.cost);

  cfg.solve_idx = 5;
  const DialMpcResult r3 = solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                                        Eigen::Vector3d::Zero(), p_ref, v_ref, u_init,
                                        H, h, obs, esdf, cfg);
  EXPECT_FALSE(r1.u_knots.isApprox(r3.u_knots, 0.0));
}

TEST(DialMpcSolver, ZeroDivisionGuardWithZeroSigma)
{
  DialMpcConfig cfg;
  cfg.horizon = 10;
  cfg.h_node = 4;
  cfg.n_sample = 32;
  cfg.n_diffuse = 3;
  cfg.sigma_scale = 0.0;

  Eigen::MatrixXd p_ref = Eigen::MatrixXd::Zero(cfg.horizon + 1, 3);
  Eigen::MatrixXd v_ref = Eigen::MatrixXd::Zero(cfg.horizon + 1, 3);
  Eigen::MatrixXd u_init = Eigen::MatrixXd::Constant(cfg.h_node + 1, 3, 0.25);
  Eigen::MatrixXd H(0, 3);
  Eigen::VectorXd h(0);
  Eigen::MatrixXd obs(0, 3);
  EsdfView esdf;

  const DialMpcResult res = solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                                         Eigen::Vector3d::Zero(), p_ref, v_ref, u_init,
                                         H, h, obs, esdf, cfg);
  EXPECT_TRUE(res.u_knots.allFinite());
  EXPECT_TRUE(res.a_seq.allFinite());
  EXPECT_TRUE(res.p_seq.allFinite());
  EXPECT_TRUE(std::isfinite(res.cost));
  EXPECT_TRUE(res.u_knots.isApprox(u_init, 1e-12));
}

TEST(DialMpcSolver, PointCloudObstacleAvoidance)
{
  DialMpcConfig cfg;
  cfg.horizon = 25;
  cfg.h_node = 6;
  cfg.n_sample = 512;
  cfg.n_diffuse = 8;
  cfg.obs_safe_dist = 0.38;
  cfg.obs_hard_dist = 0.22;
  cfg.seed = 42;
  cfg.solve_idx = 0;

  Eigen::MatrixXd p_ref = Eigen::MatrixXd::Zero(cfg.horizon + 1, 3);
  Eigen::MatrixXd v_ref = Eigen::MatrixXd::Zero(cfg.horizon + 1, 3);
  for (int k = 0; k <= cfg.horizon; ++k)
  {
    p_ref(k, 0) = 1.8 * static_cast<double>(k) / static_cast<double>(cfg.horizon);
    v_ref(k, 0) = 0.15;
  }
  Eigen::MatrixXd u_init = Eigen::MatrixXd::Zero(cfg.h_node + 1, 3);
  Eigen::MatrixXd H;
  Eigen::VectorXd h;
  makeBoxEnvelope(cfg.mass * cfg.a_max_axis, H, h);

  Eigen::MatrixXd obs(3, 3);
  obs << 0.80,  0.00, 0.00,
         0.80,  0.05, 0.00,
         0.80, -0.05, 0.00;
  EsdfView esdf;

  const DialMpcResult res = solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d(0.10, 0.0, 0.0),
                                         Eigen::Vector3d::Zero(), p_ref, v_ref, u_init,
                                         H, h, obs, esdf, cfg);
  EXPECT_FALSE(res.collided);
  EXPECT_GE(res.min_obs_dist, cfg.obs_hard_dist);
}

TEST(DialMpcSolver, InvalidInputsThrow)
{
  DialMpcConfig cfg;
  cfg.horizon = 10;
  cfg.h_node = 4;
  Eigen::MatrixXd p_ref = Eigen::MatrixXd::Zero(cfg.horizon + 1, 3);
  Eigen::MatrixXd v_ref = Eigen::MatrixXd::Zero(cfg.horizon + 1, 3);
  Eigen::MatrixXd u_init = Eigen::MatrixXd::Zero(cfg.h_node + 1, 3);
  Eigen::MatrixXd H(0, 3);
  Eigen::VectorXd h(0);
  Eigen::MatrixXd obs(0, 3);
  EsdfView esdf;

  // NaN in p0.
  EXPECT_THROW(
      solveDialMpc(Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0),
                   Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                   p_ref, v_ref, u_init, H, h, obs, esdf, cfg),
      std::invalid_argument);

  // Wrong p_ref rows.
  Eigen::MatrixXd bad_pref = Eigen::MatrixXd::Zero(cfg.horizon, 3);
  EXPECT_THROW(
      solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                   bad_pref, v_ref, u_init, H, h, obs, esdf, cfg),
      std::invalid_argument);

  // Mismatched wrench_H_world and wrench_h.
  Eigen::MatrixXd bad_H = Eigen::MatrixXd::Ones(4, 3);
  Eigen::VectorXd bad_h = Eigen::VectorXd::Ones(3);
  EXPECT_THROW(
      solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                   p_ref, v_ref, u_init, bad_H, bad_h, obs, esdf, cfg),
      std::invalid_argument);
}

TEST(DialMpcSolver, BoundaryValidationEsdfConfigAndUInit)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();

  // Invalid EsdfView: tiny resolution (1e-320) whose reciprocal overflows to inf.
  std::vector<float> grid(8, 1.0f);
  EsdfView tiny_esdf;
  tiny_esdf.data = grid.data();
  tiny_esdf.nx = 2;
  tiny_esdf.ny = 2;
  tiny_esdf.nz = 2;
  tiny_esdf.resolution = 1e-320;
  EXPECT_FALSE(tiny_esdf.valid());
  EXPECT_EQ(queryEsdfTrilinear(tiny_esdf, Eigen::Vector3d::Zero()),
            std::numeric_limits<double>::infinity());

  // Invalid EsdfView: null data or NaN origin, and non-finite query point.
  EsdfView empty_esdf;
  EXPECT_FALSE(empty_esdf.valid());
  EXPECT_EQ(queryEsdfTrilinear(empty_esdf, Eigen::Vector3d::Zero()),
            std::numeric_limits<double>::infinity());

  EsdfView valid_esdf;
  valid_esdf.data = grid.data();
  valid_esdf.nx = 2;
  valid_esdf.ny = 2;
  valid_esdf.nz = 2;
  valid_esdf.resolution = 1.0;
  EXPECT_EQ(queryEsdfTrilinear(valid_esdf, Eigen::Vector3d(nan, 0.0, 0.0)),
            std::numeric_limits<double>::infinity());

  EsdfView nan_origin_esdf = valid_esdf;
  nan_origin_esdf.origin = Eigen::Vector3d(nan, 0.0, 0.0);
  EXPECT_FALSE(nan_origin_esdf.valid());
  EXPECT_EQ(queryEsdfTrilinear(nan_origin_esdf, Eigen::Vector3d::Zero()),
            std::numeric_limits<double>::infinity());

  // Common valid inputs for solveDialMpc throw checks.
  DialMpcConfig cfg;
  cfg.horizon = 10;
  cfg.h_node = 4;
  Eigen::MatrixXd p_ref = Eigen::MatrixXd::Zero(cfg.horizon + 1, 3);
  Eigen::MatrixXd v_ref = Eigen::MatrixXd::Zero(cfg.horizon + 1, 3);
  Eigen::MatrixXd u_init = Eigen::MatrixXd::Zero(cfg.h_node + 1, 3);
  Eigen::MatrixXd H(0, 3);
  Eigen::VectorXd h(0);
  Eigen::MatrixXd obs(0, 3);

  // Tiny esdf_resolution in solveDialMpc throws std::invalid_argument.
  EXPECT_THROW(
      solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                   p_ref, v_ref, u_init, H, h, obs, tiny_esdf, cfg),
      std::invalid_argument);

  // Invalid EsdfView with data != nullptr (nx == 0 or NaN origin) throws std::invalid_argument.
  EsdfView bad_dim_esdf = valid_esdf;
  bad_dim_esdf.nx = 0;
  EXPECT_THROW(
      solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                   p_ref, v_ref, u_init, H, h, obs, bad_dim_esdf, cfg),
      std::invalid_argument);
  EXPECT_THROW(
      solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                   p_ref, v_ref, u_init, H, h, obs, nan_origin_esdf, cfg),
      std::invalid_argument);

  // NaN in u_init throws std::invalid_argument.
  Eigen::MatrixXd nan_u_init = u_init;
  nan_u_init(0, 0) = nan;
  EXPECT_THROW(
      solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                   p_ref, v_ref, nan_u_init, H, h, obs, empty_esdf, cfg),
      std::invalid_argument);

  // NaN / negative in DialMpcConfig scalars throws std::invalid_argument.
  {
    DialMpcConfig bad_cfg = cfg;
    bad_cfg.w_pos = nan;
    EXPECT_THROW(
        solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                     p_ref, v_ref, u_init, H, h, obs, empty_esdf, bad_cfg),
        std::invalid_argument);
  }
  {
    DialMpcConfig bad_cfg = cfg;
    bad_cfg.v_max = nan;
    EXPECT_THROW(
        solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                     p_ref, v_ref, u_init, H, h, obs, empty_esdf, bad_cfg),
        std::invalid_argument);
  }
  {
    DialMpcConfig bad_cfg = cfg;
    bad_cfg.obs_safe_dist = -0.1;
    EXPECT_THROW(
        solveDialMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                     p_ref, v_ref, u_init, H, h, obs, empty_esdf, bad_cfg),
        std::invalid_argument);
  }
}
