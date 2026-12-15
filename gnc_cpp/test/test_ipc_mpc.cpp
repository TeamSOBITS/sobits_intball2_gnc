#include <gtest/gtest.h>

#include "sobits_intball2_gnc_cpp/guidance/ipc_mpc/ipc_mpc_solver.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{

using namespace sobits_intball2_gnc::guidance::ipc_mpc;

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


TEST(IpcMpcSolver, HorizonOneAndEmptySegIndicesFallback)
{
  IpcMpcConfig cfg;
  // N == 1 solves cleanly without w_du coupling.
  Eigen::MatrixXd p_ref1(1, 3);
  p_ref1 << 0.2, 0.0, 0.0;
  Eigen::MatrixXd v_ref1 = Eigen::MatrixXd::Zero(1, 3);
  Eigen::MatrixXd empty_H(0, 3);
  Eigen::VectorXd empty_h(0);

  const IpcMpcResult res1 = solveIpcMpc(
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
      p_ref1, v_ref1, {}, {}, empty_H, empty_h, cfg);
  ASSERT_TRUE(res1.success) << "OSQP status: " << res1.status;
  EXPECT_EQ(res1.U.rows(), 1);
  EXPECT_EQ(res1.P.rows(), 2);
  EXPECT_TRUE(res1.P.allFinite());

  // Empty seg_indices with non-empty corridors falls back to corridor 0.
  const int N = 6;
  Eigen::MatrixXd p_ref = Eigen::MatrixXd::Zero(N, 3);
  p_ref.col(0).setConstant(0.3);
  Eigen::MatrixXd v_ref = Eigen::MatrixXd::Zero(N, 3);
  SegmentCorridor cor;
  cor.lo = Eigen::Vector3d(-0.5, -0.5, -0.5);
  cor.hi = Eigen::Vector3d(0.5, 0.5, 0.5);
  const IpcMpcResult res_fb = solveIpcMpc(
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
      p_ref, v_ref, {cor}, {}, empty_H, empty_h, cfg);
  ASSERT_TRUE(res_fb.success) << "OSQP status: " << res_fb.status;
  EXPECT_TRUE(res_fb.P.allFinite());

  // seg_indices wrong length and OOB must throw std::invalid_argument.
  EXPECT_THROW(
      solveIpcMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                  p_ref, v_ref, {cor}, {0, 0}, empty_H, empty_h, cfg),
      std::invalid_argument);
  EXPECT_THROW(
      solveIpcMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                  p_ref, v_ref, {cor}, {-1, 0, 0, 0, 0, 0}, empty_H, empty_h, cfg),
      std::invalid_argument);
  EXPECT_THROW(
      solveIpcMpc(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                  p_ref, v_ref, {cor}, {0, 0, 0, 0, 0, 1}, empty_H, empty_h, cfg),
      std::invalid_argument);
}

}  // namespace

TEST(IpcMpcSolver, BasicGoalReachingAndDynamicsConsistency)
{
  const int N = 25;
  IpcMpcConfig cfg;
  cfg.dt = 0.30;
  cfg.mass = 3.216;
  cfg.v_cap = 0.24;
  cfg.j_max = 0.15;

  const Eigen::Vector3d p0 = Eigen::Vector3d::Zero();
  const Eigen::Vector3d v0 = Eigen::Vector3d::Zero();
  const Eigen::Vector3d a0 = Eigen::Vector3d::Zero();
  const Eigen::Vector3d goal(0.6, 0.2, -0.1);

  Eigen::MatrixXd p_ref(N, 3);
  p_ref.rowwise() = goal.transpose();
  Eigen::MatrixXd v_ref = Eigen::MatrixXd::Zero(N, 3);

  Eigen::MatrixXd H;
  Eigen::VectorXd h;
  makeBoxEnvelope(Eigen::Vector3d(0.18, 0.10, 0.12), H, h);

  const IpcMpcResult res =
      solveIpcMpc(p0, v0, a0, p_ref, v_ref, {}, {}, H, h, cfg);

  ASSERT_TRUE(res.success) << "OSQP status: " << res.status;
  ASSERT_EQ(res.U.rows(), N);
  ASSERT_EQ(res.U.cols(), 3);
  ASSERT_EQ(res.P.rows(), N + 1);
  ASSERT_EQ(res.V.rows(), N + 1);
  ASSERT_EQ(res.A.rows(), N + 1);
  EXPECT_TRUE(res.U.allFinite());
  EXPECT_TRUE(res.P.allFinite());
  EXPECT_TRUE(res.V.allFinite());
  EXPECT_TRUE(res.A.allFinite());
  EXPECT_GE(res.solve_time_ms, 0.0);
  EXPECT_NEAR(res.max_slack, 0.0, 1e-5);
  EXPECT_NEAR(res.max_sfc_slack, 0.0, 1e-5);

  const double dist_start = (goal - p0).norm();
  const double dist_end = (goal - res.P.row(N).transpose()).norm();
  EXPECT_LT(dist_end, 0.15 * dist_start);
  EXPECT_LE(res.U.cwiseAbs().maxCoeff(), cfg.j_max + 1e-4);
  for (int k = 1; k <= N; ++k)
  {
    EXPECT_LE(res.V.row(k).norm(), cfg.v_cap + 1e-3);
  }

  // Verify exact ZOH triple-integrator dynamics rollout.
  const double dt = cfg.dt;
  for (int r = 0; r < N; ++r)
  {
    const Eigen::RowVector3d p_exp =
        res.P.row(r) + dt * res.V.row(r) + 0.5 * dt * dt * res.A.row(r) +
        (1.0 / 6.0) * dt * dt * dt * res.U.row(r);
    const Eigen::RowVector3d v_exp =
        res.V.row(r) + dt * res.A.row(r) + 0.5 * dt * dt * res.U.row(r);
    const Eigen::RowVector3d a_exp = res.A.row(r) + dt * res.U.row(r);
    EXPECT_TRUE(res.P.row(r + 1).isApprox(p_exp, 1e-12));
    EXPECT_TRUE(res.V.row(r + 1).isApprox(v_exp, 1e-12));
    EXPECT_TRUE(res.A.row(r + 1).isApprox(a_exp, 1e-12));
  }
}

TEST(IpcMpcSolver, CorridorHalfSpaceAndAabbSatisfaction)
{
  const int N = 20;
  IpcMpcConfig cfg;
  cfg.dt = 0.35;
  cfg.max_accept_sfc_slack_m = 0.02;

  const Eigen::Vector3d p0 = Eigen::Vector3d::Zero();
  const Eigen::Vector3d v0 = Eigen::Vector3d::Zero();
  const Eigen::Vector3d a0 = Eigen::Vector3d::Zero();

  // Reference pulls to y = 0.5, while SFC half-space restricts y <= 0.15.
  Eigen::MatrixXd p_ref(N, 3);
  p_ref.rowwise() = Eigen::RowVector3d(0.5, 0.5, 0.0);
  Eigen::MatrixXd v_ref = Eigen::MatrixXd::Zero(N, 3);

  SegmentCorridor cor;
  cor.lo = Eigen::Vector3d(-0.2, -0.2, -0.2);
  cor.hi = Eigen::Vector3d(0.8, 0.4, 0.2);
  // n^T p >= n^T q with n = (0, -1, 0), q = (0, 0.15, 0) => y <= 0.15
  cor.planes.push_back(HalfSpace{Eigen::Vector3d(0.0, 0.15, 0.0), Eigen::Vector3d(0.0, -1.0, 0.0)});
  // Include a degenerate zero-normal plane to confirm it is safely skipped.
  cor.planes.push_back(HalfSpace{Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d::Zero()});

  std::vector<SegmentCorridor> corridors{cor};
  std::vector<int> seg_indices(static_cast<std::size_t>(N), 0);

  Eigen::MatrixXd H;
  Eigen::VectorXd h;
  makeBoxEnvelope(Eigen::Vector3d(0.18, 0.10, 0.12), H, h);

  const IpcMpcResult res =
      solveIpcMpc(p0, v0, a0, p_ref, v_ref, corridors, seg_indices, H, h, cfg);

  ASSERT_TRUE(res.success) << "OSQP status: " << res.status;
  EXPECT_LE(res.P.block(1, 1, N, 1).maxCoeff(), 0.15 + 2e-3);
  EXPECT_LE(res.P.block(1, 0, N, 1).maxCoeff(), 0.80 + 2e-3);
  EXPECT_GE(res.P.block(1, 2, N, 1).minCoeff(), -0.20 - 2e-3);
  EXPECT_LT(res.max_slack, 2e-3);
  EXPECT_LT(res.max_sfc_slack, 2e-3);
}

TEST(IpcMpcSolver, InscribedVelocityPolyhedronEnforcesEuclideanNormCap)
{
  // IP-M1: Pulling hard along the 3D body diagonal (1, 1, 1) and edge diagonal (1, 1, 0)
  // must keep Euclidean speed ||v_k||_2 <= v_cap (eliminating the L_inf sqrt(3)*v_cap overshoot).
  const int N = 20;
  IpcMpcConfig cfg;
  cfg.dt = 0.35;
  cfg.mass = 3.216;
  cfg.v_cap = 0.15;
  cfg.j_max = 0.25;

  Eigen::MatrixXd H;
  Eigen::VectorXd h;
  makeBoxEnvelope(Eigen::Vector3d(0.30, 0.30, 0.30), H, h);

  for (const Eigen::Vector3d& dir : {Eigen::Vector3d(1.0, 1.0, 1.0),
                                     Eigen::Vector3d(1.0, 1.0, 0.0),
                                     Eigen::Vector3d(1.0, 0.0, 0.0)})
  {
    const Eigen::Vector3d unit = dir.normalized();
    Eigen::MatrixXd p_ref(N, 3);
    Eigen::MatrixXd v_ref(N, 3);
    for (int k = 0; k < N; ++k)
    {
      p_ref.row(k) = (5.0 * unit).transpose();
      v_ref.row(k) = (0.40 * unit).transpose();
    }

    const IpcMpcResult res = solveIpcMpc(
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        p_ref, v_ref, {}, {}, H, h, cfg);
    ASSERT_TRUE(res.success) << "OSQP status: " << res.status;

    double max_speed = 0.0;
    for (int k = 1; k <= N; ++k)
    {
      const double spd = res.V.row(k).norm();
      max_speed = std::max(max_speed, spd);
      EXPECT_LE(spd, cfg.v_cap + 1e-3) << "Euclidean speed exceeded v_cap at step " << k;
    }
    EXPECT_GT(max_speed, 0.80 * cfg.v_cap);
  }
}

TEST(IpcMpcSolver, SfcSlackGateRejectsExcessiveViolation)
{
  // IP-01: Start 0.25 m outside the half-space y <= 0.0 so the QP requires large slack.
  const int N = 15;
  const Eigen::Vector3d p0(0.0, 0.25, 0.0);
  const Eigen::Vector3d v0(0.0, 0.02, 0.0);
  const Eigen::Vector3d a0 = Eigen::Vector3d::Zero();
  Eigen::MatrixXd p_ref(N, 3);
  p_ref.rowwise() = Eigen::RowVector3d(0.5, 0.2, 0.0);
  Eigen::MatrixXd v_ref = Eigen::MatrixXd::Zero(N, 3);

  SegmentCorridor cor;
  cor.lo = Eigen::Vector3d(-0.5, -0.5, -0.5);
  cor.hi = Eigen::Vector3d(1.0, 0.0, 0.5);
  cor.planes.push_back(HalfSpace{Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(0.0, -1.0, 0.0)});
  std::vector<SegmentCorridor> corridors{cor};
  std::vector<int> seg_indices(static_cast<std::size_t>(N), 0);

  Eigen::MatrixXd H;
  Eigen::VectorXd h;
  makeBoxEnvelope(Eigen::Vector3d(0.18, 0.10, 0.12), H, h);

  // Disabled gate (-1.0) reports large max_sfc_slack without failing raw QP solve.
  IpcMpcConfig cfg_open;
  cfg_open.max_accept_sfc_slack_m = -1.0;
  const IpcMpcResult res_open =
      solveIpcMpc(p0, v0, a0, p_ref, v_ref, corridors, seg_indices, H, h, cfg_open);
  ASSERT_TRUE(res_open.success);
  EXPECT_GE(res_open.max_sfc_slack, res_open.max_slack);
  EXPECT_GT(res_open.max_sfc_slack, 0.15);

  // Enabled gate (0.02 m) must reject the heavily slacked solution.
  IpcMpcConfig cfg_gated;
  cfg_gated.max_accept_sfc_slack_m = 0.02;
  const IpcMpcResult res_gated =
      solveIpcMpc(p0, v0, a0, p_ref, v_ref, corridors, seg_indices, H, h, cfg_gated);
  EXPECT_FALSE(res_gated.success);
  EXPECT_EQ(res_gated.status, "sfc_slack_exceeded");
  EXPECT_GT(res_gated.max_sfc_slack, 0.02);
}

TEST(IpcMpcSolver, ThrustEnvelopeBoundSatisfactionAndA0Projection)
{
  const int N = 20;
  IpcMpcConfig cfg;
  cfg.dt = 0.35;
  cfg.mass = 3.216;
  cfg.v_cap = 0.15;
  cfg.j_max = 0.15;

  // Initial velocity exceeds v_cap AND initial acceleration exceeds thrust envelope.
  const Eigen::Vector3d p0 = Eigen::Vector3d::Zero();
  const Eigen::Vector3d v0(0.30, -0.20, 0.12);
  const Eigen::Vector3d a0(0.20, 0.15, -0.10);

  Eigen::MatrixXd p_ref(N, 3);
  p_ref.rowwise() = Eigen::RowVector3d(2.0, -1.5, 1.0);
  Eigen::MatrixXd v_ref(N, 3);
  v_ref.rowwise() = Eigen::RowVector3d(0.20, -0.10, 0.08);

  // Asymmetric / rotated polyhedral force envelope (12 faces).
  Eigen::MatrixXd H(12, 3);
  Eigen::VectorXd h(12);
  const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
  H << 1.0, 0.0, 0.0,
      -1.0, 0.0, 0.0,
       0.0, 1.0, 0.0,
       0.0, -1.0, 0.0,
       0.0, 0.0, 1.0,
       0.0, 0.0, -1.0,
       inv_sqrt2, inv_sqrt2, 0.0,
      -inv_sqrt2, -inv_sqrt2, 0.0,
       inv_sqrt2, -inv_sqrt2, 0.0,
      -inv_sqrt2, inv_sqrt2, 0.0,
       0.0, inv_sqrt2, inv_sqrt2,
       0.0, -inv_sqrt2, -inv_sqrt2;
  h << 0.10, 0.10, 0.06, 0.06, 0.07, 0.07,
       0.08, 0.08, 0.08, 0.08, 0.065, 0.065;

  Eigen::MatrixXd warm_u = Eigen::MatrixXd::Zero(N, 3);
  const IpcMpcResult res =
      solveIpcMpc(p0, v0, a0, p_ref, v_ref, {}, {}, H, h, cfg, &warm_u);

  ASSERT_TRUE(res.success) << "OSQP status: " << res.status;
  // All accelerations (including projected a0_eff at row 0) must satisfy H * (m * a) <= h.
  for (int k = 0; k <= N; ++k)
  {
    const Eigen::Vector3d f = cfg.mass * res.A.row(k).transpose();
    const Eigen::VectorXd viol = H * f - h;
    EXPECT_LE(viol.maxCoeff(), 5e-4) << "at step k=" << k;
  }
}

TEST(IpcMpcSolver, EmptyWrenchAndEmptyCorridorSolveCleanly)
{
  const int N = 10;
  IpcMpcConfig cfg;
  Eigen::MatrixXd p_ref(N, 3);
  p_ref.rowwise() = Eigen::RowVector3d(0.3, 0.0, 0.0);
  Eigen::MatrixXd v_ref = Eigen::MatrixXd::Zero(N, 3);
  Eigen::MatrixXd empty_H(0, 3);
  Eigen::VectorXd empty_h(0);

  const IpcMpcResult res = solveIpcMpc(
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
      p_ref, v_ref, {}, {}, empty_H, empty_h, cfg);

  ASSERT_TRUE(res.success) << "OSQP status: " << res.status;
  EXPECT_EQ(res.U.rows(), N);
  EXPECT_TRUE(res.P.allFinite());
}

TEST(IpcMpcSolver, InvalidConfigsNanAndDegenerateCorridorsThrow)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const int N = 8;
  const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
  const Eigen::MatrixXd p_ref = Eigen::MatrixXd::Zero(N, 3);
  const Eigen::MatrixXd v_ref = Eigen::MatrixXd::Zero(N, 3);
  const Eigen::MatrixXd empty_H(0, 3);
  const Eigen::VectorXd empty_h(0);
  const IpcMpcConfig cfg;

  // Zero-size p_ref (horizon <= 0).
  EXPECT_THROW(
      solveIpcMpc(zero, zero, zero, Eigen::MatrixXd(0, 3), Eigen::MatrixXd(0, 3),
                  {}, {}, empty_H, empty_h, cfg),
      std::invalid_argument);

  // dt <= 0 and NaN dt.
  {
    IpcMpcConfig bad = cfg;
    bad.dt = 0.0;
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, empty_H, empty_h, bad),
                 std::invalid_argument);
    bad.dt = -0.1;
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, empty_H, empty_h, bad),
                 std::invalid_argument);
    bad.dt = nan;
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, empty_H, empty_h, bad),
                 std::invalid_argument);
  }

  // Negative weight / invalid max_iter / invalid eps / negative time_limit_s / NaN slack gate.
  {
    IpcMpcConfig bad = cfg;
    bad.w_p = -1.0;
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, empty_H, empty_h, bad),
                 std::invalid_argument);
  }
  {
    IpcMpcConfig bad = cfg;
    bad.w_s1 = nan;
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, empty_H, empty_h, bad),
                 std::invalid_argument);
  }
  {
    IpcMpcConfig bad = cfg;
    bad.max_accept_sfc_slack_m = nan;
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, empty_H, empty_h, bad),
                 std::invalid_argument);
  }
  {
    IpcMpcConfig bad = cfg;
    bad.max_iter = 0;
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, empty_H, empty_h, bad),
                 std::invalid_argument);
  }
  {
    IpcMpcConfig bad = cfg;
    bad.eps = 0.0;
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, empty_H, empty_h, bad),
                 std::invalid_argument);
  }
  {
    IpcMpcConfig bad = cfg;
    bad.time_limit_s = -1.0;
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, empty_H, empty_h, bad),
                 std::invalid_argument);
  }

  // NaN / Inf in state and reference inputs.
  EXPECT_THROW(
      solveIpcMpc(Eigen::Vector3d(nan, 0.0, 0.0), zero, zero, p_ref, v_ref,
                  {}, {}, empty_H, empty_h, cfg),
      std::invalid_argument);
  EXPECT_THROW(
      solveIpcMpc(zero, Eigen::Vector3d(0.0, inf, 0.0), zero, p_ref, v_ref,
                  {}, {}, empty_H, empty_h, cfg),
      std::invalid_argument);
  {
    Eigen::MatrixXd bad_pref = p_ref;
    bad_pref(2, 1) = nan;
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, bad_pref, v_ref, {}, {}, empty_H, empty_h, cfg),
                 std::invalid_argument);
  }

  // Mismatched or non-finite wrench envelope.
  {
    Eigen::MatrixXd bad_H = Eigen::MatrixXd::Ones(4, 3);
    Eigen::VectorXd bad_h = Eigen::VectorXd::Ones(3);
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, bad_H, bad_h, cfg),
                 std::invalid_argument);
  }
  {
    Eigen::MatrixXd H = Eigen::MatrixXd::Ones(2, 3);
    Eigen::VectorXd h(2);
    h << 1.0, nan;
    EXPECT_THROW(solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, H, h, cfg),
                 std::invalid_argument);
  }

  // seg_indices non-empty with empty corridors.
  EXPECT_THROW(
      solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, std::vector<int>(N, 0),
                  empty_H, empty_h, cfg),
      std::invalid_argument);

  // Inverted AABB corridor (lo > hi).
  {
    SegmentCorridor bad_cor;
    bad_cor.lo = Eigen::Vector3d(1.0, 0.0, 0.0);
    bad_cor.hi = Eigen::Vector3d(0.0, 1.0, 1.0);
    EXPECT_THROW(
        solveIpcMpc(zero, zero, zero, p_ref, v_ref, {bad_cor}, std::vector<int>(N, 0),
                    empty_H, empty_h, cfg),
        std::invalid_argument);
  }

  // NaN in corridor plane.
  {
    SegmentCorridor bad_cor;
    bad_cor.lo = Eigen::Vector3d(-1.0, -1.0, -1.0);
    bad_cor.hi = Eigen::Vector3d(1.0, 1.0, 1.0);
    bad_cor.planes.push_back(HalfSpace{Eigen::Vector3d(nan, 0.0, 0.0), Eigen::Vector3d(1.0, 0.0, 0.0)});
    EXPECT_THROW(
        solveIpcMpc(zero, zero, zero, p_ref, v_ref, {bad_cor}, std::vector<int>(N, 0),
                    empty_H, empty_h, cfg),
        std::invalid_argument);
  }

  // NaN in warm_start_u.
  {
    Eigen::MatrixXd bad_u = Eigen::MatrixXd::Zero(N, 3);
    bad_u(0, 2) = inf;
    EXPECT_THROW(
        solveIpcMpc(zero, zero, zero, p_ref, v_ref, {}, {}, empty_H, empty_h, cfg, &bad_u),
        std::invalid_argument);
  }
}
