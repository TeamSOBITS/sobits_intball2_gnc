#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace sobits_intball2_gnc::guidance::common
{

// GCOPTER C2 smoothed L1 hinge: psi(v) and dpsi/dv.
inline void smoothedL1(double v, double mu, double& f, double& df)
{
  if (v <= 0.0)
  {
    f = 0.0;
    df = 0.0;
  }
  else if (v < mu)
  {
    const double u = v / mu;
    const double u2 = u * u;
    f = (mu - 0.5 * v) * u2 * u;
    df = u2 * (3.0 - 2.0 * u);
  }
  else
  {
    f = v - 0.5 * mu;
    df = 1.0;
  }
}

// GCOPTER's C2 bijection tau -> T in (t_min, +inf) shifted by t_min:
//   T(tau) = t_min + ((0.5 * tau + 1) * tau + 1)          for tau > 0
//          = t_min + 1 / ((0.5 * tau - 1) * tau + 1)      for tau <= 0
inline double forwardT(double tau, double t_min)
{
  if (tau > 0.0)
  {
    return t_min + (0.5 * tau + 1.0) * tau + 1.0;
  }
  const double den = (0.5 * tau - 1.0) * tau + 1.0;
  return t_min + 1.0 / den;
}

inline double backwardT(double T, double t_min)
{
  const double dt = std::max(T - t_min, 1e-4);
  if (dt > 1.0)
  {
    return std::sqrt(2.0 * dt - 1.0) - 1.0;
  }
  return 1.0 - std::sqrt(2.0 / dt - 1.0);
}

inline double dTdTau(double tau)
{
  if (tau > 0.0)
  {
    return tau + 1.0;
  }
  const double den = (0.5 * tau - 1.0) * tau + 1.0;
  return (1.0 - tau) / (den * den);
}

// 6-DoF body-frame wrench [f_body; tau_body] under face_travel attitude assumption.
inline Eigen::Matrix<double, 6, 1> computeFaceTravelWrench6(
    const Eigen::Vector3d& vel,
    const Eigen::Vector3d& acc,
    const Eigen::Vector3d& jrk,
    double mass,
    double inertia,
    double v_eps)
{
  const double v2 = vel.squaredNorm();
  const double vr2 = v2 + v_eps * v_eps;

  Eigen::Vector3d ex;
  if (v2 > 1e-12)
  {
    ex = vel / std::sqrt(v2);
  }
  else
  {
    ex = Eigen::Vector3d(1.0, 0.0, 0.0);
  }
  Eigen::Vector3d up(0.0, 0.0, 1.0);
  if (std::abs(ex.dot(up)) > 0.99)
  {
    up = Eigen::Vector3d(0.0, 1.0, 0.0);
  }
  const Eigen::Vector3d ey = up.cross(ex).normalized();
  const Eigen::Vector3d ez = ex.cross(ey);
  Eigen::Matrix3d R;
  R.col(0) = ex;
  R.col(1) = ey;
  R.col(2) = ez;

  const Eigen::Vector3d f_body = mass * (R.transpose() * acc);
  const Eigen::Vector3d vxa = vel.cross(acc);
  const Eigen::Vector3d vxj = vel.cross(jrk);
  const Eigen::Vector3d alpha_w =
      vxj / vr2 - (2.0 * vel.dot(acc) / (vr2 * vr2)) * vxa;
  const Eigen::Vector3d tau_body = inertia * (R.transpose() * alpha_w);

  Eigen::Matrix<double, 6, 1> w;
  w.head<3>() = f_body;
  w.tail<3>() = tau_body;
  return w;
}

}  // namespace sobits_intball2_gnc::guidance::common
