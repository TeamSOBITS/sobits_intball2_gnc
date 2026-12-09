#include "sobits_intball2_teleop/shared_control/cbf_filter.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sobits_intball2_teleop
{
namespace
{
constexpr double kMinGradient = 1e-6;
}  // namespace

void CbfParams::validate() const
{
  if (!(std::isfinite(alpha) && alpha > 0.0)) {throw std::invalid_argument("shared_control: alpha must be > 0");}
  if (!(std::isfinite(robot_radius) && robot_radius >= 0.0)) {
    throw std::invalid_argument("shared_control: robot_radius must be >= 0");
  }
  if (!(std::isfinite(margin) && margin >= 0.0)) {throw std::invalid_argument("shared_control: margin must be >= 0");}
  if (!(std::isfinite(lag_time) && lag_time >= 0.0)) {
    throw std::invalid_argument("shared_control: lag_time must be >= 0");
  }
}

const char * cbf_reason_name(CbfReason reason)
{
  switch (reason) {
    case CbfReason::None: return "";
    case CbfReason::InvalidInput: return "invalid_input";
    case CbfReason::OutOfMap: return "out_of_map";
    case CbfReason::NoGradient: return "no_gradient";
  }
  return "";
}

double allowed_approach_speed(double h, double alpha, double braking_accel)
{
  if (h < 0.0) {return alpha * h;}
  return std::min(alpha * h, std::sqrt(2.0 * braking_accel * h));
}

CbfResult filter_linear(
  const DistanceField & field, const Vec3 & p, const Quat & q, const Vec3 & u, double speed_cap,
  double braking_accel, const CbfParams & params)
{
  CbfResult res;
  if (!p.allFinite() || !q.allFinite() || q.norm() < 1e-9 || !u.allFinite() || !std::isfinite(speed_cap) ||
    speed_cap <= 0.0 || !std::isfinite(braking_accel) || braking_accel <= 0.0)
  {
    res.reason = CbfReason::InvalidInput;
    return res;
  }
  if (!field.inside(p)) {
    res.reason = CbfReason::OutOfMap;
    return res;
  }

  const double d = field.distance(p);
  const Vec3 g = field.gradient(p);
  const double gn = g.norm();
  res.distance = d;
  if (!(gn >= kMinGradient)) {
    res.reason = CbfReason::NoGradient;
    return res;
  }
  // Away from the wall, in the body frame: rotate by the inverse of body -> reference.
  const Vec3 n_body = quat_rotate(quat_conj(q.normalized()), g / gn);

  const Vec3 v_op = u * speed_cap;
  const double s_op = -n_body.dot(v_op);   // > 0: approaching
  const double h = d - params.robot_radius - params.margin - params.lag_time * std::max(s_op, 0.0);
  const double s_max = allowed_approach_speed(h, params.alpha, braking_accel);
  res.h = h;
  res.approach_speed = s_op;
  res.allowed_speed = s_max;

  if (s_op <= s_max || (u.array() == 0.0).all()) {   // safe as commanded, or a neutral stick
    res.linear = u;
    return res;
  }

  Vec3 v = v_op + (s_op - s_max) * n_body;
  const double top = v.cwiseAbs().maxCoeff() / speed_cap;
  if (top > 1.0) {v = v / top;}   // keep the direction: scale the whole vector, not each axis
  res.linear = v / speed_cap;
  res.assist = std::min(1.0, (v - v_op).norm() / speed_cap);
  res.intervened = true;
  return res;
}
}  // namespace sobits_intball2_teleop
