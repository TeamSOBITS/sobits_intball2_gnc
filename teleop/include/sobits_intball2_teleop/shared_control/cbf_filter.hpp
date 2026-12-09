#ifndef SOBITS_INTBALL2_TELEOP__SHARED_CONTROL__CBF_FILTER_HPP_
#define SOBITS_INTBALL2_TELEOP__SHARED_CONTROL__CBF_FILTER_HPP_
// Velocity filter with a control barrier function (CBF): keep the vehicle away from walls. ROS-free.
//
//   h = d - r - m - tau * max(s_op, 0)   room left before the safety boundary
//       d      ESDF distance at the vehicle position (reference frame, e.g. iss_body)
//       r, m   vehicle radius, margin
//       s_op   speed at which the operator's command approaches the wall
//       tau    lag between the commanded and the real motion (0 = ignore)
//   n = grad d / |grad d|   unit vector pointing away from the nearest wall
//   Allowed approach speed:
//       h >= 0 :  s_max = min(alpha * h, sqrt(2 * a * h))      (a = braking acceleration)
//       h <  0 :  s_max = alpha * h   (< 0: the command must move AWAY from the wall)
//   If the operator approaches faster than s_max, only the component along n is corrected:
//       v = v_op + (s_op - s_max) * n
//   Motion along the wall is untouched. A neutral stick (zero translation) stays zero.
//
// This limits the velocity COMMAND; the vehicle's controller produces the thrust that follows it. It
// is not a guarantee: it assumes the controller tracks the command (see tau and the margin).
#include <limits>

#include "sobits_intball2_teleop/core/quat_math.hpp"
#include "sobits_intball2_teleop/shared_control/esdf_map.hpp"

namespace sobits_intball2_teleop
{
struct CbfParams
{
  double alpha = 0.5;          // [1/s] how fast the room may shrink
  double robot_radius = 0.15;  // [m] (not measured)
  double margin = 0.05;        // [m] the ESDF is centre-to-centre: the surface is about res/2 closer
  double lag_time = 0.0;       // [s] tau
  void validate() const;       // throws std::invalid_argument
};

enum class CbfReason {None, InvalidInput, OutOfMap, NoGradient};
const char * cbf_reason_name(CbfReason reason);   // "", "invalid_input", "out_of_map", "no_gradient"

struct CbfResult
{
  Vec3 linear = Vec3::Zero();   // body frame, fraction of the speed cap
  double assist = 0.0;          // 0 = no intervention .. 1
  bool intervened = false;
  CbfReason reason = CbfReason::None;
  double distance = std::numeric_limits<double>::quiet_NaN();       // d [m]
  double h = std::numeric_limits<double>::quiet_NaN();              // room left [m]
  double approach_speed = 0.0;                                      // s_op [m/s]
  double allowed_speed = std::numeric_limits<double>::quiet_NaN();  // s_max [m/s]
};

// s_max(h) [m/s]: how fast the vehicle may approach a wall with room h left.
double allowed_approach_speed(double h, double alpha, double braking_accel);

// Filter the operator's translation. On bad input (non-finite values, speed_cap or braking_accel not
// positive), outside the map or without a wall direction, the translation is stopped (zero) and
// `reason` says why.
//   field         distance map in the reference frame
//   p             vehicle position in the reference frame [m]
//   q             vehicle orientation (body -> reference), [x, y, z, w]
//   linear_cmd    operator's translation, body frame, fraction of the speed cap, each in [-1, 1]
//   speed_cap     speed at fraction 1 [m/s]
//   braking_accel deceleration the filter assumes [m/s^2] (the weakest axis at the current level)
CbfResult filter_linear(
  const DistanceField & field, const Vec3 & p, const Quat & q, const Vec3 & linear_cmd, double speed_cap,
  double braking_accel, const CbfParams & params);
}  // namespace sobits_intball2_teleop
#endif
