#ifndef SOBITS_INTBALL2_TELEOP__BACKEND__TELEOP_NODE_HPP_
#define SOBITS_INTBALL2_TELEOP__BACKEND__TELEOP_NODE_HPP_
// Teleop backend: operator keys -> moving reference on /gnc/trajectory_setpoint.
//
// Wires the ROS-free reference generator to TF, the guidance goal status, the JAXA ctl status and
// the trajectory topic, runs the enable/stop state machine, and talks to the RViz panel through
// JSON on /gnc/teleop/key_state and /gnc/teleop/state.
//
// Start it only while no /gnc/move_to goal is running: while one is, input is ignored and nothing
// is published.
//
// Shared control (off at start, parameter shared_control.enabled): while on, the translation part of
// every input (panel keys, Joy-Con, ...) is limited by the CBF filter so the vehicle slows down before
// a wall (shared_control/cbf_filter.hpp). Turned on and off with the std_srvs/SetBool service
// /gnc/teleop/set_shared_control; the state shows whether it is on and how much it changed the command.
#include <action_msgs/msg/goal_status_array.hpp>
#include <ib2_msgs/msg/ctl_status.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2/buffer_core.h>
#include <tf2_msgs/msg/tf_message.hpp>
#include <trajectory_msgs/msg/multi_dof_joint_trajectory.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <memory>
#include <optional>
#include <string>

#include "sobits_intball2_teleop/core/input_lease.hpp"
#include "sobits_intball2_teleop/core/link.hpp"
#include "sobits_intball2_teleop/core/reference.hpp"
#include "sobits_intball2_teleop/shared_control/cbf_filter.hpp"

namespace sobits_intball2_teleop
{
struct Pose
{
  Vec3 p;
  Quat q;
  double stamp;   // header stamp [s] on the TF publisher's clock
};

class TeleopNode : public rclcpp::Node
{
public:
  explicit TeleopNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

  // One control tick (public so tests can drive it without waiting for the timer).
  void tick();
  TeleopLink & link() {return link_;}

private:
  enum class Phase {Idle, Run, Stopping, Hold};

  double now_seconds();
  std::optional<Pose> pose() const;
  bool ctl_idle(double now) const;
  bool guidance_blocked(double now) const;
  std::pair<std::vector<double>, FanDutyStatus> fan_snapshot();
  TeleopLimits limits_for(int speed_level, int accel_level) const;
  void apply_levels(const KeyState & key);
  void publish_state(Status status);
  void go_idle(Status status);
  void publish_setpoint(const Setpoint & sp);
  void publish_marker(const Setpoint & sp, Status status);
  void clear_marker();
  void on_key(const std_msgs::msg::String & msg);
  void publish_wire_state();
  void load_shared_control();
  Vec3 shared_control(const Vec3 & linear, const Vec3 & p_meas, const Quat & q_meas);
  void on_set_shared_control(
    const std_srvs::srv::SetBool::Request::SharedPtr request, std_srvs::srv::SetBool::Response::SharedPtr response);

  // parameters
  double rate_, guidance_cooldown_, estop_hold_, stall_timeout_, tf_timeout_, resume_;
  double wmax_per_vmax_, alpha_per_acc_, mass_, inertia_;
  std::string reference_frame_, target_frame_;
  std::vector<double> speed_values_, accel_values_;
  std::vector<std::array<double, 3>> fan_positions_;
  Vec6 axis_maxima_;
  int speed_level_, accel_level_;

  TeleopLink link_;
  InputLease lease_;
  std::unique_ptr<TeleopReference> ref_;
  TeleopLimits limits_;

  tf2::BufferCore tf_buffer_{tf2::Duration(std::chrono::seconds(10))};
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr tf_sub_;
  rclcpp::Subscription<ib2_msgs::msg::CtlStatus>::SharedPtr ctl_sub_;
  rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr guidance_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr duty_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr key_sub_;
  rclcpp::Publisher<trajectory_msgs::msg::MultiDOFJointTrajectory>::SharedPtr trajectory_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::TimerBase::SharedPtr wire_timer_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr shared_control_srv_;

  // shared control
  std::unique_ptr<EsdfMap> esdf_;        // null: no map, cannot be turned on
  CbfParams cbf_params_;
  bool shared_control_on_ = false;
  double assist_ = 0.0;                  // last tick's intervention (0 while off or idle)
  double wall_distance_ = -1.0;          // last tick's ESDF distance, -1 = unknown
  CbfReason last_cbf_reason_ = CbfReason::None;

  // /ctl/status
  std::optional<int> ctl_type_;
  double ctl_received_ = 0.0;
  // guidance
  bool guidance_active_ = false;
  std::optional<double> guidance_last_active_;
  // /ctl/duty
  std::vector<double> duties_;
  std::optional<double> duty_received_;
  bool duty_valid_ = false;

  Phase phase_ = Phase::Idle;
  double hold_until_ = 0.0;
  bool estop_latched_ = false;
  uint64_t latch_releases_ = 0;   // link_.releases() when the latch was set
  std::optional<double> stalled_since_;
  bool stall_stopped_ = false;
  std::optional<double> last_t_;
  std::optional<Status> last_logged_;
};
}  // namespace sobits_intball2_teleop
#endif
