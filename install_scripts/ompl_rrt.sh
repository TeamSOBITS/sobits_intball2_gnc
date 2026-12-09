#!/usr/bin/env bash
# Optional dependency for trajectory_tracking_mode="replan_rrt_star" (OMPL RRT*).
# After installing, rebuild sobits_intball2_gnc_cpp so OMPL bindings are enabled:
#   colcon build --packages-select sobits_intball2_gnc_cpp
set -euo pipefail

sudo apt-get update
sudo apt-get install -y ros-humble-ompl
