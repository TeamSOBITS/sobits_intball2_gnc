<a name="readme-top"></a>

[JA](README_ja.md) | [EN](README.md)

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![License][license-shield]][license-url]

# sobits_intball2_gnc

<!-- Table of Contents -->
<details>
  <summary>Table of Contents</summary>

  <ol>
    <li>
      <a href="#introduction">Introduction</a>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
        <li><a href="#optional-joy-con">Optional: Joy-Con</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#autonomous-navigation">Autonomous Navigation</a></li>
        <li><a href="#switching-motion-modes">Switching Motion Modes</a></li>
        <li><a href="#rviz-visualization">RViz Visualization</a></li>
        <li><a href="#teleoperation">Teleoperation</a></li>
        <li><a href="#shared-control">Shared Control</a></li>
      </ul>
    </li>
    <li><a href="#gnc-architecture-and-package-structure">GNC Architecture and Package Structure</a></li>
    <li><a href="#milestone">Milestone</a></li>
    <li><a href="#third-party-code-and-licenses">Third-Party Code and Licenses</a></li>
    <li><a href="#references">References</a></li>
  </ol>
</details>

<!-- Introduction -->
## Introduction

A ROS 2 Humble package for autonomous navigation and keyboard/Joy-Con teleoperation of Int-Ball2 in the Int-Ball2 simulator. This package provides the `replan_space_gcopter` (*Space-GCOPTER*) extended preset (ESDF wall gate, clearance-aware search, and 10 Hz SafetyGatekeeper with `pi_stop`/`pi_backoff` backup trajectories), WLS-QP optimal thrust allocation with direct 8-fan duty output, optional control extensions (default OFF: SO(3) attitude control and latency compensation), and multi-depth inputs (`virtual` / `stereo` / `da3` / `da3_stereo` / `stereo_da3`). Note that `replan_space_gcopter` (*Space-GCOPTER*) is a custom *GCOPTER*-based extension developed for JAXA Int-Ball2 and is not an official release of ZJU FAST Lab.

<p align="center">
  <img src="docs/minco_obstacle_avoidance.gif" alt="Astronaut obstacle avoidance using MINCO (2x speed)" width="640">
</p>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- Getting Started -->
## Getting Started

This section explains how to set up this repository.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Prerequisites

First, prepare the following environment before proceeding to installation.

| System | Version |
| --- | --- |
| Ubuntu | 22.04 (Jammy Jellyfish) |
| ROS | Humble Hawksbill |
| Python | 3.10 |

> [!NOTE]
> For instructions on installing `Ubuntu` and `ROS`, refer to the [SOBITS Manual](https://github.com/TeamSOBITS/sobits_manual#%E9%96%8B%E7%99%BA%E7%92%B0%E5%A2%83%E3%81%AB%E3%81%A4%E3%81%84%E3%81%A6).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Installation

1. Move to the `src` directory of your ROS 2 workspace.
   ```sh
   cd ~/colcon_ws/src/
   ```
2. Clone this repository.
   ```sh
   git clone -b humble-devel https://github.com/TeamSOBITS/sobits_intball2_gnc.git
   ```
3. Move into the repository directory.
   ```sh
   cd sobits_intball2_gnc/
   ```
4. Install dependencies (runs `rosdep install` and fetches GCOPTER headers).
   ```sh
   bash install.sh
   ```
   To also install Python dependencies for the evaluation tools (`eval/requirements.txt`), pass `--eval` (or run `pip install -r eval/requirements.txt`).
   ```sh
   bash install.sh --eval
   ```
5. Move to the root of your workspace.
   ```sh
   cd ~/colcon_ws/
   ```
6. Build the packages.
   ```sh
   colcon build --packages-select sobits_intball2_gnc_cpp sobits_intball2_gnc sobits_intball2_teleop
   ```
7. Source the built workspace.
   ```sh
   source ~/colcon_ws/install/setup.bash
   ```

> [!NOTE]
> Run the additional scripts only when using optional trajectory generation or direct translational force control methods.
> - `replan_rrt_star` (OMPL RRT\*): run `bash install_scripts/ompl_rrt.sh`, then rebuild `sobits_intball2_gnc_cpp`
> - `replan_gusto`, `replan_scvx`, `direct_ipc` (OSQP-dependent methods): run `bash install_scripts/osqp.sh`, then rebuild `sobits_intball2_gnc_cpp`

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Optional: Joy-Con

If you want to operate with Joy-Con controllers, perform the following setup once on the PC connected to the Joy-Cons (or on the host machine if using a container). One L and one R Joy-Con are used.

1. Pair the L and R Joy-Cons via Bluetooth.
2. Add a udev rule (without this rule, `/dev/input/eventN` is only readable by `root` and the `input` group).
   ```sh
   echo 'SUBSYSTEM=="input", KERNEL=="event*", ATTRS{id/vendor}=="057e", ATTRS{id/product}=="2006|2007", MODE="0666"' | sudo tee /etc/udev/rules.d/99-joycon.rules
   ```
   Reload and trigger the udev rules to apply them.
   ```sh
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```
3. Reconnect the Joy-Cons and verify that four input devices (L, L IMU, R, R IMU) are recognized.
   ```sh
   grep -H Joy-Con /sys/class/input/event*/device/name
   ```
   Verify that each reported device number `N` has permissions `crw-rw-rw-`.
   ```sh
   ls -l /dev/input/eventN
   ```
4. When using inside a container, connect the Joy-Cons before starting the container (restart the container if the device numbers change).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- Usage -->
## Usage

### Autonomous Navigation

1. Launch [gnc_bringup.launch.py](gnc_py/launch/gnc_bringup.launch.py) to start the control node, TF, map, and RViz.
   ```sh
   ros2 launch sobits_intball2_gnc gnc_bringup.launch.py
   ```
2. Launch [guidance.launch.py](gnc_py/launch/guidance.launch.py) to start the Action Server (`/gnc/move_to`) that generates and tracks target trajectories.
   ```sh
   ros2 launch sobits_intball2_gnc guidance.launch.py
   ```
3. For absolute navigation, run `move_to_client` with a TF frame name defined in [maps/iss_location.yaml](gnc_py/maps/iss_location.yaml).
   ```sh
   ros2 run sobits_intball2_gnc move_to_client nav_entry
   ```
4. For relative navigation, run `move_relative_client` with translation (`-x -y -z` [m]) and rotation (`-r -p -w` [deg]).
   ```sh
   ros2 run sobits_intball2_gnc move_relative_client -x 0.3 -w 90
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Switching Motion Modes

Normally, select the motion mode via `guidance.motion_profile` (`fast` / `avoidance` / `custom`; default is `fast` = `static_minco`).

Switch to fast motion (`static_minco`, fixed attitude, no arrival attitude alignment).

```sh
ros2 param set /guidance_node guidance.motion_profile fast
```

Switch to obstacle avoidance (`replan_minco`, heading-aligned, A\* path, obstacle avoidance).

```sh
ros2 param set /guidance_node guidance.motion_profile avoidance
```

Specify an individual method and detailed parameters directly (such as `guidance.trajectory_tracking_mode` and `look_at`).

```sh
ros2 param set /guidance_node guidance.motion_profile custom
```

The motion modes available under `custom` are listed below.

| Mode Name | Category | Overview & Key Settings | Optional Dependency |
| --- | --- | --- | --- |
| `static_minco` | Batch planning | MINCO minimum control-effort trajectory (default) | None |
| `static_min_snap` | Batch planning | Minimum-Snap polynomial trajectory | None |
| `replan_space_gcopter` | Local replanning | v2.0 extended preset (`replan_gcopter` base + wall gate, TTL, clearance-aware search, 10 Hz SafetyGatekeeper, [replan_space_gcopter_override.yaml](gnc_py/config/replan_space_gcopter_override.yaml)) | None |
| `replan_minco` | Local replanning | 1 Hz asynchronous MINCO + rebound obstacle avoidance | None |
| `replan_rrt_star` | Local replanning | OMPL RRT\* local path planning (`look_at` supported) | `ompl_rrt.sh` |
| `replan_gcopter` | Local replanning | Safe Flight Corridor (SFC) + 6-DoF MINCO (default `gcopter_sfc_backend: box`) | None |
| `replan_gusto` | Local replanning | 1 Hz local replanning via GuSTO Sequential Convex Programming (SCP) | `osqp.sh` |
| `replan_scvx` | Local replanning | Successive convexification with subsampled FOH discretization (FOH-SCvx, 1 Hz local replanning) | `osqp.sh` |
| `direct_dial_mpc` | Direct force | Diffusion-annealing sampling-based MPC (10 Hz) | None |
| `direct_ipc` | Direct force | Integrated planning and control via linear MPC with SFC (10 Hz, default `ipc_mpc_sfc_backend: firi`) | `osqp.sh` |

For SFC-based methods, the shared switchable backend (`box` / `emvp` / `firi`) can be changed via dynamic parameters applied at goal start (`guidance.gcopter_sfc_backend` and `guidance.ipc_mpc_sfc_backend`).

```sh
ros2 param set /guidance_node guidance.gcopter_sfc_backend firi
```

> [!TIP]
> Refer to [guidance/README.md](gnc_py/sobits_intball2_gnc/guidance/README.md) for prerequisites, multi-depth inputs (`guidance.depth.extra_sources`), and detailed parameters of each method; [control/README.md](gnc_py/sobits_intball2_gnc/control/README.md) for WLS-QP thrust allocation and default-OFF control extensions (SO(3) and latency compensation); and [gnc_cpp/README.md](gnc_cpp/README.md#仮想カメラシム専用) for the virtual depth camera and obstacle placement.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### RViz Visualization

[gnc.rviz](gnc_py/rviz/gnc.rviz), opened by `gnc_bringup.launch.py`, includes the main planning and control visualization topics.

- **Trajectory & Control**: Global and local trajectories (`/gnc/trajectory_path_speed`, `/gnc/trajectory_path_speed_local`), direct translational force command (`/gnc/direct_force_cmd`), Safe Flight Corridor (`/gnc/sfc_markers`), look-at FOV and line of sight (`/gnc/look_at_markers`), and SafetyGatekeeper backup stopping trajectory (`/guidance/backup_trajectory`)
- **Top-Left Status Overlay**: `/gnc/guidance_method_label` (control mode, effective method/profile, attitude mode, replanning latency, estimated velocity, and velocity limit). Other features still work even if `ros-humble-rviz-2d-overlay-plugins` (installed by `install.sh`) is not installed.
- **On-Vehicle Marker**: `/gnc/control_status_marker` continues to be published and is hidden by default in RViz.

For topic specifications, see [guidance/README.md](gnc_py/sobits_intball2_gnc/guidance/README.md#topics-actions-services) and [control/README.md](gnc_py/sobits_intball2_gnc/control/README.md#io).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Teleoperation

Relative-motion teleoperation is supported via keyboard and Joy-Con.

1. Launch the integrated control node (`jaxa_control_node`). Pass `use_rviz:=false` to use the teleop RViz window instead.
   ```sh
   ros2 launch sobits_intball2_gnc gnc_bringup.launch.py use_rviz:=false
   ```
2. Launch [teleop.launch.py](teleop/launch/teleop.launch.py) to start the teleop node and its dedicated RViz.
   ```sh
   ros2 launch sobits_intball2_teleop teleop.launch.py
   ```
3. Click the 3D view in RViz and press `Enter` to start. Press `Enter` again to stop.
4. When operating with Joy-Con controllers, launch the Joy-Con node after starting the teleop node (see [Optional: Joy-Con](#optional-joy-con) for prerequisites).
   ```sh
   ros2 launch sobits_intball2_teleop joycon.launch.py
   ```

<p align="center">
  <img src="docs/images/teleop_tracking.png" alt="Teleop RViz screen (left: 3D view from behind and above the vehicle, right: Panel displaying input source, velocity, acceleration, error, and 8 fan duty commands)" width="840">
</p>

For key bindings, Joy-Con controls, and RViz Panel details, see [teleop/README.md](teleop/README.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Shared Control

When the vehicle approaches a wall during teleoperation, Shared Control attenuates the velocity component directed toward the wall and stops the vehicle short of contact (CBF-based velocity command limiting). It works for both keyboard and Joy-Con input and is OFF when the teleop node starts.

Enable it via the `SHARED CTRL` button at the top right of the Panel, or by calling the service.

```sh
ros2 service call /gnc/teleop/set_shared_control std_srvs/srv/SetBool "{data: true}"
```

- While ON, the distance to the wall and the attenuation ratio are shown to the right of `TRANSLATION` on the Panel (e.g., `SHARED CTRL ON · wall 0.42 m · assist 40%`). When using Joy-Con, the R Joy-Con vibrates proportionally to the attenuation ratio.
- Only the translational velocity component toward the wall is attenuated; motion along the wall, away from the wall, and rotation are unaffected.
- If the wall distance table (ESDF, `gnc_py/maps/jem_esdf.*`) cannot be loaded, Shared Control cannot be enabled and the Panel displays `SHARED CTRL: NO MAP`.

For details on the mechanism, configuration, and map regeneration, see [teleop/README.md](teleop/README.md#shared-control).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## GNC Architecture and Package Structure

| Module / Package | Role & Details |
| --- | --- |
| **[Guidance](gnc_py/sobits_intball2_gnc/guidance/README.md)** | Generation and tracking of paths, target trajectories, and direct translational force commands (batch planning, 1 Hz local replanning, 10 Hz direct-force MPC, SafetyGatekeeper, multi-depth inputs) |
| **[Navigation](gnc_py/sobits_intball2_gnc/navigation/README.md)** | Publishes waypoint TFs and maps (self-localization uses the simulator TF) |
| **[Control](gnc_py/sobits_intball2_gnc/control/README.md)** | Position/attitude hold and tracking of target trajectories and direct translational force commands (`jaxa_control_node`, WLS-QP thrust allocation, SO(3) attitude control, latency compensation) |
| **[C++ Core & Virtual Camera](gnc_cpp/README.md)** | Trajectory generation, direct-force MPC, switchable SFC generators, backup stopping trajectory, static ESDF view, occupancy grid map (monotonic TTL, multi-depth), RRT\*, JAXA controller port, and virtual depth camera |
| **[Teleop](teleop/README.md)** | Relative-motion teleoperation via keyboard and Joy-Con (including RViz Panel) and wall-approach attenuation Shared Control |
| **[Evaluation Harnesses](eval/README.md)** | `eval/headless/` (pure Python closed-loop evaluation) and `eval/gazebo/` (Gazebo batch auto-trials, cross-run audit, new-layout checker) (with `COLCON_IGNORE`) |
| **[Headless Evaluation](eval/headless/README.md)** | Pure Python closed-loop evaluation harness (`InMemoryGncHarness`, `nominal` / `realistic` profiles, all registered methods, SO(3) control ablation, compute latency model, 3D visualization) |
| **[Gazebo Auto-Trial Evaluation](eval/gazebo/README.md)** | Batch auto-trials of 14 methods on Gazebo, `events.jsonl` logging, cross-run audit, and new-layout checker |
| **[ESDF Tools](gnc_py/sobits_intball2_gnc/guidance/README.md#static-esdf-tools)** | Tools to build the static distance field (`gnc_py/maps/jem_esdf.*`, used by Shared Control and the Guidance wall gate) from `jem_octomap.bt` (`gnc_py/tools/`, excluded from build) |
| **[Gazebo Verification Tools](gnc_py/tools/gazebo/README.md)** | Tracking analysis, braking checks, and obstacle placement scripts |

```text
sobits_intball2_gnc/
├── gnc_py/              # sobits_intball2_gnc (ament_python: guidance / navigation / control / launch / config / maps / tools / test)
├── gnc_cpp/             # sobits_intball2_gnc_cpp (ament_cmake: C++ core / pybind11 extensions / virtual camera node)
├── teleop/              # sobits_intball2_teleop (ament_cmake: keyboard & Joy-Con teleop / RViz Panel / Shared Control)
├── eval/                # Evaluation harnesses (with COLCON_IGNORE, excluded from build: headless / gazebo)
├── install_scripts/     # Optional dependency install scripts (ompl_rrt.sh / osqp.sh)
├── licenses/            # Full third-party license texts and notices (Apache-2.0.txt / GCOPTER-MIT.txt / THIRD_PARTY_NOTICES.md)
└── docs/                # 5 active documents, demo GIF, images, and archive/
    ├── gnc_architecture_notes.md
    ├── perception_depth_integration.md
    ├── future_research.md
    ├── gazebo_refactor_verification_runbook_20261219.md
    └── archive/         # Completed design notes and verification logs
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- Milestone -->
## Milestone

Please visit the [Issues page](https://github.com/TeamSOBITS/sobits_intball2_gnc/issues) to check current bugs and feature requests.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Third-Party Code and Licenses

This repository is licensed under BSD-3-Clause (`LICENSE`). The third-party components below remain subject to their respective licenses. See also [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md).

| Component | Source | License |
| --- | --- | --- |
| `gnc_py/sobits_intball2_gnc/common/utils/stopping_profile.py` | [JAXA Int-Ball2 platform works](https://github.com/jaxa/int-ball2_platform_works) `ctl_only` (modified) | Apache-2.0 (`licenses/Apache-2.0.txt`) |
| `gnc_cpp/{include/sobits_intball2_gnc_cpp,src}/control/jaxa_*` | [JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator) `ctl_only`, `fsm` (modified) | Apache-2.0 (`licenses/Apache-2.0.txt`) |
| `gnc_py/config/jaxa_control.yaml`, vehicle physical parameters, `wrench_envelope.csv` | JAXA Int-Ball2 `ctl.yaml`, `sim.yaml` | Apache-2.0 |
| `gnc_py/maps/iss_octomap.bt`, `jem_octomap.bt`, and `gnc_py/maps/jem_esdf.*` generated from `jem_octomap.bt` | Generated from [JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator) ISS mesh | Apache-2.0 |
| `gnc_cpp/include/sobits_intball2_gnc_cpp/guidance/common/sdlp.hpp` | [GCOPTER](https://github.com/ZJU-FAST-Lab/GCOPTER) (Seidel LP solver, modified) | MIT with original attribution (`licenses/GCOPTER-MIT.txt`, `licenses/THIRD_PARTY_NOTICES.md`) |
| GCOPTER headers (fetched by `install.sh`, included in build artifacts) | [GCOPTER](https://github.com/ZJU-FAST-Lab/GCOPTER) | MIT (`licenses/GCOPTER-MIT.txt`) |
| OSQP v0.6.3 (optional dependency, fetched and statically linked by `install_scripts/osqp.sh`) | [OSQP](https://github.com/osqp/osqp) | Apache-2.0 (`licenses/Apache-2.0.txt`) |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- References -->
## References

<details>
  <summary>References (16 entries)</summary>

- Seidel, Raimund. "Small-dimensional linear programming and convex hulls made easy." *Discrete & Computational Geometry*, vol. 6, no. 1, 1991, pp. 423–434. ([DOI:10.1007/BF02574699](https://doi.org/10.1007/BF02574699))
- Mellinger, Daniel, and Vijay Kumar. "Minimum snap trajectory generation and control for quadrotors." *2011 IEEE International Conference on Robotics and Automation (ICRA)*, 2011, pp. 2520–2525. ([DOI:10.1109/ICRA.2011.5980409](https://doi.org/10.1109/ICRA.2011.5980409))
- Şucan, Ioan A., Mark Moll, and Lydia E. Kavraki. "The Open Motion Planning Library." *IEEE Robotics & Automation Magazine*, vol. 19, no. 4, 2012, pp. 72–82. ([DOI:10.1109/MRA.2012.2205651](https://doi.org/10.1109/MRA.2012.2205651))
- Hornung, Armin, Kai M. Wurm, Maren Bennewitz, Cyrill Stachniss, and Wolfram Burgard. "OctoMap: an efficient probabilistic 3D mapping framework based on octrees." *Autonomous Robots*, vol. 34, no. 3, 2013, pp. 189–206. ([DOI:10.1007/s10514-012-9321-0](https://doi.org/10.1007/s10514-012-9321-0))
- Liu, Sikang, Michael Watterson, Kartik Mohta, Ke Sun, Subhrajit Bhattacharya, Camillo J. Taylor, and Vijay Kumar. "Planning Dynamically Feasible Trajectories for Quadrotors Using Safe Flight Corridors in 3-D Complex Environments." *IEEE Robotics and Automation Letters*, vol. 2, no. 3, 2017, pp. 1688–1695. ([DOI:10.1109/LRA.2017.2663526](https://doi.org/10.1109/LRA.2017.2663526), [GitHub](https://github.com/sikang/DecompROS))
- Bonalli, Riccardo, Abhishek Cauligi, Andrew Bylard, and Marco Pavone. "GuSTO: Guaranteed Sequential Trajectory Optimization via Sequential Convex Programming." *2019 International Conference on Robotics and Automation (ICRA)*, 2019, pp. 6741–6747. ([DOI:10.1109/ICRA.2019.8794205](https://doi.org/10.1109/ICRA.2019.8794205), [GitHub](https://github.com/StanfordASL/GuSTO.jl))
- Stellato, Bartolomeo, Goran Banjac, Paul Goulart, Alberto Bemporad, and Stephen Boyd. "OSQP: an operator splitting solver for quadratic programs." *Mathematical Programming Computation*, vol. 12, no. 4, 2020, pp. 637–672. ([DOI:10.1007/s12532-020-00179-2](https://doi.org/10.1007/s12532-020-00179-2), [GitHub](https://github.com/osqp/osqp))
- Malyuta, Danylo, Taylor P. Reynolds, Michael Szmuk, Thomas Lew, Riccardo Bonalli, Marco Pavone, and Behçet Açıkmeşe. "Convex Optimization for Trajectory Generation: A Tutorial on Generating Dynamically Feasible Trajectories Reliably and Efficiently." *IEEE Control Systems Magazine*, vol. 42, no. 5, 2022, pp. 40–113. ([DOI:10.1109/MCS.2022.3187542](https://doi.org/10.1109/MCS.2022.3187542))
- Wang, Zhepei, Xin Zhou, Chao Xu, and Fei Gao. "Geometrically Constrained Trajectory Optimization for Multicopters." *IEEE Transactions on Robotics* (T-RO), vol. 38, no. 5, 2022, pp. 3259–3278. ([DOI:10.1109/TRO.2022.3160022](https://doi.org/10.1109/TRO.2022.3160022), [arXiv:2103.00190](https://arxiv.org/abs/2103.00190), [GitHub](https://github.com/ZJU-FAST-Lab/GCOPTER))
- Zhou, Xin, et al. "Swarm of micro flying robots in the wild." *Science Robotics*, vol. 7, no. 66, 2022, eabm5954. ([DOI:10.1126/scirobotics.abm5954](https://www.science.org/doi/10.1126/scirobotics.abm5954), [GitHub](https://github.com/ZJU-FAST-Lab/EGO-Planner-v2))
- Nishishita, Taisei, Daichi Hirano, Shinji Mitani, and Seiko Piotr Yamaguchi. "Dynamic Motion Planning of FPV Camera Free-Flyers for Autonomous Crew Tracking and Collision Avoidance." *International Astronautical Congress (IAC-22)*, 2022, IAC-22,D1,6,2,x69912. ([IAF](https://iafastro.directory/iac/paper/id/69912/summary/))
- Liu, Weixiang, Yunfan Ren, and Fu Zhang. "Integrated Planning and Control for Quadrotor Navigation in Presence of Suddenly Appearing Objects and Disturbances." *IEEE Robotics and Automation Letters*, vol. 9, no. 1, 2024, pp. 899–906. ([DOI:10.1109/LRA.2023.3311358](https://doi.org/10.1109/LRA.2023.3311358), [GitHub](https://github.com/hku-mars/IPC))
- Nishishita, Taisei, K. Watanabe, Daichi Hirano, and Shinji Mitani. "GNC Design and Orbital Performance Evaluation of ISS Onboard Autonomous Free-Flying Robot Int-Ball2." *2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2024, pp. 4519–4526. ([DOI:10.1109/IROS58592.2024.10802183](https://doi.org/10.1109/IROS58592.2024.10802183))
- Xue, Haoru, Chaoyi Pan, Zeji Yi, Guannan Qu, and Guanya Shi. "Full-Order Sampling-Based MPC for Torque-Level Locomotion Control via Diffusion-Style Annealing." *2025 IEEE International Conference on Robotics and Automation (ICRA)*, 2025, pp. 4974–4981. ([DOI:10.1109/ICRA55743.2025.11127320](https://doi.org/10.1109/ICRA55743.2025.11127320), [arXiv:2409.15610](https://arxiv.org/abs/2409.15610), [GitHub](https://github.com/LeCAR-Lab/dial-mpc))
- Zheng, Han, Zhe Chen, Yiwen Fu, Ming Yang, and Tong Qin. "SCAN-Planner: Spatial Collision-Aware Local Planning for Route-Guided Long-Range Quadruped Navigation." *arXiv preprint*, 2026. ([arXiv:2606.19555](https://arxiv.org/abs/2606.19555))
- Zhang, Dawei, Nuo Chen, Shuo Liu, Roberto Tron, and Zhiwen Fan. "Embedding Semantic Risk into Distance Fields and CBFs for Online Monocular Safe Control." *arXiv preprint*, 2026. ([arXiv:2606.01605](https://arxiv.org/abs/2606.01605))

</details>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[contributors-shield]: https://img.shields.io/github/contributors/TeamSOBITS/sobits_intball2_gnc.svg?style=for-the-badge
[contributors-url]: https://github.com/TeamSOBITS/sobits_intball2_gnc/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/TeamSOBITS/sobits_intball2_gnc.svg?style=for-the-badge
[forks-url]: https://github.com/TeamSOBITS/sobits_intball2_gnc/network/members
[stars-shield]: https://img.shields.io/github/stars/TeamSOBITS/sobits_intball2_gnc.svg?style=for-the-badge
[stars-url]: https://github.com/TeamSOBITS/sobits_intball2_gnc/stargazers
[issues-shield]: https://img.shields.io/github/issues/TeamSOBITS/sobits_intball2_gnc.svg?style=for-the-badge
[issues-url]: https://github.com/TeamSOBITS/sobits_intball2_gnc/issues
[license-shield]: https://img.shields.io/github/license/TeamSOBITS/sobits_intball2_gnc.svg?style=for-the-badge
[license-url]: LICENSE
