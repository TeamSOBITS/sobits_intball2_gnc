<a name="readme-top"></a>

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![License][license-shield]][license-url]

# sobits_intball2_gnc

<details>
  <summary>目次</summary>
  <ol>
    <li><a href="#概要">概要</a></li>
    <li><a href="#gncの枠組みとパッケージ構成">GNCの枠組みとパッケージ構成</a></li>
    <li><a href="#セットアップ">セットアップ</a></li>
    <li><a href="#実行方法">実行方法</a></li>
    <li><a href="#マイルストーン">マイルストーン</a></li>
    <li><a href="#第三者コードとライセンス">第三者コードとライセンス</a></li>
    <li><a href="#参考文献">参考文献</a></li>
  </ol>
</details>

## 概要

Int-Ball2 シミュレータでロボットを自律移動させるための ROS 2 Humble 対応パッケージです．

<p align="center">
  <img src="docs/minco_obstacle_avoidance.gif" alt="MINCOによる宇宙飛行士の回避（2倍速）" width="640">
</p>

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## GNCの枠組みとパッケージ構成

| モジュール / パッケージ | 役割・詳細 |
| --- | --- |
| **[Guidance](gnc_py/sobits_intball2_gnc/guidance/README.md)** | 経路・目標軌道の生成と追従（`static_minco` 既定・`replan_minco`・`static_min_snap`・`replan_rrt_star`・`static_toppra`） |
| **[Navigation](gnc_py/sobits_intball2_gnc/navigation/README.md)** | 移動先地点の TF と地図を配信（自己位置はシミュレータの TF を使用） |
| **[Control](gnc_py/sobits_intball2_gnc/control/README.md)** | 位置・姿勢保持および目標軌道の追従（`control_node` / `jaxa_control_node`） |
| **[C++実装・仮想カメラ](gnc_cpp/README.md)** | 軌道生成・占有格子地図・RRT*・JAXA 制御器移植・シム用仮想深度カメラノード |
| **[Teleop](teleop/README.md)** | キーボードおよび Joy-Con による相対移動テレオペ（RViz Panel 含む） |
| **[Gazebo 検証ツール](gnc_py/tools/gazebo/README.md)** | 追従解析・制動確認・障害物配置スクリプト |

```text
sobits_intball2_gnc/
├── gnc_py/              # sobits_intball2_gnc（ament_python: guidance / navigation / control / launch / config / tools/gazebo / test）
├── gnc_cpp/             # sobits_intball2_gnc_cpp（ament_cmake: C++ 実装・pybind11 拡張・仮想カメラノード）
├── teleop/              # sobits_intball2_teleop（ament_cmake: キーボード / Joy-Con テレオペ・RViz Panel）
├── install_scripts/     # 任意依存の追加導入スクリプト（toppra.sh / ompl_rrt.sh）
└── docs/                # 画像・設計メモ
```

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## セットアップ

環境条件: Ubuntu 22.04 (Jammy Jellyfish) / ROS 2 Humble Hawksbill / Python 3.10

```sh
cd ~/colcon_ws/src/
git clone -b humble-devel https://github.com/TeamSOBITS/sobits_intball2_gnc.git
cd sobits_intball2_gnc
bash install.sh
cd ~/colcon_ws/
colcon build --packages-select sobits_intball2_gnc_cpp sobits_intball2_gnc sobits_intball2_teleop
source ~/colcon_ws/install/setup.bash
```

> [!NOTE]
> オプションの軌道生成手法を使う場合のみ，追加スクリプトを実行してください．
> - `static_toppra`（TOPP-RA）: `bash install_scripts/toppra.sh`
> - `replan_rrt_star`（OMPL RRT*）: `bash install_scripts/ompl_rrt.sh` 実行後，`sobits_intball2_gnc_cpp` を再ビルド

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## 実行方法

```sh
ros2 launch sobits_intball2_gnc gnc_bringup.launch.py  # 制御・TF・マップ・RViz を起動
ros2 launch sobits_intball2_gnc guidance.launch.py     # Guidance Action Server (/gnc/move_to) を起動
ros2 run sobits_intball2_gnc move_to_client nav_entry  # 絶対移動（maps/iss_location.yaml の TF 名）
ros2 run sobits_intball2_gnc move_relative_client -x 0.3 -w 90  # 相対移動（static_minco 固定）
```

通常は `guidance.motion_profile`（`fast` / `avoidance` / `custom`）で移動方式を選びます（既定は `fast` = `static_minco`）．

```sh
ros2 param set /guidance_node guidance.motion_profile fast       # static_minco・姿勢固定・姿勢合わせなし
ros2 param set /guidance_node guidance.motion_profile avoidance  # replan_minco・進行方向向き・A*・障害物回避
ros2 param set /guidance_node guidance.motion_profile custom     # 個別パラメータ使用（static_min_snap / replan_rrt_star / look_at 等）
```

> [!TIP]
> `custom` では `guidance.trajectory_tracking_mode`（`replan_rrt_star` 等）や `guidance.rrt_star_*` パラメータ（可視化トピック `/gnc/rrt_star_local_path`・`/gnc/rrt_star_tracking_point`）を直接指定できます．詳細は [guidance/README.md](gnc_py/sobits_intball2_gnc/guidance/README.md) を参照してください．

- キーボード・Joy-Con テレオペの手順・操作一覧: [teleop/README.md](teleop/README.md)
- シミュレータ用仮想深度カメラ・障害物配置: [gnc_cpp/README.md](gnc_cpp/README.md#仮想カメラシム専用)

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## マイルストーン

現時点のバグや新規機能の依頼は [Issue ページ](https://github.com/TeamSOBITS/sobits_intball2_gnc/issues) をご覧ください．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## 第三者コードとライセンス

本リポジトリは BSD-3-Clause（`LICENSE`）です．以下の第三者由来部分は元のライセンスに従います．

| 対象 | 出典 | ライセンス |
| --- | --- | --- |
| `gnc_py/sobits_intball2_gnc/common/utils/stopping_profile.py` | [JAXA Int-Ball2 platform works](https://github.com/jaxa/int-ball2_platform_works) `ctl_only`（改変あり） | Apache-2.0（`licenses/Apache-2.0.txt`） |
| `gnc_cpp/{include/sobits_intball2_gnc_cpp,src}/control/jaxa_*` | [JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator) `ctl_only`・`fsm`（改変あり） | Apache-2.0（`licenses/Apache-2.0.txt`） |
| `gnc_py/config/jaxa_control.yaml`・機体物理パラメータ・`wrench_envelope.csv` | JAXA Int-Ball2 `ctl.yaml`・`sim.yaml` | Apache-2.0 |
| `gnc_py/maps/iss_octomap.bt`・`jem_octomap.bt` | [JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator) ISS メッシュより生成 | Apache-2.0 |
| GCOPTER ヘッダ（`install.sh` で取得，ビルド成果物に含む） | [GCOPTER](https://github.com/ZJU-FAST-Lab/GCOPTER) | MIT（`licenses/GCOPTER-MIT.txt`） |

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## 参考文献

- Mellinger, Daniel, and Vijay Kumar. "Minimum snap trajectory generation and control for quadrotors." *2011 IEEE International Conference on Robotics and Automation (ICRA)*, 2011, pp. 2520–2525. ([DOI:10.1109/ICRA.2011.5980409](https://doi.org/10.1109/ICRA.2011.5980409))
- Şucan, Ioan A., Mark Moll, and Lydia E. Kavraki. "The Open Motion Planning Library." *IEEE Robotics & Automation Magazine*, vol. 19, no. 4, 2012, pp. 72–82. ([DOI:10.1109/MRA.2012.2205651](https://doi.org/10.1109/MRA.2012.2205651))
- Hornung, Armin, Kai M. Wurm, Maren Bennewitz, Cyrill Stachniss, and Wolfram Burgard. "OctoMap: an efficient probabilistic 3D mapping framework based on octrees." *Autonomous Robots*, vol. 34, no. 3, 2013, pp. 189–206. ([DOI:10.1007/s10514-012-9321-0](https://doi.org/10.1007/s10514-012-9321-0))
- Pham, Hung, and Quang-Cuong Pham. "A new approach to Time-Optimal Path Parameterization based on Reachability Analysis." *IEEE Transactions on Robotics*, vol. 34, no. 3, 2018, pp. 645–659. ([arXiv:1707.07239](https://arxiv.org/abs/1707.07239), [GitHub](https://github.com/hungpham2511/toppra))
- Wang, Zhepei, Xin Zhou, Chao Xu, and Fei Gao. "Geometrically Constrained Trajectory Optimization for Multicopters." *IEEE Transactions on Robotics* (T-RO), vol. 38, no. 5, 2022, pp. 3259–3278. ([arXiv:2103.00190](https://arxiv.org/abs/2103.00190), [GitHub](https://github.com/ZJU-FAST-Lab/GCOPTER))
- Zhou, Xin, et al. "Swarm of micro flying robots in the wild." *Science Robotics*, vol. 7, no. 66, 2022, eabm5954. ([DOI:10.1126/scirobotics.abm5954](https://www.science.org/doi/10.1126/scirobotics.abm5954), [GitHub](https://github.com/ZJU-FAST-Lab/EGO-Planner-v2))
- Nishishita, Taisei, Daichi Hirano, Shinji Mitani, and Seiko Piotr Yamaguchi. "Dynamic Motion Planning of FPV Camera Free-Flyers for Autonomous Crew Tracking and Collision Avoidance." *International Astronautical Congress (IAC-22)*, 2022, IAC-22,D1,6,2,x69912. ([IAF](https://iafastro.directory/iac/paper/id/69912/summary/))
- Nishishita, Taisei, K. Watanabe, Daichi Hirano, and Shinji Mitani. "GNC Design and Orbital Performance Evaluation of ISS Onboard Autonomous Free-Flying Robot Int-Ball2." *2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2024, pp. 4519–4526. ([DOI:10.1109/IROS58592.2024.10802183](https://doi.org/10.1109/IROS58592.2024.10802183))
- Zheng, Han, Zhe Chen, Yiwen Fu, Ming Yang, and Tong Qin. "SCAN-Planner: Spatial Collision-Aware Local Planning for Route-Guided Long-Range Quadruped Navigation." arXiv preprint, 2026. ([arXiv:2606.19555](https://arxiv.org/abs/2606.19555))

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
