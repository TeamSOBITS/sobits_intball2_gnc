<a name="readme-top"></a>

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![License][license-shield]][license-url]

# sobits_intball2_gnc

<!-- 目次 -->
<details>
  <summary>目次</summary>

  <ol>
    <li>
      <a href="#概要">概要</a>
    </li>
    <li>
      <a href="#セットアップ">セットアップ</a>
      <ul>
        <li><a href="#環境条件">環境条件</a></li>
        <li><a href="#インストール方法">インストール方法</a></li>
        <li><a href="#joy-conを使う場合任意">Joy-Conを使う場合（任意）</a></li>
      </ul>
    </li>
    <li>
      <a href="#実行方法">実行方法</a>
      <ul>
        <li><a href="#自律移動">自律移動</a></li>
        <li><a href="#移動方式の切り替え">移動方式の切り替え</a></li>
        <li><a href="#rviz-可視化">RViz 可視化</a></li>
        <li><a href="#テレオペ">テレオペ</a></li>
        <li><a href="#shared-control壁に近づく速さを弱める">Shared Control（壁に近づく速さを弱める）</a></li>
      </ul>
    </li>
    <li><a href="#gncの枠組みとパッケージ構成">GNCの枠組みとパッケージ構成</a></li>
    <li><a href="#マイルストーン">マイルストーン</a></li>
    <li><a href="#第三者コードとライセンス">第三者コードとライセンス</a></li>
    <li><a href="#参考文献">参考文献</a></li>
  </ol>
</details>

<!-- レポジトリの概要 -->
## 概要

Int-Ball2 シミュレータでロボットを自律移動させたり，キーボードや Joy-Con で操作（テレオペ）したりするための ROS 2 Humble 対応パッケージです．

<p align="center">
  <img src="docs/minco_obstacle_avoidance.gif" alt="MINCOによる宇宙飛行士の回避（2倍速）" width="640">
</p>

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

<!-- セットアップ -->
## セットアップ

ここで，本レポジトリのセットアップ方法について説明します．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### 環境条件

まず，以下の環境を整えてから，次のインストール段階に進んでください．

| System | Version |
| --- | --- |
| Ubuntu | 22.04 (Jammy Jellyfish) |
| ROS | Humble Hawksbill |
| Python | 3.10 |

> [!NOTE]
> `Ubuntu` や `ROS` のインストール方法に関しては，[SOBITS Manual](https://github.com/TeamSOBITS/sobits_manual#%E9%96%8B%E7%99%BA%E7%92%B0%E5%A2%83%E3%81%AB%E3%81%A4%E3%81%84%E3%81%A6) を参照してください．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### インストール方法

1. ROS 2 ワークスペースの `src` フォルダに移動します．
   ```sh
   cd ~/colcon_ws/src/
   ```
2. 本レポジトリをクローンします．
   ```sh
   git clone -b humble-devel https://github.com/TeamSOBITS/sobits_intball2_gnc.git
   ```
3. レポジトリの中へ移動します．
   ```sh
   cd sobits_intball2_gnc/
   ```
4. 依存パッケージをインストールします．
   ```sh
   bash install.sh
   ```
5. パッケージをコンパイルします．
   ```sh
   cd ~/colcon_ws/
   ```
   ```sh
   colcon build --packages-select sobits_intball2_gnc_cpp sobits_intball2_gnc sobits_intball2_teleop
   ```
   ```sh
   source ~/colcon_ws/install/setup.bash
   ```

> [!NOTE]
> オプションの軌道生成・直接力制御手法を使う場合のみ，追加スクリプトを実行してください．
> - `static_toppra`（TOPP-RA）: `bash install_scripts/toppra.sh`
> - `replan_rrt_star`（OMPL RRT*）: `bash install_scripts/ompl_rrt.sh` 実行後，`sobits_intball2_gnc_cpp` を再ビルド
> - `replan_gusto`・`replan_ct_scvx`・`direct_ipc`・`replan_corridor_qp`・`replan_astrobee_qp`・`replan_dynus`（OSQP 依存手法）: `bash install_scripts/osqp.sh` 実行後，`sobits_intball2_gnc_cpp` を再ビルド

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### Joy-Conを使う場合（任意）

Joy-Con で操作する場合は，Joy-Con をつなぐ PC（コンテナを使う場合はホスト）で次の準備を 1 回だけ行います．Joy-Con は L と R を 1 本ずつ使います．

1. L と R の Joy-Con を Bluetooth でペアリングします．
2. udev の規則を置きます．規則がないと，Joy-Con のデバイス（`/dev/input/eventN`）は root と `input` グループしか読めません．
   ```sh
   echo 'SUBSYSTEM=="input", KERNEL=="event*", ATTRS{id/vendor}=="057e", ATTRS{id/product}=="2006|2007", MODE="0666"' | sudo tee /etc/udev/rules.d/99-joycon.rules
   ```
   udev 規則を再読み込みして反映します．
   ```sh
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```
3. Joy-Con をつなぎ直してから，4 つの入力デバイス（Joy-Con (L)・Joy-Con (L) (IMU)・Joy-Con (R)・Joy-Con (R) (IMU)）が認識されたことを確認します．
   ```sh
   grep -H Joy-Con /sys/class/input/event*/device/name
   ```
   上で出た各番号 `N` について，権限が `crw-rw-rw-` になっていることを確認します．
   ```sh
   ls -l /dev/input/eventN
   ```
4. コンテナの中で使う場合は，Joy-Con をつないだあとでコンテナを起動します．コンテナからは起動時にあったデバイスしか見えないためです．Joy-Con をつなぎ直してデバイスの番号が変わったときも，コンテナを再起動してください．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

<!-- 実行方法 -->
## 実行方法

### 自律移動

1. [gnc_bringup.launch.py](gnc_py/launch/gnc_bringup.launch.py) を起動し，制御ノード・TF・マップ・RViz を立ち上げます．
   ```sh
   ros2 launch sobits_intball2_gnc gnc_bringup.launch.py
   ```
2. [guidance.launch.py](gnc_py/launch/guidance.launch.py) を起動し，目標軌道の生成・追従を行う Action Server（`/gnc/move_to`）を立ち上げます．
   ```sh
   ros2 launch sobits_intball2_gnc guidance.launch.py
   ```
3. 絶対移動を行う場合は，[maps/iss_location.yaml](gnc_py/maps/iss_location.yaml) の TF フレーム名を指定して `move_to_client` を実行します．
   ```sh
   ros2 run sobits_intball2_gnc move_to_client nav_entry
   ```
4. 相対移動を行う場合は，移動量（`-x -y -z` [m]）と回転（`-r -p -w` [deg]）を指定して `move_relative_client` を実行します．
   ```sh
   ros2 run sobits_intball2_gnc move_relative_client -x 0.3 -w 90
   ```

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### 移動方式の切り替え

通常は `guidance.motion_profile`（`fast` / `avoidance` / `custom`）で移動方式を選びます（既定は `fast` = `static_minco`）．

- 高速移動（`static_minco`・姿勢固定・到着時姿勢合わせなし）に切り替える場合：
  ```sh
  ros2 param set /guidance_node guidance.motion_profile fast
  ```
- 障害物回避（`replan_minco`・進行方向向き・A* 経路・障害物回避）に切り替える場合：
  ```sh
  ros2 param set /guidance_node guidance.motion_profile avoidance
  ```
- 個別パラメータで細かく指定する（`static_min_snap` / `replan_rrt_star` / `static_toppra` / `replan_gcopter` / `replan_gusto` / `replan_ct_scvx` / `replan_corridor_qp` / `replan_astrobee_qp` / `replan_dynus` / `direct_dial_mpc` / `direct_mppi` / `direct_ipc` / `look_at` 等）場合：
  ```sh
  ros2 param set /guidance_node guidance.motion_profile custom
  ```

> [!TIP]
> `custom` では `guidance.trajectory_tracking_mode` や各手法のパラメータを直接指定できます．詳細は [guidance/README.md](gnc_py/sobits_intball2_gnc/guidance/README.md) を参照してください．シミュレータ用の仮想深度カメラ・障害物配置は [gnc_cpp/README.md](gnc_cpp/README.md#仮想カメラシム専用) を参照してください．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### RViz 可視化

`gnc_bringup.launch.py` で開く [gnc.rviz](gnc_py/rviz/gnc.rviz) には，大域・局所軌道（`/gnc/trajectory_path_speed`・`/gnc/trajectory_path_speed_local`），直接並進力指令（`/gnc/direct_force_cmd`），安全飛行回廊（`/gnc/sfc_markers`），注視 FOV・視線（`/gnc/look_at_markers`），および画面左上の状態表示（`/gnc/guidance_method_label`: 制御モード・手法・姿勢モード・速度上限・推定速度・再計画の遅れ）をまとめて配置しています．状態表示には `ros-humble-rviz-2d-overlay-plugins`（`install.sh` で導入）が必要で，未導入でも動作し，この表示だけが出ません．機体上の制御モード表示（`/gnc/control_status_marker`）は発行を続け，RViz では既定で無効にしています．各トピックの仕様は [guidance/README.md](gnc_py/sobits_intball2_gnc/guidance/README.md#topics-actions-services) および [control/README.md](gnc_py/sobits_intball2_gnc/control/README.md#io) を参照してください．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### テレオペ

キーボードおよび Joy-Con で相対移動テレオペができます．

1. 統合制御ノード（`jaxa_control_node`）を起動します．テレオペ側の RViz を使うため `use_rviz:=false` を指定します．
   ```sh
   ros2 launch sobits_intball2_gnc gnc_bringup.launch.py use_rviz:=false
   ```
2. [teleop.launch.py](teleop/launch/teleop.launch.py) を起動し，テレオペノードと専用 RViz を立ち上げます．
   ```sh
   ros2 launch sobits_intball2_teleop teleop.launch.py
   ```
3. RViz の 3D 画面をクリックし，`Enter` で開始します．もう一度 `Enter` で終了です．
4. Joy-Con で操作する場合は，teleop ノードを起動したあとで Joy-Con のノードを起動します（事前準備は [Joy-Conを使う場合](#joy-conを使う場合任意) を参照）．
   ```sh
   ros2 launch sobits_intball2_teleop joycon.launch.py
   ```

<p align="center">
  <img src="docs/images/teleop_tracking.png" alt="テレオペのRViz画面（左: 機体後方斜め上からの3D表示，右: 入力元・速度・加速度・誤差・8基のファン指令dutyを表示するPanel）" width="840">
</p>

キー割り当て・Joy-Con 操作・RViz Panel の見方の詳細は [teleop/README.md](teleop/README.md) を参照してください．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### Shared Control（壁に近づく速さを弱める）

テレオペで機体が壁に近づくときに壁に向かう速さを弱め，機体を壁の手前で止める機能です（CBF による速度指令の制限）．キーボードと Joy-Con のどちらで操作していても効きます．teleop ノード起動時は OFF です．

- Panel 右上の「SHARED CTRL」ボタン，またはサービスで ON にします．
  ```sh
  ros2 service call /gnc/teleop/set_shared_control std_srvs/srv/SetBool "{data: true}"
  ```
- ON の間は，Panel の「TRANSLATION」の右に壁までの距離と速度を弱めた割合が表示されます（例：`SHARED CTRL ON · wall 0.42 m · assist 40%`）．Joy-Con で操作しているときは，弱めた割合に応じて R の Joy-Con が振動します．
- 弱めるのは並進のうち壁に向かう成分だけです．壁に沿う動き，壁から離れる動き，回転は変わりません．
- 壁までの距離の表（ESDF，`gnc_py/maps/jem_esdf.*`）を読み込めないときは ON にできず，Panel に `SHARED CTRL: NO MAP` と表示されます．

仕組み・設定・地図の作り直しは [teleop/README.md](teleop/README.md#shared-control) を参照してください．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## GNCの枠組みとパッケージ構成

| モジュール / パッケージ | 役割・詳細 |
| --- | --- |
| **[Guidance](gnc_py/sobits_intball2_gnc/guidance/README.md)** | 経路・目標軌道・直接並進力指令の生成と追従（`static_minco` 既定・`replan_minco`・`static_min_snap`・`replan_rrt_star`・`static_toppra`・`replan_gcopter`・`replan_gusto`・`replan_ct_scvx`・`replan_corridor_qp`・`replan_astrobee_qp`・`replan_dynus`・`direct_dial_mpc`・`direct_mppi`・`direct_ipc`） |
| **[Navigation](gnc_py/sobits_intball2_gnc/navigation/README.md)** | 移動先地点の TF と地図を配信（自己位置はシミュレータの TF を使用） |
| **[Control](gnc_py/sobits_intball2_gnc/control/README.md)** | 位置・姿勢保持および目標軌道・直接並進力指令の追従（`jaxa_control_node`） |
| **[C++実装・仮想カメラ](gnc_cpp/README.md)** | 軌道生成・直接力 MPC（MINCO / GCOPTER / GuSTO / CT-SCvx / Corridor QP / Astrobee QP / DYNUS / DIAL-MPC / IPC-MPC）・占有格子地図・RRT\*・JAXA 制御器移植・シム用仮想深度カメラノード |
| **[Teleop](teleop/README.md)** | キーボードおよび Joy-Con による相対移動テレオペ（RViz Panel 含む）と，壁に近づく速さを弱める Shared Control |
| **[オフライン評価](offline_eval/README.md)** | 純 Python の閉ループ評価ハーネス（`COLCON_IGNORE` 付き，13 手法・3D 可視化対応） |
| **[Gazebo 自動試行評価](gazebo_eval/README.md)** | Gazebo 上での 13 手法バッチ自動試行・メトリクス集計・新配置チェッカー（`COLCON_IGNORE` 付き） |
| **[ESDF ツール](gnc_py/tools/README.md)** | `jem_octomap.bt` から壁までの距離の表（`gnc_py/maps/jem_esdf.*`，Shared Control が使用）を作るツール（ビルド・インストール対象外） |
| **[Gazebo 検証ツール](gnc_py/tools/gazebo/README.md)** | 追従解析・制動確認・障害物配置スクリプト |

```text
sobits_intball2_gnc/
├── gnc_py/              # sobits_intball2_gnc（ament_python: guidance / navigation / control / launch / config / maps / tools（ESDF）/ tools/gazebo / test）
├── gnc_cpp/             # sobits_intball2_gnc_cpp（ament_cmake: C++ 実装・pybind11 拡張・仮想カメラノード）
├── teleop/              # sobits_intball2_teleop（ament_cmake: キーボード / Joy-Con テレオペ・RViz Panel・Shared Control）
├── offline_eval/        # 軽量オフライン評価ハーネス（COLCON_IGNORE 付き・ビルド対象外）
├── gazebo_eval/         # Gazebo バッチ自動試行・新配置チェッカー（COLCON_IGNORE 付き・ビルド対象外）
├── install_scripts/     # 任意依存の追加導入スクリプト（toppra.sh / ompl_rrt.sh / osqp.sh）
└── docs/                # 画像
```

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

<!-- マイルストーン -->
## マイルストーン

現時点のバグや新規機能の依頼を確認するために [Issue ページ](https://github.com/TeamSOBITS/sobits_intball2_gnc/issues) をご覧ください．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## 第三者コードとライセンス

本リポジトリは BSD-3-Clause（`LICENSE`）です．以下の第三者由来部分は元のライセンスに従います．

| 対象 | 出典 | ライセンス |
| --- | --- | --- |
| `gnc_py/sobits_intball2_gnc/common/utils/stopping_profile.py` | [JAXA Int-Ball2 platform works](https://github.com/jaxa/int-ball2_platform_works) `ctl_only`（改変あり） | Apache-2.0（`licenses/Apache-2.0.txt`） |
| `gnc_cpp/{include/sobits_intball2_gnc_cpp,src}/control/jaxa_*` | [JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator) `ctl_only`・`fsm`（改変あり） | Apache-2.0（`licenses/Apache-2.0.txt`） |
| `gnc_py/config/jaxa_control.yaml`・機体物理パラメータ・`wrench_envelope.csv` | JAXA Int-Ball2 `ctl.yaml`・`sim.yaml` | Apache-2.0 |
| `gnc_py/maps/iss_octomap.bt`・`jem_octomap.bt`，`jem_octomap.bt` から作った `gnc_py/maps/jem_esdf.*` | [JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator) ISS メッシュより生成 | Apache-2.0 |
| GCOPTER ヘッダ（`install.sh` で取得，ビルド成果物に含む） | [GCOPTER](https://github.com/ZJU-FAST-Lab/GCOPTER) | MIT（`licenses/GCOPTER-MIT.txt`） |
| OSQP v0.6.3（任意依存，`install_scripts/osqp.sh` で取得し静的リンク） | [OSQP](https://github.com/osqp/osqp) | Apache-2.0（`licenses/Apache-2.0.txt`） |

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

<!-- 参考文献 -->
## 参考文献

<details>
  <summary>参考文献一覧（24件）</summary>

- Mellinger, Daniel, and Vijay Kumar. "Minimum snap trajectory generation and control for quadrotors." *2011 IEEE International Conference on Robotics and Automation (ICRA)*, 2011, pp. 2520–2525. ([DOI:10.1109/ICRA.2011.5980409](https://doi.org/10.1109/ICRA.2011.5980409))
- Şucan, Ioan A., Mark Moll, and Lydia E. Kavraki. "The Open Motion Planning Library." *IEEE Robotics & Automation Magazine*, vol. 19, no. 4, 2012, pp. 72–82. ([DOI:10.1109/MRA.2012.2205651](https://doi.org/10.1109/MRA.2012.2205651))
- Hornung, Armin, Kai M. Wurm, Maren Bennewitz, Cyrill Stachniss, and Wolfram Burgard. "OctoMap: an efficient probabilistic 3D mapping framework based on octrees." *Autonomous Robots*, vol. 34, no. 3, 2013, pp. 189–206. ([DOI:10.1007/s10514-012-9321-0](https://doi.org/10.1007/s10514-012-9321-0))
- Williams, Grady, Paul Drews, Brian Goldfain, James M. Rehg, and Evangelos A. Theodorou. "Aggressive driving with model predictive path integral control." *2016 IEEE International Conference on Robotics and Automation (ICRA)*, 2016, pp. 1433–1440. ([DOI:10.1109/ICRA.2016.7487277](https://doi.org/10.1109/ICRA.2016.7487277))
- Liu, Sikang, Michael Watterson, Kartik Mohta, Ke Sun, Subhrajit Bhattacharya, Camillo J. Taylor, and Vijay Kumar. "Planning Dynamically Feasible Trajectories for Quadrotors Using Safe Flight Corridors in 3-D Complex Environments." *IEEE Robotics and Automation Letters*, vol. 2, no. 3, 2017, pp. 1688–1695. ([DOI:10.1109/LRA.2017.2663526](https://doi.org/10.1109/LRA.2017.2663526), [GitHub](https://github.com/sikang/DecompROS))
- Williams, Grady, Andrew Aldrich, and Evangelos A. Theodorou. "Model Predictive Path Integral Control: From Theory to Parallel Computation." *Journal of Guidance, Control, and Dynamics*, vol. 40, no. 2, 2017, pp. 344–357. ([DOI:10.2514/1.G001921](https://doi.org/10.2514/1.G001921))
- Bualat, Maria G., Trey Smith, Ernest E. Smith, Terrence Fong, and Dwaine Wheeler. "Astrobee: A New Tool for ISS Operations." *2018 SpaceOps Conference*, 2018. ([DOI:10.2514/6.2018-2517](https://doi.org/10.2514/6.2018-2517), [GitHub](https://github.com/nasa/astrobee))
- Pham, Hung, and Quang-Cuong Pham. "A new approach to Time-Optimal Path Parameterization based on Reachability Analysis." *IEEE Transactions on Robotics*, vol. 34, no. 3, 2018, pp. 645–659. ([arXiv:1707.07239](https://arxiv.org/abs/1707.07239), [GitHub](https://github.com/hungpham2511/toppra))
- Williams, Grady, Paul Drews, Brian Goldfain, James M. Rehg, and Evangelos A. Theodorou. "Information-Theoretic Model Predictive Control: Theory and Applications to Autonomous Driving." *IEEE Transactions on Robotics*, vol. 34, no. 6, 2018, pp. 1603–1622. ([DOI:10.1109/TRO.2018.2865891](https://doi.org/10.1109/TRO.2018.2865891))
- Bonalli, Riccardo, Abhishek Cauligi, Andrew Bylard, and Marco Pavone. "GuSTO: Guaranteed Sequential Trajectory Optimization via Sequential Convex Programming." *2019 International Conference on Robotics and Automation (ICRA)*, 2019, pp. 6741–6747. ([DOI:10.1109/ICRA.2019.8794205](https://doi.org/10.1109/ICRA.2019.8794205), [GitHub](https://github.com/StanfordASL/GuSTO.jl))
- Stellato, Bartolomeo, Goran Banjac, Paul Goulart, Alberto Bemporad, and Stephen Boyd. "OSQP: an operator splitting solver for quadratic programs." *Mathematical Programming Computation*, vol. 12, no. 4, 2020, pp. 637–672. ([DOI:10.1007/s12532-020-00179-2](https://doi.org/10.1007/s12532-020-00179-2), [GitHub](https://github.com/osqp/osqp))
- Tordesillas, Jesus, and Jonathan P. How. "MINVO Basis: Finding Simplexes with Minimum Volume Enclosing Polynomial Curves." *Computer-Aided Design*, vol. 151, 2022, Art. no. 103341. ([DOI:10.1016/j.cad.2022.103341](https://doi.org/10.1016/j.cad.2022.103341))
- Wang, Zhepei, Xin Zhou, Chao Xu, and Fei Gao. "Geometrically Constrained Trajectory Optimization for Multicopters." *IEEE Transactions on Robotics* (T-RO), vol. 38, no. 5, 2022, pp. 3259–3278. ([DOI:10.1109/TRO.2022.3160022](https://doi.org/10.1109/TRO.2022.3160022), [arXiv:2103.00190](https://arxiv.org/abs/2103.00190), [GitHub](https://github.com/ZJU-FAST-Lab/GCOPTER))
- Zhou, Xin, et al. "Swarm of micro flying robots in the wild." *Science Robotics*, vol. 7, no. 66, 2022, eabm5954. ([DOI:10.1126/scirobotics.abm5954](https://www.science.org/doi/10.1126/scirobotics.abm5954), [GitHub](https://github.com/ZJU-FAST-Lab/EGO-Planner-v2))
- Nishishita, Taisei, Daichi Hirano, Shinji Mitani, and Seiko Piotr Yamaguchi. "Dynamic Motion Planning of FPV Camera Free-Flyers for Autonomous Crew Tracking and Collision Avoidance." *International Astronautical Congress (IAC-22)*, 2022, IAC-22,D1,6,2,x69912. ([IAF](https://iafastro.directory/iac/paper/id/69912/summary/))
- Liu, Weixiang, Yunfan Ren, and Fu Zhang. "Integrated Planning and Control for Quadrotor Navigation in Presence of Suddenly Appearing Objects and Disturbances." *IEEE Robotics and Automation Letters*, vol. 9, no. 1, 2024, pp. 899–906. ([DOI:10.1109/LRA.2023.3311358](https://doi.org/10.1109/LRA.2023.3311358), [GitHub](https://github.com/hku-mars/IPC))
- Nishishita, Taisei, K. Watanabe, Daichi Hirano, and Shinji Mitani. "GNC Design and Orbital Performance Evaluation of ISS Onboard Autonomous Free-Flying Robot Int-Ball2." *2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2024, pp. 4519–4526. ([DOI:10.1109/IROS58592.2024.10802183](https://doi.org/10.1109/IROS58592.2024.10802183))
- Elango, Purnanand, Dayou Luo, Abhinav G. Kamath, Samet Uzun, Taewan Kim, and Behçet Açıkmeşe. "Continuous-time successive convexification for constrained trajectory optimization." *Automatica*, vol. 180, 2025, Art. no. 112464. ([DOI:10.1016/j.automatica.2025.112464](https://doi.org/10.1016/j.automatica.2025.112464), [arXiv:2404.16826](https://arxiv.org/abs/2404.16826), [GitHub](https://github.com/UW-ACL/ct-scvx))
- Kondo, Kota, Mason Peterson, Nicholas Rober, Juan R. Viso, Lucas Jia, Jialin Chen, Henry Merton, and Jonathan P. How. "DYNUS: Uncertainty-aware Trajectory Planner in Dynamic Unknown Environments." *arXiv preprint*, 2025. ([arXiv:2504.16734](https://arxiv.org/abs/2504.16734), [DOI:10.48550/arXiv.2504.16734](https://doi.org/10.48550/arXiv.2504.16734), [GitHub](https://github.com/mit-acl/dynus))
- Ren, Yunfan, Fangcheng Zhu, Guozheng Lu, Yixi Cai, Longji Yin, Fanze Kong, Jiarong Lin, Nan Chen, and Fu Zhang. "Safety-assured high-speed navigation for MAVs." *Science Robotics*, vol. 10, no. 98, 2025, eado6187. ([DOI:10.1126/scirobotics.ado6187](https://doi.org/10.1126/scirobotics.ado6187), [GitHub](https://github.com/hku-mars/SUPER))
- Xue, Haoru, Chaoyi Pan, Zeji Yi, Guannan Qu, and Guanya Shi. "Full-Order Sampling-Based MPC for Torque-Level Locomotion Control via Diffusion-Style Annealing." *2025 IEEE International Conference on Robotics and Automation (ICRA)*, 2025, pp. 4974–4981. ([DOI:10.1109/ICRA55743.2025.11127320](https://doi.org/10.1109/ICRA55743.2025.11127320), [arXiv:2409.15610](https://arxiv.org/abs/2409.15610), [GitHub](https://github.com/LeCAR-Lab/dial-mpc))
- Smith, Trey, et al. "Astrobee: Free-Flying Robots for the International Space Station." *IEEE Transactions on Field Robotics*, vol. 3, 2026, pp. 296–337. ([DOI:10.1109/TFR.2026.3664810](https://doi.org/10.1109/TFR.2026.3664810))
- Zheng, Han, Zhe Chen, Yiwen Fu, Ming Yang, and Tong Qin. "SCAN-Planner: Spatial Collision-Aware Local Planning for Route-Guided Long-Range Quadruped Navigation." *arXiv preprint*, 2026. ([arXiv:2606.19555](https://arxiv.org/abs/2606.19555))
- Zhang, Dawei, Nuo Chen, Shuo Liu, Roberto Tron, and Zhiwen Fan. "Embedding Semantic Risk into Distance Fields and CBFs for Online Monocular Safe Control." *arXiv preprint*, 2026. ([arXiv:2606.01605](https://arxiv.org/abs/2606.01605))

</details>

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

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
