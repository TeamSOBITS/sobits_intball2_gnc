# Guidance

waypoint 列から，時間の関数としての滑らかな目標軌道（位置・速度・加速度・目標姿勢）または直接並進力指令を生成し，`/gnc/move_to` アクションとして goal 駆動で機体を動かすモジュールです．軌道・指令はファンで出せる力・トルクの範囲（24 面レンチ包絡）に収まるように生成し，計画できないときは goal を abort してその場で制動・停止します．

| モード | 種別 | 特徴 | 追加セットアップ |
| --- | --- | --- | --- |
| `static_minco`（既定） | MINCO | 24 面レンチ包絡を考慮して一度だけ計画 | 不要 |
| `replan_minco` | MINCO | 大域軌道＋1 秒ごとの局所再計画・障害物回避 | 不要 |
| `static_min_snap` | minimum snap | 比較用．並進のみ（`target_speed`・`max_accel` で時間スケーリング，姿勢は開始時固定） | 不要 |
| `replan_rrt_star` | OMPL RRT\* | 衝突時の局所再計画（B スプライン平滑化） | 要（`install_scripts/ompl_rrt.sh`） |
| `static_toppra` | TOPP-RA | 時間最適経路パラメータ化 | 要（`install_scripts/toppra.sh`） |
| `replan_gcopter` | GCOPTER + MINCO | 安全飛行回廊（SFC）＋6-DoF MINCO による 1 Hz 非同期局所再計画（`face_travel`・`astar`・`depth` 専用） | 不要 |
| `replan_gusto` | GuSTO SCP | 逐次凸計画法（GuSTO）による 1 Hz 非同期局所再計画（条件は `replan_gcopter` と共通） | 要（`install_scripts/osqp.sh`） |
| `replan_ct_scvx` | CT-SCvx | 連続時間制約充足付き逐次凸化（CT-SCvx）による 1 Hz 非同期局所再計画（条件は `replan_gcopter` と共通） | 要（`install_scripts/osqp.sh`） |
| `replan_corridor_qp` | SFC + QP | 安全飛行回廊（SFC）上の多項式 QP による 1 Hz 非同期局所再計画（条件は `replan_gcopter` と共通） | 要（`install_scripts/osqp.sh`） |
| `replan_astrobee_qp` | Astrobee QP | NASA Astrobee 方式の凸 QP による 1 Hz 非同期局所再計画（条件は `replan_gcopter` と共通） | 要（`install_scripts/osqp.sh`） |
| `replan_dynus` | DYNUS | 動的障害物・能動 Yaw を考慮した MINVO 基底 QP による 1 Hz 非同期局所再計画（条件は `replan_gcopter` と共通） | 要（`install_scripts/osqp.sh`） |
| `direct_dial_mpc` | DIAL-MPC | 拡散アニーリング型サンプリングベース MPC による 10 Hz 非同期直接並進力制御（`DirectForceTracker`） | 不要 |
| `direct_mppi` | MPPI | `direct_dial_mpc` の単段サンプリング（MPPI）プリセットによる 10 Hz 非同期直接並進力制御 | 不要 |
| `direct_ipc` | IPC-MPC | 安全飛行回廊（SFC）付き線形化 MPC（OSQP）による 10 Hz 非同期直接並進力制御 | 要（`install_scripts/osqp.sh`） |

## 目次

- [構成](#構成)
- [move_toの使い方](#guidance-node-usage)
- [よく使う設定](#common-settings)
- [実行の流れ](#execution-flow)
- [トピック・アクション・サービス](#topics-actions-services)
- [パラメータ一覧（参照用）](#parameters)
- [その他の ROS I/O ラッパ](#other-ros-io-wrappers)

<a id="構成"></a>
## 構成

```text
guidance/
├── guidance.py                   # GuidanceNode（唯一のROSノード）．/gnc/move_to（ib2_msgs/action/CtlCommand）を提供
├── guidance_params.py            # パラメータの既定値・goalごとの読み取り・motion_profile（fast / avoidance / custom）
├── move_to.py, move_relative.py  # goal送信CLI
├── ros/                          # ROS入出力ラッパ（publisher・subscriber・action・障害物地図・SFC/look_at可視化ラッパ）
├── executor/                     # 1つのgoalの流れ（事前回転→軌道追従→到着時回転，PlanningContext，TrackerBuilder，cancel制動）
├── search/                       # ROS非依存の経路探索（出発前に1回作る共通A*経路，C++のsearch/と対応）
├── planners/                     # 軌道・経路生成と直接力ソルバ（手法ごとに分離，任意依存は遅延import）
│   ├── base_trajectory_generator.py
│   ├── common/                   # 局所再計画プラナ共通部品（local_guide / local_plan）
│   ├── minco/                    # static_minco / replan_minco（MINCO + rebound障害物回避）
│   ├── min_snap/                 # static_min_snap（並進オンリー：target_speed / max_accel）
│   ├── rrt_star/                 # replan_rrt_star（OMPL RRT*＋Bスプライン，任意依存）
│   ├── toppra/                   # static_toppra（TOPP-RA，任意依存）
│   ├── gcopter_minco/            # replan_gcopter（SFC＋6-DoF MINCO 局所再計画）
│   ├── scp_gusto/                # replan_gusto（GuSTO SCP 局所再計画，OSQP 任意依存）
│   ├── ct_scvx/                  # replan_ct_scvx（連続時間 SCvx 局所再計画，OSQP 任意依存）
│   ├── corridor_qp/              # replan_corridor_qp（SFC＋QP 局所再計画，OSQP 任意依存）
│   ├── astrobee_qp/              # replan_astrobee_qp（Astrobee 方式 QP 局所再計画，OSQP 任意依存）
│   ├── dynus/                    # replan_dynus（DYNUS 方式局所再計画，OSQP 任意依存）
│   ├── dial_mpc/                 # direct_dial_mpc / direct_mppi（10 Hz サンプリングベース直接並進力 MPC）
│   └── ipc_mpc/                  # direct_ipc（10 Hz SFC＋OSQP 直接並進力 MPC，OSQP 任意依存）
├── trajectory_tracking/          # 追従器（Base / Static / Replan / DirectForce）
├── align/                        # 事前・到着時の姿勢合わせ（SLERP + 台形ランプ）
├── estimation/                   # 状態推定（velocity_estimator.py の TF 速度推定・model_kf_estimator.py のモデル Kalman フィルタ）
├── evaluation/                   # 評価指標の計算（look_at_metrics.py・wrench_evaluation.py）
└── utils/                        # 姿勢参照生成（fixed / face_travel / look_at）・数学ユーティリティ
```

cancel 後の制動プロファイルは `guidance/` の外，`common/utils/stopping_profile.py`（ROS 非依存，JAXA `ctl_only` の `stoppingProfile()` の移植）に配置しています．

[上に戻る](#目次)

<a id="guidance-node-usage"></a>
## move_toの使い方

`/gnc/move_to`（`ib2_msgs/action/CtlCommand`）で，機体を目標の位置・姿勢へ動かします．

### 1. 起動

2 つの launch ファイルを別々に起動します．起動前に `ros2 node list` で多重起動していないことを確認してください．

制御・TF・機体モデル・RViz・名前付き地点の TF 配信を起動します．

```sh
ros2 launch sobits_intball2_gnc gnc_bringup.launch.py
```

`guidance_node`（`gnc_params.yaml` を読み込みます）を起動します．

```sh
ros2 launch sobits_intball2_gnc guidance.launch.py
```

### 2. goal を送る

名前付き地点（`maps/iss_location.yaml` の TF フレーム名，例: `nav_entry`・`inspection_entry_1`・`above_dock_2`）を指定します．

```sh
ros2 run sobits_intball2_gnc move_to_client nav_entry
```

現在位置からの相対移動（機体座標系，移動量は `-x -y -z` [m]，回転は `-r -p -w` [deg]）は `move_relative_client` で送ります．

```sh
ros2 run sobits_intball2_gnc move_relative_client -x 0.3 -w 90
```

相対移動は move_to の設定（姿勢モード・追従モード・経由点・障害物回避など）に関係なく，開始時の姿勢のまま直進して到着後に回転します（`static_minco` 固定）．移動量が `guidance.relative_move_max_distance` を超える goal は拒否します．障害物回避は行わないため，壁との距離は操作者が確認してください．

任意の座標へ送る場合は標準の `ros2 action` を使用します．

```sh
ros2 action send_goal /gnc/move_to ib2_msgs/action/CtlCommand \
  "{target: {header: {frame_id: 'iss_body'}, \
     pose: {position: {x: 10.936, y: -3.636, z: 4.121}, \
            orientation: {x: 0.7071067811865476, y: -0.7071067811865475, z: 0.0, w: 0.0}}}, \
    type: {type: 40}}" --feedback
```

`--feedback` 付きで `Ctrl-C` すると goal がキャンセルされ，Guidance が現在の速度・角速度から停止地点を計算して減速・静止保持します．制動中に送った goal は拒否されます．

### 3. 結果を確かめる

リポジトリルートから検証スクリプトを実行します．

現在の位置・姿勢（`iss_body <- body`）を確認します．

```sh
python3 gnc_py/tools/gazebo/get_pose.py
```

追従誤差・duty 飽和・wrench をまとめて出力します．

```sh
python3 gnc_py/tools/gazebo/move_to_full_analysis.py nav_entry
```

途中で cancel し，制動・静定を計測します．

```sh
python3 gnc_py/tools/gazebo/move_to_cancel_brake_test.py inspection_entry_2
```

詳細は [gnc_py/tools/gazebo/README.md](../../tools/gazebo/README.md) を参照してください．

[上に戻る](#目次)

<a id="common-settings"></a>
## よく使う設定

通常は `guidance.motion_profile`（3 択）を設定します．値は次に送る goal から反映され，走行中の goal には影響しません．

| profile | 用途 | goal ごとの実効設定 |
| --- | --- | --- |
| `fast`（既定） | 障害物がない場所を速く移動 | `static_minco`，`attitude_reference_mode: fixed`，出発前・到着時の姿勢合わせなし，障害物回避なし |
| `avoidance` | 深度または仮想障害物を避けて移動 | `replan_minco`，`attitude_reference_mode: face_travel`，出発前・到着時の姿勢合わせあり，1 秒ごとの非同期再計画，障害物回避あり，A\* 大域経路，local 速度上限 `0.15 m/s` |
| `custom` | 個別パラメータをそのまま使用（比較・実験・注視移動） | プロファイルによる上書きなし．`guidance.trajectory_tracking_mode`（`static_min_snap`・`replan_rrt_star`・`static_toppra`・`replan_gcopter`・`replan_gusto`・`replan_ct_scvx`・`replan_corridor_qp`・`replan_astrobee_qp`・`replan_dynus`・`direct_dial_mpc`・`direct_mppi`・`direct_ipc` 等）や `attitude_reference_mode: look_at` を直接指定 |

障害物回避プロファイルへ切り替えます．

```sh
ros2 param set /guidance_node guidance.motion_profile avoidance
```

`custom` で個別モード（例: `static_min_snap`）を使う場合は，プロファイルを `custom` にしてから追従モードを指定します．

```sh
ros2 param set /guidance_node guidance.motion_profile custom
```

```sh
ros2 param set /guidance_node guidance.trajectory_tracking_mode static_min_snap
```

- `avoidance` を使うには，起動時に `guidance.obstacle_source: depth` または `boxes` を設定しておく必要があります．`depth` で新鮮な深度フレームを受け取っていない場合は goal を abort します．
- `replan_rrt_star` は C++（`gnc_cpp/src/guidance/rrt_star/local_planner.cpp`）で計算します．任意依存のため，利用前に `bash install_scripts/ompl_rrt.sh` を実行して `sobits_intball2_gnc_cpp` を再ビルドしてください．
- `static_toppra` も任意依存です．利用前に `bash install_scripts/toppra.sh` を実行してください．
- `replan_gcopter`・`replan_gusto`・`replan_ct_scvx`・`replan_corridor_qp`・`replan_astrobee_qp`・`replan_dynus` および `direct_dial_mpc`・`direct_mppi`・`direct_ipc` は `motion_profile: custom`，`attitude_reference_mode: face_travel`，`global_planner: astar`，`obstacle_source: depth` が必要です（`via_waypoints` は非対応）．
- `replan_gusto`・`replan_ct_scvx`・`replan_corridor_qp`・`replan_astrobee_qp`・`replan_dynus`・`direct_ipc` は C++ ソルバが任意依存の OSQP を使用するため，利用前に `bash install_scripts/osqp.sh` を実行して `sobits_intball2_gnc_cpp` を再ビルドしてください．

[上に戻る](#目次)

<a id="execution-flow"></a>
## 実行の流れ（`GuidanceExecutor.execute()`）

経由点がなく並進が 1 cm 未満の goal（その場での回転）は，1・2 を飛ばして 3 のみ実行します．

1. **出発前の姿勢合わせ**（`pre_align`，`attitude_reference_mode=face_travel` のとき）: 最初の進行方向へ向きを合わせます．`/gnc/checkpoints` で静止保持，最大 `align_timeout` 秒．
2. **軌道の追従 / 直接並進力制御**: `/gnc/trajectory_setpoint`（および `direct_*` では `/gnc/direct_force_cmd`）へ参照・指令を出力します．方式は `trajectory_tracking_mode` で決まります．
   - `static_minco`（既定）: MINCO で一度だけ計画した軌道．24 面レンチ包絡を考慮します．
   - `replan_minco`: ゴールまでの global 軌道を一度だけ作り，先読み距離先までの local 軌道を 1 秒ごとに作り直します（EGO-Planner-v2 と同じ構成）．最初の global 軌道を作れなければ `static_minco` へフォールバックします．
   - `static_min_snap`: minimum snap（Mellinger & Kumar 2011）で一度だけ計画した軌道．区間時間を区間の長さに比例して決め，比を最適化し（`min_snap_optimize_segment_times`），速度 `target_speed`・加速度上限（`max_accel`）のどちらかが上限ちょうどになるように時間スケーリングします．24 面レンチ包絡は考慮せず，移動中の姿勢は開始時のまま固定です（`face_travel` / `look_at` は無視されます）．
   - `replan_rrt_star`（任意依存: OMPL）: OMPL `RRTstar` → `partialShortcutPath` → `smoothBSpline` の経路を作り，追従点（`v_des = a_des = 0`）を出力します（Nishishita et al., IAC-22 相当）．残りの経路が衝突したら別スレッドで再計画し，姿勢は共通の `guidance.attitude_reference_mode` に従います．時間で決まる軌道がないため，追従点がゴールに達してから位置の収束を待ちます．
   - `static_toppra`（任意依存: `toppra`）: TOPP-RA による時間最適経路パラメータ化軌道．
   - `replan_gcopter`: 共通の `planners/common/`（大域 A\* 経路の先読み・局所誘導）と `trajectory_tracking/`（非同期追従器 `ReplanTrajectoryTracker`）上で，安全飛行回廊（SFC）と 6-DoF MINCO を C++ で解く 1 Hz 局所再計画（`face_travel`・`global_planner: astar`・`obstacle_source: depth` 専用）．
   - `replan_gusto`（任意依存: OSQP）: `replan_gcopter` と同じ共通基盤上で，GuSTO 方式の逐次凸計画法（SCP）を C++＋OSQP で解く 1 Hz 局所再計画．
   - `replan_ct_scvx`（任意依存: OSQP）: `replan_gcopter` と同じ共通基盤上で，連続時間制約充足付き逐次凸化（CT-SCvx）を C++＋OSQP で解く 1 Hz 局所再計画．
   - `replan_corridor_qp`（任意依存: OSQP）: `replan_gcopter` と同じ共通基盤上で，安全飛行回廊（SFC）上の多項式 QP を C++＋OSQP で解く 1 Hz 局所再計画．
   - `replan_astrobee_qp`（任意依存: OSQP）: `replan_gcopter` と同じ共通基盤上で，NASA Astrobee 方式の凸 QP を C++＋OSQP で解く 1 Hz 局所再計画．
   - `replan_dynus`（任意依存: OSQP）: `replan_gcopter` と同じ共通基盤上で，動的障害物追跡と能動 Yaw を含む DYNUS 方式 MINVO QP を C++＋OSQP で解く 1 Hz 局所再計画．
   - `direct_dial_mpc` / `direct_mppi` / `direct_ipc`（`direct_ipc` は OSQP 任意依存）: `DirectForceTracker` 上で 10 Hz 非同期 MPC ソルバを実行し，world 座標系の並進力指令を `/gnc/direct_force_cmd`（50 Hz 保持・タイムアウト監視付き）へ，同期した姿勢参照を `/gnc/trajectory_setpoint` へ出力します．予測ホライズンは `/gnc/trajectory_path_speed_local` に可視化されます．
   - 軌道を作れないときは goal を `TERMINATE_ABORTED` で返し，4 と同じ制動で停止します．
   - 計画時間が過ぎても，位置誤差が `align_pos_tolerance_m` 以下に `align_pos_settle_time` 秒続くまで待ちます（最大 `align_pos_timeout` 秒）．
3. **到着時の姿勢合わせ**（`align_at_arrival`）: 目標姿勢へ合わせます．`/gnc/checkpoints` で静止保持，最大 `align_timeout` 秒．
4. **cancel されたとき・軌道を作れなかったとき**（`GuidanceExecutor.brake()`）:
   - アクション結果を返したあと，別スレッドで制動を実行します．
   - JAXA `ctl_only` と同じく，先に回転を止め（その間の並進は等速），次に並進を一定の減速度で止める軌道を `/gnc/trajectory_setpoint` へ出力します．
   - 停止点から `stopping.tolerance_pos`・`stopping.tolerance_att` 以内に `stopping.duration_goal` 秒留まるか，最大待機時間（軌道時間＋`stopping.wait_cancel` 秒）に達したら，停止点を `/gnc/checkpoints` で静止保持します．

`CtlCommand.action` にはオプションを渡すフィールドが無いため，goal ごとの設定はすべて ROS パラメータで渡します．

[上に戻る](#目次)

<a id="topics-actions-services"></a>
## トピック・アクション・サービス

### 入力トピック

| トピック名 | 型 | 説明 |
| --- | --- | --- |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | `iss_body <- body` の TF（`TfClient` 経由，到着判定・整列判定に使用） |
| `/imu/imu` | `ib2_msgs/IMU` | 角速度（cancel 後の制動の初期角速度に使用） |
| `/guidance/virtual_obstacles` | `visualization_msgs/MarkerArray` | 地図にない障害物（仮想の箱，CUBE）の追加・削除 |

### 出力トピック

| トピック名 | 型 | 説明 |
| --- | --- | --- |
| `/gnc/trajectory_setpoint` | `trajectory_msgs/MultiDOFJointTrajectory` | 軌道追従の目標位置・速度・加速度・姿勢・角速度（Control 側が購読） |
| `/gnc/direct_force_cmd` | `geometry_msgs/WrenchStamped` | `direct_*` モード時の並進力直接指令（world 座標系，50 Hz，Control 側が購読・RViz 矢印表示） |
| `/gnc/checkpoints` | `geometry_msgs/PoseArray` | 事前整列・到着時整列での静止保持目標（Control 側が購読） |
| `/gnc/trajectory_path_speed` | `visualization_msgs/Marker` | 速度で色分けした大域軌道の RViz 表示（transient local，表示のみ） |
| `/gnc/trajectory_path_speed_local` | `visualization_msgs/Marker` | 速度を持つ全局所軌道および `DirectForce` MPC 予測ホライズンの統一速度色分け RViz 表示（transient local，表示のみ） |
| `/gnc/global_corridor_astar` | `nav_msgs/Path` | `global_planner: astar` で出発前に作った A\* shortcut 後の折線（transient local，表示のみ） |
| `/gnc/local_plan_path` | `nav_msgs/Path` | `replan_rrt_star` 等の局所計画経路の RViz 表示（transient local，表示のみ） |
| `/gnc/tracking_point` | `visualization_msgs/Marker` | 追従点マーカー（表示のみ） |
| `/gnc/guidance_method_label` | `rviz_2d_overlay_msgs/OverlayText` | RViz 左上の状態表示（制御モード・手法・姿勢・速度上限・推定速度・再計画の遅れ，5 Hz，表示のみ，`rviz_2d_overlay_msgs` が無ければ発行しない） |
| `/gnc/sfc_markers` | `visualization_msgs/MarkerArray` | Safe Flight Corridor の多面体ワイヤーフレーム／半透明面の RViz 表示（再構築時のみ更新，transient local） |
| `/gnc/look_at_markers` | `visualization_msgs/MarkerArray` | `look_at` 時のカメラ FOV フラスタム・注視対象・視線（LOS）の RViz 表示 |
| `/guidance/obstacles_active` | `visualization_msgs/MarkerArray` | 現在の障害物地図に入っている仮想の箱の一覧（RViz 表示，transient local） |

### アクション

| アクション名 | 型 | 説明 |
| --- | --- | --- |
| `/gnc/move_to` | `ib2_msgs/action/CtlCommand` | 目標姿勢への goal 駆動 move-to（`GuidanceExecutor` が実行）．`MOVE_TO_ABSOLUTE_TARGET`（`iss_body`）と `MOVE_TO_RELATIVE_TARGET`（`body`）を受理 |

[上に戻る](#目次)

<a id="parameters"></a>
## パラメータ一覧（参照用）

普段は [よく使う設定](#common-settings) だけで足ります．

<details>
<summary>パラメータ一覧（gnc_params.yaml）</summary>

### goal ごとの設定（参照用）

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.motion_profile` | 移動プロファイル（`fast` / `avoidance` / `custom`）．`fast` / `avoidance` は対応する追従・姿勢・MINCO 回避設定を goal ごとに上書きし，`custom` は上書きしない | `fast` |
| `guidance.trajectory_tracking_mode` | 軌道追従・直接力方式（`static_minco` / `static_min_snap` / `replan_minco` / `replan_rrt_star`［任意］ / `static_toppra`［任意］ / `replan_gcopter` / `replan_gusto`［任意］ / `replan_ct_scvx`［任意］ / `replan_corridor_qp`［任意］ / `replan_astrobee_qp`［任意］ / `replan_dynus`［任意］ / `direct_dial_mpc` / `direct_mppi` / `direct_ipc`［任意］） | `static_minco` |
| `guidance.via_waypoints` | 経由点の TF フレーム名の配列（順に経由）．`['']` で経由なし | `['']` |
| `guidance.attitude_reference_mode` | 移動中の姿勢参照（`fixed` / `face_travel` / `look_at`）．`fast` / `avoidance` ではプロファイルが上書き（明示指定時は維持） | `face_travel` |
| `guidance.look_at_target_frame` | `look_at` で注視する TF フレーム名（非空なら最優先・動的対象に対応） | `""` |
| `guidance.look_at_target_position` | `look_at` で注視する固定 3D 座標 `[x, y, z]`（TF 未指定時のみ使用） | `[]` |
| `guidance.look_at_camera` | `face_travel` / `look_at` で進行方向・対象へ向けるカメラ軸（`main` / `stereo`） | `main` |
| `guidance.pre_align` | 出発前の姿勢合わせを行うか（`face_travel` のときのみ有効） | `true` |
| `guidance.align_at_arrival` | 到着後に姿勢合わせを行うか | `true` |
| `guidance.align_at_arrival_camera` | 到着後どのカメラ軸を基準に合わせるか（`main` / `stereo`） | `main` |

### MINCO（`static_minco`・`replan_minco`）

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.minco_via_half_width` | 経由点・分割点を ±この幅 [m] の箱の中で動かせる．`0.0` で厳密通過 | `0.0` |
| `guidance.minco_attitude_resample_spacing_m` | 経路をこの間隔 [m] で分割して姿勢経由点を配置．`0.0` で分割しない | `0.3` |
| `guidance.minco_freetime` | `replan_minco` の global を区間時間最適化（`plan_minco`）で解く．`false` は `target_speed`・加速度上限から決定 | `false` |
| `guidance.minco_local_replan_period` | `replan_minco` の local 再計画周期 [s] | `1.0` |
| `guidance.minco_planning_horizon_m` | `replan_minco` の local 先読み距離 [m] | `4.0` |
| `guidance.minco_local_max_vel` | `attitude_reference_mode=face_travel` のときの local 速度上限 [m/s] | `0.15` |
| `guidance.minco_envelope` | `replan_minco` でファン 24 面レンチ包絡（`wrench_envelope_safety_margin` 倍）を課すか．`false` で下のスカラー上限のみ | `true` |
| `guidance.minco_accel_limit` | `minco_envelope=false` 時の加速度ノルム上限 [m/s²] | `0.0563` |
| `guidance.minco_ang_accel_limit` | `minco_envelope=false` 時の角加速度ノルム上限 [rad/s²] | `0.602` |
| `guidance.minco_obstacle_avoidance` | `replan_minco` で障害物地図を回避するか（`face_travel` が必要） | `false` |
| `guidance.minco_local_piece_length_m` | 障害物回避時の local 1 区間長 [m] | `1.5` |
| `guidance.minco_obstacle_clearance_soft` | 障害物回避の緩い余裕 [m] | `0.2` |
| `guidance.minco_obstacle_clearance` | 障害物回避の硬い余裕 [m]（`_soft` より小さくする） | `0.1` |
| `guidance.minco_obstacle_lbfgs_delta` | 障害物回避 local 解の L-BFGS 打ち切り条件（相対コスト減少） | `1e-3` |
| `guidance.minco_report_wrench_use` | 採用した local 解のレンチ使用率（`wrench_use`）をログ出力するか | `true` |
| `guidance.minco_async_replan` | `replan_minco` の local 再計画を別スレッドで非同期実行するか | `true` |
| `guidance.global_planner` | 大域経路生成方式（`straight` / `astar`） | `straight` |

### minimum snap（`static_min_snap`）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: static_min_snap` で使用します．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.min_snap_order` | 2 乗積分を最小にする微分の階数．`4` = snap，`3` = jerk，`2` = 加速度（`2`〜`4` 以外は拒否） | `4` |
| `guidance.min_snap_optimize_segment_times` | 合計時間を変えずに区間時間の比を最適化するか（Mellinger & Kumar V-C (14)） | `true` |

制限: 24 面レンチ包絡は考慮しないため `fast`（`static_minco`）より安全側ではありません．経由点（`guidance.via_waypoints`）がないと直線 1 区間になります．相対移動の goal は `static_minco` になります．

### RRT\* 局所再計画（`replan_rrt_star`，任意依存: OMPL）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: replan_rrt_star` で使用します（要 `install_scripts/ompl_rrt.sh`＋`sobits_intball2_gnc_cpp` 再ビルド）．姿勢は共通の `guidance.attitude_reference_mode` を使用します．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.rrt_star_lookahead_m` | 追従点の先読み距離 d [m]．巡航速度 ≈ d·kp/kd（JAXA ゲインで 0.11 ≈ 0.06 m/s，0.27 ≈ 0.15 m/s，0.36 ≈ 0.20 m/s） | `0.11` |
| `guidance.rrt_star_ompl_solve_time_s` | 1 回の試行で OMPL `RRTstar` が解く時間 [s] | `0.1` |
| `guidance.rrt_star_max_attempts` | 平滑化後の経路が衝突したとき（または未解時）の再試行回数上限 | `50` |
| `guidance.rrt_star_collision_check_period` | 残り経路の衝突確認周期 [s] | `0.05` |
| `guidance.rrt_star_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.3` |
| `guidance.rrt_star_path_facing_ahead_m` | `face_travel` 時に経路の先を見る距離 [m] | `0.5` |
| `guidance.rrt_star_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `20.0` |
| `guidance.rrt_star_bounds` | RRT\* のサンプリング範囲 `[xmin, ymin, zmin, xmax, ymax, zmax]`（JEM） | `[9.6, -11.9, 3.6, 12.3, -2.4, 6.0]` |

### GCOPTER 局所再計画（`replan_gcopter`）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: replan_gcopter` で使用します（要 `attitude_reference_mode: face_travel`，`global_planner: astar`，`obstacle_source: depth`）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.gcopter_local_max_vel` | 局所軌道の速度上限 [m/s] | `0.15` |
| `guidance.gcopter_replan_period` | 局所再計画周期 [s] | `1.0` |
| `guidance.gcopter_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.3` |
| `guidance.gcopter_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `20.0` |

### GuSTO 局所再計画（`replan_gusto`，任意依存: OSQP）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: replan_gusto` で使用します（要 `install_scripts/osqp.sh`＋`sobits_intball2_gnc_cpp` 再ビルド，および `replan_gcopter` と同じ前提条件）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.gusto_local_max_vel` | 局所軌道の速度上限 [m/s] | `0.15` |
| `guidance.gusto_replan_period` | 局所再計画周期 [s] | `1.0` |
| `guidance.gusto_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.3` |
| `guidance.gusto_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `20.0` |

### CT-SCvx 局所再計画（`replan_ct_scvx`，任意依存: OSQP）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: replan_ct_scvx` で使用します（要 `install_scripts/osqp.sh`＋`sobits_intball2_gnc_cpp` 再ビルド，および `replan_gcopter` と同じ前提条件）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.ct_scvx_local_max_vel` | 局所軌道の速度上限 [m/s] | `0.15` |
| `guidance.ct_scvx_replan_period` | 局所再計画周期 [s] | `1.0` |
| `guidance.ct_scvx_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.3` |
| `guidance.ct_scvx_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `20.0` |

### Corridor QP 局所再計画（`replan_corridor_qp`，任意依存: OSQP）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: replan_corridor_qp` で使用します（要 `install_scripts/osqp.sh`＋`sobits_intball2_gnc_cpp` 再ビルド，および `replan_gcopter` と同じ前提条件）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.corridor_qp_local_max_vel` | 局所軌道の速度上限 [m/s] | `0.15` |
| `guidance.corridor_qp_replan_period` | 局所再計画周期 [s] | `1.0` |
| `guidance.corridor_qp_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.3` |
| `guidance.corridor_qp_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `20.0` |

### Astrobee QP 局所再計画（`replan_astrobee_qp`，任意依存: OSQP）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: replan_astrobee_qp` で使用します（要 `install_scripts/osqp.sh`＋`sobits_intball2_gnc_cpp` 再ビルド，および `replan_gcopter` と同じ前提条件）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.astrobee_qp_local_max_vel` | 局所軌道の速度上限 [m/s] | `0.15` |
| `guidance.astrobee_qp_replan_period` | 局所再計画周期 [s] | `1.0` |
| `guidance.astrobee_qp_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.3` |
| `guidance.astrobee_qp_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `20.0` |

### DYNUS 局所再計画（`replan_dynus`，任意依存: OSQP）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: replan_dynus` で使用します（要 `install_scripts/osqp.sh`＋`sobits_intball2_gnc_cpp` 再ビルド，および `replan_gcopter` と同じ前提条件）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.dynus_local_max_vel` | 局所軌道の速度上限 [m/s] | `0.15` |
| `guidance.dynus_replan_period` | 局所再計画周期 [s] | `1.0` |
| `guidance.dynus_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.3` |
| `guidance.dynus_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `20.0` |

### DIAL-MPC 直接並進力制御（`direct_dial_mpc`）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: direct_dial_mpc` で使用します（追加依存なし，`replan_gcopter` と同じ前提条件）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.dial_mpc_local_max_vel` | 局所目標速度の上限 [m/s] | `0.15` |
| `guidance.dial_mpc_control_dt` | 10 Hz 非同期ソルバの制御周期 [s] | `0.10` |
| `guidance.dial_mpc_horizon` | MPC 予測ホライズンステップ数 | `25` |
| `guidance.dial_mpc_n_sample` | 1 アニーリング反復あたりのロールアウト標本数 | `256` |
| `guidance.dial_mpc_n_diffuse` | 拡散アニーリング反復回数 | `3` |
| `guidance.dial_mpc_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.30` |
| `guidance.dial_mpc_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `18.0` |
| `guidance.dial_mpc_stale_timeout` | ソルバ応答途絶とみなす経過時間閾値 [s] | `0.30` |

### MPPI 直接並進力制御（`direct_mppi`）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: direct_mppi` で使用します（追加依存なし，`replan_gcopter` と同じ前提条件）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.mppi_local_max_vel` | 局所目標速度の上限 [m/s] | `0.15` |
| `guidance.mppi_control_dt` | 10 Hz 非同期ソルバの制御周期 [s] | `0.10` |
| `guidance.mppi_horizon` | MPC 予測ホライズンステップ数 | `25` |
| `guidance.mppi_n_sample` | ロールアウト標本数 | `512` |
| `guidance.mppi_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.30` |
| `guidance.mppi_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `18.0` |
| `guidance.mppi_stale_timeout` | ソルバ応答途絶とみなす経過時間閾値 [s] | `0.30` |

### IPC-MPC 直接並進力制御（`direct_ipc`，任意依存: OSQP）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: direct_ipc` で使用します（要 `install_scripts/osqp.sh`＋`sobits_intball2_gnc_cpp` 再ビルド，および `replan_gcopter` と同じ前提条件）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.ipc_local_max_vel` | 局所目標速度の上限 [m/s] | `0.15` |
| `guidance.ipc_control_dt` | 10 Hz 非同期ソルバの制御周期 [s] | `0.10` |
| `guidance.ipc_horizon` | MPC 予測ホライズンステップ数 | `20` |
| `guidance.ipc_mpc_dt` | MPC 内部離散化時間刻み [s] | `0.35` |
| `guidance.ipc_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.30` |
| `guidance.ipc_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `18.0` |
| `guidance.ipc_stale_timeout` | ソルバ応答途絶とみなす経過時間閾値 [s] | `0.30` |

### 姿勢合わせ・到着判定

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.align_tolerance_deg` | 姿勢合わせの収束判定角度 [deg] | `3.0` |
| `guidance.align_settle_time` | 角度が閾値内に連続して留まるべき時間 [s] | `0.5` |
| `guidance.align_timeout` | 姿勢合わせの打ち切り時間 [s] | `60.0` |
| `guidance.align_pos_tolerance_m` | 軌道追従の到着判定の位置誤差許容値 [m] | `0.05` |
| `guidance.align_pos_settle_time` | 位置誤差が許容値内に連続して留まるべき時間 [s] | `0.5` |
| `guidance.align_pos_timeout` | 位置収束待ちの打ち切り時間 [s] | `10.0` |

### その他（実行中に変更可能）

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.tf_staleness_timeout` | TF の stamp がこの時間 [s] 止まったら TF 断とみなす（sim クロック基準） | `1.0` |
| `guidance.velocity_estimate_alpha` | Guidance 側 TF 速度推定の EMA 係数（1.0 で無フィルタ） | `0.3` |

### 起動時のみ（実行中に変えても反映されない）

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.target_speed` | 巡航速度 [m/s]（区間時間配分，`replan_minco` の global） | `0.5` |
| `guidance.attitude_speed_threshold` | 進行方向の姿勢参照を更新する速度の下限 [m/s] | `0.02` |
| `guidance.rate` | `/gnc/trajectory_setpoint` 発行レート [Hz] | `50.0` |
| `guidance.velocity_estimate_rate` | Guidance 側 TF 速度推定の更新レート [Hz] | `10.0` |
| `guidance.max_angular_rate_deg` | `q_des` のレート制限 [deg/s] | `90.0` |
| `guidance.align_angular_speed_deg` | 姿勢合わせランプの巡航角速度 [deg/s] | `15.0` |
| `guidance.align_angular_accel_deg` | 姿勢合わせランプの角加速度 [deg/s²] | `2.4` |
| `guidance.align_traj_publish_rate_hz` | 姿勢合わせランプの中間目標の publish レート [Hz] | `20.0` |
| `guidance.wrench_envelope_safety_margin` | 達成可能な wrench 範囲の縮小係数（フィードバック余力，全モード共通） | `0.7` |
| `guidance.camera_forward_axis.main` | メインカメラの前方軸（機体座標系） | `[1.0, 0.0, 0.0]` |
| `guidance.camera_forward_axis.stereo` | ステレオカメラの前方軸（機体座標系） | `[0.0, 1.0, 0.0]` |
| `guidance.stopping.*` | cancel 後制動のパラメータ（`x_threshold`, `theta_threshold`, `f_max`, `t_max`, `tolerance_pos`, `tolerance_att`, `duration_goal`, `wait_cancel`） | `gnc_params.yaml` 参照 |
| `guidance.obstacle_map_file` | 障害物地図（OctoMap `.bt`）．相対パスは `share/sobits_intball2_gnc/maps/` 基準．`""` で静的地図なし | `jem_octomap.bt` |
| `guidance.obstacle_grid_resolution` | 障害物格子の解像度 [m] | `0.05` |
| `guidance.relative_move_max_distance` | 相対移動 goal の移動量上限 [m]（打ち間違い防止用） | `10.0` |
| `guidance.obstacle_grid_inflation` | 障害物格子の膨張 [m]（機体半径 0.1m＋余裕 0.1m） | `0.2` |
| `guidance.obstacle_source` | 障害物入力（`depth`: 静的 OctoMap＋深度占有 / `boxes`: `/guidance/virtual_obstacles` のみ） | `depth`（yaml） / `boxes`（コード既定） |
| `guidance.depth.*` | `obstacle_source: depth` の深度入力パラメータ | `gnc_params.yaml` 参照 |

### Control 側と共有（起動時のみ，`gnc_params.yaml` の各セクションと同じ値を使用）

| パラメータ名 | 役割 | デフォルト値（コード / `gnc_params.yaml`） |
| --- | --- | --- |
| `tf_correction.reference_frame` | 自己位置の親フレーム | `iss_body` |
| `tf_correction.target_frame` | 機体フレーム | `body` |
| `trajectory_controller.max_force` | 加速度上限の算出に使う力 [N]（軸別，最も厳しい軸を使用） | `[0.181, 0.0996, 0.122]` |
| `trajectory_controller.mass` | 機体質量 [kg] | `3.216` |
| `trajectory_controller.inertia` | 機体慣性（等方）[kg·m²] | `0.0136` |
| `thrust_allocator.*` | ファンの配置・推力上限（wrench 包絡域・cancel 制動の最大減速度算出に使用） | `gnc_params.yaml` 参照 |
| `hover_control.max_force` | Control 側出力の各軸上限 [N]（cancel 制動の減速度上限に使用） | `0.1` |

`gnc_cpp` の `wrench_envelope.hpp`（MINCO）の質量・慣性は C++ の定数（3.216 kg・0.0136 kg·m²）で，上の `trajectory_controller.*` の影響は受けません．

</details>

[上に戻る](#目次)

<a id="other-ros-io-wrappers"></a>
## その他の ROS I/O ラッパ

`path_publisher`・`multi_dof_joint_trajectory_publisher`・`checkpoint_publisher`・`ctl_command_action_server` は `console_scripts` 登録済みですが，通常は `guidance_node` から利用するライブラリであり，単体 `ros2 run` はデバッグ用途のみです．

[上に戻る](#目次)
