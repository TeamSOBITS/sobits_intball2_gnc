# Guidance

waypoint 列から滑らかな目標軌道（位置・速度・加速度・目標姿勢）または直接並進力指令を生成し，`/gnc/move_to` アクションとして goal 駆動で機体を動かすモジュールです．軌道・指令はファンで出せる力・トルクの範囲（24 面レンチ包絡）に収まるように生成し，計画できないときは goal を abort してその場で制動・停止します．

| モード | 種別 | 特徴 | 追加セットアップ |
| --- | --- | --- | --- |
| `static_minco`（既定） | MINCO | 24 面レンチ包絡を考慮して一度だけ計画 | 不要 |
| `static_min_snap` | minimum snap | 比較用・注視移動用．`target_speed` と 24 面レンチ包絡で時間スケーリング，姿勢は開始時固定または `look_at`（固定点） | 不要 |
| `replan_space_gcopter` | *Space-GCOPTER*（v2.0 拡張） | `replan_gcopter` 基盤＋静的 ESDF 壁面ゲート・TTL・非対称膨張・クリアランス考慮探索・10 Hz SafetyGatekeeper＋補助停止軌道（[replan_space_gcopter_override.yaml](../../config/replan_space_gcopter_override.yaml)） | 不要 |
| `replan_minco` | MINCO | 大域軌道＋1 秒ごとの局所再計画・障害物回避 | 不要 |
| `replan_rrt_star` | OMPL RRT\* | 衝突時の局所再計画（B スプライン平滑化，`look_at` 対応） | 要（`install_scripts/ompl_rrt.sh`） |
| `replan_gcopter` | GCOPTER + MINCO | 安全飛行回廊（SFC）＋6-DoF MINCO による 1 Hz 非同期局所再計画（`face_travel`・`astar`・`depth` 専用，既定 `gcopter_sfc_backend: box`） | 不要 |
| `replan_gusto` | GuSTO SCP | 逐次凸計画法（GuSTO）による 1 Hz 非同期局所再計画（条件は `replan_gcopter` と共通） | 要（`install_scripts/osqp.sh`） |
| `replan_scvx` | FOH-SCvx | サブサンプリング FOH 離散化による逐次凸化（SCvx）での 1 Hz 非同期局所再計画（条件は `replan_gcopter` と共通） | 要（`install_scripts/osqp.sh`） |
| `direct_dial_mpc` | DIAL-MPC | 拡散アニーリング型サンプリングベース MPC による 10 Hz 非同期直接並進力制御（`DirectForceTracker`） | 不要 |
| `direct_ipc` | IPC-MPC | 安全飛行回廊（SFC）付き線形化 MPC（OSQP）による 10 Hz 非同期直接並進力制御（既定 `ipc_mpc_sfc_backend: firi`） | 要（`install_scripts/osqp.sh`） |

> 注：`replan_space_gcopter`（*Space-GCOPTER*）は JAXA Int-Ball2 向けに独自開発した *GCOPTER* ベースの拡張であり，ZJU FAST Lab の公式リリースではありません．

## 目次

- [構成](#構成)
- [move_toの使い方](#guidance-node-usage)
- [よく使う設定](#common-settings)
- [実行の流れ](#execution-flow)
- [トピック・アクション・サービス](#topics-actions-services)
- [パラメータ一覧（参照用）](#parameters)
- [その他の ROS I/O ラッパ](#other-ros-io-wrappers)
- [静的 ESDF 生成ツール（`gnc_py/tools/`）](#static-esdf-tools)

<a id="構成"></a>
## 構成

```text
guidance/
├── guidance.py                   # GuidanceNode（唯一の ROS ノード）．/gnc/move_to（ib2_msgs/action/CtlCommand）を提供
├── guidance_params.py            # パラメータ既定値・goal ごとの読み取り・motion_profile・extra_sources 検証
├── move_to.py, move_relative.py  # goal 送信 CLI
├── params/                       # goal 実行リクエスト型定義（execution_request.py）
├── ros/                          # ROS 入出力ラッパ（depth_pipeline.py・param_updates.py・publisher/subscriber/action・SFC/look_at/backup_trajectory 可視化）
├── executor/                     # 1 goal の実行制御（guidance_executor.py・planning_context.py・tracker_builder.py・reference_route_runner.py・replan_local_builders.py・direct_mpc_builders.py・cancel_brake.py・executor_telemetry.py）
├── search/                       # ROS 非依存の経路探索・障害物地図（obstacle_map.py・obstacle_types.py・static_esdf_map.py・reference_route.py・path_shortcut.py）
├── safety/                       # 10 Hz SafetyGatekeeper FSM（NOMINAL / BACKUP_STOP / EMERGENCY_BRAKE / SAFE_HOLD / ABORT）・pi_stop/pi_backoff・動的/静的回避・進行チェック・event_logger.py
│   ├── gatekeeper.py, types.py, state_handlers.py, risk_signals.py
│   ├── backup_generator.py, braking_limiter.py, static_escape_engine.py
│   └── recovery_actions.py, recovery_supervisor.py, progress.py, event_logger.py
├── planners/                     # 軌道・経路生成と直接力ソルバ（手法ごとに分離，任意依存は遅延 import）
│   ├── base_trajectory_generator.py
│   ├── common/                   # 局所再計画プラナ共通部品（local_guide / local_plan）
│   ├── minco/                    # static_minco / replan_minco（MINCO + rebound 障害物回避）
│   ├── min_snap/                 # static_min_snap（target_speed / レンチ包絡，姿勢固定または look_at）
│   ├── rrt_star/                 # replan_rrt_star（OMPL RRT*＋B スプライン，任意依存）
│   ├── gcopter_minco/            # replan_gcopter / replan_space_gcopter（SFC＋6-DoF MINCO 局所再計画）
│   ├── scp_gusto/                # replan_gusto（GuSTO SCP 局所再計画，OSQP 任意依存）
│   ├── scvx/                     # replan_scvx（FOH-SCvx 局所再計画，OSQP 任意依存）
│   ├── dial_mpc/                 # direct_dial_mpc（10 Hz 拡散アニーリング型サンプリングベース直接並進力 MPC）
│   └── ipc_mpc/                  # direct_ipc（10 Hz SFC＋OSQP 直接並進力 MPC，OSQP 任意依存）
├── trajectory_tracking/          # 追従器（base/static/replan/direct_force・goal_checker.py・replan_async.py・replan_gk_bridge.py）
├── align/                        # 事前・到着時の姿勢合わせ（angular_trajectory.py・attitude_aligner.py・fov_aligner.py・heading_aligner.py）
├── estimation/                   # 状態推定（velocity_estimator.py の TF 速度推定・model_kf_estimator.py のモデル Kalman フィルタ）
├── evaluation/                   # 評価指標の計算（look_at_metrics.py・wrench_evaluation.py）
└── utils/                        # 姿勢参照生成（fixed / face_travel / look_at）・braking_cap・quintic_hermite・static_escape・timer_monitor
```

cancel 後の制動プロファイルは `guidance/` の外，`common/utils/stopping_profile.py`（ROS 非依存，JAXA `ctl_only` の `stoppingProfile()` の移植）に配置しています．

[上に戻る](#目次)

<a id="guidance-node-usage"></a>
## move_toの使い方

`/gnc/move_to`（`ib2_msgs/action/CtlCommand`）で，機体を目標の位置・姿勢へ動かします．

### 1. 起動

制御・TF・機体モデル・RViz・名前付き地点の TF 配信を起動します（起動前に `ros2 node list` で多重起動がないことを確認してください）．

```sh
ros2 launch sobits_intball2_gnc gnc_bringup.launch.py
```

`guidance_node`（`gnc_params.yaml` を読み込みます）を起動します．

```sh
ros2 launch sobits_intball2_gnc guidance.launch.py
```

### 2. goal を送る

名前付き地点（`maps/iss_location.yaml` の TF フレーム名，例：`nav_entry`・`inspection_entry_1`・`above_dock_2`）を指定します．

```sh
ros2 run sobits_intball2_gnc move_to_client nav_entry
```

現在位置からの相対移動（機体座標系，移動量は `-x -y -z` [m]，回転は `-r -p -w` [deg]）は `move_relative_client` で送ります（`static_minco` 固定・障害物回避なし，`guidance.relative_move_max_distance` 超過時は拒否）．

```sh
ros2 run sobits_intball2_gnc move_relative_client -x 0.3 -w 90
```

任意の座標へ送る場合は標準の `ros2 action` を使用します（`--feedback` 中に `Ctrl-C` すると cancel 制動へ移行し，制動中の新規 goal は拒否します）．

```sh
ros2 action send_goal /gnc/move_to ib2_msgs/action/CtlCommand \
  "{target: {header: {frame_id: 'iss_body'}, \
     pose: {position: {x: 10.936, y: -3.636, z: 4.121}, \
            orientation: {x: 0.7071067811865476, y: -0.7071067811865475, z: 0.0, w: 0.0}}}, \
    type: {type: 40}}" --feedback
```

### 3. 結果を確かめる

リポジトリルートから検証スクリプトを実行します（詳細は [gnc_py/tools/gazebo/README.md](../../tools/gazebo/README.md) を参照）．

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

[上に戻る](#目次)

<a id="common-settings"></a>
## よく使う設定

通常は `guidance.motion_profile`（3 択）を設定します．値は次に送る goal から反映され，走行中の goal には影響しません．

| profile | 用途 | goal ごとの実効設定 |
| --- | --- | --- |
| `fast`（既定） | 障害物がない場所を速く移動 | `static_minco`，`attitude_reference_mode: fixed`，出発前・到着時の姿勢合わせなし，障害物回避なし |
| `avoidance` | 深度または仮想障害物を避けて移動 | `replan_minco`，`attitude_reference_mode: face_travel`，出発前・到着時の姿勢合わせあり，1 秒ごとの非同期再計画，障害物回避あり，A\* 大域経路，local 速度上限 `0.15 m/s` |
| `custom` | 個別パラメータをそのまま使用（比較・実験・注視移動） | プロファイルによる上書きなし．`guidance.trajectory_tracking_mode`（`static_min_snap`・`replan_rrt_star`・`replan_gcopter`・`replan_space_gcopter`・`replan_gusto`・`replan_scvx`・`direct_dial_mpc`・`direct_ipc` 等）や `attitude_reference_mode: look_at` を直接指定 |

障害物回避プロファイルへ切り替えます．

```sh
ros2 param set /guidance_node guidance.motion_profile avoidance
```

`custom` で個別モード（例：`static_min_snap`）を使う場合は，プロファイルを `custom` にしてから追従モードを指定します．

```sh
ros2 param set /guidance_node guidance.motion_profile custom
```

```sh
ros2 param set /guidance_node guidance.trajectory_tracking_mode static_min_snap
```

- **障害物ソース**: `avoidance` および `replan_gcopter` / `replan_space_gcopter` / `replan_gusto` / `replan_scvx` / `direct_dial_mpc` / `direct_ipc` は `guidance.obstacle_source: depth` が必要です（新鮮な深度フレーム未受信時は goal を abort）．
- **マルチ深度入力（既定 OFF）**: `guidance.depth.extra_sources` に JSON 配列を指定すると，主カメラ（`guidance.depth.topic`）に加えて副深度カメラを並列購読・統合できます（各要素は `name`・`topic` 必須，`camera_info_topic`・`allow_free_clear`［既定 `false`］・`min_range`・`max_range`・`skip_pixel` 任意，ソース別の鮮度管理付き）．
- **任意依存**: `replan_rrt_star` は `install_scripts/ompl_rrt.sh`，`replan_gusto`・`replan_scvx`・`direct_ipc` は `install_scripts/osqp.sh` を実行し，`sobits_intball2_gnc_cpp` を再ビルドしてください．

[上に戻る](#目次)

<a id="execution-flow"></a>
## 実行の流れ（`GuidanceExecutor.execute()`）

経由点がなく並進が 1 cm 未満の goal（その場回転）は 1・2 を飛ばして 3 のみ実行します．`CtlCommand.action` にはオプション欄が無いため，goal ごとの設定はすべて ROS パラメータで渡します．

1. **出発前の姿勢合わせ**（`pre_align`，`face_travel` 時）: 最初の進行方向へ向きを合わせます（`/gnc/checkpoints` で静止保持，最大 `align_timeout` 秒）．
2. **軌道の追従 / 直接並進力制御**: `trajectory_tracking_mode` に応じて `/gnc/trajectory_setpoint`（`direct_*` では `/gnc/direct_force_cmd` も併用）へ参照・指令を出力します．
   - `static_minco` / `static_min_snap`: 一括計画（`static_min_snap` は 24 面レンチ包絡を時間スケーリングで考慮．姿勢は開始時固定，または `look_at` で注視点を出発時に 1 回だけ読み，計画位置から注視）．
   - `replan_minco` / `replan_rrt_star`: 1 Hz 非同期再計画または衝突時再計画（`replan_rrt_star` は `look_at` 対応）．
   - `replan_gcopter` / `replan_space_gcopter` / `replan_gusto` / `replan_scvx`: 共通の `planners/common/`（A\* 局所誘導）と `ReplanTrajectoryTracker` 上での 1 Hz 非同期局所再計画．`safety_gatekeeper_enabled: true`（`replan_space_gcopter` 等）では 10 Hz の `SafetyGatekeeper` が `BACKUP_STOP` / `EMERGENCY_BRAKE` / `SAFE_HOLD` / `ABORT` を監視し，`pi_stop` / `pi_backoff` 補助軌道を `/guidance/backup_trajectory` へ可視化します．
   - `direct_dial_mpc` / `direct_ipc`: `DirectForceTracker` 上で 10 Hz 非同期 MPC を実行し，並進力指令を `/gnc/direct_force_cmd`（50 Hz 保持），同期姿勢参照を `/gnc/trajectory_setpoint` へ出力します．
   - 計画失敗時は goal を `TERMINATE_ABORTED` で返し 4 と同じ制動を実行します．計画終了後は位置誤差が `align_pos_tolerance_m` 以下に `align_pos_settle_time` 秒収束するまで待機します（最大 `align_pos_timeout` 秒）．
3. **到着時の姿勢合わせ**（`align_at_arrival`）: 目標姿勢へ合わせます（`/gnc/checkpoints` で静止保持，最大 `align_timeout` 秒）．
4. **cancel・計画失敗時の制動**（`GuidanceExecutor.brake()`）: アクション返却後に別スレッドで JAXA `ctl_only` 相当の停止軌道（回転停止→一定減速停止）を出力し，`stopping.tolerance_pos`・`stopping.tolerance_att` 以内に `stopping.duration_goal` 秒収まるか最大待機時間後に停止点を `/gnc/checkpoints` で保持します．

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
| `/gnc/guidance_method_label` | `rviz_2d_overlay_msgs/OverlayText` | RViz 左上の状態表示（制御モード・実効手法/プロファイル・姿勢・再計画遅延・推定速度・速度上限，5 Hz，`rviz_2d_overlay_msgs` 未導入時は非発行） |
| `/gnc/sfc_markers` | `visualization_msgs/MarkerArray` | Safe Flight Corridor の多面体ワイヤーフレーム／半透明面の RViz 表示（再構築時のみ更新，transient local） |
| `/gnc/look_at_markers` | `visualization_msgs/MarkerArray` | `look_at` 時のカメラ FOV フラスタム・注視対象・実際の光軸（注視対象と同じ距離まで延長）の RViz 表示 |
| `/guidance/obstacles_active` | `visualization_msgs/MarkerArray` | 現在の障害物地図に入っている仮想の箱の一覧（RViz 表示，transient local） |
| `/guidance/backup_trajectory` | `visualization_msgs/msg/Marker` | SafetyGatekeeper 補助軌道（`pi_stop` / `pi_backoff`）の RViz 表示（QoS depth 1，volatile，lifetime 1.0 s） |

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
| `guidance.trajectory_tracking_mode` | 軌道追従・直接力方式（`static_minco` / `static_min_snap` / `replan_minco` / `replan_rrt_star`［任意］ / `replan_gcopter` / `replan_space_gcopter` / `replan_gusto`［任意］ / `replan_scvx`［任意］ / `direct_dial_mpc` / `direct_ipc`［任意］）．`fast` では `static_minco`，`avoidance` では `replan_minco` に上書き | `replan_space_gcopter`（`fast` 時は `static_minco`） |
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

制限：24 面レンチ包絡は考慮しないため `fast`（`static_minco`）より安全側ではありません．経由点（`guidance.via_waypoints`）がないと直線 1 区間になります．相対移動の goal は `static_minco` になります．

### RRT\* 局所再計画（`replan_rrt_star`，任意依存：OMPL）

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

### GCOPTER 局所再計画（`replan_gcopter`・`replan_space_gcopter`）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: replan_gcopter`（または `replan_space_gcopter`）で使用します（要 `attitude_reference_mode: face_travel`，`global_planner: astar`，`obstacle_source: depth`）．現行 [config/gnc_params.yaml](../../config/gnc_params.yaml) では `motion_profile` の既定を `fast` としつつ，詳細パラメータは `replan_space_gcopter`（WLS-QP 経路）に合わせて設定されているため，`motion_profile: custom` に切り替えるだけで利用できます（[config/replan_space_gcopter_override.yaml](../../config/replan_space_gcopter_override.yaml) での明示上書きも可能）．

| パラメータ名 | 役割 | デフォルト値（`gnc_params.yaml`） |
| --- | --- | --- |
| `guidance.gcopter_local_max_vel` | 局所軌道の速度上限 [m/s] | `0.15` |
| `guidance.gcopter_replan_period` | 局所再計画周期 [s] | `1.0` |
| `guidance.gcopter_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.3` |
| `guidance.gcopter_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `20.0` |
| `guidance.gcopter_sfc_backend` | 安全飛行回廊（SFC）生成バックエンド（`box` / `emvp` / `firi`，ゴール開始時反映） | `box` |
| `guidance.gcopter_use_physical_stop_envelope` | 停止・保持軌道に未縮小物理レンチ包絡×`gcopter_rho_stop` を使用するか | `true` |
| `guidance.gcopter_rho_stop` | 非常停止時の物理レンチ包絡倍率 | `0.88` |
| `guidance.gcopter_strict_hold_clearance` | 保持軌道のクリアランス違反時に警告ではなく失敗扱いとするか | `true` |
| `guidance.gcopter_sfc_fallback_to_box` | `firi` SFC 失敗時に `box` SFC へフォールバックするか | `true` |
| `guidance.gcopter_human_hard_floor_m` | 回廊生成時の人体ハードフロア距離 [m]（`0.0` で無効） | `0.25` |
| `guidance.gcopter_clearance_aware_astar` | 26 近傍クリアランス考慮 A\* ソフトコストを有効化するか | `true` |
| `guidance.gcopter_clearance_preserving_shortcut` | 障害物クリアランスを悪化させるショートカットを拒否するか | `true` |
| `guidance.gcopter_truncate_fix_stub` | `truncate_waypoints` で 0.10 m 未満の末尾スタブを統合・除去するか | `true` |
| `guidance.gcopter_low_speed_stretch_guard` | 低速時の時間伸長発散ガードと姿勢トルクテーパーを有効化するか | `true` |
| `guidance.gcopter_overextension_guard` | GCOPTER 計画の時間過伸長・ゴールオーバーシュート棄却ガードを有効化するか | `true` |
| `guidance.smooth_low_speed_heading` | `attitude_speed_threshold` 付近で `face_travel` 向き補間を平滑化するか | `true` |
| `guidance.safety_gatekeeper_enabled` | 10 Hz SafetyGatekeeper（`NOMINAL` / `BACKUP_STOP` / `EMERGENCY_BRAKE` / `SAFE_HOLD` / `ABORT`）を有効化するか | `true` |
| `guidance.safety_monitor_rate_hz` | 安全監視ループの実行周期 [Hz] | `10.0` |
| `guidance.safety_lookahead_s` | 実行中軌道の安全先読みホライズン [s] | `2.0` |
| `guidance.safety_robot_radius_m` | 機体包絡球半径 [m] | `0.10` |
| `guidance.safety_human_hard_floor_m` | 深度障害物の表面間ハードフロア距離 [m] | `0.09` |
| `guidance.safety_safe_hold_resume_m` | 復帰および `SAFE_HOLD` 解除に必要な動的障害物クリアランス閾値 [m]（`YIELD` 撤去後の独立パラメータ） | `0.145` |
| `guidance.safety_static_hard_floor_m` | 即時 `BACKUP_STOP` を発動する静的壁面ハードフロア（表面間距離） [m] | `0.04` |
| `guidance.safety_static_resume_margin_m` | 静的壁面復帰のヒステリシス余裕 [m] | `0.02` |
| `guidance.safety_backup_stop_resume_s` | `BACKUP_STOP` から復帰する前の静止＋安全確認時間 [s] | `0.5` |
| `guidance.safety_stop_max_duration_s` | `pi_stop` の最大継続時間 [s] | `12.0` |
| `guidance.safety_backup_require_known_free` | `pi_stop` / `pi_backoff` で known-free 領域を要求するか | `true` |
| `guidance.safety_unknown_gap_tolerance_cells` | 未知ギャップ許容セル数（`-1` でソース別自動：`0` GT/DA3，`1` Stereo） | `-1` |
| `guidance.replan_forward_dt` | 局所再計画の前方積分刻み [s] | `1.0` |
| `guidance.replan_solve_overrun_s` | 非同期再計画ソルブのタイムオーバー棄却閾値 [s] | `3.0` |
| `guidance.safety_cluster_radius_m` | 移動障害物クラスタの空間半径 [m] | `0.35` |
| `guidance.safety_cluster_reappear_window_s` | 移動障害物クラスタ再出現ウィンドウ [s] | `10.0` |
| `guidance.safety_cluster_move_range_m` | 再出現ウィンドウ内の最大予測移動距離 [m] | `0.60` |
| `guidance.safety_retreat_min_dist_m` / `max_dist_m` / `max_speed_mps` | `pi_backoff`（Level 2 履歴後退）の最小・最大距離 [m] と上限速度 [m/s] | `0.05` / `0.15` / `0.05` |
| `guidance.safety_max_retreat_attempts` | Level 3 `SAFE_HOLD` 移行前の最大後退試行回数 | `2` |
| `guidance.safety_safe_hold_max_duration_s` | `ABORT` 移行前の `SAFE_HOLD` 最大待機時間 [s] | `10.0` |
| `guidance.safety_max_safe_hold_entries` | goal あたりの `SAFE_HOLD` 累積進入上限（`0` で無効） | `3` |
| `guidance.safety_progress_check_enabled` | 3D 進行停滞チェッカーを有効化するか | `true` |
| `guidance.safety_progress_window_s` / `min_net_dist_m` / `min_angle_deg` / `hard_window_s` | 進行停滞ウィンドウ [s]・最小純前進距離 [m]・最小姿勢変化 [deg]・第 2 段ハードウィンドウ [s] | `18.0` / `0.08` / `15.0` / `60.0` |
| `guidance.safety_depth_delay_margin_gt_m` / `stereo_m` / `da3_m` | 深度ソース別の動的復帰遅延マージン [m] | `0.13` / `0.31` / `0.22` |
| `guidance.fov_alignment_enabled` / `max_angle_deg` / `min_speed_mps` / `retreat_max_speed_mps` | カメラ視野整列制約の有効化・許容角度 [deg]・速度閾値 [m/s]・後退上限 [m/s] | `true` / `35.0` / `0.02` / `0.05` |
| `guidance.braking_cap_enabled` / `tau_gk_s` / `c_poly` / `margin_m` / `rho_stop` | 軸別多項式制動速度上限の有効化・反応遅延 [s]・係数・停止余裕 [m]・推力包絡倍率 | `true` / `0.50` / `1.875` / `0.120` / `0.88` |
| `guidance.static_escape_enabled` / `speed_mps` / `max_dist_m` / `look_timeout_s` / `push_timeout_s` / `max_attempts` / `align_tol_deg` | 2 段階静的壁面脱出の有効化と各閾値 | `true` / `0.04` / `0.25` / `6.0` / `9.25` / `2` / `15.0` |
| `guidance.events_jsonl_path` | 構造化テレメトリ `events.jsonl` の出力先（空文字で無効） | `""` |

### GuSTO 局所再計画（`replan_gusto`，任意依存：OSQP）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: replan_gusto` で使用します（要 `install_scripts/osqp.sh`＋`sobits_intball2_gnc_cpp` 再ビルド，および `replan_gcopter` と同じ前提条件）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.gusto_local_max_vel` | 局所軌道の速度上限 [m/s] | `0.15` |
| `guidance.gusto_replan_period` | 局所再計画周期 [s] | `1.0` |
| `guidance.gusto_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.3` |
| `guidance.gusto_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `20.0` |
| `guidance.gusto_clearance_aware_astar` | 26 近傍クリアランス考慮 A\* ソフトコストを有効化するか | `false` |
| `guidance.gusto_clearance_preserving_shortcut` | 障害物クリアランスを悪化させるショートカットを拒否するか | `false` |

### FOH-SCvx 局所再計画（`replan_scvx`，任意依存：OSQP）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: replan_scvx` で使用します（要 `install_scripts/osqp.sh`＋`sobits_intball2_gnc_cpp` 再ビルド，および `replan_gcopter` と同じ前提条件）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.scvx_local_max_vel` | 局所軌道の速度上限 [m/s] | `0.15` |
| `guidance.scvx_replan_period` | 局所再計画周期 [s] | `1.0` |
| `guidance.scvx_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.3` |
| `guidance.scvx_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `20.0` |
| `guidance.scvx_clearance_aware_astar` | 26 近傍クリアランス考慮 A\* ソフトコストを有効化するか | `false` |
| `guidance.scvx_clearance_preserving_shortcut` | 障害物クリアランスを悪化させるショートカットを拒否するか | `false` |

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
| `guidance.dial_mpc_stale_timeout` | ソルバ応答途絶とみなす経過時間閾値 [s] | `0.80`（yaml） / `0.30`（コード既定） |

### IPC-MPC 直接並進力制御（`direct_ipc`，任意依存：OSQP）

`guidance.motion_profile: custom` かつ `guidance.trajectory_tracking_mode: direct_ipc` で使用します（要 `install_scripts/osqp.sh`＋`sobits_intball2_gnc_cpp` 再ビルド，および `replan_gcopter` と同じ前提条件）．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `guidance.ipc_local_max_vel` | 局所目標速度の上限 [m/s] | `0.15` |
| `guidance.ipc_control_dt` | 10 Hz 非同期ソルバの制御周期 [s] | `0.10` |
| `guidance.ipc_horizon` | MPC 予測ホライズンステップ数 | `20` |
| `guidance.ipc_mpc_dt` | MPC 内部離散化時間刻み [s] | `0.35` |
| `guidance.ipc_goal_facing_hold_m` | ゴールからこの距離 [m] 以内では姿勢を固定 | `0.30` |
| `guidance.ipc_path_facing_max_rate_deg` | `face_travel` 時の姿勢回転速度上限 [deg/s] | `18.0` |
| `guidance.ipc_stale_timeout` | ソルバ応答途絶とみなす経過時間閾値 [s] | `0.80`（yaml） / `0.30`（コード既定） |
| `guidance.ipc_mpc_sfc_backend` | 安全飛行回廊（SFC）生成バックエンド（`box` / `emvp` / `firi`，ゴール開始時反映） | `firi` |
| `guidance.ipc_human_hard_floor_m` | 回廊生成時の人体ハードフロア距離 [m]（`0.0` で無効，例：`0.22`） | `0.0` |
| `guidance.ipc_clearance_aware_astar` | 26 近傍クリアランス考慮 A\* ソフトコストを有効化するか | `false` |
| `guidance.ipc_clearance_preserving_shortcut` | 障害物クリアランスを悪化させるショートカットを拒否するか | `false` |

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
| `guidance.esdf_startup_load` | 起動時に事前計算済み静的 ESDF を読み込むか | `false` |
| `guidance.esdf_file` | `share/maps/` 配下の静的 ESDF ファイル名 | `jem_esdf.npy` |
| `guidance.obstacle_grid_separate_inflation` | 静的壁面と深度障害物で別々の膨張半径を使うか | `false` |
| `guidance.obstacle_grid_static_inflation` | 非対称膨張有効時の静的壁面膨張半径 [m] | `0.15` |
| `guidance.obstacle_grid_depth_inflation` | 非対称膨張有効時の深度障害物膨張半径 [m] | `0.22` |
| `guidance.obstacle_source` | 障害物入力（`depth`：静的 OctoMap＋深度占有 / `boxes`：`/guidance/virtual_obstacles` のみ） | `depth`（yaml） / `boxes`（コード既定） |
| `guidance.depth.*` | `obstacle_source: depth` の深度入力パラメータ（`topic`, `timeout`, `skip_pixel`, `min_range`, `max_range`, `p_hit`, `p_miss`, `p_min`, `p_max`, `p_occ`, `marker_period`） | `gnc_params.yaml` 参照 |
| `guidance.depth.extra_sources` | 副深度ソース定義の JSON 配列文字列（`""` で単一主カメラのみ．キー：`name`, `topic`, `camera_info_topic`, `allow_free_clear`, `min_range`, `max_range`, `skip_pixel`） | `""` |
| `guidance.depth.ttl_s` | 深度占有ボクセルの TTL 減衰時間 [s]（`<= 0` で無効） | `0.0` |
| `guidance.depth.wall_gate_enabled` | 静的 JEM 壁面近傍の深度ノイズを弾く壁面ゲートを有効化するか | `false` |
| `guidance.depth.wall_gate_tol_hard` | 壁面ゲートのハード棄却帯幅 [m] | `0.12` |
| `guidance.depth.wall_gate_tol_soft` | 壁面ゲートのソフト帯幅 [m]（動的アンカー要求） | `0.20` |
| `guidance.depth.wall_gate_anchor_radius` | ソフト帯内の動的アンカー探索半径 [m] | `0.15` |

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

<a id="static-esdf-tools"></a>
## 静的 ESDF 生成ツール（`gnc_py/tools/`）

`gnc_py/maps/jem_octomap.bt` から壁面までの静的距離場（`gnc_py/maps/jem_esdf.npy`・`jem_esdf.json`）を生成・検証するオフライン用スクリプト群です（ROS 非依存，`colcon` ビルド対象外）．生成物は Guidance（`esdf_startup_load`・`wall_gate_enabled`），teleop の Shared Control，および `eval/headless` で共通利用されます．

リポジトリルートから `jem_octomap.bt` を元に ESDF を再生成します．

```sh
python3 gnc_py/tools/make_esdf.py --bt gnc_py/maps/jem_octomap.bt --out gnc_py/maps --padding 10
```

生成した ESDF の統計と登録地点（`iss_location.yaml`）の整合を確認します．

```sh
python3 gnc_py/tools/esdf_stats.py --locations gnc_py/maps/iss_location.yaml
```

<details>
<summary>ESDF ツールのファイル一覧・データ仕様・Python API・既知の制限</summary>

### ファイル一覧

| ファイル | 内容 |
| --- | --- |
| `gnc_py/tools/make_esdf.py` | `.bt`（OctoMap）から `jem_esdf.npy` と `jem_esdf.json` を生成するコマンド |
| `gnc_py/tools/esdf_stats.py` | 生成済み ESDF の統計・`iss_location.yaml` との整合を出力するコマンド |
| `gnc_py/tools/dump_bt_leaves.cpp` | 検証用．公式 `liboctomap` で `.bt` の葉を CSV 出力し，自作パーサと照合する（手動 `g++` ビルド） |
| `gnc_py/maps/jem_esdf.npy` | float32 3D 配列（最近傍占有ボクセル中心までの距離 [m]） |
| `gnc_py/maps/jem_esdf.json` | メタデータ（元 `.bt` の sha256・解像度・原点・範囲・生成条件） |
| `gnc_py/maps/jem_esdf_stats.txt` | `esdf_stats.py` が出力した統計サマリ |

### 座標系・値・未知領域

- **座標系と軸順**: `.bt` と同じ `iss_body` 座標系（z 上向き），配列軸は `(x, y, z)`（`esdf[ix, iy, iz]`），C-order（z 最速）です．格子点位置は `origin + resolution * (ix, iy, iz)` で，`origin` はボクセル `[0, 0, 0]` の中心座標です．
- **距離の定義**: 無膨張地図に対するボクセル中心間距離 [m]（占有ボクセル内は `0`）です．壁表面までの距離は `resolution / 2`（2.5 cm）ほど小さくなるため，CBF や安全マージン設計時に考慮します．
- **余白と未知領域**: `.bt` 外接箱の上下左右前後に 10 ボクセル（0.5 m）の余白を付与し，未知領域は自由空間として距離を計算します（`jem_octomap.bt` は占有葉のみ収録のため，自由と未観測は区別しません）．格子外では最近傍格子点距離に格子箱までの距離を加算した下限値を返します．
- **形式と検証**: C++（`teleop/src/shared_control/esdf_map.cpp`・`gnc_cpp/.../esdf_view.hpp`）から直接読めるよう `.npy`＋`.json` に分離しています．純 Python `.bt` パーサの出力は公式 `liboctomap`（`dump_bt_leaves.cpp`）と全占有葉で一致することを確認済みです．

### Python からの読み込み例

```python
from sobits_intball2_gnc.guidance.search.obstacle_map import StaticEsdfMap
m = StaticEsdfMap.from_precomputed("gnc_py/maps", expected_bt="gnc_py/maps/jem_octomap.bt")
d = m.query_nearest([10.9, -5.0, 5.0])
inside = m.inside_grid([10.9, -5.0, 5.0])
```

### 既知の制限

- 静的地図のみを扱い，動的障害物（宇宙飛行士等）は含みません．
- 解像度 5 cm の中心間距離かつ三線形補間のため，壁際・角で補間誤差が生じ，勾配はセル境界で不連続（中軸付近ではノルムが 1 未満）になります．
- `iss_octomap.bt`（ISS 全体）用の ESDF は未生成で，実機での座標照合は未実施です．

</details>

[上に戻る](#目次)
