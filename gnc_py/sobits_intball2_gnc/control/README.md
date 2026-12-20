# Control

`guidance_node` から受け取った目標（軌道 setpoint・直接力指令・静止保持 checkpoint）を追従する force/torque（または 8 ファン duty）を計算するモジュールです．JAXA 制御器を C++ へ移植した統合制御ノード `jaxa_control_node`（`control.py`）に加え，既定 ON の最適推力配分（WLS-QP）および制御拡張モジュール（SO(3) 姿勢制御・遅延補償）を提供します．

## 目次

- [起動](#launch)
- [入出力](#io)
- [デバッグ用](#debug)
- [構成](#構成)
- [パラメータ](#parameters)

<a id="launch"></a>
## 起動

`control.py`（ノード名 `jaxa_control_node`）を起動し，[config/gnc_params.yaml](../../config/gnc_params.yaml) と [config/jaxa_control.yaml](../../config/jaxa_control.yaml) を読み込みます（別ファイルは `params_file:=<path>`，`gnc_bringup.launch.py` では `use_control:=false` で除外可能）．

```sh
ros2 launch sobits_intball2_gnc control.launch.py
```

- **基本制御**: [JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator) の `ctl_only`（位置・姿勢制御器）を C++（`gnc_cpp/src/control/jaxa_*`）へ移植した制御器を使用し，`ControlModeManager` で `FREE_DRIFT > FAULT_STOP > DIRECT_FORCE > TRAJECTORY > HOLD` を調停します．
- **推力配分と安全出力**: `gnc_params.yaml` では `control.optimal_thrust_allocation_enabled: true` が既定で有効になっており，GNC 側で WLS-QP 最適推力配分（`OptimalThrustAllocator`）を解き `control.direct_fan_duty_topic`（既定 `/ctl/duty`）へ 8 ファン duty を直接出力します（診断用に `/ctl/wrench_total` も出力）．`false` にすると `/ctl/wrench` を出力し推力配分を JAXA `fsm` に任せます．
- **既定 OFF の制御拡張（`TRAJECTORY` / `HOLD`）**: `SO3AttitudeController`（幾何学的 SO(3) 姿勢制御），`StateDelayPredictor`（Smith 予測器による遅延補償）を個別トグルで有効化できます．
- **安全・運用機能**: `~/free_drift` サービス（`std_srvs/srv/SetBool`）と `~/free_drift_active` トピック（transient local）を提供し，`singleton_lock.py` で多重起動を防止します．TF（`iss_body <- body`，シム限定オラクル）または IMU がタイムアウトすると `FAULT_STOP`（ゼロ wrench）へ遷移します．

[上に戻る](#目次)

<a id="io"></a>
## 入出力

### 入力

| トピック名 | 型 | 送り元 | 説明 |
| --- | --- | --- | --- |
| `/imu/imu` | `ib2_msgs/IMU` | シム | 角速度・加速度 |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | シム | `iss_body <- body` の自己位置（`TfClient`） |
| `/gnc/trajectory_setpoint` | `trajectory_msgs/MultiDOFJointTrajectory` | `guidance_node` | 移動中の目標（位置・速度・加速度・姿勢・角速度）．`trajectory_controller.timeout` 秒途切れると減速後に checkpoint 保持へ戻る |
| `/gnc/direct_force_cmd` | `geometry_msgs/WrenchStamped` | `guidance_node` | 直接力指令（`wrench.force`，world 座標系，任意）．時刻同期・ウォッチドッグ内（既定 `0.15` 秒）・ノルム上限内のときのみ `DIRECT_FORCE` を有効化し，姿勢トルク優先の wrench envelope 射影を適用 |
| `/gnc/checkpoints` | `geometry_msgs/PoseArray` | `guidance_node` | 止まる場所（`frame_id: iss_body`）．先頭ポーズを保持，空配列で現在位置を保持し直す |
| `/ctl/status` | `ib2_msgs/CtlStatus` | JAXA `ctl_only` | `ctl_only` が止まっているかの安全確認 |

### 出力

| トピック名 | 型 | 説明 |
| --- | --- | --- |
| `/ctl/wrench` | `geometry_msgs/WrenchStamped` | 推力配分に渡す合計 force/torque（bridge 経由で JAXA `fsm` へ送信） |
| `/ctl/wrench_total` | `geometry_msgs/WrenchStamped` | 診断用：推力配分に渡す合計 force/torque |
| `/ctl/duty` | `std_msgs/Float64MultiArray` | 8 ファン duty 直接出力（`control.optimal_thrust_allocation_enabled: true` 時のみ有効，トピック名は `control.direct_fan_duty_topic` で変更可） |
| `/gnc/control_status_marker` | `visualization_msgs/Marker` | 現在の制御モード（`HOLD` / `TRAJECTORY` / `DIRECT_FORCE` / `FAULT_STOP` / `FREE_DRIFT`）の RViz マーカー |
| `~/free_drift_active` | `std_msgs/Bool` | 現在の `FREE_DRIFT` 状態（transient local） |

### JAXA `fsm` への安全出力条件

JAXA の `fsm` は `NAV_OFF` でも止まらず，`/ctl/wrench` が届けば `/ctl/duty` を出力します．衝突を防ぐため，`/ctl/status` が 3 秒以内に届いており，かつ `ctl_only` が自身の wrench を出力していない状態でのみ `/ctl/wrench`（および直接 duty）を出力します．

[上に戻る](#目次)

<a id="debug"></a>
## デバッグ用

普段は使用しません．

止まる場所を手で送ります（普段は `guidance_node` が送ります）．

```sh
ros2 topic pub --once /gnc/checkpoints geometry_msgs/msg/PoseArray \
  "{header: {frame_id: iss_body}, poses: [{position: {x: 0.5, y: 0.0, z: 0.0}, orientation: {w: 1.0}}]}"
```

JAXA の Navigation と `ctl_only` をオン／オフします（引数は `on` / `off`）．

```sh
ros2 run sobits_intball2_gnc set_operation_type_client off
```

`jaxa_control_node` を止めた状態でファンを直接回します（`NAV_OFF` で実行）．

```sh
ros2 run sobits_intball2_gnc fan_duty_publisher --help
```

`gnc_py/tools/gazebo/` の検証スクリプトは [gnc_py/tools/gazebo/README.md](../../tools/gazebo/README.md) を参照してください．

[上に戻る](#目次)

<a id="構成"></a>
## 構成

```text
control/
├── control.py         # 統合制御ノード（jaxa_control_node）
├── allocators/        # 推力配分・ファン配置モデル（ROS 非依存，単体テスト可能）
│   ├── optimal_thrust_allocator.py                # WLS-QP 最適推力配分器（OptimalThrustAllocator）
│   └── thrust_allocator.py                        # ファン配置モデル・推力上限・デバッグ配分ユーティリティ
├── controllers/       # 制御器・モード調停ロジック（ROS 非依存，単体テスト可能）
│   ├── control_mode_manager.py    # 制御モード調停（FREE_DRIFT > FAULT_STOP > DIRECT_FORCE > TRAJECTORY > HOLD）
│   ├── delay_predictor.py         # Smith 予測器による遅延補償（StateDelayPredictor）
│   ├── jaxa_control_params.py     # jaxa_control.* パラメータから C++ 制御器インスタンスを生成
│   ├── so3_attitude_controller.py # 幾何学的 SO(3) 姿勢制御器（SO3AttitudeController）
│   └── tracking_controller.py     # 追従・直接力・ホバー切替ロジック（JaxaTrackingController）
├── ros/               # ROS 入出力ラッパ（Node 非継承，渡された node に pub/sub を接続）
│   ├── control_status_marker_publisher.py         # /gnc/control_status_marker 出力
│   ├── ctl_status_subscriber.py                   # /ctl/status 購読（安全出力確認用）
│   ├── direct_force_subscriber.py                 # /gnc/direct_force_cmd 購読・検証
│   ├── fan_duty_publisher.py                      # /ctl/duty へ 8 基分の duty 配列を publish
│   ├── imu_subscriber.py                          # /imu/imu（ib2_msgs/IMU）購読
│   ├── multi_dof_joint_trajectory_subscriber.py   # /gnc/trajectory_setpoint 購読
│   ├── pose_array_subscriber.py                   # /gnc/checkpoints 購読
│   ├── set_operation_type_client.py               # JAXA NAV_ON/NAV_OFF サービス呼び出し
│   └── wrench_publisher.py                        # /ctl/wrench・/ctl/wrench_total 出力
└── utils/             # 純粋な汎用ユーティリティ（ROS 非依存）
    ├── quat_math.py               # クォータニオン・ベクトルの純粋関数群
    └── singleton_lock.py          # flock による制御ノードの多重起動防止
```

TF 自己位置取得（`TfClient`）は `control/` と `guidance/` で共有するため `common/ros/tf_client.py` にあります．

[上に戻る](#目次)

<a id="parameters"></a>
## パラメータ

共通パラメータは [config/gnc_params.yaml](../../config/gnc_params.yaml)，JAXA 制御器のゲイン等は [config/jaxa_control.yaml](../../config/jaxa_control.yaml) で管理します．

<details>
<summary>パラメータ一覧（gnc_params.yaml / jaxa_control.yaml）</summary>

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `tf_correction.reference_frame` | 自己位置の親フレーム | `iss_body` |
| `tf_correction.target_frame` | 機体フレーム | `body` |
| `tf_correction.timeout` | TF / IMU ステール判定の閾値 [s] | `1.0` |
| `trajectory_controller.vel_filter_alpha` | 速度推定の EMA 係数（50 Hz 基準） | `0.3`（コード既定値；`gnc_params.yaml` 未記載時はコード既定値を使用） |
| `trajectory_controller.timeout` | setpoint ステール判定の閾値 [s] | `0.2` |
| `trajectory_controller.trajectory_envelope_projection` | `TRAJECTORY` / `HOLD` モード時の 24 面レンチ包絡射影＋PID 積分フリーズ有効化 | `true` |
| `trajectory_controller.trajectory_envelope_rho` | 物理レンチ包絡に対する射影倍率 | `0.98` |
| `trajectory_controller.trajectory_envelope_torque_rho` | トルク放射上限倍率（`0.0` で無効） | `0.72` |
| `trajectory_controller.trajectory_envelope_allocator_aware` | JAXA `Wp` / `Wm` 配分を考慮した縮小率精緻化の有効化 | `false` |
| `trajectory_controller.so3_attitude_enabled` | 幾何学的 SO(3) 姿勢制御器（`SO3AttitudeController`）の有効化 | `false` |
| `trajectory_controller.so3_max_torque` | SO(3) 姿勢トルクのノルム上限 [Nm]（`0.0` で無効） | `0.0` |
| `trajectory_controller.delay_compensation_s` | Smith 予測器（`StateDelayPredictor`）の遅延補償時間 [s]（`0.0` で無効，範囲 `[0.0, 0.25]`） | `0.0` |
| `control.optimal_thrust_allocation_enabled` | GNC 側 WLS-QP 最適推力配分＋8 ファン duty 直接出力の有効化（起動時のみ） | `true` |
| `control.optimal_thrust_force_weight` | WLS-QP の並進力重み | `1.0` |
| `control.optimal_thrust_torque_weight` | WLS-QP の姿勢トルク重み（姿勢優先） | `100.0` |
| `control.optimal_thrust_reg_lambda` | WLS-QP の推力 L2 正則化係数 | `1.0e-4` |
| `control.direct_fan_duty_topic` | 最適推力配分有効時の 8 ファン duty 出力トピック名（起動時のみ） | `/ctl/duty` |
| `direct_force.timeout` | `/gnc/direct_force_cmd` ウォッチドッグ閾値 [s] | `0.15` |
| `direct_force.stamp_tolerance` | direct_force と setpoint の時刻差許容値 [s] | `0.05` |
| `direct_force.max_force_norm` | 直接力指令のノルム上限 [N] | `0.25` |
| `direct_force.hold_latch_speed` | 減速停止後に位置をラッチする速度閾値 [m/s] | `0.005` |
| `thrust_allocator.*` | 8 ファン配置・推力上限（wrench envelope 計算用） | `config/gnc_params.yaml` 参照 |
| `jaxa_control.*` | JAXA 位置・姿勢制御器のゲイン・質量・慣性等 | `config/jaxa_control.yaml` 参照 |

</details>

[上に戻る](#目次)
