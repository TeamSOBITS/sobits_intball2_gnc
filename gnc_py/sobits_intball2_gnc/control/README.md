# Control

guidance_node から受け取った目標（軌道の setpoint，任意の直接力指令，止まる場所の checkpoint）を追従する force/torque を計算するモジュールです．JAXA 制御器を C++ へ移植した統合制御ノード `jaxa_control_node`（`control.py`）を提供します．

## 目次

- [起動](#launch)
- [入出力](#io)
- [デバッグ用](#debug)
- [構成](#構成)
- [パラメータ](#parameters)

<a id="launch"></a>
## 起動

```sh
ros2 launch sobits_intball2_gnc control.launch.py
```

`control.py`（ノード名 `jaxa_control_node`）を起動し，[config/gnc_params.yaml](../../config/gnc_params.yaml) と [config/jaxa_control.yaml](../../config/jaxa_control.yaml)（`jaxa_control.*`）を読み込みます（別ファイルは `params_file:=<path>`）．
`gnc_bringup.launch.py` では既定で `jaxa_control_node` を起動し，`use_control:=false` で制御ノード起動を外せます．

- [JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator) の `ctl_only`（位置・姿勢制御器）を C++（`gnc_cpp/src/control/jaxa_*`）へ移植した制御器を使用します．
- `ControlModeManager` により `FREE_DRIFT > FAULT_STOP > DIRECT_FORCE > TRAJECTORY > HOLD` の優先順位で制御モードを調停します．何も届いていない間は，起動した位置・姿勢でホバリングします．
- 計算した force/torque は `/ctl/wrench` へ出力し，推力配分は JAXA 側の `fsm` に任せます（`/ctl/status` で `ctl_only` が非動作であることを確認した場合のみ送信）．診断用に `/ctl/wrench_total` も出力します．
- `~/free_drift` サービス（`std_srvs/srv/SetBool`）と `~/free_drift_active` トピック（`std_msgs/msg/Bool`，transient local）を提供し，ファン出力を止めて漂流させる状態へ切り替えられます．
- シングルトンロック（`singleton_lock.py`）を取るため，制御ノードを多重起動することはできません．
- TF（`iss_body` <- `body`）はシミュレータ限定のオラクルで，実機にはありません．TF または IMU がタイムアウトすると `FAULT_STOP`（ゼロ wrench）へ遷移します．

[上に戻る](#目次)

<a id="io"></a>
## 入出力

### 入力

| トピック名 | 型 | 送り元 | 説明 |
| --- | --- | --- | --- |
| `/imu/imu` | `ib2_msgs/IMU` | シム | 角速度・加速度 |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | シム | `iss_body <- body` の自己位置（`TfClient`） |
| `/gnc/trajectory_setpoint` | `trajectory_msgs/MultiDOFJointTrajectory` | guidance_node | 移動中の目標（位置・速度・加速度・姿勢・角速度）．届いている間は checkpoint より優先し，`trajectory_controller.timeout` 秒途切れると減速後に checkpoint 保持へ戻る |
| `/gnc/direct_force_cmd` | `geometry_msgs/WrenchStamped` | guidance_node | 直接力指令（`wrench.force`，world 座標系，任意）．`/gnc/trajectory_setpoint` と時刻同期しておりウォッチドッグ内（既定 `0.15` 秒）かつノルム上限内のときのみ `DIRECT_FORCE` を有効化し，姿勢トルク優先の wrench envelope 射影を適用 |
| `/gnc/checkpoints` | `geometry_msgs/PoseArray` | guidance_node | 止まる場所（frame_id: `iss_body`）．先頭のポーズを保持．空配列で現在位置を保持し直す |
| `/ctl/status` | `ib2_msgs/CtlStatus` | JAXA の `ctl_only` | `ctl_only` が止まっているかの安全確認 |

### 出力

| トピック名 | 型 | 説明 |
| --- | --- | --- |
| `/ctl/wrench` | `geometry_msgs/WrenchStamped` | 推力配分に渡す合計の force/torque．bridge 経由で JAXA の `fsm` に届く |
| `/ctl/wrench_total` | `geometry_msgs/WrenchStamped` | 診断用: 推力配分に渡す合計の force/torque |
| `/gnc/control_status_marker` | `visualization_msgs/Marker` | 現在の制御モード（`HOLD` / `TRAJECTORY` / `DIRECT_FORCE` / `FAULT_STOP` / `FREE_DRIFT`）を機体上方に色分け表示する RViz マーカー |
| `~/free_drift_active` | `std_msgs/Bool` | 現在の `FREE_DRIFT` 状態（transient local） |

### JAXA `fsm` への安全出力条件

JAXA の `fsm` は `NAV_OFF` でも止まらず，`/ctl/wrench` が届けば `/ctl/duty` を出力します．衝突を防ぐため，`/ctl/status` が 3 秒以内に届いており，かつ `ctl_only` が自身の wrench を出力していない状態でのみ `/ctl/wrench` を出力します．

[上に戻る](#目次)

<a id="debug"></a>
## デバッグ用

普段は使用しません．

止まる場所を手で送ります（普段は `guidance_node` が送ります）．

```sh
ros2 topic pub --once /gnc/checkpoints geometry_msgs/msg/PoseArray \
  "{header: {frame_id: iss_body}, poses: [{position: {x: 0.5, y: 0.0, z: 0.0}, orientation: {w: 1.0}}]}"
```

JAXA の Navigation と `ctl_only` をオン／オフします（`fsm` はどちらでも動き続けます．引数は `on` / `off`）．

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
├── control.py         # 統合制御ノード（jaxa_control_node）．gnc_cpp の JAXA 位置・姿勢制御器を呼び /ctl/wrench へ出力
├── ros/               # ROS 入出力ラッパ（Node は継承せず，渡された node に pub/sub を接続）
│   ├── control_status_marker_publisher.py         # /gnc/control_status_marker 出力（RViz モード表示）
│   ├── ctl_status_subscriber.py                   # /ctl/status 購読（安全出力確認用）
│   ├── direct_force_subscriber.py                 # /gnc/direct_force_cmd 購読・検証
│   ├── fan_duty_publisher.py                      # /ctl/duty へ 8 基分の duty 配列を publish（デバッグ CLI 用）
│   ├── imu_subscriber.py                          # /imu/imu（ib2_msgs/IMU）購読
│   ├── multi_dof_joint_trajectory_subscriber.py   # /gnc/trajectory_setpoint 購読
│   ├── pose_array_subscriber.py                   # /gnc/checkpoints 購読
│   ├── set_operation_type_client.py               # JAXA の NAV_ON/NAV_OFF（/platform_manager/set_operation_type）呼び出し
│   └── wrench_publisher.py                        # /ctl/wrench・/ctl/wrench_total 出力
└── utils/             # ROS 非依存ロジック（単体テスト可能）
    ├── control_mode_manager.py    # 制御モード調停（FREE_DRIFT > FAULT_STOP > DIRECT_FORCE > TRAJECTORY > HOLD）
    ├── jaxa_control_params.py     # jaxa_control.* パラメータから C++ 制御器インスタンスを生成
    ├── quat_math.py               # クォータニオン/ベクトルの純粋関数群
    ├── singleton_lock.py          # flock による制御ノードの多重起動防止
    ├── thrust_allocator.py        # ファン配置モデル・推力上限およびデバッグ配分ユーティリティ
    └── tracking_controller.py     # jaxa_control_node 用の追従・直接力・ホバー切替ロジック
```

TF 自己位置取得（`TfClient`）は `control/` と `guidance/` で共有するため `common/ros/tf_client.py` にあります．

[上に戻る](#目次)

<a id="parameters"></a>
## パラメータ

共通パラメータは [config/gnc_params.yaml](../../config/gnc_params.yaml)，JAXA 制御器のゲイン等は [config/jaxa_control.yaml](../../config/jaxa_control.yaml) で管理します．

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `tf_correction.reference_frame` | 自己位置の親フレーム | `iss_body` |
| `tf_correction.target_frame` | 機体フレーム | `body` |
| `tf_correction.timeout` | TF / IMU ステール判定の閾値 [s] | `1.0` |
| `trajectory_controller.vel_filter_alpha` | 速度推定の EMA 係数（50 Hz 基準） | `0.3`（コード既定値・`gnc_params.yaml` 共通） |
| `trajectory_controller.timeout` | setpoint ステール判定の閾値 [s] | `0.2` |
| `direct_force.timeout` | `/gnc/direct_force_cmd` ウォッチドッグ閾値 [s] | `0.15` |
| `direct_force.stamp_tolerance` | direct_force と setpoint の時刻差許容値 [s] | `0.05` |
| `direct_force.max_force_norm` | 直接力指令のノルム上限 [N] | `0.25` |
| `direct_force.hold_latch_speed` | 減速停止後に位置をラッチする速度閾値 [m/s] | `0.005` |
| `thrust_allocator.*` | 8 ファン配置・推力上限（wrench envelope 計算用） | `config/gnc_params.yaml` 参照 |
| `jaxa_control.*` | JAXA 位置・姿勢制御器のゲイン・質量・慣性等 | `config/jaxa_control.yaml` 参照 |

[上に戻る](#目次)
