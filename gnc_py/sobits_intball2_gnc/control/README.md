# Control

guidance_node から受け取った目標（軌道の setpoint，止まる場所の checkpoint）を追従する force/torque を計算し，8 基のファンへ配分するモジュールです．SOBITS 実装の `control_node`（`control.py`）と，JAXA 制御器移植版の `jaxa_control_node`（`jaxa_control.py`）の 2 つの制御ノードを提供します．

## 目次

- [起動](#launch)
- [JAXA 制御器ノード（`jaxa_control`）](#jaxa-control)
- [入出力](#io)
- [デバッグ用](#debug)
- [構成](#構成)
- [パラメータ](#parameters)

<a id="launch"></a>
## 起動

```sh
ros2 launch sobits_intball2_gnc control.launch.py
```

`control_node` を起動し，[config/gnc_params.yaml](../../config/gnc_params.yaml) を読み込みます（別ファイルは `params_file:=<path>`）．
`gnc_bringup.launch.py` では `controller:=jaxa`（既定）または `controller:=sobits` で制御ノードを選択でき，`use_control:=false` で制御ノード起動を外せます．
何も届いていない間は，起動した位置・姿勢でホバリングします．切り替えは yaml で行います（起動時のみ）:

| パラメータ | 値 |
| --- | --- |
| `hover_control.mode` | `tf_imu`（既定，TF で補正）/ `imu`（IMU のみ．絶対参照がないため位置・姿勢はゆっくりドリフトする） |
| `control.thrust_allocation` | `builtin`（既定，このノードが推力配分して `/ctl/duty` を出力）/ `jaxa_fsm`（`/ctl/wrench` を出力し，推力配分は JAXA の `fsm` に任せる） |

- TF（`iss_body` <- `body`）はシミュレータ限定のオラクルで，実機にはありません．TF が `tf_correction.timeout` 秒止まると IMU のみのホバリングに落ち，復帰すると再び補正します．
- `jaxa_fsm` は JAXA の `ctl_only` が STAND_BY（NAV_OFF）のときのみ `/ctl/wrench` を出力します．

[上に戻る](#目次)

<a id="jaxa-control"></a>
## JAXA 制御器ノード（`jaxa_control`）

`jaxa_control.py`（ノード名 `jaxa_control_node`）は，[JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator) の `ctl_only`（位置・姿勢制御器）を C++（`gnc_cpp/src/control/jaxa_*`）へ移植し，`control_node` と同じ入出力インターフェース（TF・IMU・`/gnc/trajectory_setpoint`・`/gnc/checkpoints`）で駆動できるようにした比較・基準用の制御ノードです．

```sh
ros2 launch sobits_intball2_gnc control_jaxa.launch.py
```

- パラメータは `config/gnc_params.yaml` と `config/jaxa_control.yaml`（`jaxa_control.*`）を読み込みます．
- 計算した force/torque は `/ctl/wrench` へ出力し，推力配分は JAXA 側の `fsm` に任せます（`/ctl/status` で `ctl_only` が非動作であることを確認した場合のみ送信）．診断用に `/ctl/wrench_total` も出力します．
- `~/free_drift` サービス（`std_srvs/srv/SetBool`）と `~/free_drift_active` トピック（`std_msgs/msg/Bool`，transient local）を提供し，ファン出力を止めて漂流させる状態へ切り替えられます．
- `control_node` と同じシングルトンロック（`singleton_lock.py`）を取るため，両方を同時に起動することはできません．

[上に戻る](#目次)

<a id="io"></a>
## 入出力

### 入力

| トピック名 | 型 | 送り元 | 説明 |
| --- | --- | --- | --- |
| `/imu/imu` | `ib2_msgs/IMU` | シム | 角速度・加速度 |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | シム | `iss_body <- body` の自己位置（`TfClient`） |
| `/gnc/trajectory_setpoint` | `trajectory_msgs/MultiDOFJointTrajectory` | guidance_node | 移動中の目標（位置・速度・加速度・姿勢・角速度）．届いている間は checkpoint より優先し，`trajectory_controller.timeout` 秒途切れると checkpoint 保持に戻る |
| `/gnc/checkpoints` | `geometry_msgs/PoseArray` | guidance_node | 止まる場所（frame_id: `iss_body`）．先頭のポーズを保持．空配列で現在位置を保持し直す |
| `/ctl/status` | `ib2_msgs/CtlStatus` | JAXA の `ctl_only` | `jaxa_fsm` および `jaxa_control_node` 使用時のみ．`ctl_only` が止まっているかの確認 |

### 出力

| トピック名 | 型 | 説明 |
| --- | --- | --- |
| `/ctl/duty` | `std_msgs/Float64MultiArray` | 8 基のファンへの duty（`control_node` の `builtin` 時のみ） |
| `/ctl/wrench` | `geometry_msgs/WrenchStamped` | 推力配分に渡す合計の force/torque（`jaxa_fsm` および `jaxa_control_node` 使用時）．bridge 経由で JAXA の `fsm` に届く |
| `/ctl/wrench_correction` | `geometry_msgs/WrenchStamped` | 診断用: 制御則が要求する補正 force/torque（上限クランプ前，`control_node`） |
| `/ctl/wrench_total` | `geometry_msgs/WrenchStamped` | 診断用: 推力配分に渡す合計の force/torque |
| `/ctl/wrench_achieved` | `geometry_msgs/WrenchStamped` | 診断用: duty で実際に出せる force/torque（`control_node` の `builtin` 時のみ） |

JAXA の `fsm` は NAV_OFF でも止まらず，`/ctl/wrench` が届けば `/ctl/duty` を出力します．そのため `builtin` では `/ctl/wrench` を出力せず，`jaxa_fsm` / `jaxa_control_node` でも `/ctl/status` が 3 秒以内に届いていて `ctl_only` が自分の wrench を出力していない状態のときのみ出力します．

[上に戻る](#目次)

<a id="debug"></a>
## デバッグ用

普段は使用しません．

```sh
# 止まる場所を手で送る（普段は guidance_node が送る）
ros2 topic pub --once /gnc/checkpoints geometry_msgs/msg/PoseArray \
  "{header: {frame_id: iss_body}, poses: [{position: {x: 0.5, y: 0.0, z: 0.0}, orientation: {w: 1.0}}]}"

# checkpoint 配列を 1 つ先へ進める
ros2 service call /gnc/advance_checkpoint std_srvs/srv/Trigger

# JAXA の Navigation と ctl_only をオン/オフ（fsm はどちらでも動き続ける）
ros2 run sobits_intball2_gnc set_operation_type_client off   # on / off

# control_node を止めた状態でファンを直接回す（NAV_OFF で）
ros2 run sobits_intball2_gnc fan_duty_publisher --help
```

`gnc_py/tools/gazebo/` の検証スクリプトは [gnc_py/tools/gazebo/README.md](../../tools/gazebo/README.md) を参照してください．

[上に戻る](#目次)

<a id="構成"></a>
## 構成

```text
control/
├── control.py         # SOBITS 制御ノード（control_node）。IMU(+TF) -> HoverController -> ThrustAllocator -> FanDutyPublisher
├── jaxa_control.py    # JAXA 制御器移植ノード（jaxa_control_node）。gnc_cpp の JAXA 位置・姿勢制御器を呼び /ctl/wrench へ出力
├── ros/               # ROS 入出力ラッパ（Node は継承せず、渡された node に pub/sub を接続）
│   ├── ctl_status_subscriber.py                   # /ctl/status 購読（jaxa_fsm / jaxa_control_node の安全確認用）
│   ├── fan_duty_publisher.py                      # /ctl/duty へ 8 基分の duty 配列を publish（[0,1] にクランプ）
│   ├── imu_subscriber.py                          # /imu/imu（ib2_msgs/IMU）購読
│   ├── pose_array_subscriber.py                   # /gnc/checkpoints 購読
│   ├── multi_dof_joint_trajectory_subscriber.py   # /gnc/trajectory_setpoint 購読
│   ├── set_operation_type_client.py               # JAXA の NAV_ON/NAV_OFF（/platform_manager/set_operation_type）呼び出し
│   └── wrench_publisher.py                        # /ctl/wrench_* 出力
└── utils/             # ROS 非依存ロジック（単体テスト可能）
    ├── quat_math.py                        # クォータニオン/ベクトルの純粋関数群
    ├── pose_control_law.py                 # (target, current) -> (force, torque) の純粋な誤差則
    ├── hover_law.py                        # IMU のみのホバリング制御則
    ├── pose_corrector.py                   # TF ポーズに基づくホバリング補正・チェックポイント保持
    ├── hover_controller.py                 # 全体を束ねるオーケストレーション
    ├── trajectory_controller.py            # Guidance の移動目標へのフィードフォワード＋フィードバック追従
    ├── jaxa_control_params.py              # jaxa_control.* パラメータから C++ 制御器インスタンスを生成
    ├── jaxa_tracking_controller.py         # jaxa_control_node 用の追従・ホバー切替ロジック
    ├── thrust_allocator.py                 # body 系 wrench -> 8 基の非負ファン duty 配分（最小二乗/ミニマックス）
    ├── translation_direction_controller.py # 並進方向ベクトル指令の変換（現状未配線）
    └── singleton_lock.py                   # flock による制御ノードの多重起動防止
```

TF 自己位置取得（`TfClient`）は `control/` と `guidance/` で共有するため `common/ros/tf_client.py` にあります．

[上に戻る](#目次)

<a id="parameters"></a>
## パラメータ

`control_node` のパラメータは [config/gnc_params.yaml](../../config/gnc_params.yaml)，`jaxa_control_node` のゲイン等は [config/jaxa_control.yaml](../../config/jaxa_control.yaml) で管理します．

### 固定パラメータ（起動時のみ，実行中は変更不可）

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `hover_control.mode` | ホバリング方式（`imu`=純 IMU / `tf_imu`=TF 補正あり） | `tf_imu` |
| `hover_control.control_rate` | 制御ループ周期 [Hz] | `50.0` |
| `tf_correction.reference_frame` | 自己位置の親フレーム | `iss_body` |
| `tf_correction.target_frame` | 機体フレーム | `body` |
| `tf_correction.poll_rate` | TF 取得レート [Hz] | `50.0` |
| `tf_correction.smooth_window` | 平滑化ウィンドウ幅 [サンプル数] | `5` |
| `tf_correction.smooth_sigma` | 平滑化のガウス重み σ | `2.0` |
| `tf_correction.checkpoint_topic` | チェックポイント配列のトピック名 | `/gnc/checkpoints` |
| `trajectory_controller.mass` | 機体質量（フィードフォワード用）[kg] | `3.216` |
| `trajectory_controller.inertia` | 機体慣性，等方性（フィードフォワード用）[kg·m²] | `0.0136` |
| `thrust_allocator.kj` | 推力→duty 変換係数 | `4.082482905` |
| `thrust_allocator.fj_max` | ファン 1 基あたりの最大推力 [N] | `0.06` |
| `thrust_allocator.cg` | 重心位置 [m] | `[0.001489, 0.001363, 0.000249]` |
| `thrust_allocator.fan_positions` | 8 ファンの搭載位置（機体座標系）[m] | `config/gnc_params.yaml` 参照 |
| `thrust_allocator.fan_vectors` | 8 ファンの推力方向単位ベクトル | `config/gnc_params.yaml` 参照 |
| `control.status_log_period` | ステータスログの出力間隔 [s]（0 で無効） | `2.0` |
| `control.thrust_allocation` | 推力配分の担当（`builtin` / `jaxa_fsm`） | `builtin` |

### 動的パラメータ（`ros2 param set` で実行中に変更可能）

| パラメータ名 | 役割 | デフォルト値 |
| --- | --- | --- |
| `hover_control.kd_w` | 角速度ダンピングゲイン [Nm/(rad/s)] | `[0.02, 0.02, 0.02]` |
| `hover_control.kp_a` | 加速度外乱抑制ゲイン [N/(m/s²)] | `[0.5, 0.5, 0.5]` |
| `hover_control.deadband_w` | ジャイロ不感帯 [rad/s] | `0.01` |
| `hover_control.deadband_a` | 加速度残差不感帯 [m/s²] | `0.02` |
| `hover_control.acc_bias_alpha` | 加速度バイアス推定の EMA 係数 | `0.01` |
| `hover_control.max_force` | IMU 則の出力力クランプ [N] | `0.1` |
| `hover_control.max_torque` | IMU 則の出力トルククランプ [Nm] | `0.02` |
| `tf_correction.kp_pos` | 位置誤差→力ゲイン [N/m] | `[0.635, 0.635, 0.635]` |
| `tf_correction.kd_pos` | 速度→力ゲイン [N/(m/s)] | `[2.573, 2.573, 2.573]` |
| `tf_correction.kp_att_align` | 姿勢誤差→トルクゲイン（align 中）[Nm] | `[0.20, 0.20, 0.20]` |
| `tf_correction.kd_att_align` | 相対角速度誤差→トルクゲイン（align 中）[Nm/(rad/s)] | `[0.2816, 0.2816, 0.2816]` |
| `tf_correction.kp_att_hold` | 姿勢誤差→トルクゲイン（hold 中）[Nm] | `[0.20, 0.20, 0.20]` |
| `tf_correction.kd_att_hold` | 相対角速度誤差→トルクゲイン（hold 中）[Nm/(rad/s)] | `[0.1408, 0.1408, 0.1408]` |
| `tf_correction.align_tolerance_deg` | align→hold 切替の角度閾値 [deg] | `3.0` |
| `tf_correction.align_settle_time` | 角度閾値内が連続してこの時間続いたら hold gain に切替 [s] | `0.5` |
| `tf_correction.align_gain_max_duration` | align gain を使う時間の保険上限 [s] | `30.0` |
| `tf_correction.vel_filter_alpha` | 速度推定の EMA 係数 | `0.3` |
| `tf_correction.att_filter_alpha` | 角速度誤差推定の EMA 係数 | `0.3` |
| `tf_correction.max_corr_force` | TF 補正の出力力クランプ [N] | `0.05` |
| `tf_correction.max_corr_torque` | TF 補正の出力トルククランプ [Nm] | `0.3` |
| `tf_correction.timeout` | TF ステール判定の閾値 [s] | `1.0` |
| `tf_correction.torque_direction_preserving` | 大角度補正時に指令回転軸の方向を維持してクランプするか | `false` |
| `trajectory_controller.kp_pos` | 軌道追従の位置誤差→力ゲイン [N/m] | `[0.635, 0.635, 0.635]` |
| `trajectory_controller.kd_pos` | 軌道追従の速度誤差→力ゲイン [N/(m/s)] | `[2.573, 2.573, 2.573]` |
| `trajectory_controller.max_force` | 軌道追従の出力力クランプ [N]（軸別，ファンモデル理論値） | `[0.181, 0.0996, 0.122]` |
| `trajectory_controller.kp_att` | 軌道追従の姿勢誤差→トルクゲイン [Nm] | `[0.20, 0.20, 0.20]` |
| `trajectory_controller.kd_att` | 軌道追従の角速度誤差→トルクゲイン [Nm/(rad/s)] | `[0.0626, 0.0626, 0.0626]` |
| `trajectory_controller.att_filter_alpha` | 軌道追従の角速度誤差推定 EMA 係数 | `1.0` |
| `trajectory_controller.max_torque` | 軌道追従の出力トルククランプ [Nm] | `0.32` |
| `trajectory_controller.timeout` | setpoint ステール判定の閾値 [s] | `0.2` |
| `trajectory_controller.torque_direction_preserving` | 大角度補正時に指令回転軸の方向を維持してクランプするか | `false` |
| `thrust_allocator.force_weight_ref` | 配分の力チャンネル重み参照値 [N] | `0.1` |
| `thrust_allocator.torque_weight_ref` | 配分のトルクチャンネル重み参照値 [Nm] | `0.32` |
| `thrust_allocator.torque_axis_balance` | 軸ごとの物理トルク上限で重み付け（非推奨，下記参照） | `false` |
| `thrust_allocator.minimax_objective` | L2 最小二乗の代わりにミニマックス目的関数を使用 | `true` |

`thrust_allocator.torque_axis_balance` は**非推奨**: duty 飽和緩和を狙って `true` で sim 検証しましたが，同一ルート・同一条件で duty >= 0.95 飽和頻度は `false` と同等（48% → 48.3%，改善なし），`t_des` 最大は悪化（0.30 Nm → 0.35 Nm），所要時間も悪化（約 51〜54 秒 → 約 62 秒）しました．

`thrust_allocator.minimax_objective` は要求ピーク値（`t_des` / `f_des` 最大）を下げる効果があり（`t_des` 最大 0.30 Nm → 0.22 Nm），`wrench_envelope_safety_margin`（guidance 側）との併用で duty 飽和頻度を最も改善できたためデフォルト `true` に変更済みです．

[上に戻る](#目次)
