# eval/gazebo

`sobits_intball2_gnc` 向けの Gazebo シミュレータ自動バッチ試行ランナーおよび障害物配置検証ツールです（`COLCON_IGNORE` 配置済みのため `colcon build` 対象外）．

## 使い方（バッチ自動試行）

いずれのコマンドも，Gazebo シミュレータ・`gnc_bringup.launch.py`・`guidance.launch.py`・`virtual_camera.launch.py` を起動した状態で**リポジトリルート**から実行します．

実行前にノード・トピック・深度レンジ・残留障害物を確認します（試行は行いません）．

```sh
python3 eval/gazebo/run_trial.py --pattern a --method replan_minco --preflight-only
```

複数パターン・複数手法でバッチ自動試行を実行します（既定タイムアウトは `300 s`，`speed < 0.12 m/s` では最大 `600 s` まで自動延長，`--timeout` 指定時は指定値を優先）．

```sh
python3 eval/gazebo/run_trial.py --pattern a b c --method replan_minco replan_gcopter direct_dial_mpc --speed 0.15 --repeat 3
```

14 手法すべてを一括評価する場合は `--method all` を指定します．

```sh
python3 eval/gazebo/run_trial.py --pattern a --method all --speed 0.15 --repeat 1
```

深度入力ソース（`virtual` / `stereo` / `da3` / `da3_stereo` / `stereo_da3`）を `--depth-source` で切り替えられます．

```sh
python3 eval/gazebo/run_trial.py --pattern a --method replan_space_gcopter_wls --depth-source stereo_da3 --speed 0.15
```

中断したバッチディレクトリから再開する場合は `--resume`（エラー試行も再実行する場合は `--retry-errors` を併用）を指定します．

```sh
python3 eval/gazebo/run_trial.py --pattern a b --method replan_space_gcopter_wls --resume eval/gazebo/results/<run_dir>
```

複数回の実行ディレクトリを後から再集計する場合は `eval.gazebo.core.aggregate` を実行します．

```sh
python3 -m eval.gazebo.core.aggregate eval/gazebo/results/<run_dir> --table
```

結果ディレクトリおよび `guidance_node` ログを横断監査する場合は `audit_results.py`（読み取り専用）を実行します．

```sh
python3 eval/gazebo/audit_results.py eval/gazebo/results/<run_dir> --guidance-log /tmp/guidance.log
```

個別試行のディレクトリを指定して，3D 軌跡画像（`trajectory_3d.png`）とアニメーション（`trajectory_3d.gif`）を出力します（`--png` / `--gif` で出力先を変更可能）．

```sh
python3 eval/headless/tools/plot_trial_3d.py eval/gazebo/results/<run_dir>/<trial>
```

<img src="../../docs/images/trajectory_3d_sample.gif" alt="plot_trial_3d による3D軌跡アニメーション例" width="520">

### 途中停止（Graceful Stop）

1 試行ごとに `summary.json` と各 CSV・`events.jsonl` を書き出すため，途中停止しても完了済みデータは残ります．

| 停止方法 | 挙動 | 終了コード |
| --- | --- | --- |
| `--stop-file <path>` | 次の試行開始前にファイル存在を確認し，存在すれば集計を書き出して終了 | `0` |
| `SIGUSR1`（`kill -USR1 <PID>`） | 実行中の試行を完了・片付けした直後に集計を書き出して終了 | `0` |
| `Ctrl+C`（`SIGINT`） | 進行中の `move_to` をキャンセルし，障害物を自動削除して完了分を集計 | `130` |

停止フラグファイルを指定して起動する例です．

```sh
python3 eval/gazebo/run_trial.py --pattern a b c --method replan_gcopter direct_ipc --speed 0.15 --stop-file /tmp/stop_eval.flag
```

別ターミナルから実行中の試行完了後に安全停止させる場合は，フラグファイルを作成します．

```sh
touch /tmp/stop_eval.flag
```

## 対応手法（14 手法）・深度ソース・障害物パターン

`--method` のパラメータは `guidance.motion_profile=custom` 上で [gnc_py/config/gnc_params.yaml](../../gnc_py/config/gnc_params.yaml) のキーへ自動マッピングされます．障害物配置は [eval/headless/configs/patterns.yaml](../headless/configs/patterns.yaml) と共通です（ISS 振動位相 `--spawn-phase` 既定 `280.0 deg` でスポーンし，試行終了時に自動削除）．

<details>
<summary>対応手法一覧（14 手法・look_at 互換性）</summary>

| 区分 | 手法名 | 大域経路 | 速度パラメータ | `look_at` 対応 |
| --- | --- | --- | --- | --- |
| Replan（局所再計画） | `replan_space_gcopter` | `astar` | `guidance.gcopter_local_max_vel`（v2.0 拡張プリセット） | 非対応 |
| Replan（局所再計画） | `replan_space_gcopter_wls` | `astar` | `guidance.gcopter_local_max_vel`（WLS-QP 推力配分有効版） | 非対応 |
| Replan（局所再計画） | `replan_space_gcopter_wls_so3` | `astar` | `guidance.gcopter_local_max_vel`（`replan_space_gcopter_wls`＋SO(3) 姿勢制御） | 非対応 |
| Replan（局所再計画） | `replan_space_gcopter_wls_delay` | `astar` | `guidance.gcopter_local_max_vel`（`replan_space_gcopter_wls`＋遅延補償） | 非対応 |
| Replan（局所再計画） | `replan_minco` | `astar` | `guidance.minco_local_max_vel`（`minco_obstacle_avoidance=true`） | 非対応 |
| Replan（サンプリング） | `replan_rrt_star` | `astar` | `guidance.rrt_star_lookahead_m`（`1.8 * speed`） | 対応 |
| Replan（局所再計画） | `replan_gcopter` | `astar` | `guidance.gcopter_local_max_vel` | 非対応 |
| Replan（局所再計画） | `replan_gusto` | `astar` | `guidance.gusto_local_max_vel` | 非対応 |
| Replan（局所再計画） | `replan_gusto_x_wls` | `astar` | `guidance.gusto_local_max_vel`（WLS-QP 推力配分有効版） | 非対応 |
| Replan（局所再計画） | `replan_scvx` | `astar` | `guidance.scvx_local_max_vel` | 非対応 |
| DirectForce（10 Hz 直接力） | `direct_dial_mpc` | `astar` | `guidance.dial_mpc_local_max_vel` | 非対応 |
| DirectForce（10 Hz 直接力） | `direct_ipc` | `astar` | `guidance.ipc_local_max_vel` | 非対応 |
| Static（一括計画） | `static_minco` | `straight` | `guidance.target_speed` | 非対応 |
| Static（一括計画） | `static_min_snap` | `straight` | `guidance.target_speed`（姿勢 `fixed`・`pre_align=false`・`align_at_arrival=false`．`look_at` では姿勢 `look_at`・`pre_align=true`） | 対応（注視点は出発時に 1 回だけ読む） |

</details>

<details>
<summary>対応深度ソース一覧（--depth-source）</summary>

| ソース名 | 主カメラ | 副カメラ | 既定最大レンジ [m] |
| --- | --- | --- | --- |
| `virtual` | 仮想深度（`main`） | なし | `2.5` |
| `stereo` | ステレオ深度（`stereo`） | なし | `2.0` |
| `da3` | DA3 単眼深度（`main`） | なし | `2.5` |
| `da3_stereo` | DA3 単眼深度（`main`） | ステレオ深度（`stereo`，上限 `2.0 m`） | `2.5` |
| `stereo_da3` | ステレオ深度（`stereo`） | DA3 単眼深度（`main`，上限 `2.5 m`） | `2.0` |

</details>

<details>
<summary>共通障害物パターン一覧（patterns.yaml）</summary>

| パターン名 | 内容 |
| --- | --- |
| `none` | 障害物なし（JEM 壁面のみ） |
| `a` / `b` / `c` | `score_manager`（`rules.yaml`）準拠の宇宙飛行士配置（1〜2 体） |
| `slalom_1` / `slalom_2` / `slalom_3` | JEM 通路スラローム配置（1〜3 体） |
| `h1` / `h2` / `h3` | ホールドアウト配置（2〜3 体） |
| `look_marker` / `laptop` | `look_at` 姿勢モード用注視ターゲット（TF フレーム配信あり） |

</details>

## `look_at` 評価・新配置検証・出力仕様・メトリクス

<details>
<summary>look_at 姿勢モードでの評価方法（replan_rrt_star / static_min_snap）</summary>

`--attitude-mode look_at` と以下のいずれかの注視先を指定します（注視先フレームが TF にない場合は開始前チェックで失敗させます）．

| 注視先 | 指定 | 備考 |
| --- | --- | --- |
| 固定点（`iss_body` 内） | `--look-at-pos X Y Z` | スポーン不要．最も簡単 |
| 常に配信される TF フレーム | `--look-at-frame <地点名>`（例：`capture_point_1_2`） | スポーン不要 |
| パターンが出す目印 | `--pattern look_marker --look-at-frame look_target` | 経路外に小さな箱を出し，`publish_tf` で `look_target` を配信 |
| 持ち運び物体（ノートパソコン） | `--pattern laptop --look-at-frame laptop` | `intball2_programs` の `models/<model>.sdf` から試行ごとにスポーン・削除（`type: object` は `collision: true` 時のみ衝突有効） |

```sh
python3 eval/gazebo/run_trial.py --pattern laptop --method replan_rrt_star --speed 0.15 --attitude-mode look_at --look-at-frame laptop --repeat 3
```

</details>

<details>
<summary>新配置・動的障害物の作成と事前検証（check_patterns.py）</summary>

別 YAML ファイルに `patterns:` を記述し，`run_trial.py` の前に `check_patterns.py` で壁面・障害物・start/goal 機体との干渉を検証できます．

```yaml
patterns:
  custom_corridor:
    - slot: human_1
      type: mesh
      mesh: float2_blue.dae
      position: [10.8, -5.8, 5.0]
      rotation_rpy: [0.0, 0.0, 1.57]
    - slot: cargo_1
      type: box
      size: [0.4, 0.3, 0.5]
      position: [11.1, -6.8, 5.0]
      rotation_rpy: [0.0, 0.0, 0.0]
      mass: 2.0
```

動的障害物・TF 配信（任意）：

- `publish_tf: true`：`/gazebo/model_states` の実姿勢から `iss_body -> <tf_frame>`（既定 `slot` 名）を 20 Hz・sim time で配信します．
- `motion`：`mode: physics`（初速 1 回付与，`profile: linear` のみ）または `mode: kinematic`（20 Hz で逐次更新，`linear` / `sine` / `waypoints` 全対応），`trigger.type`（`immediate` / `time` / `distance`）．

1. 精密 FCL クリアランス検証（Gazebo 不要）を実行します．

```sh
python3 eval/gazebo/check_patterns.py --pattern custom_corridor --pattern-file /tmp/custom_patterns.yaml
```

2. 三面図プレビュー PNG を出力します．

```sh
python3 eval/gazebo/check_patterns.py --pattern custom_corridor --pattern-file /tmp/custom_patterns.yaml --plot /tmp/custom_3view.png
```

3. 実機スポーン安定性テスト（稼働中 Gazebo に 1.5 s 一時スポーンし自動削除）を実行します．

```sh
python3 eval/gazebo/check_patterns.py --pattern custom_corridor --pattern-file /tmp/custom_patterns.yaml --live-gazebo
```

4. 検証に通過したら，`--pattern-file` を指定して `run_trial.py` を実行します．

```sh
python3 eval/gazebo/run_trial.py --pattern custom_corridor --pattern-file /tmp/custom_patterns.yaml --method replan_gcopter --speed 0.15
```

</details>

<details>
<summary>出力ファイル（RECORDING_VERSION = 4）とディレクトリ構成</summary>

既定では `eval/gazebo/results/<run_dir>/`（`.gitignore` 対象）に出力されます．

| ファイル | 内容 |
| --- | --- |
| `<trial>/control.csv` | TF 姿勢・目標セットポイント・8 ファン duty・指令レンチ・DirectForce 指令（`df_fx..df_valid`） |
| `<trial>/direct_force.csv` | `/gnc/direct_force_cmd` および `/gnc/control_status_marker`（`control_mode`）時系列 |
| `<trial>/look_at.csv` | `attitude_mode=look_at` 時のカメラ・注視対象時系列 |
| `<trial>/world.csv`・`humans.csv` | `/gazebo/model_states` 由来の機体・ISS・障害物ワールド姿勢 |
| `<trial>/global_route.csv` | 出発前の A\* 参照経路（`/gnc/global_corridor_astar`） |
| `<trial>/replan.log`・`rosout.log` | 再計画ログおよびノード WARN/ERROR ログ |
| `<trial>/events.jsonl` | 構造化テレメトリイベントログ（`log_scan.py` / `audit_results.py` が併用参照） |
| `<trial>/distance_timeseries.csv` | FCL による壁面・各障害物との最短距離時系列 |
| `<trial>/summary.json`・`trial.png` | 試行ごとの全評価指標（`direct_force`・`look_at`・`gatekeeper` 含む）および軌跡・速度・duty プロット |
| `all_summaries.json`・`aggregate.json`・`summary_table.md` | 条件別集計 JSON および手法・パターン比較 Markdown 表 |

```text
eval/gazebo/
├── COLCON_IGNORE
├── README.md
├── run_trial.py          # バッチ自動試行 CLI（--depth-source / --resume / --retry-errors 対応）
├── audit_results.py      # 結果ディレクトリ・guidance ログ横断監査 CLI（読み取り専用）
├── check_patterns.py     # 新配置の精密 FCL 検証・3 面図プロット・実機スポーン安定性テスト CLI
├── core/                 # scenario.py, capabilities.py, iss_phase.py, spawn_pose.py, aggregate.py, plotting.py
├── ros/                  # goal_client.py, motion_driver.py, params.py, preflight.py, recorder.py, spawner.py, tf_cache.py, trial_setup.py
├── recording/            # schema.py, csv_writer.py, log_scan.py
├── metrics/              # summary.py, mesh_distance.py, clearance.py, direct_force.py, look_at.py, phases.py, progress.py, tracking.py, trajectory.py, wrench_usage.py
└── tests/                # test_*.py（events.jsonl・Gatekeeper・進捗・バッチ制御・WLS/preflight 等）
```

</details>

<details>
<summary>自動計測メトリクス一覧（summary.json）</summary>

各試行の終了時に [metrics/summary.py](metrics/summary.py) が生成する `summary.json` の主要セクション・キー一覧です．実機相当の真値位置は `/gazebo/model_states` の ISS 相対座標（`truth_control`）から算出されます．

### 1. 成否・到達・回避判定

| 項目 | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `goal_reached` | bool | ROS アクション `move_to` が成功ステータスで完了したか | プランナ・制御系としての公式完了判定．`false` 時は `goal_result_type`・`goal_failure_reason` で失敗要因を見る |
| `collision` | bool | 全サンプル（離陸前〜着陸後含む）で壁面または障害物との FCL メッシュ距離が `<= 0.001 m`（姿勢補間含む）となったか | Gazebo 上での物理的接触の有無．`true` 時は `first_collision_sim_time` で発生時刻を特定できる |
| `avoidance_success` | bool | `goal_reached` かつ `goal_position_reached` かつ無衝突，かつ飛行中の壁面・障害物クリアランスが `margins_m`（既定 `0.0 m`）以上か | 回避ベンチマークにおける総合成功判定 |
| `final_goal_error_m` | m / `null` | 終了時刻の真値位置と `goal_xyz` の距離（`<= 0.05 m` で `goal_position_reached: true`） | アクション成功と実位置精度の乖離（定常偏差など）を確認する |
| `reference_end_error_m` | m / `null` | 非ゼロの最終目標セットポイント `ref_[x,y,z]` と `goal_xyz` の距離 | 目標軌道自体がゴールへ正しく終端しているか（計画の打ち切り有無）を切り分ける |

### 2. クリアランス（`closest_approach`・`clearance_time_s`）

| 項目 | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `closest_approach.wall` | m, s | 飛行窓（`depart`〜`arrive`）における ISS 内壁メッシュとの最短距離 `distance_m` と発生時刻 `sim_time`（`0.05 m` 以下は `0.001 m` 刻みで姿勢補間し精密化） | 壁面への最接近量と時刻を測る．離散サンプリング間のすり抜け接触も見逃さない |
| `closest_approach.<slot>` | m, s, str | 各障害物スロット（`human_1` 等）との最短距離 `distance_m`・発生時刻 `sim_time`・モデル名 `name` | どの障害物にいつ最も近づいたかを特定し，回避マージン不足の原因を分析する |
| `clearance_time_s.wall` / `astronauts` | s, m | 飛行中の `0.2 m`・`0.3 m` 未満滞在時間（`flight`）および通路領域（`y <= -4.0 m`）での最小距離 `min_m` と閾値未満滞在時間（`corridor`） | 瞬間的な接近だけでなく，壁や人物の近くを危険なまま長く飛んでいないかを見る |

### 3. 運動・速度制限（`motion`・`speed_limit`）

| 項目 | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `motion.travel_time_s` | s / `null` | 出発（スタートから `0.02 m` 離脱）からゴール到達（`0.05 m` 以内）までの飛行時間（未到達時は `null`） | 純粋な飛行所要時間．`pre_departure_s`（指令送信〜出発）や `total_time_s` と合わせて評価する |
| `motion.path_length_m` | m / `null` | 真値位置の積算移動距離 | 迂回の大きさや蛇行の有無を見る |
| `motion.speed_max_mps` / `speed_mean_mps` | m/s / `null` | 0.5 s 窓の有限差分から算出した飛行中の最大・平均並進速度 | 想定速度プロファイルどおりの速度が出ているかを確認する |
| `speed_limit` | m/s, s, bool | 超過時間（`time_over_s`）は指令速度の `1.05` 倍（`limit_mps`）基準，超過判定（`exceeded`）・超過幅（`overrun_mps`）は指令速度（`target_speed_mps`）基準で算出した速度上限メトリクス（最大速度 `peak_mps` を含む） | 軌道や制御が設定速度上限を大きく上回っていないかを検証する |

### 4. 追従精度（`tracking`・`global_route_deviation_m`）

| 項目 | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `tracking.position_cross_track_m` | m（`rms`, `max`） | 実位置から目標軌道ポリラインへの最短距離（横方向ずれ）の RMS・最大値 | 時間遅れを除いた空間的な軌道追従精度を測る |
| `tracking.setpoint_distance_m` | m（`rms`, `max`） | 同時刻の目標セットポイント `ref_[x,y,z]` との距離誤差の RMS・最大値 | 時間遅れを含む瞬時追従誤差．`cross_track` より大きければ加減速遅れが主因 |
| `tracking.attitude_deg` | deg（`rms`, `max`） | 実姿勢と目標姿勢 `ref_q` の回転角誤差の RMS・最大値 | 姿勢制御の追従品質．悪化時はファン飽和や目標姿勢の急変を確認する |
| `tracking.ref_attitude_step_max_deg` | deg / `null` | 隣接制御ステップ間での目標姿勢 `ref_q` の最大ジャンプ角 | プランナが連続性のない急激な姿勢ステップを出力していないかを検出する |
| `tracking.heading_err_rms_deg` / `max_deg` | deg / `null` | `face_travel` 時のみ算出．移動区間（`>= 0.02 m/s`）でのカメラ光軸と実進行方向の角度差 RMS・最大値 | 前方カメラが進行方向（未知障害物側）を正しく向き続けられているかを見る |
| `global_route_deviation_m` | m（`mean`, `max`） | 飛行位置と出発前 A\* 大域経路（`global_route.csv`）との距離の平均・最大値 | 局所回避で大域経路からどの程度逸脱したかを把握する |

### 5. アクチュエータ負荷・レンチ使用率（`fan_duty`・`fan_duty_by_phase`・`wrench_usage`）

| 項目 | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `fan_duty` | 無次元, 回, s | 8 ファン duty の平均（`mean`）・最大（`max`），飽和（`>= 0.989`）の割合（`saturated_fraction`）・飽和ファン数（`saturated_fans_mean`/`max`）・最長連続飽和時間（`saturated_longest_s`）・単発ゼロ落ち回数（`zero_dropouts`） | 実機相当の推力飽和と通信ドロップの健全性を確認する |
| `fan_duty_by_phase` | s, 無次元 | 飛行を `accel` / `cruise` / `avoidance`（障害物 `< 0.6 m`） / `decel` の 4 フェーズに分けた滞在時間・飽和割合・最長連続飽和時間 | 「どの局面（回避中か加速中か）でファンが飽和したか」を特定する |
| `wrench_usage` | 無次元比率 | 指令レンチ（`fx..tz`）の物理包絡に対する使用率（`total` / `force` / `torque` 各々の `max`, `p95`, 計画マージン `0.7` 超の割合 `over_planning_fraction`, `1.0` 超の割合 `saturated_fraction`） | 並進力とトルクのどちらが物理限界を圧迫しているかを切り分ける |

### 6. 記録品質・再計画・Gatekeeper・DirectForce・`look_at`

| 項目 | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `sampling` / `world_sampling` | 回, s | `control.csv`・`world.csv` の `dt > 0.1 s` ギャップ回数（`gaps`）と最大間隔（`max_gap_s`） | シミュレータやレコーダの遅延・欠落による評価信頼性の低下を検出する |
| `replan` | 回, s, m, deg | `replan.log` 集計．採用回数（`replans`）・初回採用時刻（`first_adoption_t_s`）・最大採用間隔（`adoption_gap_max_s`）・3 s 超途絶回数（`adoption_gaps_over_3s`）・`solve_s` / `lag_s` / `jump_m` / `att_jump_deg` / `planned_wrench_use` の `max`/`p95`・衝突予測採用数（`collides`）・`fallbacks`・`rest_replan_failures` | 再計画がリアルタイムに途切れず，かつ滑らかな接続（`jump_m`, `att_jump_deg`）で回っているかを見る |
| `gatekeeper` | bool, str, s, 回 | 有効有無（`enabled`）・最終状態（`final_state`: `NOMINAL` / `BACKUP_STOP` / `EMERGENCY_BRAKE` / `SAFE_HOLD` / `ABORT`）・`backup_stop_dwell_s`・`gatekeeper_emergency_brake_dwell_s`・`yield_dwell_s`（過去ログ互換キー）・状態遷移回数（`transition_count`）（非搭載時は省略） | Gatekeeper による安全介入（補助停止・非常停止・安全保持・中断）の頻度を把握する |
| `runtime_diagnostics` | 回, ms, s | `DIRECT_FORCE <-> TRAJECTORY` 切替回数（`df_traj_switch_count` と CSV/ログ内訳）・コールバックジッタ警告数/最大値（`callback_jitter_warn_count`, `callback_jitter_max_ms`）・ソルブ経過時間警告数/最大値（`solve_age_warn_count`, `solve_age_max_s`） | 実時間実行の安定性と制御モード切替のばたつき（チャタリング）を監視する |
| `direct_force` | 比率, 回, N | DirectForce 手法時のみ．`DIRECT_FORCE` 滞在割合（`direct_force_mode_frac`）・軌道フォールバック回数（`fallback_to_trajectory_count`）・`df_traj_switch_count`・指令力ノルム（`force_norm_mean_n`, `force_norm_max_n`） | 直接並進力制御が安定して維持されたか，フォールバックが起きていないかを見る |
| `look_at` | deg, 比率, 回 | `attitude_mode=look_at` 時のみ．視線角誤差（`theta_err_mean_deg` / `median` / `p95` / `max`）・視野内維持率（`fov_ratio`）・視野外脱出回数（`fov_drop_count`） | 注視ターゲットをカメラ視野内に保てたかを評価する |
| `log` | 回, str | `rosout.log` の `warn` / `error` / `warn_other` 件数・`abort_reason`・モード遷移回数 | 異常ログやノード異常終了の有無を確認する |

</details>

## 単体テスト

`eval/gazebo` の全単体テストを実行します．

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest eval/gazebo/tests
```
