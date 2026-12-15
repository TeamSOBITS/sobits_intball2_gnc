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

9 手法すべてを一括評価する場合は `--method all` を指定します．

```sh
python3 eval/gazebo/run_trial.py --pattern a --method all --speed 0.15 --repeat 1
```

複数回の実行ディレクトリを後から再集計する場合は `eval.gazebo.core.aggregate` を実行します．

```sh
python3 -m eval.gazebo.core.aggregate eval/gazebo/results/<run_dir> --table
```

個別試行のディレクトリを指定して，3D 軌跡画像（`trajectory_3d.png`）とアニメーション（`trajectory_3d.gif`）を出力します（`--png` / `--gif` で出力先を変更可能）．

```sh
python3 eval/headless/tools/plot_trial_3d.py eval/gazebo/results/<run_dir>/<trial>
```

<img src="../../docs/images/trajectory_3d_sample.gif" alt="plot_trial_3d による3D軌跡アニメーション例" width="520">

### 途中停止（Graceful Stop）

1 試行ごとに `summary.json` と各 CSV を書き出すため，途中停止しても完了済みデータは残ります．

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

## 対応手法（9 手法）と障害物パターン

`--method` のパラメータは `guidance.motion_profile=custom` 上で [gnc_py/config/gnc_params.yaml](../../gnc_py/config/gnc_params.yaml) のキーへ自動マッピングされます．障害物配置は [eval/headless/configs/patterns.yaml](../headless/configs/patterns.yaml) と共通です（ISS 振動位相 `--spawn-phase` 既定 `280.0 deg` でスポーンし，試行終了時に自動削除）．

<details>
<summary>対応手法一覧（9 手法・look_at 互換性）</summary>

| 区分 | 手法名 | 大域経路 | 速度パラメータ | `look_at` 対応 |
| --- | --- | --- | --- | --- |
| Replan（サンプリング） | `replan_rrt_star` | `astar` | `guidance.rrt_star_lookahead_m`（`1.8 * speed`） | 対応 |
| Replan（局所再計画） | `replan_minco` | `astar` | `guidance.minco_local_max_vel`（`minco_obstacle_avoidance=true`） | 非対応 |
| Replan（局所再計画） | `replan_gcopter` | `astar` | `guidance.gcopter_local_max_vel` | 非対応 |
| Replan（局所再計画） | `replan_gusto` | `astar` | `guidance.gusto_local_max_vel` | 非対応 |
| Replan（局所再計画） | `replan_scvx` | `astar` | `guidance.scvx_local_max_vel` | 非対応 |
| DirectForce（10 Hz 直接力） | `direct_dial_mpc` | `astar` | `guidance.dial_mpc_local_max_vel` | 非対応 |
| DirectForce（10 Hz 直接力） | `direct_ipc` | `astar` | `guidance.ipc_local_max_vel` | 非対応 |
| Static（一括計画） | `static_minco` | `straight` | `guidance.target_speed` | 非対応 |
| Static（一括計画） | `static_min_snap` | `straight` | `guidance.target_speed`（姿勢 `fixed`・`pre_align=false`・`align_at_arrival=false`） | 非対応 |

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

## `look_at` 評価・新配置検証・出力仕様

<details>
<summary>look_at 姿勢モードでの評価方法（replan_rrt_star）</summary>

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
| `<trial>/distance_timeseries.csv` | FCL による壁面・各障害物との最短距離時系列 |
| `<trial>/summary.json`・`trial.png` | 試行ごとの全評価指標（`direct_force`・`look_at` 含む）および軌跡・速度・duty プロット |
| `all_summaries.json`・`aggregate.json`・`summary_table.md` | 条件別集計 JSON および手法・パターン比較 Markdown 表 |

```text
eval/gazebo/
├── COLCON_IGNORE
├── README.md
├── run_trial.py          # バッチ自動試行 CLI
├── check_patterns.py     # 新配置の精密 FCL 検証・3面図プロット・実機スポーン安定性テスト CLI
├── core/                 # scenario.py, capabilities.py, iss_phase.py, spawn_pose.py, aggregate.py, plotting.py
├── ros/                  # goal_client.py, motion_driver.py, params.py, preflight.py, recorder.py, spawner.py, tf_cache.py, trial_setup.py
├── recording/            # schema.py, csv_writer.py, log_scan.py
├── metrics/              # summary.py, mesh_distance.py, clearance.py, direct_force.py, look_at.py, phases.py, tracking.py, trajectory.py, wrench_usage.py
└── tests/                # conftest.py, test_gazebo_eval.py, test_log_scan_and_capabilities.py, test_gazebo_safety_and_recovery.py
```

</details>

## 単体テスト

`eval/gazebo` の全単体テストを実行します．

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest eval/gazebo/tests
```
