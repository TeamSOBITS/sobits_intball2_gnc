# gazebo_eval

`sobits_intball2_gnc` 向けの Gazebo 実機シミュレータ自動バッチ試行ランナーおよび障害物配置検証ツールです．`COLCON_IGNORE` を配置しているため，`colcon build` / `colcon list` の対象からは自動的に除外されます．

## ディレクトリ構成

```text
gazebo_eval/
├── COLCON_IGNORE
├── README.md
├── run_trial.py          # バッチ自動試行 CLI
├── check_patterns.py     # 新配置の精密 FCL 検証・3面図プロット・実機スポーン安定性テスト CLI
├── core/                 # scenario.py, iss_phase.py, spawn_pose.py, aggregate.py, plotting.py
├── ros/                  # goal_client.py, motion_driver.py, params.py, preflight.py, recorder.py, spawner.py, tf_cache.py, trial_setup.py
├── recording/            # schema.py, csv_writer.py, log_scan.py
├── metrics/              # summary.py, mesh_distance.py, clearance.py, direct_force.py, look_at.py, phases.py, tracking.py, trajectory.py, wrench_usage.py
└── tests/                # test_gazebo_eval.py
```

## 対応手法（13 手法）と姿勢モード

`--method` には以下の 13 手法（または全手法を展開する `all`）を指定できます．すべてのパラメータは `guidance.motion_profile=custom` 上で [gnc_py/config/gnc_params.yaml](../gnc_py/config/gnc_params.yaml) のキーへ自動マッピングされます．

<details>
<summary>対応手法一覧（13 手法・look_at 互換性）</summary>

| 区分 | 手法名 | 大域経路 | 速度パラメータ | `look_at` 対応 |
| --- | --- | --- | --- | --- |
| Replan（サンプリング） | `replan_rrt_star` | `astar` | `guidance.rrt_star_lookahead_m`（`1.8 * speed`） | 対応 |
| Replan（局所再計画） | `replan_minco` | `astar` | `guidance.minco_local_max_vel`（`minco_obstacle_avoidance=true`） | 非対応 |
| Replan（局所再計画） | `replan_gcopter` | `astar` | `guidance.gcopter_local_max_vel` | 非対応 |
| Replan（局所再計画） | `replan_gusto` | `astar` | `guidance.gusto_local_max_vel` | 非対応 |
| Replan（局所再計画） | `replan_ct_scvx` | `astar` | `guidance.ct_scvx_local_max_vel` | 非対応 |
| Replan（局所再計画） | `replan_corridor_qp` | `astar` | `guidance.corridor_qp_local_max_vel` | 非対応 |
| Replan（局所再計画） | `replan_astrobee_qp` | `astar` | `guidance.astrobee_qp_local_max_vel` | 非対応 |
| Replan（局所再計画） | `replan_dynus` | `astar` | `guidance.dynus_local_max_vel` | 対応 |
| DirectForce（10 Hz 直接力） | `direct_dial_mpc` | `astar` | `guidance.dial_mpc_local_max_vel` | 非対応 |
| DirectForce（10 Hz 直接力） | `direct_mppi` | `astar` | `guidance.mppi_local_max_vel` | 非対応 |
| DirectForce（10 Hz 直接力） | `direct_ipc` | `astar` | `guidance.ipc_local_max_vel` | 非対応 |
| Static（一括計画） | `static_minco` | `straight` | `guidance.target_speed` | 非対応 |
| Static（一括計画） | `static_toppra` | `straight` | `guidance.target_speed` | 非対応 |

</details>

## 障害物配置 SSOT

障害物配置は [offline_eval/configs/patterns.yaml](../offline_eval/configs/patterns.yaml) を Single Source of Truth（SSOT）として読み込みます（パターン名は大文字・小文字を区別しません）．各試行では ISS 振動位相（`--spawn-phase`，既定 `280.0 deg`）を揃えて物理ありで 1 回のみスポーンし，試行終了時に自動削除します．

| パターン名 | 内容 |
| --- | --- |
| `none` | 障害物なし（JEM 壁面のみ） |
| `a` / `b` / `c` | `score_manager`（`rules.yaml`）準拠の宇宙飛行士配置（1〜2 体） |
| `slalom_1` / `slalom_2` / `slalom_3` | JEM 通路スラローム配置（1〜3 体） |
| `h1` / `h2` / `h3` | ホールドアウト配置（2〜3 体） |

## 使い方（バッチ自動試行）

いずれのコマンドも，Gazebo シミュレータ・`gnc_bringup.launch.py`・`guidance.launch.py`・`virtual_camera.launch.py` を起動した状態でリポジトリルートから実行します．

実行前にノード・トピック・深度レンジ・残留障害物を確認します（試行は行いません）．

```sh
python3 gazebo_eval/run_trial.py --pattern a --method replan_minco --preflight-only
```

複数パターン・複数手法でバッチ自動試行を実行します．

```sh
python3 gazebo_eval/run_trial.py --pattern a b c --method replan_minco replan_gcopter direct_dial_mpc --speed 0.15 --repeat 3
```

13 手法すべてを一括評価する場合は `--method all` を指定します．

```sh
python3 gazebo_eval/run_trial.py --pattern a --method all --speed 0.15 --repeat 1
```

`look_at` 姿勢モード（対応手法：`replan_rrt_star`，`replan_dynus`）で評価する場合は，`--attitude-mode look_at` と注視先を指定します．注視先は次のいずれかです．

| 注視先 | 指定 | 備考 |
| --- | --- | --- |
| 固定点（`iss_body` 内） | `--look-at-pos X Y Z` | スポーン不要．最も簡単 |
| 常に配信される TF フレーム | `--look-at-frame <地点名>`（`gnc_py/maps/iss_location.yaml` の地点，例: `capture_point_1_2`） | スポーン不要 |
| パターンが出す目印 | `--pattern look_marker --look-at-frame look_target` | 経路外に小さな箱を出し，`publish_tf` で `look_target` を配信する |
| 持ち運び物体（ノートパソコン） | `--pattern laptop --look-at-frame laptop` | `intball2_common` のテンプレート（`models/laptop.sdf`）から，試行ごとにスポーン・削除する．Gazebo 側のコンテナが Fuel のモデルを取得できる必要がある |

```sh
python3 gazebo_eval/run_trial.py --pattern laptop --method replan_dynus --speed 0.15 --attitude-mode look_at --look-at-frame laptop --repeat 3
```

パターン YAML の `type: object` は，`intball2_programs` の `models/<model>.sdf`（`laptop` など）から持ち運び物体を出します（メッシュは `gnc` に置かず，`intball2_common` を参照）．`size` は外形の箱で，距離計算・事前検証に使い，`collision: true` のときだけ衝突を付けます（既定は衝突なし）．対応する `model` は，`intball2_programs` の `models/` にある SDF 名です．

注視先のフレームが TF になく，パターンも配信しない場合は，開始前チェック（`look_at target`）で失敗します．guidance は注視先がないと注視を行わずに走るため，チェックがないと注視を検証していない試行が成功として残ります．

複数回の実行ディレクトリを後から再集計する場合は `gazebo_eval.core.aggregate` を実行します．

```sh
python3 -m gazebo_eval.core.aggregate gazebo_eval/results/<run_dir> --table
```

## 新配置・新障害物の作成と事前検証（`check_patterns.py`）

新しい配置や直方体障害物（`type: box`）を追加する場合，別 YAML ファイルに `patterns:` を記述し，`run_trial.py` を回す前に `check_patterns.py` で壁面・障害物同士・start/goal 機体との干渉を検証できます．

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

### 動的障害物（`motion`）と TF 配信（`publish_tf`）

各障害物エントリには任意で `publish_tf`・`tf_frame`・`motion` を指定できます（省略時は静止・TF なし）．

- `publish_tf: true`: `/gazebo/model_states` の実姿勢から `iss_body -> <tf_frame>`（既定は `slot` 名）を 20 Hz・sim time で配信します（`gnc_py/maps/iss_location.yaml` の既存フレーム名と重複する場合は事前検証で失敗させます）．
- `motion`:
  - `mode: physics`: トリガー発火時に ISS 回転成分を含む厳密ワールド初速を 1 回だけ付与します（`profile: linear` のみ許可，`sine` / `waypoints` 指定時は YAML 読込時に `ValueError`）．
  - `mode: kinematic`: トリガー発火後 20 Hz で `SetModelState` により逐次更新します（`linear` / `sine` / `waypoints` 全対応）．
  - `trigger.type`: `immediate` / `time`（`after_departure_s`）/ `distance`（`within_m` で発火・ラッチ）．

### 1. 精密 FCL クリアランス検証（Gazebo 不要）

`iss/jpm.dae`・`human_obstacles/*.dae`・`Int-Ball2_*.dae`・`fcl.Box` による厳密な表面間距離を計算し，壁面（既定 `>= 0.05 m`）・移動軌道サンプル点と壁面（`waypoints` 全点・`sine` 1 周期・`linear` 既定 `0..10 s`）・障害物間（既定 `>= 0.05 m`）・start/goal 機体（既定 `>= 0.10 m`），および `publish_tf` フレーム重複の PASS/FAIL 表を表示します．

```sh
python3 gazebo_eval/check_patterns.py --pattern custom_corridor --pattern-file /tmp/custom_patterns.yaml
```

### 2. 三面図プレビュー出力（`--plot`）

XY（上面）・YZ（側面）・XZ（正面）の 3 面図 PNG を出力し，JEM 壁断面・start→goal 経路・障害物外形・クリアランスを視覚的に確認します．

```sh
python3 gazebo_eval/check_patterns.py --pattern custom_corridor --pattern-file /tmp/custom_patterns.yaml --plot /tmp/custom_3view.png
```

### 3. 実機スポーン安定性テスト（`--live-gazebo`）

稼働中の Gazebo に物理ありで一時スポーンし，既定 `1.5 s` 間の最大並進速度（`<= 0.20 m/s`）および初期位置からの最大変位（`<= 0.15 m`）で壁接触による吹き飛びやガクガクを検知します（終了時に自動削除）．

```sh
python3 gazebo_eval/check_patterns.py --pattern custom_corridor --pattern-file /tmp/custom_patterns.yaml --live-gazebo
```

検証に通過したら，`--pattern-file` を指定して `run_trial.py` でバッチ試行を実行します．

```sh
python3 gazebo_eval/run_trial.py --pattern custom_corridor --pattern-file /tmp/custom_patterns.yaml --method replan_gcopter --speed 0.15
```

## 出力ファイル（`RECORDING_VERSION = 4`）

既定では `gazebo_eval/results/<run_dir>/`（`.gitignore` 対象）に以下が出力されます．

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

## 単体テスト

`gazebo_eval` の単体テストを実行します．

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest gazebo_eval/tests/test_gazebo_eval.py
```
