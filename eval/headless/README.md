# eval/headless

`sobits_intball2_gnc` 向けの軽量・純 Python 閉ループ評価ハーネスです．Gazebo を起動せずに本体プランナと JAXA 制御器を直接呼び出して評価できます（`COLCON_IGNORE` 配置済みのため `colcon build` 対象外）．

## 使い方

いずれのコマンドも，`sobits_intball2_gnc` および `sobits_intball2_gnc_cpp` が import 可能な環境で**リポジトリルート**から実行します．

スモーク設定で短時間の閉ループ評価を実行します．

```sh
python3 eval/headless/run_benchmark.py --config eval/headless/configs/smoke.yaml --out-dir /tmp/headless_eval_smoke
```

単一試行で手法・Level・障害物パターン・SFC バックエンドを指定して実行します．

```sh
python3 eval/headless/run_benchmark.py --single-trial --method replan_gcopter --level 3 --pattern a --sfc-backend firi
```

出力ディレクトリから結果の Markdown 集計表を生成します（`look_at` 指標が含まれる場合は関連列を自動追加します）．

```sh
python3 eval/headless/gen_table.py /tmp/headless_eval_smoke
```

個別試行のディレクトリを指定して，3D 軌跡画像（`trajectory_3d.png`）とアニメーション（`trajectory_3d.gif`）を出力します（`--png` / `--gif` で出力先を変更可能）．

```sh
python3 eval/headless/tools/plot_trial_3d.py /tmp/headless_eval_smoke/direct_dial_mpc__pat_a__L3__s0
```

<img src="../../docs/images/trajectory_3d_sample.gif" alt="plot_trial_3d による3D軌跡アニメーション例" width="520">

## 評価レベル（Level 1〜4）

`--level`（または設定 YAML の `levels`）で環境の忠実度と外乱条件を切り替えます（定義元：[core/scenarios.py](core/scenarios.py) の `LEVEL_SPECS`）．

| Level | 名称 | 知覚モード | ドリフト | 深度ノイズ | 推力倍率 | 状態ノイズ（位置 / 速度） | 計算遅延（既定） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1` | `walls_only` | `none`（JEM 壁のみ） | OFF | 0 m | 1.00 | 0 / 0 | OFF |
| `2` | `known_obstacles` | `oracle`（既知障害物） | OFF | 0 m | 1.00 | 0 / 0 | OFF |
| `3` | `realistic` | `camera`（深度カメラ） | ON | 0.005 m | 1.00 | 0 / 0 | OFF |
| `4` | `perturbed` | `camera`（深度カメラ） | ON | 0.015 m | 0.90 | 0.005 m / 0.003 m/s | ON |

- 計算遅延は `--compute-latency` / `--no-compute-latency` で明示的に切り替えられます．決定論的な再現評価を行う場合は，ホスト負荷の影響を避けるため `--latency-override-ms <ms>` を指定してください．

## 対応手法（8 手法）と設定ファイル

| 区分 | 登録モード名 | 備考 |
| --- | --- | --- |
| DirectForce（10 Hz 直接並進力） | `direct_dial_mpc`，`direct_ipc` | `direct_ipc` の既定 SFC は `firi` |
| Replan（1 Hz 局所再計画） | `replan_gcopter`，`replan_gusto`，`replan_scvx`，`replan_rrt_star` | `replan_gcopter` の既定 SFC は `box` / `replan_rrt_star` のみ `look_at` 対応 |
| Static（一括計画） | `static_minco`，`static_min_snap` | 障害物なし・既知経路向け |

- **SFC バックエンドの上書き**：`replan_gcopter`・`direct_ipc` は設定 YAML の `sfc_backend` または `--sfc-backend {box,emvp,firi}` で切り替えられます．
- **`look_at` 姿勢モード**：`attitude_mode: look_at`（`--look-at-target` / `--look-at-frame`）は現在 `replan_rrt_star` のみ対応しており，他手法で指定した場合は入口ガードにより `ValueError` で拒否されます．

| 設定ファイル（`configs/`） | 用途 |
| --- | --- |
| [configs/patterns.yaml](configs/patterns.yaml) | `eval/headless/`・`eval/gazebo/` 共通の障害物配置定義 |
| [configs/smoke.yaml](configs/smoke.yaml) | 短時間の動作確認用スモーク設定 |
| [configs/level3_sim.yaml](configs/level3_sim.yaml) | Level 3（未知障害物・計算遅延 OFF）標準評価設定 |
| [configs/level3_holdout.yaml](configs/level3_holdout.yaml) | Level 3 ホールドアウトシナリオ評価設定 |
| [configs/level4_robustness.yaml](configs/level4_robustness.yaml) | Level 4（未知障害物・計算遅延 ON・複合外乱）ロバスト性評価設定 |

## 障害物パターン・カスタマイズ・詳細仕様

<details>
<summary>共通障害物パターン一覧（patterns.yaml）</summary>

障害物配置は [configs/patterns.yaml](configs/patterns.yaml) に一元管理しており，[eval/gazebo/](../gazebo/README.md) と共通利用します（パターン名は大文字・小文字を区別しません）．

| パターン名 | 内容 |
| --- | --- |
| `none` | 障害物なし（JEM 壁面のみ） |
| `a` / `b` / `c` | `score_manager`（`rules.yaml`）準拠の宇宙飛行士配置（1〜2 体） |
| `slalom_1` / `slalom_2` / `slalom_3` | JEM 通路スラローム配置（1〜3 体） |
| `h1` / `h2` / `h3` | ホールドアウト配置（2〜3 体） |
| `look_marker` / `laptop` | `look_at` 姿勢モード用注視ターゲット（TF フレーム配信あり） |

</details>

<details>
<summary>新配置・新障害物の追加方法（--pattern-file）</summary>

障害物要素は `type: mesh`（`.dae` メッシュ）と `type: box`（直方体）に対応し，任意の動的障害物・TF 配信フィールドも指定できます（省略時は静止・TF なし）．

- `publish_tf: true` / `tf_frame`：省略時は `slot` 名を使用（`gnc_py/maps/iss_location.yaml` の既存フレーム名と重複不可）
- `motion`：`mode`（`physics` は `profile: linear` のみ / `kinematic` は逐次更新），`trigger`（`immediate` / `time` + `after_departure_s` / `distance` + `within_m`），`profile`（`linear` / `sine` / `waypoints`）

別 YAML ファイルに `patterns:` マッピングを記述します．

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
      size: [0.4, 0.4, 0.6]
      position: [11.1, -6.8, 5.0]
      rotation_rpy: [0.0, 0.0, 0.0]
      mass: 2.0
```

`--pattern-file` で作成した YAML を指定して単一試行を実行します．

```sh
python3 eval/headless/run_benchmark.py --single-trial --method replan_gcopter --level 3 --pattern custom_corridor --pattern-file /tmp/custom_patterns.yaml
```

</details>

<details>
<summary>新手法（アダプタ）の追加方法</summary>

`gnc_py/` や `gnc_cpp/` を変更せず（`colcon build` 不要），`eval/headless/` 内だけで新しいプランナを試作・評価できます．

1. `eval/headless/adapters/` 配下に新規ファイルを作成し，[adapters/base.py](adapters/base.py) の `PlannerAdapter` を継承して `initialize(snapshot)` と `step(t, pos, vel, quat, snapshot) -> PlannerCommand` を実装します．
2. クラスまたはファクトリに `@register_adapter("<name>")` を付与し，[adapters/__init__.py](adapters/__init__.py) に 1 行の import を追加します．
3. 追加した手法名を指定して単一試行を実行します．

```sh
python3 eval/headless/run_benchmark.py --single-trial --method <name> --level 3 --pattern a
```

</details>

<details>
<summary>参照する本体設定ファイルと人体メッシュ探索</summary>

機体物理・制御器・カメラ・GNC・ESDF の各パラメータは，リポジトリ内の公式設定ファイルを直接読み込みます．

- [gnc_py/config/jaxa_control.yaml](../../gnc_py/config/jaxa_control.yaml)
- [gnc_py/config/virtual_camera.yaml](../../gnc_py/config/virtual_camera.yaml)
- [gnc_py/config/gnc_params.yaml](../../gnc_py/config/gnc_params.yaml)
- `gnc_py/maps/jem_esdf.{npy,json}`
- [eval/headless/configs/patterns.yaml](configs/patterns.yaml)

人体障害物メッシュの探索順序：

- **優先モード（`.dae`）**：`intball2_programs/media/meshes/human_obstacles/*.dae` を `ament_index_python`・`AMENT_PREFIX_PATH`・`INTBALL2_HUMAN_MESH_DIR`・`--mesh-dir` から自動探索します．
- **フォールバックモード（`capsule`）**：`intball2_programs` 未導入環境では，手続き的なカプセル三角メッシュを自動生成します．

</details>

## 単体テスト

`eval/headless` の全単体テストを実行します．

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest eval/headless/tests
```
