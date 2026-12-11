# offline_eval

`sobits_intball2_gnc` 向けの軽量・純 Python 閉ループ評価ハーネスです．`COLCON_IGNORE` を配置しているため，`colcon build` / `colcon list` の対象からは自動的に除外されます．

## Single Source of Truth（SSOT）参照

機体物理・制御器・カメラ・GNC・ESDF の各パラメータは，リポジトリ内の公式設定ファイルを直接読み込みます．

- [gnc_py/config/jaxa_control.yaml](../gnc_py/config/jaxa_control.yaml)
- [gnc_py/config/virtual_camera.yaml](../gnc_py/config/virtual_camera.yaml)
- [gnc_py/config/gnc_params.yaml](../gnc_py/config/gnc_params.yaml)
- `gnc_py/maps/jem_esdf.{npy,json}`
- [offline_eval/configs/patterns.yaml](configs/patterns.yaml)（`offline_eval/`・`gazebo_eval/` 共通の障害物配置 SSOT）

### 登録済みプランナ（13 手法）

各アダプタは `sobits_intball2_gnc` 本体のプランナと JAXA 制御器を直接呼び出し，ソルバ実装を重複させません．

| 区分 | 登録モード名 |
| --- | --- |
| DirectForce（10 Hz 直接並進力） | `direct_dial_mpc`，`direct_mppi`，`direct_ipc` |
| Replan（1 Hz 局所再計画） | `replan_gcopter`，`replan_gusto`，`replan_ct_scvx`，`replan_corridor_qp`，`replan_astrobee_qp`，`replan_dynus`，`replan_rrt_star` |
| Static（一括計画） | `static_minco`，`static_toppra`，`static_min_snap` |

## 設定ファイル（`configs/`）

| ファイル | 用途 |
| --- | --- |
| [configs/patterns.yaml](configs/patterns.yaml) | 共通障害物配置 SSOT（`none` / `a`–`c` / `slalom_1`–`slalom_3` / `h1`–`h3`） |
| [configs/smoke.yaml](configs/smoke.yaml) | 短時間の動作確認用スモーク設定 |
| [configs/level3_sim.yaml](configs/level3_sim.yaml) | Level 3（未知障害物・計算遅延）標準評価設定 |
| [configs/level3_holdout.yaml](configs/level3_holdout.yaml) | Level 3 ホールドアウトシナリオ評価設定 |
| [configs/level4_robustness.yaml](configs/level4_robustness.yaml) | Level 4（未知障害物・計算遅延・複合外乱）ロバスト性評価設定 |

## 使い方

いずれのコマンドもリポジトリルートから実行します（`sobits_intball2_gnc` および `sobits_intball2_gnc_cpp` が import 可能な環境）．

### 1. スモーク実行

スモーク設定で閉ループ評価を実行します．

```sh
python3 offline_eval/run_benchmark.py --config offline_eval/configs/smoke.yaml --out-dir /tmp/offline_eval_smoke
```

### 2. Markdown 集計表の生成

出力ディレクトリから結果の Markdown 表を生成します．

```sh
python3 offline_eval/gen_table.py /tmp/offline_eval_smoke
```

試行ごとの `metrics.json` に `look_at` 指標が含まれる場合，`gen_table.py` は `look_at` 集計列（`Theta RMS`，`FOV Drop Max`，`Att RMS`，`Vis-FOV`，`LOS Occ`，`Omega Viol`，`Torque Sat`）を自動的に追加します．

### 3. 3D 軌跡 PNG・GIF アニメーションの生成

個別試行のディレクトリを指定して，3D 軌跡画像（`trajectory_3d.png`）とアニメーション（`trajectory_3d.gif`）を出力します（`--png` / `--gif` で出力先を変更可能）．

```sh
python3 offline_eval/tools/plot_trial_3d.py /tmp/offline_eval_smoke/direct_dial_mpc__pat_a__L3__s0
```

## 人体障害物メッシュの自動探索

- **優先モード（`.dae`）**: `gnc_py/config/virtual_camera.yaml` と同じ `intball2_programs` パッケージ共有ディレクトリ（`intball2_programs/media/meshes/human_obstacles/*.dae`）を，`ament_index_python`・`AMENT_PREFIX_PATH`・環境変数 `INTBALL2_HUMAN_MESH_DIR` または `--mesh-dir` から自動探索します．
- **フォールバックモード（`capsule`）**: `intball2_programs` が未導入の環境では，外部バイナリを同梱せずに手続き的なカプセル三角メッシュを自動生成します．

## 新手法の追加方法

`gnc_py/` や `gnc_cpp/` を変更せず（`colcon build` も不要），`offline_eval/` 内だけで新しいプランナを試作・評価できます．

1. `offline_eval/adapters/` 配下に新規ファイルを作成し，[adapters/base.py](adapters/base.py) の `PlannerAdapter` を継承して `initialize(snapshot)` と `step(t, pos, vel, quat, snapshot) -> PlannerCommand` を実装します（軌道生成手法は `pos_des` / `vel_des` / `acc_des` / `q_des_override`，直接並進力制御手法は `direct_force_world` を返します）．
2. クラスまたはファクトリに `@register_adapter("<name>")` を付与し，[adapters/__init__.py](adapters/__init__.py) に 1 行の import を追加します．
3. 追加した手法名を指定して単一試行で即座に実行します．

```sh
python3 offline_eval/run_benchmark.py --single-trial --method <name> --level 3 --pattern a
```

## 新配置・新障害物の追加方法

障害物配置は [configs/patterns.yaml](configs/patterns.yaml) に一元管理しており，`offline_eval/` と [gazebo_eval/](../gazebo_eval/README.md) の両方で共通利用されます．パターン名は大文字・小文字を区別しません（例：`A` と `a` は同一）．

| パターン名 | 内容 |
| --- | --- |
| `none` | 障害物なし（JEM 壁面のみ） |
| `a` / `b` / `c` | `score_manager`（`rules.yaml`）準拠の宇宙飛行士配置（1〜2 体） |
| `slalom_1` / `slalom_2` / `slalom_3` | JEM 通路スラローム配置（1〜3 体） |
| `h1` / `h2` / `h3` | ホールドアウト配置（2〜3 体） |

障害物要素は次の 2 種類に対応しています．

- `type: mesh`: `.dae` メッシュ障害物（`mesh`，`position: [x, y, z]`，`rotation_rpy: [r, p, y]`，任意の `slot`）
- `type: box`: 直方体障害物（`size: [sx, sy, sz]`，`position: [x, y, z]`，`rotation_rpy: [r, p, y]`，任意の `mass`・`slot`）
- 任意の動的障害物・TF 配信フィールド（省略時は静止・TF なし，`offline_eval/` でも `distance` トリガや動的 `look_at` 追従 `--look-at-frame` を含め完全対応）：
  - `publish_tf: true` および任意の `tf_frame`（省略時は `slot` 名を使用，`gnc_py/maps/iss_location.yaml` の既存フレーム名と重複不可）
  - `motion`: `mode`（`physics` は初速 1 回付与のため `profile: linear` のみ許可 / `kinematic` は逐次更新），`trigger`（`immediate` / `time` + `after_departure_s` / `distance` + `within_m`），`profile`（`linear` + `velocity` / `sine` + `amplitude`, `period_s` / `waypoints` + `points`, `speed_mps`, `loop`）

新しい配置や障害物を試す場合は，別 YAML ファイルに `patterns:` マッピングを記述します．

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
python3 offline_eval/run_benchmark.py --single-trial --method replan_gcopter --level 3 --pattern custom_corridor --pattern-file /tmp/custom_patterns.yaml
```

## 単体テスト

オフライン評価ハーネスの単体テストを実行します．

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest offline_eval/tests/test_offline_eval.py
```
