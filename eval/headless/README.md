# eval/headless

Gazebo を起動せずに CPU のみの PC で Int-Ball2 の自律飛行・障害物回避を高速に試し，3D での挙動確認と定量評価を行えるオフライン評価ツールです．本体のプランナと制御器をそのまま呼び出すため，設計変更のスクリーニングや回帰確認を短時間で回せます．

## クイックスタート

いずれのコマンドも，`sobits_intball2_gnc` および `sobits_intball2_gnc_cpp` が import 可能な環境で**リポジトリルート**から実行します．

まず，スモーク設定で短時間の閉ループ評価を実行します．

```sh
python3 eval/headless/run_benchmark.py --config eval/headless/configs/smoke.yaml --out-dir /tmp/headless_eval_smoke
```

続いて，出力ディレクトリから結果の Markdown 集計表を生成します（`look_at` 指標が含まれる場合は関連列を自動追加します）．

```sh
python3 eval/headless/gen_table.py /tmp/headless_eval_smoke
```

## 目的別の使い方

### 動きを見る（3D ライブ視聴・録画・画像/GIF 出力）

任意依存の `rerun-sdk`（`pip install "rerun-sdk>=0.20,<0.23"`）を導入すると，実行中の 3D ライブ視聴が利用できます（未導入時も通常評価はそのまま動作します）．

```sh
python3 eval/headless/run_benchmark.py --single-trial --method replan_space_gcopter_wls --level nominal --pattern a --rerun-live --rerun-speed 1.0 --rerun-hz 15
```

<img src="../../docs/images/rerun_live_viewer.png" alt="Rerun による 3D ライブビューア表示例" width="760">

ライブ表示の代わりに `.rrd` ファイルへ録画する場合は `--rerun-save` を指定します．

```sh
python3 eval/headless/run_benchmark.py --single-trial --method replan_space_gcopter_wls --level nominal --pattern a --rerun-save /tmp/trial.rrd
```

個別試行のディレクトリを指定して，3D 軌跡画像（`trajectory_3d.png`）とアニメーション（`trajectory_3d.gif`）を出力します（`--png` / `--gif` で出力先を変更可能）．

```sh
python3 eval/headless/tools/plot_trial_3d.py /tmp/headless_eval_smoke/replan_space_gcopter_wls__pat_a__nominal__s0
```

<img src="../../docs/images/trajectory_3d_sample.gif" alt="plot_trial_3d による3D軌跡アニメーション例" width="520">

### 条件を変えて試す（プロファイル・手法・障害物パターン）

`--level`（または設定 YAML の `levels`）で環境の忠実度と外乱条件を切り替えます．全試行が未知障害物・深度カメラ前提で実行されます．

| 名前 | 主な用途 | 深度ノイズ | 計算遅延（既定） | 公式プラントモデル |
| --- | --- | --- | --- | --- |
| `nominal` | 標準条件での高速な機能・性能確認 | 0.005 m | OFF | OFF |
| `realistic` | 外乱・気流・遅延を含むロバスト性評価 | 0.015 m | ON（既定 50 ms） | ON |

単一試行で手法・プロファイル・障害物パターン・SFC バックエンド（`box` / `emvp` / `firi`）を指定して実行します．

```sh
python3 eval/headless/run_benchmark.py --single-trial --method replan_space_gcopter_wls --level nominal --pattern a --sfc-backend firi
```

登録済みの対応手法一覧は `--list-methods` で確認できます．

```sh
python3 eval/headless/run_benchmark.py --list-methods
```

決定論的な再現評価を行う場合は，ホスト負荷の影響を避けるため `--latency-override-ms <ms>` で計算遅延を固定し，必要に応じて `--max-vel <m/s>` で目標速度上限を上書きできます（計算遅延自体の ON/OFF は `--compute-latency` / `--no-compute-latency` で切替可能）．

```sh
python3 eval/headless/run_benchmark.py --single-trial --method replan_space_gcopter_wls --level realistic --pattern a --latency-override-ms 50 --max-vel 0.2
```

- **並列実行**：`--workers <N>` で複数試行を並列実行します（`--rerun-live` 指定時は `workers=1` に固定）．
- **再開・再試行・上書き**：既存の `--out-dir` に対して `--resume` で完了済み試行をスキップして再開し，`--retry-errors` を併用すると `metrics.json` に `error` を含む試行を退避して再実行します．結果を上書きする場合は `--overwrite` を指定します．
- **安全な途中停止**：`--stop-file <path>` を指定し，実行中にそのファイルを作成すると新規試行の投入を停止して安全に終了します．
- **`look_at` 姿勢モード**：`attitude_mode: look_at`（`--look-at-target` / `--look-at-frame`）は現在 `replan_rrt_star` と `static_min_snap` のみ対応しており，他手法では入口ガードにより `ValueError` で拒否されます．

### Gazebo の結果と比較する

Gazebo 検証パターンを直接参照するスクリーニング設定（`screening.yaml`）を実行します（`.dae` 人体メッシュが導入された環境向けです）．

```sh
python3 eval/headless/run_benchmark.py --config eval/headless/configs/screening.yaml --out-dir /tmp/headless_eval_screening
```

続けて，アーカイブ済み Gazebo ベースラインと Headless 出力を突き合わせてパリティ比較表を生成します．

```sh
python3 eval/headless/compare_gazebo_parity.py --headless-json /tmp/headless_eval_screening
```

## 設定ファイル一覧

`eval/headless/configs/` 配下の全 9 ファイルと用途です．

| 設定ファイル（`configs/`） | 用途 |
| --- | --- |
| [configs/patterns.yaml](configs/patterns.yaml) | `eval/headless/`・`eval/gazebo/` 共通の障害物配置定義 |
| [configs/generalization_patterns.yaml](configs/generalization_patterns.yaml) | 汎化評価用の追加障害物・動的障害物パターン定義 |
| [configs/screening.yaml](configs/screening.yaml) | Gazebo 検証パターン（`eval/gazebo/configs/`）を直接参照する 6 シナリオのスクリーニング設定 |
| [configs/smoke.yaml](configs/smoke.yaml) | 短時間の動作確認用スモーク設定 |
| [configs/nominal_sim.yaml](configs/nominal_sim.yaml) | `nominal`（公称モデル一致・計算遅延 OFF）標準評価設定 |
| [configs/nominal_holdout.yaml](configs/nominal_holdout.yaml) | `nominal` ホールドアウトシナリオ評価設定 |
| [configs/realistic_robustness.yaml](configs/realistic_robustness.yaml) | `realistic`（公式プラントモデル・外乱あり・計算遅延 ON）ロバスト性評価設定 |
| [configs/realistic_generalization.yaml](configs/realistic_generalization.yaml) | `realistic` 汎化評価設定 |
| [configs/realistic_generalization_cross.yaml](configs/realistic_generalization_cross.yaml) | `realistic` 交差・動的障害物汎化評価設定 |

## 詳細仕様・開発者向け

<details>
<summary>評価プロファイル・対応手法の詳細（LEVEL_SPECS / _PRESETS）</summary>

評価プロファイルの定義元は [core/scenarios.py](core/scenarios.py) の `LEVEL_SPECS`（`LevelSpec`）です．

| 名前 | `perception_mode` | `enable_drift` | `depth_noise_std_m` | `force_scale` | `pos_noise_std_m` | `vel_noise_std_mps` | `enable_compute_latency` | `default_compute_latency_ms` | `official_plant` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `nominal` | `camera` | `True` | `0.005` | `1.0` | `0.0` | `0.0` | `False` | `0.0` | `False` |
| `realistic` | `camera` | `True` | `0.015` | `1.0` | `0.0` | `0.0` | `True` | `50.0` | `True`（[core/plant/official_plant.py](core/plant/official_plant.py)） |

手法定義は [core/method_presets.py](core/method_presets.py) の `_PRESETS`（`MethodPreset`）で一元管理され，全手法が [core/executor_harness.py](core/executor_harness.py) の `InMemoryGncHarness` → 本番 `GuidanceExecutor` を経由して実行されます．

| 区分 | 登録モード名 | 備考 |
| --- | --- | --- |
| Replan（局所再計画） | `replan_space_gcopter`，`replan_space_gcopter_wls`，`replan_space_gcopter_wls_so3`，`replan_gcopter`，`replan_gusto`，`replan_scvx`，`replan_rrt_star` | `replan_space_gcopter*` はクリアランス考慮探索＋制御包絡射影有効版（`_wls` は WLS 最適推力配分，`_so3` は `SO3AttitudeController` 有効）/ `replan_rrt_star` は `look_at` 対応 |
| Static（一括計画） | `static_min_snap` | 出発点からゴールまでの直線を一度だけ計画（障害物は避けない）/ `look_at` 対応（注視点は出発時に 1 回だけ読む） |

- **SFC バックエンドの上書き**：設定 YAML の `sfc_backend` または `--sfc-backend {box,emvp,firi}` で切り替えられます（対応手法に反映）．
- **実行プロファイル（`--profile`）**：`default` または `runtime_faithful` を指定できます．
- **並列実行の隔離**：[executors/local.py](executors/local.py) は `sdlp.hpp` 対策として各試行をサブプロセス隔離で実行します．
- **`colcon build` 対象外**：本ディレクトリには `COLCON_IGNORE` を配置済みのため，`colcon build` の対象にはなりません．

</details>

<details>
<summary>自動計測メトリクス一覧（metrics.json）</summary>

各試行の終了時に `metrics.json` へ自動保存される評価指標です（定義元：[core/metrics.py](core/metrics.py)・[core/executor_harness.py](core/executor_harness.py)）．

**集計する範囲**：移動時間・追従・速度・推力・ファン・`look_at` の指標は，`eval/gazebo` と同じ**飛行区間**（スタートから `0.02 m` を超えて離れた時点〜ゴールから `0.05 m` 以内に最初に入った時点．未到達なら末尾まで）だけで集計します．出発前の向き合わせと到着後の整定は含みません．一度も出発しなかった試行は全区間で集計します．衝突・クリアランス・`arrived`・`flight_time_s`・`path_length_m` は試行全体が対象です．

> [!NOTE]
> 以前は推力・ファン・追従を試行全体で，移動時間を `0.25 m` の到着判定で集計していました．それ以前の `metrics.json` とは値を直接比べられません．

### 1. 成否・到達性

| 項目キー | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `success` | bool | 実行結果の総合合否（`core/metrics.py` では `arrived and not collision` だが，ハーネス側で `executor_status == STATUS_SUCCESS` に上書きされる） | 最重要の総合合否指標．`false` 時は `executor_status`・`arrived`・`collision` で原因を切り分ける |
| `executor_status` | str | 本番 `GuidanceExecutor` が返した終了ステータス（`STATUS_SUCCESS` 等） | タイムアウトや異常中断など，軌道幾何だけでは判別しづらい終了理由を確認する |
| `arrived` | bool | 終了時の `final_dist_m <= 0.25 m` かつ `final_speed_mps <= 0.05 m/s`（既定閾値） | ゴール収束と停止安定性を確認する．`false` ならタイムアウト・スタック・振動停止を疑う |
| `collision` | bool | `wall_collision or human_collision` | 壁・障害物のいずれかへの接触有無．`true` なら安全制約破綻 |
| `wall_collision` | bool | `min_wall_clearance_m < 0.0` | JEM 内壁との接触有無．廊下隅や知覚欠損による壁面干渉を検出する |
| `human_collision` | bool | `min_human_clearance_m < 0.0` | 障害物メッシュとの接触有無．回避失敗や動的障害物との交差を検出する |
| `final_dist_m` | m | 試行終了時刻のゴール位置とのユークリッド距離 | 未到達時の「あと何 m で届かなかったか」を把握する |
| `final_pos_error_m` | m | `final_dist_m` と同値の最終位置誤差（ハーネス側で付与） | 互換キーとして位置誤差を集計する |
| `final_speed_mps` | m/s | 試行終了時刻の並進速度ノルム | ゴール付近で減速しきれているか（オーバーシュートや振動残存の有無）を見る |
| `flight_time_s` | s | 試行開始から終了までの総飛行時間（`t[-1] - t[0]`） | 姿勢整定等も含めた全体の所要時間 |
| `travel_time_s` | s / `null` | スタートから `depart_distance_m`（`0.02 m`）離脱後，ゴールから `0.05 m` 以内へ初到達するまでの移動時間（未離脱・未到達時は `null`） | Gazebo 評価指標と整合した純粋な移動所要時間（到着後の整定を除外） |
| `path_length_m` | m | 試行全体の積算移動距離 | 迂回の大きさや蛇行・無駄な往復の有無を定量化する |
| `travel_path_length_m` | m / `null` | 上記離脱点から初到達点（未到達時は末尾）までの積算移動距離（未離脱時は `null`） | Gazebo 評価指標と整合した移動距離 |
| `pre_align_s` | s | 試行開始から最初の軌道生成時刻（`_first_traj_t`）までの経過時間（未生成時は `t[-1]`） | 離陸・初期整定や初回計画に要した待機時間を確認する |

### 2. 安全性・クリアランス・公式プラント外乱

| 項目キー | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `min_wall_clearance_m` | m | JEM 壁面 ESDF 距離から機体半径（`0.10 m`）を引いた表面クリアランス最小値 | 壁面に対する安全余裕の下限．`0.0` 未満は衝突，極端に小さい場合は壁際通過リスクあり |
| `min_human_clearance_m` | m / `null` | 障害物メッシュとの最短距離から機体半径（`0.10 m`）を引いた最小値（障害物なし時は `null`） | 障害物回避の安全余裕．`0.0` 未満は衝突，目標安全マージンとの乖離を確認する |
| `n_relaxed_total` | 回 | 再計画時に安全制約（SFC 等）を段階的に緩和した総回数 | 厳格な安全回廊で解けず制約を緩めた頻度．増加は狭隘部での苦戦を示す |
| `n_relaxed_by_layer` | dict[str, int] | 制約緩和の層（レイヤー）別の発火回数内訳 | どの安全層までフォールバックが到達したかを特定する |
| `wall_gate_blocked` | 回 | 知覚グリッドの壁面ゲート（wall gate）で遮断されたレイ数 | 壁面近傍の誤占有・ノイズ遮断が作動した回数を測る |
| `wall_gate_total` | 回 | 知覚グリッドの壁面ゲートで検査された総レイ数 | 遮断率の分母．現行ハーネスからは未連携のため既定値 `0` が出力される |
| `wall_gate_block_rate` | 比率 [0, 1] / `null` | `wall_gate_blocked / wall_gate_total`（`wall_gate_total == 0` 時は `null`） | 深度観測のうち壁面ゲートで弾かれた割合 |
| `official_plant` | bool | 公式プラントモデル（`OfficialPlantModel`）が有効だったか | `realistic` 条件の適用有無を識別する |
| `airflow_force_norm_mean` | N | 公式プラント有効時のみ出力．気流外乱力ノルムの平均値 | 気流外乱の強さを把握する |
| `hill_force_norm_mean` | N | 公式プラント有効時のみ出力．Hill 方程式に基づく微小重力外乱力ノルムの平均値 | 軌道力学外乱の強さを把握する |
| `collision_count` | 回 | 公式プラント有効時のみ出力．プラント側で記録された衝突回数 | クリアランス判定と併せて物理接触を検証する |
| `nav_delay_s` | s | 公式プラント有効時のみ出力．航法観測遅延設定値 | 評価時の遅延条件を再現記録する |

### 3. 追従精度（位置・姿勢・進行方向）

| 項目キー | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `track_err_rms_m` | m | 実位置と目標位置 `pos_des` の誤差ノルムの RMS | 軌道全体の位置追従精度．大きい場合は推力不足・外乱・急峻な目標軌道を疑う |
| `track_err_max_m` | m | 実位置と目標位置 `pos_des` の誤差ノルムの最大値 | 瞬間的な追従遅れや外乱スパイクの大きさを把握する |
| `att_err_rms_deg` | deg | 実姿勢と目標姿勢 `q_des` の測地線角度誤差の RMS | 姿勢制御の追従品質．悪化時はトルク飽和や目標姿勢の急変を確認する |
| `att_err_max_deg` | deg | 実姿勢と目標姿勢 `q_des` の測地線角度誤差の最大値 | 急旋回や外乱時の最大姿勢遅れを確認する |
| `heading_err_rms_deg` | deg / `null` | `face_travel` 時のみ算出．移動区間（速度 `>= 0.02 m/s`）でのカメラ光軸と進行方向の角度差 RMS | 進行方向を向いて飛行できているか（前方深度カメラによる未知障害物視認性）を測る |
| `heading_err_max_deg` | deg / `null` | `face_travel` 時のみ算出．同角度差の最大値 | 急加減速や切り返し時にカメラが進行方向から大きく外れていないかを確認する |
| `max_speed_mps` | m/s | 試行中の最大並進速度ノルム | 想定速度域内で運用されているかの確認 |
| `speed_violation_frac` | 比率 [0, 1] | 実速度が `ssot.max_vel_mps + 0.01 m/s` を超過したステップ割合 | 速度上限の遵守率．`> 0` なら目標速度設定や減速制御に改善余地がある |
| `attitude_mode` | str | 試行で使用した姿勢制御モード（`face_travel` / `look_at`） | `heading_err_*` や `look_at` 指標の有効条件を識別する |

### 4. アクチュエータ負荷・飽和

| 項目キー | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `fan_duty_mean` | 比率 [0, 1] | 飛行区間の全 8 ファンの平均デューティ比 | 飛行全体の推力負荷水準を比較する |
| `fan_saturation_frac` | 比率 [0, 1] | 8 ファンのうち 1 基でも `duty >= 0.989`（Gazebo 基準と共通）に達したステップ割合 | 制御入力がハードウェア上限に張り付いている時間割合．`> 0` は推力/トルク余裕不足のサイン |
| `n_saturation_triggered` | 回 | `alloc_saturated == True` またはいずれかのファンが `duty >= 0.989` に達した制御ステップ数 | 飽和発生回数の絶対値を確認する |
| `zero_dropouts` | 回 | 全 8 ファンの `duty` が同時に 0 となった回数（`t=0` の制御開始前初期サンプルを除く） | 飛行中の意図しない制御出力途絶を検出する |
| `wrench_usage_p95` | 無次元比率 | 指令レンチ（`[force_body_cmd, torque_body_cmd]`）の物理包絡使用率 95 パーセンタイル | 定常〜高負荷時の物理限界に対する余裕（`1.0` が物理包絡境界） |
| `wrench_usage_max` | 無次元比率 | 同指令レンチ使用率の最大値 | ピーク負荷が物理限界を超えていないか（`> 1.0` は実現不能な指令の生成）を確認する |
| `actual_wrench_usage_p95` | 無次元比率 / `null` | アロケータ出力後の実発生レンチの物理包絡使用率 95 パーセンタイル | 飽和クリップ後に実際に機体へ加わった負荷水準を測る |
| `actual_wrench_usage_max` | 無次元比率 / `null` | 同実発生レンチ使用率の最大値 | 指令値 `wrench_usage_max` と比較してクリップによる損失を確認する |
| `proj_alpha_lt1_count` | 回 | 軌道包絡射影（`trajectory_envelope_projection`）が作動し縮小率 `< 1` となったステップ数 | 現行ハーネスからは未連携のため既定値 `0` が出力される |
| `proj_alpha_lt1_rate` | 比率 [0, 1] | `proj_alpha_lt1_count / proj_step_count`（`proj_step_count == 0` 時は `0.0`） | 現行ハーネスからは未連携のため既定値 `0.0` が出力される |

### 5. 計算時間・遅延・再計画・Gatekeeper

| 項目キー | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `solve_mean_ms` / `solve_p95_ms` / `solve_max_ms` | ms | `solve_time_ms > 0` の全ソルブ時間の平均・95 パーセンタイル・最大値 | プランナの計算負荷と最悪計算時間を把握する（再計画周期内に収まるか） |
| `adopted_solve_mean_ms` / `adopted_solve_p95_ms` / `adopted_solve_max_ms` | ms | 実際に採用された計画のソルブ時間平均・95 パーセンタイル・最大値 | 現行ハーネスからは未連携のため既定値 `0.0` が出力される |
| `plan_lag_mean_ms` / `plan_lag_p95_ms` / `plan_lag_max_ms` | ms | 計画開始から採用までの実遅延（`plan_lag_ms`）の平均・95 パーセンタイル・最大値 | 遅延が大きいほど状態推定とのズレが増え，追従誤差や衝突リスクが高まる |
| `replan_count` | 回 | 再計画の実行回数 | 飛行時間に対して意図通りの周期で再計画が回っているかを確認する |
| `replan_failures` | 回 | 再計画の失敗回数（互換キー `replan_failed` も同値） | 数値最適化の収束失敗や経路探索不能の頻度．`> 0` はロバスト性低下の要因 |
| `emergency_brake_dwell_s` | s | プランナ側の緊急ブレーキ（`emergency_brake`）総滞在時間 | 危険回避のための急制動が作動した時間 |
| `gatekeeper_emergency_brake_dwell_s` | s | Gatekeeper の緊急ブレーキ（`gatekeeper_emergency_brake_active`）総滞在時間 | Gatekeeper が危険と判定して非常停止を掛けた時間 |
| `backup_stop_dwell_s` | s | Gatekeeper のバックアップ停止（`backup_stop_active`）総滞在時間 | 安全な代替軌道（バックアップ軌道）へ退避停止した時間 |
| `yield_dwell_s` | s | 待機・譲歩（`yield_active`）総滞在時間 | 動的障害物等の通過待ちで停止・減速待機した時間 |
| `safe_hold_dwell_s` | s | Gatekeeper の `SAFE_HOLD` 状態総滞在時間 | 安全保持モードに留まった時間を把握する |
| `gk_final_state` | str / `null` | 試行終了時の Gatekeeper 状態名 | 最終状態で通常走行か退避・保持状態かを確認する |
| `gk_transition_count` | 回 | Gatekeeper の状態遷移総回数 | 頻繁な切り替わり（チャタリング）の有無を確認する |
| `gatekeeper` | dict | `final_state`・`transition_count`・`safe_hold_dwell_s`・`backup_stop_dwell_s`・`yield_dwell_s`・`gatekeeper_emergency_brake_dwell_s` をまとめた構造化サマリー | Gatekeeper 挙動をネスト構造で参照・集計するときに利用する |

### 6. `look_at` 追従系（`attitude_mode == "look_at"` 時のみ `look_at` キー下に記録）

いずれも上記の**飛行区間**だけで集計します．

| 項目キー | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `theta_err_mean_deg` / `median_deg` / `p95_deg` / `max_deg` / `rms_deg` | deg | カメラ光軸と注視対象方向との視線角度誤差の各統計量 | 注視追従の精度．移動しながらターゲットを正面に捉え続けられているかを測る |
| `fov_ratio` | 比率 [0, 1] | ターゲットがカメラ視野角（既定半角 `40.0 deg`）内に収まっていた時間割合 | 撮影・監視タスクの達成度（`1.0` に近いほど良好） |
| `fov_drop_count` | 回 | ターゲットが視野外（`in_fov == False`）へ外れた回数 | 追従途切れの頻度を把握する |
| `fov_drop_longest_s` | s | 連続して視野外となった最長継続時間 | 一時的なロストがどれほど長く続いたかを確認する |
| `att_err_rms_deg` / `att_err_p95_deg` / `att_err_max_deg` | deg | `look_at` 区間における実姿勢と目標姿勢 `q_des` の誤差統計量 | 注視目標に対する姿勢追従の安定度を確認する |
| `los_occluded_frac` | 比率 [0, 1] | JEM 壁面 ESDF または障害物メッシュで視線（LOS）が遮蔽された割合 | 姿勢制御ではなく経路選択によってターゲットが隠れた割合を切り分ける |
| `visible_in_fov_ratio` | 比率 [0, 1] | 非遮蔽区間（`~occluded`）に限定したときの視野内維持率 | 遮蔽の影響を除いた純粋なカメラ追従性能を評価する |
| `omega_limit_violation_frac` | 比率 [0, 1] | 角速度ノルムが `ssot.max_angular_rate_deg` を超過した割合 | 急激な注視対象移動等で角速度上限に張り付いていないかを確認する |
| `torque_saturation_frac` | 比率 [0, 1] | 3 軸いずれかの指令トルクが `0.99 * ssot.max_torque_nm` 以上となった割合 | 注視追従のために姿勢トルクが飽和していないかを確認する |

### よくある読み解き例

- **`att_err_rms_deg` 悪化 ＋ `fan_saturation_frac > 0`（または `torque_saturation_frac > 0`）**：姿勢目標に発生可能トルクが追いついていない（アクチュエータ飽和）状態です．速度・角速度上限を下げるか，目標姿勢変化を滑らかにします．
- **`yield_dwell_s` 増加 ＋ `flight_time_s` 増加（かつ `collision == false`）**：動的障害物や狭隘部に対して Gatekeeper 等が安全側に減速・待機した結果であり，安全性優先のトレードオフが機能しています．
- **`fov_ratio` 低下 ＋ `los_occluded_frac` 高 vs `omega_limit_violation_frac` 高**：`los_occluded_frac` が高ければ経路による遮蔽，`omega_limit_violation_frac` が高ければ近接時の角速度限界が主因です．

> [!NOTE]
> `core/metrics.py` が定義する `proj_alpha_lt1_count` / `proj_alpha_lt1_rate`，`adopted_solve_mean_ms` / `adopted_solve_p95_ms` / `adopted_solve_max_ms`，および `wall_gate_total`（これに伴う `wall_gate_block_rate`）は，現行の `core/executor_harness.py` から値が渡されていないため既定値（`0` / `0.0` / `null`）が出力されます．

</details>

<details>
<summary>共通障害物パターン一覧（patterns.yaml）</summary>

障害物配置は [configs/patterns.yaml](configs/patterns.yaml) に一元管理しており，[eval/gazebo/](../gazebo/README.md) と共通利用します（パターン名は大文字・小文字を区別しません）．

| パターン名 | 内容 |
| --- | --- |
| `none` | 障害物なし（JEM 壁面のみ） |
| `a` / `b` / `c` | `score_manager`（`rules.yaml`）準拠の宇宙飛行士配置（1〜2 体） |
| `slalom_1` / `slalom_2` / `slalom_3` | JEM 通路スラローム配置（1〜3 体） |
| `h1` / `h2` / `h3` | ホールドアウト配置（2〜3 体） |
| `look_marker` / `laptop` | `look_at` 姿勢モード用注視ターゲット（`look_marker` は `type: box`，`laptop` は `type: object`，いずれも TF フレーム配信あり） |

</details>

<details>
<summary>新配置・新障害物の追加方法（--pattern-file）</summary>

障害物要素は `type: mesh`（`.dae` メッシュ），`type: box`（直方体），および `type: object`（`intball2_programs` の `models/<model>.sdf` テンプレートを用いる可搬物体，`model` とバウンディングボックス `size` が必須）に対応し，任意の動的障害物・TF 配信フィールドも指定できます（省略時は静止・TF なし）．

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
    - slot: laptop_1
      type: object
      model: laptop
      size: [0.35, 0.25, 0.03]
      position: [11.5, -4.5, 5.5]
      publish_tf: true
      tf_frame: laptop_1
```

`--pattern-file` で作成した YAML を指定して単一試行を実行します．

```sh
python3 eval/headless/run_benchmark.py --single-trial --method replan_gcopter --level nominal --pattern custom_corridor --pattern-file /tmp/custom_patterns.yaml
```

</details>

<details>
<summary>新手法（プリセット）の追加方法</summary>

`eval/headless/` の全手法は [core/method_presets.py](core/method_presets.py) の `_PRESETS` に `MethodPreset` として登録し，[core/executor_harness.py](core/executor_harness.py) の `InMemoryGncHarness` → 本番 `GuidanceExecutor` を経由して評価します．

1. [core/method_presets.py](core/method_presets.py) の `_PRESETS` 辞書に新しい `MethodPreset` エントリを追加します（`trajectory_tracking_mode`，`request_overrides`，制御・配分フラグ，必要に応じ `supported_attitude_modes` を指定）．
2. 追加した手法名を指定して単一試行を実行します．

```sh
python3 eval/headless/run_benchmark.py --single-trial --method <name> --level nominal --pattern a
```

</details>

<details>
<summary>参照する本体設定ファイル・メッシュ探索・気流データ再生成</summary>

機体物理・制御器・カメラ・GNC・ESDF の各パラメータは，リポジトリ内の公式設定ファイルを直接読み込みます．

- [gnc_py/config/jaxa_control.yaml](../../gnc_py/config/jaxa_control.yaml)
- [gnc_py/config/virtual_camera.yaml](../../gnc_py/config/virtual_camera.yaml)
- [gnc_py/config/gnc_params.yaml](../../gnc_py/config/gnc_params.yaml)
- `gnc_py/maps/jem_esdf.{npy,json}`
- [eval/headless/configs/patterns.yaml](configs/patterns.yaml)

人体障害物メッシュの探索順序：

- **優先モード（`.dae`）**：`intball2_programs/media/meshes/human_obstacles/*.dae` を `ament_index_python`・`AMENT_PREFIX_PATH`・`INTBALL2_HUMAN_MESH_DIR`・`--mesh-dir` から自動探索します．
- **フォールバックモード（`capsule`）**：`intball2_programs` 未導入環境では，手続き的なカプセル三角メッシュを自動生成します．

JPM 気流データセット（[assets/airflow/jpm_airflow_601f_f16.npz](assets/airflow/jpm_airflow_601f_f16.npz)）の決定論的再生成には [tools/build_airflow_npz.py](tools/build_airflow_npz.py) を使用します．

</details>

## 単体テスト

日常の高速チェックは `@pytest.mark.slow`（フル飛行シミュレーション系）を除外して実行します．

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m "not slow" eval/headless/tests/
```

全量フル実行（`@pytest.mark.slow` を含む）はマーカー指定を外して実行します．

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest eval/headless/tests/
```
