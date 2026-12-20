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

## 対応手法と設定ファイル

| 区分 | 登録モード名 | 備考 |
| --- | --- | --- |
| DirectForce（10 Hz 直接並進力） | `direct_dial_mpc`，`direct_ipc`，`direct_dial_mpc_x_wls`，`direct_ipc_x_wls` | `direct_ipc` の既定 SFC は `firi` / `*_x_wls` は拡張制御・WLS 推力配分有効版 |
| Replan（1 Hz 局所再計画） | `replan_gcopter`，`replan_space_gcopter`，`replan_space_gcopter_wls`，`replan_space_gcopter_wls_so3`，`replan_gusto`，`replan_scvx`，`replan_gusto_x_wls`，`replan_scvx_x_wls`，`replan_rrt_star` | `replan_gcopter` の既定 SFC は `box` / `replan_space_gcopter*` は v2.0 拡張＋SO(3) 姿勢制御アブレーション / `replan_rrt_star` のみ `look_at` 対応 |
| Static（一括計画） | `static_minco`，`static_min_snap` | 障害物なし・既知経路向け |

- **SFC バックエンドの上書き**：`replan_gcopter`・`replan_space_gcopter*`・`direct_ipc`・`direct_ipc_x_wls` は設定 YAML の `sfc_backend` または `--sfc-backend {box,emvp,firi}` で切り替えられます（非対応手法では無視されます）．
- **`*_x_wls`・制御アブレーション**：`replan_space_gcopter_wls_so3` は `replan_space_gcopter_wls` 上で `SO3AttitudeController` を有効化します．`replan_{gusto,scvx}_x_wls` は知覚共通基盤・クリアランス考慮探索・制御包絡射影・Gatekeeper・WLS-QP 配分を有効化，`direct_ipc_x_wls` は知覚共通基盤・クリアランス考慮探索・人体ハードフロア SFC・WLS-QP 配分を有効化，`direct_dial_mpc_x_wls` は知覚共通基盤・WLS-QP 配分のみを有効化します．
- **`look_at` 姿勢モード**：`attitude_mode: look_at`（`--look-at-target` / `--look-at-frame`）は現在 `replan_rrt_star` のみ対応しており，他手法では入口ガードにより `ValueError` で拒否されます．

| 設定ファイル（`configs/`） | 用途 |
| --- | --- |
| [configs/patterns.yaml](configs/patterns.yaml) | `eval/headless/`・`eval/gazebo/` 共通の障害物配置定義 |
| [configs/generalization_patterns.yaml](configs/generalization_patterns.yaml) | 汎化評価用の追加障害物・動的障害物パターン定義 |
| [configs/smoke.yaml](configs/smoke.yaml) | 短時間の動作確認用スモーク設定 |
| [configs/level3_sim.yaml](configs/level3_sim.yaml) | Level 3（未知障害物・計算遅延 OFF）標準評価設定 |
| [configs/level3_holdout.yaml](configs/level3_holdout.yaml) | Level 3 ホールドアウトシナリオ評価設定 |
| [configs/level4_robustness.yaml](configs/level4_robustness.yaml) | Level 4（未知障害物・計算遅延 ON・複合外乱）ロバスト性評価設定 |
| [configs/level4_generalization.yaml](configs/level4_generalization.yaml) | Level 4 汎化評価設定 |
| [configs/level4_generalization_cross.yaml](configs/level4_generalization_cross.yaml) | Level 4 交差・動的障害物汎化評価設定 |

## メトリクス・カスタマイズ・詳細仕様

各試行の終了時に `metrics.json` へ自動保存される評価指標（定義元：[core/metrics.py](core/metrics.py)・[core/runner.py](core/runner.py)）と，パターン・アダプタ追加手順です．

<details>
<summary>自動計測メトリクス一覧（metrics.json）</summary>

### 1. 成否・到達性

| 項目キー | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `success` | bool | `arrived and not collision`（無衝突かつ到達条件を満たしたか） | 最重要の総合合否指標．`false` 時は `arrived` と `collision` で原因を切り分ける |
| `arrived` | bool | 終了時の `final_dist_m <= 0.25 m` かつ `final_speed_mps <= 0.05 m/s`（既定閾値，1.0 s 連続保持で早期終了） | ゴール収束と停止安定性を確認する．`false` ならタイムアウト・スタック・振動停止を疑う |
| `collision` | bool | `wall_collision or human_collision` | 壁・障害物のいずれかへの接触有無．`true` なら安全制約破綻 |
| `wall_collision` | bool | `min_wall_clearance_m < 0.0` | JEM 内壁との接触有無．廊下隅や知覚欠損による壁面干渉を検出する |
| `human_collision` | bool | `min_human_clearance_m < 0.0` | 障害物メッシュとの接触有無．回避失敗や動的障害物との交差を検出する |
| `final_dist_m` | m | 試行終了時刻のゴール位置とのユークリッド距離 | 未到達時の「あと何 m で届かなかったか」を把握する |
| `final_speed_mps` | m/s | 試行終了時刻の並進速度ノルム | ゴール付近で減速しきれているか（オーバーシュートや振動残存の有無）を見る |
| `flight_time_s` | s | 試行開始から終了までの飛行時間（`t[-1] - t[0]`） | 到達効率の指標．過剰に長い場合は退避・再計画停滞や低速化が起きている |
| `path_length_m` | m | 50 Hz 離散軌跡の積算移動距離 | 迂回の大きさや蛇行・無駄な往復の有無を定量化する |

### 2. 安全性・クリアランス

| 項目キー | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `min_wall_clearance_m` | m | JEM 壁面 ESDF 距離から機体半径（`0.10 m`）を引いた表面クリアランス最小値 | 壁面に対する安全余裕の下限．`0.0` 未満は衝突，極端に小さい場合は壁際通過リスクあり |
| `min_human_clearance_m` | m / `null` | 障害物メッシュとの最短距離から機体半径（`0.10 m`）を引いた最小値（障害物なし時は `null`） | 障害物回避の安全余裕．`0.0` 未満は衝突，目標安全マージンとの乖離を確認する |
| `n_relaxed_total` | 回 | 再計画時に安全制約（SFC 等）を段階的に緩和した総回数 | 厳格な安全回廊で解けず制約を緩めた頻度．増加は狭隘部での苦戦を示す |
| `n_relaxed_by_layer` | dict[str, int] | 制約緩和の層（レイヤー）別の発火回数内訳 | どの安全層までフォールバックが到達したかを特定する |
| `wall_gate_blocked` | 回 | 知覚グリッドの壁面ゲート（wall gate）で遮断されたレイ数 | 壁面近傍の誤占有・ノイズ遮断が作動した回数を測る |
| `wall_gate_block_rate` | 比率 [0, 1] / `null` | `wall_gate_blocked / wall_gate_total`（`wall_gate_total == 0` 時は `null`） | 深度観測のうち壁面ゲートで弾かれた割合．高すぎる場合は視野の壁面占有が大きい |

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

### 4. アクチュエータ負荷・飽和・電力

| 項目キー | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `fan_saturation_frac` | 比率 [0, 1] | 8 ファンのうち 1 基でも `duty >= 0.999` に達したステップ割合 | 制御入力がハードウェア上限に張り付いている時間割合．`> 0` は推力/トルク余裕不足のサイン |
| `wrench_usage_p95` | 無次元比率 | 指令レンチ（`[force_body_cmd, torque_body_cmd]`）の物理包絡使用率 95 パーセンタイル | 定常〜高負荷時の物理限界に対する余裕（`1.0` が物理包絡境界） |
| `wrench_usage_max` | 無次元比率 | 同指令レンチ使用率の最大値 | ピーク負荷が物理限界を超えていないか（`> 1.0` は実現不能な指令の生成）を確認する |
| `actual_wrench_usage_p95` | 無次元比率 / `null` | アロケータ出力後の実発生レンチの物理包絡使用率 95 パーセンタイル | 飽和クリップ後に実際に機体へ加わった負荷水準を測る |
| `actual_wrench_usage_max` | 無次元比率 / `null` | 同実発生レンチ使用率の最大値 | 指令値 `wrench_usage_max` と比較してクリップによる損失を確認する |
| `proj_alpha_lt1_count` | 回 | 軌道包絡射影（`trajectory_envelope_projection`）が作動し縮小率 `< 1` となったステップ数 | DirectForce 以外の軌道追従で制御器が安全側へレンチを縮小した回数 |
| `proj_alpha_lt1_rate` | 比率 [0, 1] | `proj_alpha_lt1_count / proj_step_count` | 制御段での包絡射影の発動頻度．高い場合は計画側のダイナミクス制約が緩すぎる |
| `alloc_power_l2_mean` | 無次元 | 最適推力配分有効ステップにおける `alloc_power_l2`（L2 電力指標）の平均値 | 消費電力効率の比較指標（小さいほど省電力なファン配分） |
| `alloc_power_l2_integral` | 指標·s | `alloc_power_l2`（無次元指標）の時間積分（`alloc_power_l2_sum * dt`） | 飛行全体での総消費電力コストを比較する（速度と電力のトレードオフ評価） |
| `alloc_saturated_frac` | 比率 [0, 1] | 最適推力配分で飽和フラグ（`alloc_saturated`）が立ったステップ割合 | 配分最適化が限界に突き当たった頻度を見る |

> [!NOTE]
> `alloc_power_l2_mean`・`alloc_power_l2_integral`・`alloc_saturated_frac` の `alloc_*` 3 キーは，最適推力配分（`optimal_thrust_allocation=True`）有効時のみ出力されます．

### 5. 計算時間・遅延・再計画・Gatekeeper

| 項目キー | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `solve_mean_ms` / `solve_p95_ms` / `solve_max_ms` | ms | `solve_time_ms > 0` の全ソルブ時間の平均・95 パーセンタイル・最大値 | プランナの計算負荷と最悪計算時間を把握する（再計画周期内に収まるか） |
| `adopted_solve_mean_ms` / `adopted_solve_p95_ms` / `adopted_solve_max_ms` | ms | 実際に採用された計画のソルブ時間平均・95 パーセンタイル・最大値 | 失敗や破棄を除き，機体へ反映された計算コストを測る |
| `plan_lag_mean_ms` / `plan_lag_p95_ms` / `plan_lag_max_ms` | ms | 計画開始から採用までの実遅延（`plan_lag_ms`）の平均・95 パーセンタイル・最大値 | 遅延が大きいほど状態推定とのズレが増え，追従誤差や衝突リスクが高まる |
| `replan_count` | 回 | `cmd.replanned == True` となった再計画の実行回数 | 飛行時間に対して意図通りの周期で再計画が回っているかを確認する |
| `replan_failures` | 回 | `cmd.replan_failed == True` となった再計画失敗回数（互換キー `replan_failed` も同値） | 数値最適化の収束失敗や経路探索不能の頻度．`> 0` はロバスト性低下の要因 |
| `emergency_brake_dwell_s` | s | プランナ側の緊急ブレーキ（`emergency_brake`）総滞在時間 | 危険回避のための急制動が作動した時間 |
| `gatekeeper_emergency_brake_dwell_s` | s | Gatekeeper の緊急ブレーキ（`gatekeeper_emergency_brake_active`）総滞在時間 | Gatekeeper が危険と判定して非常停止を掛けた時間 |
| `backup_stop_dwell_s` | s | Gatekeeper のバックアップ停止（`backup_stop_active`）総滞在時間 | 安全な代替軌道（バックアップ軌道）へ退避停止した時間 |
| `yield_dwell_s` | s | 待機・譲歩（`yield_active`）総滞在時間 | 動的障害物等の通過待ちで停止・減速待機した時間 |

### 6. `look_at` 追従系（`attitude_mode == "look_at"` 時のみ `look_at` キー下に記録）

| 項目キー | 単位 | 何を測っているか | なぜ測るか・値の見方 |
| --- | --- | --- | --- |
| `theta_err_mean_deg` / `median_deg` / `p95_deg` / `max_deg` / `rms_deg` | deg | カメラ光軸と注視対象方向との視線角度誤差の各統計量 | 注視追従の精度．移動しながらターゲットを正面に捉え続けられているかを測る |
| `fov_ratio` | 比率 [0, 1] | ターゲットがカメラ視野角（既定半角 `40.0 deg`）内に収まっていた時間割合 | 撮影・監視タスクの達成度（`1.0` に近いほど良好） |
| `fov_drop_count` | 回 | ターゲットが視野外（`in_fov == False`）へ外れた回数 | 追従途切れの頻度を把握する |
| `fov_drop_longest_s` | s | 連続して視野外となった最長継続時間 | 一時的なロストがどれほど長く続いたかを確認する |
| `los_occluded_frac` | 比率 [0, 1] | JEM 壁面 ESDF または障害物メッシュで視線（LOS）が遮蔽された割合 | 姿勢制御ではなく経路選択によってターゲットが隠れた割合を切り分ける |
| `visible_in_fov_ratio` | 比率 [0, 1] | 非遮蔽区間（`~occluded`）に限定したときの視野内維持率 | 遮蔽の影響を除いた純粋なカメラ追従性能を評価する |
| `omega_limit_violation_frac` | 比率 [0, 1] | 角速度ノルムが `ssot.max_angular_rate_deg` を超過した割合 | 急激な注視対象移動等で角速度上限に張り付いていないかを確認する |
| `torque_saturation_frac` | 比率 [0, 1] | 3 軸いずれかの指令トルクが `0.99 * ssot.max_torque_nm` 以上となった割合 | 注視追従のために姿勢トルクが飽和していないかを確認する |

### よくある読み解き例

- **`att_err_rms_deg` 悪化 ＋ `fan_saturation_frac > 0`（または `torque_saturation_frac > 0`）**：姿勢目標に発生可能トルクが追いついていない（アクチュエータ飽和）状態です．速度・角速度上限を下げるか，目標姿勢変化を滑らかにします．
- **`yield_dwell_s` 増加 ＋ `flight_time_s` 増加（かつ `collision == false`）**：動的障害物や狭隘部に対して Gatekeeper 等が安全側に減速・待機した結果であり，安全性優先のトレードオフが機能しています．
- **`wrench_usage_max > 1.0` ＋ `proj_alpha_lt1_rate > 0`**：計画器が物理限界を超える加減速指令を出しており，制御器側の包絡射影がクリップして安全を保っている状態です．
- **`fov_ratio` 低下 ＋ `los_occluded_frac` 高 vs `omega_limit_violation_frac` 高**：`los_occluded_frac` が高ければ経路による遮蔽，`omega_limit_violation_frac` が高ければ近接時の角速度限界が主因です．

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
