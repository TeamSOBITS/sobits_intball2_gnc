# Guidance

Guidanceは、waypointの列から、時間の関数としての滑らかな目標軌道（位置・速度・加速度・目標姿勢）を作り、`/gnc/move_to`アクションのgoalに従って機体を動かすモジュールです。軌道は、ファンで出せる力・トルクの範囲（wrench envelope）に収まるように作ります。作り方は、TOPP-RA（`static_toppra`、既定）か、MINCO（`static_minco`・`replan_minco`）です。比較用に、速度・加速度の上限だけを考えるminimum snap（`static_min_snap`）もあります。軌道を作れないときは、goalをabortして、その場で止まります。

## 目次

- [構成](#構成)
- [move_toの使い方](#guidance-node-usage)
- [よく使う設定](#common-settings)
- [実行の流れ](#execution-flow)
- [トピック・アクション・サービス](#topics-actions-services)
- [パラメータ一覧（参照用）](#parameters)

<a id="構成"></a>
## 構成

```
guidance/
├── guidance.py            # GuidanceNode（唯一のROSノード）。/gnc/move_to（ib2_msgs/action/CtlCommand）を提供
├── guidance_params.py     # パラメータの既定値・goalごとの読み取り・profile
├── move_to.py, move_relative.py   # goal送信CLI
├── ros/                   # ROS入出力のラッパ（publisher・subscriber・action）
├── executor/              # 1つのgoalの流れ（事前回転→軌道追従→到着時回転、tracker組み立て、cancel時の制動）
├── search/                # ROS非依存の経路探索。出発前に1回だけ作る共通経路（C++のsearch/と対応）
├── local_planner/         # 障害物を見たlocalの計画（replan MINCO、JAXA手法、格子地図）
├── trajectory/            # 軌道の表現と生成（MINCO・TOPP-RA・多項式）
├── trajectory_tracking/   # 生成済み軌道の追従方式（static・replan MINCO・JAXA追従点）
├── align/                 # 事前/到着時の姿勢合わせ
├── estimation/            # 状態推定
├── constraints/           # 機体の制約（wrench包絡域）
├── legacy/firi/           # 接続を切ったFIRI安全回廊。コードは残してあるが、どこからも呼ばれない
└── utils/                 # 数学の小道具
```

cancelしたあとの制動のプロファイルは、`guidance/`の外の`common/utils/stopping_profile.py`にあります（ROSに依存しない。JAXA `ctl_only`の`stoppingProfile()`を移植したもの）。将来はControl側からも使うので、共通の場所に置いています。

[↑ 目次に戻る](#目次)

<a id="guidance-node-usage"></a>
## move_toの使い方

`/gnc/move_to`（`ib2_msgs/action/CtlCommand`）で、機体を目標の位置・姿勢へ動かします。

### 1. 起動

2つのlaunchを別々に起動します。起動する前に、`ros2 node list`で、すでに動いているノードがないかを確かめてください（同じノードを重ねて起動すると、機体が暴れます）。

```sh
ros2 launch sobits_intball2_gnc gnc_bringup.launch.py   # 制御・TF・機体モデル・RViz・名前付き地点のTF配信
ros2 launch sobits_intball2_gnc guidance.launch.py      # guidance_node（gnc_params.yamlを読む）
```

### 2. goalを送る

行き先には、名前の付いた地点（`maps/iss_location.yaml`のTFフレーム名。例: `nav_entry`・`inspection_entry_1`・`above_dock_2`）を指定します。

```sh
ros2 run sobits_intball2_gnc move_to_client nav_entry
```

`move_to_client`は、その地点の位置・姿勢をTFから求めてgoalを送り、完了するまで`time_to_go`と`pose_to_go`を表示します。`pose_to_go`は計画の上での残りなので、実際に着いたかどうかは分かりません（次の「3. 結果を確かめる」で確かめます）。

今いる位置から相対的に移動させるには、`move_relative_client`でgoalを送ります（機体座標系。引数はintball2_commonの`move_relative`と同じ）。移動量は`-x`・`-y`・`-z`[m]、回転は`-r`・`-p`・`-w`（ロール・ピッチ・ヨー）[deg]で指定します。

```sh
ros2 run sobits_intball2_gnc move_relative_client -x 0.3 -w 90
```

Guidanceは、goalを受け取った時点のTFの位置・姿勢を基準にして、相対のgoalを絶対のgoalに変換します。簡単なテレオペのための機能なので、move_toの設定（姿勢のモード・追従のモード・経由地・障害物回避など）に関係なく、開始時の姿勢のまま直進し、着いてから回転します（`static_toppra`に固定）。移動量が`guidance.relative_move_max_distance`を超えるgoalは拒否します。障害物は避けないので、壁との距離は操作者が確かめてください。

任意の座標へ送るには、標準の`ros2 action`を使います。

```sh
ros2 action send_goal /gnc/move_to ib2_msgs/action/CtlCommand \
  "{target: {header: {frame_id: 'iss_body'}, \
     pose: {position: {x: 10.936, y: -3.636, z: 4.121}, \
            orientation: {x: 0.7071067811865476, y: -0.7071067811865475, z: 0.0, w: 0.0}}}, \
    type: {type: 40}}" --feedback
```

`--feedback`を付けて実行中に`Ctrl-C`を押すと、goalがキャンセルされます。結果（canceled）はすぐに返ります。そのあとGuidanceは、今の速度・角速度から止まれる地点を計算して減速し、止まった地点で静止を保ちます（下の「実行の流れ」の4）。制動中に送ったgoalは拒否されます。

### 3. 結果を確かめる

```sh
python3 gnc_py/test/manual/get_pose.py                          # 今の位置・姿勢（iss_body <- body）
python3 gnc_py/test/manual/move_to_full_analysis.py nav_entry   # goalを送り、追従誤差・duty飽和・wrenchをまとめて表示
python3 gnc_py/test/manual/move_to_cancel_brake_test.py inspection_entry_2   # 途中でcancelし、止まり方（行き過ぎ・戻り・静定時間）を表示
```

`move_to_full_analysis.py`は、`move_to_client`の代わりにgoalを送り、走行中の記録からレポートとCSVを出します（詳しくは`gnc_py/test/manual/README.md`）。

[↑ 目次に戻る](#目次)

<a id="common-settings"></a>
## よく使う設定

普段は`guidance.motion_profile`だけを設定します。設定した値は次に送るgoalから効き、走行中のgoalには影響しません。

| profile | 用途 | goalごとの実効設定 |
|---|---|---|
| `fast`（既定） | 障害物がない場所を速く移動 | `static_toppra`、姿勢固定、出発前・到着時の姿勢合わせなし、障害物回避なし |
| `avoidance` | 深度または仮想障害物を避けて移動 | `replan_minco`、進行方向を向く、出発前・到着時の姿勢合わせあり、1秒ごとの非同期再計画、障害物回避あり、local速度上限`0.15 m/s` |
| `min_snap` | 比較用のminimum snap軌道（Mellinger & Kumar 2011）で移動 | `static_min_snap`、姿勢固定、出発前の姿勢合わせなし、到着時の姿勢合わせあり、障害物回避なし |
| `jaxa_baseline` | 比較用のJAXA手法（IAC-22）で障害物を避けて移動 | `jaxa_rrt`、出発前・到着時の姿勢合わせあり、経路が衝突したら非同期で再計画。値は下のJAXA手法のパラメータ表を参照 |

```sh
ros2 param set /guidance_node guidance.motion_profile avoidance
```

`jaxa_rrt` の RRT*・B スプライン補間・衝突確認・追従点は、`gnc_cpp/src/guidance/jaxa/local_planner.cpp` で計算します。再試行を含む計画では、地図の snapshot を1つだけ読み、計算している間は GIL を解放して、depth の更新と setpoint の処理を進めます。Python 版は、比較用として `gnc_py/test/jaxa_python_reference.py` に残しています。

`jaxa_baseline`は、両方の手法を JAXA の制御器（`jaxa_control_node`）で比べることを前提にしています。速度を変えるときは、`jaxa_lookahead_m`だけを`ros2 param set`で変えます（0.15 m/s に相当するのは 0.27、0.20 m/s に相当するのは 0.36）。計画に失敗すると、goalを`planning_failed`で終えます。

`avoidance`を使うには、起動時に`guidance.obstacle_source`を`depth`か`boxes`にしておく必要があります。`depth`のときに新しい深度のフレームをまだ受け取っていなければ、goalをabortします。障害物を避けない移動に、自動で切り替わることはありません。

<a id="execution-flow"></a>
## 実行の流れ（`GuidanceExecutor.execute()`）

経由点がなく、並進が1cm未満のgoal（その場での回転）では、1と2を飛ばして3だけを行う（長さ0の経路はTOPP-RAで扱えないため）。

1. **出発前の姿勢合わせ**（`pre_align`、`attitude_reference_mode=face_travel`のとき）: 最初の進行方向へ向きを合わせる。その間は`/gnc/checkpoints`で静止を保つ。最長`align_timeout`秒
2. **軌道の追従**: `/gnc/trajectory_setpoint`へ目標を出す。方式は`motion_profile`で決まる
   - `static_toppra`: 力・トルクの制約を付けて、一度だけ計画した軌道（TOPP-RA）
   - `static_minco`: MINCOで一度だけ計画した軌道
   - `static_min_snap`: minimum snap（Mellinger & Kumar 2011）で一度だけ計画した軌道。区間の時間は、まず区間の長さに比例させて決め、その比を最適化する（`min_snap_optimize_segment_times`）。そのうえで、速度（`target_speed`）か加速度（`trajectory_controller.max_force`の最小値÷質量）のどちらかがちょうど上限になるように、全体を伸び縮みさせる。wrench envelope（トルクを含む）は考えない。移動中の姿勢は、出発したときのまま（`face_travel`は無視する）
   - `replan_minco`: ゴールまでのglobalの軌道を一度だけ作り、そこから先読み距離だけ先までのlocalの軌道を、1秒ごとに作り直す（EGO-Planner v2と同じ構成）。最初のglobalの軌道を作れなければ、`static_toppra`で作り直す
   - `jaxa_rrt`: JAXAの手法のベースライン。RRT*→Bスプライン補間で経路を作り、論文の追従点（`v_des = a_des = 0`）を出す。残りの経路が衝突するようになったら、別のスレッドで計画し直し、それが終わるまでは古い経路を追う。時間で決まる軌道がないので、追従点がゴールに着いてから、下の位置の収束を待つ
   - 軌道を作れないとき（TOPP-RA・MINCOが解けない、wrench envelope・質量・慣性・`max_angular_rate`が設定されていない）は、goalを`TERMINATE_ABORTED`で返し、下の4と同じ制動で止まる
   - 計画した時間が過ぎても、位置の誤差が`align_pos_tolerance_m`以下の状態が`align_pos_settle_time`秒続くまで待つ（最長`align_pos_timeout`秒）
3. **到着時の姿勢合わせ**（`align_at_arrival`）: 目標の姿勢へ合わせる。その間は`/gnc/checkpoints`で静止を保つ。最長`align_timeout`秒
4. **cancelされたとき・軌道を作れなかったとき**（`GuidanceExecutor.brake()`）: 結果を返したあと、別のスレッドで実行する。JAXA `ctl_only`と同じく、先に回転を止め（その間、並進は等速のまま）、次に並進を一定の減速度で止める軌道を、`/gnc/trajectory_setpoint`へ出す。減速度は、ファン1基あたり`wrench_envelope_safety_margin`倍までの推力で出せる値とし、さらに各軸で`hover_control.max_force`以下に抑える。軌道を最後まで出したあと、停止点から`stopping.tolerance_pos`・`stopping.tolerance_att`以内に`stopping.duration_goal`秒いたら（最長で、軌道の時間＋`stopping.wait_cancel`秒）、停止点を`/gnc/checkpoints`で保持する。停止距離は速度の2乗に比例する（0.5 m/sからだと3〜6 m）。

`CtlCommand.action`にはオプションを渡すフィールドがないので、goalごとの設定は、すべてROSパラメータで渡す。

[↑ 目次に戻る](#目次)

<a id="topics-actions-services"></a>
## トピック・アクション・サービス

### 入力トピック

| トピック名 | 型 | 説明 |
|---|---|---|
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | `iss_body <- body`のTF（`TfClient`経由、到着判定・整列判定に使用） |
| `/imu/imu` | `ib2_msgs/IMU` | 角速度（cancel後の制動の初期角速度に使用） |
| `/guidance/virtual_obstacles` | `visualization_msgs/MarkerArray` | 地図にない障害物（仮想の箱、CUBE）の追加・削除。`test/manual/virtual_obstacle.py`で送れる。あとでセンサーからの入力に差し替える前提の入口 |

### 出力トピック

| トピック名 | 型 | 説明 |
|---|---|---|
| `/gnc/trajectory_setpoint` | `trajectory_msgs/MultiDOFJointTrajectory` | 軌道追従の目標位置・速度・加速度（Control側が購読） |
| `/gnc/checkpoints` | `geometry_msgs/PoseArray` | 事前整列・到着時整列での静止保持目標（Control側が購読） |
| `/gnc/trajectory_path_speed` | `visualization_msgs/Marker` | 速度で色分けした軌道のRViz表示（表示のみ、制御には無関係） |
| `/gnc/trajectory_path_speed_local` | `visualization_msgs/Marker` | `replan_minco`のlocal軌道のRViz表示（表示のみ） |
| `/gnc/global_corridor_astar` | `nav_msgs/Path` | `global_planner: astar`で出発前に作ったA* shortcut後の折線（transient local、表示のみ） |
| `/guidance/obstacles_active` | `visualization_msgs/MarkerArray` | 今の障害物の地図に入っている仮想の箱の一覧（RViz表示、transient local） |

### アクション

| アクション名 | 型 | 説明 |
|---|---|---|
| `/gnc/move_to` | `ib2_msgs/action/CtlCommand` | 目標姿勢へのgoal駆動move-to（`GuidanceExecutor`が実行）。`MOVE_TO_ABSOLUTE_TARGET`（`iss_body`）と`MOVE_TO_RELATIVE_TARGET`（`body`）を受ける |

`path_publisher`（`/gnc/trajectory_path`、`nav_msgs/Path`）は、`console_scripts`に登録した単体のデバッグ用のラッパで、`guidance_node`本体にはつながっていない。

[↑ 目次に戻る](#目次)

<a id="parameters"></a>
## パラメータ一覧（参照用）

普段は、[よく使う設定](#common-settings)だけで足ります。

### goalごとの設定（参照用）

| パラメータ名 | 役割 | デフォルト値 |
|---|---|---|
| `guidance.motion_profile` | 通常の移動方式（`fast` / `avoidance` / `min_snap` / `jaxa_baseline`）。下記の追従・姿勢・MINCO回避設定をgoalごとに上書きする | `fast` |
| `guidance.trajectory_tracking_mode` | 軌道追従方式（`static_toppra` / `static_minco` / `static_min_snap` / `replan_minco` / `jaxa_rrt`、[実行の流れ](#execution-flow)参照） | `static_toppra` |
| `guidance.via_waypoints` | 経由点のTFフレーム名の配列（順に経由）。`['']`で経由なし | `['']` |
| `guidance.attitude_reference_mode` | 移動中の姿勢参照。profileが上書きする。`look_at`は未実装で`face_travel`にフォールバック（警告ログ） | `face_travel` |
| `guidance.face_travel_camera` | `face_travel`で進行方向に向けるカメラ軸（`main`/`stereo`） | `main` |
| `guidance.look_at_target_frame` | `look_at`（未実装）で見る対象のTFフレーム名 | `""` |
| `guidance.pre_align` | 出発前の姿勢合わせを行うか（`face_travel`のときのみ効く） | `true` |
| `guidance.align_at_arrival` | 到着後に姿勢合わせを行うか | `true` |
| `guidance.align_at_arrival_camera` | 到着後どのカメラ軸を基準に合わせるか。`main`はgoalの姿勢そのまま、他のカメラは「goalの姿勢でメインカメラが見ていた方向」をそのカメラで向く（`compute_camera_relative_quat`） | `main` |

### MINCO（`static_minco`・`replan_minco`）

| パラメータ名 | 役割 | デフォルト値 |
|---|---|---|
| `guidance.minco_via_half_width` | 経由点・分割点を±この幅[m]の箱の中で動かせる。`0.0`で厳密に通過 | `0.0` |
| `guidance.minco_attitude_resample_spacing_m` | 経路をこの間隔[m]で分割して姿勢の経由点を置く。`0.0`で分割しない | `0.3` |
| `guidance.minco_freetime` | `replan_minco`のglobalを、区間時間も最適化する方式（`plan_minco`）で解く。`false`は`target_speed`・加速度上限から区間時間を決める方式 | `false` |
| `guidance.minco_local_replan_period` | `replan_minco`のlocal再計画周期[s] | `1.0` |
| `guidance.minco_planning_horizon_m` | `replan_minco`のlocalの先読み距離[m]（global上で直線距離がこの値以上になる最初の点を目標にする） | `4.0` |
| `guidance.minco_replan_face_travel` | `replan_minco`で進行方向を向く（`attitude_reference_mode=face_travel`も必要）。localを2回solveし、wrenchを機体座標で評価する。先読みは`4.0`程度にする | `true` |
| `guidance.minco_local_max_vel` | `minco_replan_face_travel`のときのlocalの速度上限[m/s] | `0.15` |
| `guidance.minco_envelope` | `replan_minco`の計画をファンのwrenchエンベロープ（`wrench_envelope_safety_margin`倍）の内側に収めるか。`false`でエンベロープを外し、下の2つの上限だけで計画する（EGO-Planner v2流。エンベロープの効果を測る用）。ゴールごとに有効 | `true` |
| `guidance.minco_accel_limit` | エンベロープを外している間の、加速度のノルムの上限[m/s²]。エンベロープが有効なときは使わない | `0.0563`（最大の軸の力0.181 N ÷ 質量3.216 kg） |
| `guidance.minco_ang_accel_limit` | 同、角加速度のノルムの上限[rad/s²] | `0.602`（最大の軸のトルク0.00819 N·m ÷ 慣性0.0136） |
| `guidance.minco_obstacle_avoidance` | `replan_minco`で障害物の地図（JEMの壁＋仮想の箱）を避ける（`minco_replan_face_travel`も必要）。避けきれないときは停止プロファイルで非常停止し、静止から再計画する | `false` |
| `guidance.minco_local_piece_length_m` | 障害物を避けるときのlocalの1区間の長さ[m]（EGO-Planner v2の`polyTraj_piece_length`） | `1.5` |
| `guidance.minco_obstacle_clearance_soft` | 障害物を避けるときの緩い余裕[m]（ぶつかった障害物から離す距離） | `0.2` |
| `guidance.minco_obstacle_clearance` | 障害物に対する硬い余裕[m]（守る下限）。`_soft`より小さくする | `0.1` |
| `guidance.minco_obstacle_lbfgs_delta` | 障害物を避ける局所の計算（rebound）の、L-BFGS の打ち切り（3 反復の相対的なコストの減少）。小さいほど解に時間がかかり、遅れて採用された計画で基準が跳ぶ。大きいほど速いが、障害物に少し近づき得る。大域と障害物なしの計算は 1e-8 のまま。ゴールごとに有効 | `1e-3` |
| `guidance.minco_report_wrench_use` | 採用した局所の計画が、計画用のエンベロープ（`wrench_envelope_safety_margin`倍）の何割を使うかをログに出す（`wrench_use`）。非同期の解のスレッドで計算する（同期の解では `nan`）。`false` で計算を止める。ゴールごとに有効 | `true` |
| `guidance.minco_async_replan` | `replan_minco`のlocal再計画をsetpointのループとは別に解く | `true` |
| `guidance.global_planner` | `replan_minco`のglobal経路。`straight`は直線、`astar`は出発前にA*で作った共通の経路（`avoidance`・`jaxa_baseline`） | `straight` |

### minimum snap（`static_min_snap`）

`min_snap` profileを選ぶと、この2つの両方に既定値が設定されます。profileを選んだあとに`ros2 param set`すると、その値が優先されます。

| パラメータ名 | 役割 | デフォルト値 |
|---|---|---|
| `guidance.min_snap_order` | 2乗積分を最小にする微分の階数。`4` = snap（論文）、`3` = jerk、`2` = 加速度（`2`は端点で加速度が0にならず、止まり際の指令が段差になる）。`2`〜`4`以外は拒否 | `4` |
| `guidance.min_snap_optimize_segment_times` | 合計時間を変えずに区間時間の比を最適化する（論文V-C (14)）。経由点がない（1区間）ときは効果なし | `true` |

制限: wrench envelopeを考えないので、`fast`（TOPP-RA）ほど安全側ではない。経由点（`guidance.via_waypoints`）がないと、直線の1区間になる。相対移動のgoalは、`static_toppra`になる。

### JAXA手法（`jaxa_rrt`）

`jaxa_baseline` profileは、`jaxa_rrt_bounds`以外をまとめて設定する。局所経路は、OMPLの`RRTstar`→`partialShortcutPath`→`smoothBSpline`（OMPLの既定値）で作る。最終的な経路を半ボクセルの刻みで確かめ、衝突していればやり直す。論文に値がないものは、OMPLの既定値を使う。

| パラメータ名 | 役割 | デフォルト値 |
|---|---|---|
| `guidance.jaxa_lookahead_m` | 追従点の先読み距離 d[m]。巡航速度 ≈ d·kp/kd（JAXA ゲインで d = 1.793·v） | `0.11` |
| `guidance.jaxa_ompl_solve_time_s` | 1回の試行でOMPL RRTstarが解く時間[s] | `0.1` |
| `guidance.jaxa_max_attempts` | 平滑化後の経路が衝突したとき（またはRRT*が経路を見つけられないとき）に解き直す回数の上限 | `50` |
| `guidance.jaxa_collision_check_period` | 残りの経路の衝突確認の周期[s] | `0.05` |
| `guidance.jaxa_goal_facing_hold_m` | ゴールからこの距離[m]以内では姿勢を固定する | `0.3` |
| `guidance.jaxa_attitude_mode` | 飛行中の姿勢の向け方。`goal` = ゴールを向く（論文の「撮影対象がないときはゴール」）、`path` = 追っている経路の先を向く（replan_minco と同じ。論文にはない） | `path` |
| `guidance.jaxa_path_facing_ahead_m` | `path` のとき、経路をこの距離[m]先まで見た点を向く | `0.5` |
| `guidance.jaxa_path_facing_max_rate_deg` | `path` のときの姿勢の回転上限[°/s]（仮の値、未調整） | `20.0` |
| `guidance.jaxa_rrt_bounds` | RRT*のサンプリング範囲 `[xmin, ymin, zmin, xmax, ymax, zmax]`（JEM） | `[9.6, -11.9, 3.6, 12.3, -2.4, 6.0]` |

### 姿勢合わせ・到着判定

| パラメータ名 | 役割 | デフォルト値 |
|---|---|---|
| `guidance.align_tolerance_deg` | 姿勢合わせの収束判定角度[deg] | `3.0` |
| `guidance.align_settle_time` | 角度が閾値内に連続してこの時間続いたら収束とみなす[s] | `0.5` |
| `guidance.align_timeout` | 姿勢合わせの打ち切り時間[s] | `60.0` |
| `guidance.align_pos_tolerance_m` | 軌道追従の到着判定の位置誤差許容値[m] | `0.05` |
| `guidance.align_pos_settle_time` | 位置誤差が許容値内に連続して留まるべき時間[s] | `0.5` |
| `guidance.align_pos_timeout` | 位置収束待ちの打ち切り時間[s]（超えると警告ログを出して進む） | `10.0` |

### その他（実行中に変更可能）

| パラメータ名 | 役割 | デフォルト値 |
|---|---|---|
| `guidance.tf_staleness_timeout` | TFのstampがこの時間[s]止まったらTF断とみなす（simクロック基準） | `1.0` |
| `guidance.velocity_estimate_alpha` | Guidance側TF速度推定のEMA係数（1.0で無フィルタ） | `0.3` |

### 起動時のみ（実行中に変えても反映されない）

| パラメータ名 | 役割 | デフォルト値 |
|---|---|---|
| `guidance.target_speed` | 巡航速度[m/s]（区間時間配分、`replan_minco`のglobal） | `0.5` |
| `guidance.attitude_speed_threshold` | 進行方向の姿勢参照を更新する速度の下限[m/s] | `0.02` |
| `guidance.rate` | `/gnc/trajectory_setpoint`発行レート[Hz] | `50.0` |
| `guidance.velocity_estimate_rate` | Guidance側TF速度推定の更新レート[Hz] | `10.0` |
| `guidance.max_angular_rate_deg` | `q_des`のレート制限[deg/s]（未チューニング） | `90.0` |
| `guidance.align_angular_speed_deg` | 姿勢合わせランプの巡航角速度[deg/s] | `15.0` |
| `guidance.align_angular_accel_deg` | 姿勢合わせランプの角加速度[deg/s^2]（control_nodeのゲインを変えたら手で再計算） | `2.4` |
| `guidance.align_traj_publish_rate_hz` | 姿勢合わせランプの中間目標のpublishレート[Hz] | `20.0` |
| `guidance.wrench_envelope_safety_margin` | 達成可能なwrenchの範囲をこの係数で縮め、フィードバックの余力を残す（全モード共通） | `0.7` |
| `guidance.camera_forward_axis.main` | メインカメラの前方軸（機体座標系） | `[1.0, 0.0, 0.0]` |
| `guidance.camera_forward_axis.stereo` | ステレオカメラの前方軸（機体座標系） | `[0.0, 1.0, 0.0]` |
| `guidance.stopping.x_threshold` | cancel後の制動: 停止距離がこれ未満なら即その場で静止保持[m] | `0.05` |
| `guidance.stopping.theta_threshold` | 同、回転量がこれ未満なら即停止[rad] | `0.01745` |
| `guidance.stopping.f_max`・`t_max` | 最大減速度を探すときの基準の力[N]・トルク[Nm]（結果は変わらない） | `0.181`・`0.0081904` |
| `guidance.stopping.tolerance_pos`・`tolerance_att` | 制動終了とみなす停止点からの距離[m]・角度[rad] | `0.30`・`1.0` |
| `guidance.stopping.duration_goal` | 上の範囲にこの秒数いたら制動終了[s] | `3.0` |
| `guidance.stopping.wait_cancel` | 軌道時間＋この秒数で打ち切って静止保持[s] | `10.0` |
| `guidance.obstacle_map_file` | 障害物の地図（OctoMap `.bt`）。相対パスは`share/sobits_intball2_gnc/maps/`から。`""`で静的な地図なし（仮想の箱だけ） | `jem_octomap.bt` |
| `guidance.obstacle_grid_resolution` | 障害物の格子の解像度[m]（静的地図と同じ） | `0.05` |
| `guidance.relative_move_max_distance` | 相対移動goalの移動量の上限[m]。打ち間違いよけで、衝突は防がない | `10.0` |
| `guidance.obstacle_grid_inflation` | 障害物の格子の膨張[m]（機体半径0.1m＋余裕0.1m）。マス単位で効く（解像度0.1mなら0.15は0.2と同じ） | `0.2` |
| `guidance.obstacle_source` | 障害物入力。`depth`は静的OctoMapへ最新深度占有を重ね、`boxes`は`/guidance/virtual_obstacles`だけを重ねる。 | `depth` |
| `guidance.depth.*` | `obstacle_source: depth`の深度入力（`topic`・`timeout`・`skip_pixel`・`min_range`・`max_range`・`p_hit`・`p_miss`・`p_min`・`p_max`・`p_occ`・`marker_period`）。値は`gnc_params.yaml`の`guidance.depth` | `gnc_params.yaml`参照 |

### Control側と共有（起動時のみ、`gnc_params.yaml`の各セクションと同じ値を使う）

| パラメータ名 | 役割 | デフォルト値（コード / `gnc_params.yaml`） |
|---|---|---|
| `tf_correction.reference_frame` | 自己位置の親フレーム | `iss_body` |
| `tf_correction.target_frame` | 機体フレーム | `body` |
| `trajectory_controller.max_force` | 加速度上限の算出に使う力[N]（軸別、最も厳しい軸の値を使う） | `[0.181, 0.0996, 0.122]` |
| `trajectory_controller.mass` | 加速度上限（区間時間配分・MINCOのheuristic-time）・TOPP-RA・cancel後の制動の質量[kg] | `3.216` |
| `trajectory_controller.inertia` | TOPP-RAの慣性[kg·m²]（等方） | `0.0136` |
| `thrust_allocator.*` | ファンの配置・推力上限（`kj`・`fj_max`・`cg`・`fan_positions`・`fan_vectors`など）。wrenchの範囲の算出と、cancel後の制動の最大減速度の算出に使う | `gnc_params.yaml`の`thrust_allocator`セクション |
| `hover_control.max_force` | Control側の出力の各軸上限[N]。cancel後の制動の減速度をこれ以下に抑える | `0.1` |

`gnc_cpp`の`wrench_envelope.hpp`（MINCO）の質量・慣性はC++の定数（3.216 kg・0.0136 kg·m²）なので、上の`trajectory_controller.*`の影響は受けない。


### その他のROS I/Oラッパ

`path_publisher`・`multi_dof_joint_trajectory_publisher`・`checkpoint_publisher`・`ctl_command_action_server`は、`console_scripts`に登録してあるが、普段は`guidance_node`が使うライブラリという位置づけである。単体で`ros2 run`するのは、デバッグのときだけ（各ファイルの`main()`のdocstringを参照）。

[↑ 目次に戻る](#目次)
