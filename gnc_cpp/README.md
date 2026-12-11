# gnc_cpp（パッケージ `sobits_intball2_gnc_cpp`）

`gnc_py`（`sobits_intball2_gnc`）から呼ぶ計算部分の C++ 実装と，その pybind11 拡張です．ROS に依存するのは `perception/virtual_camera_node.cpp`（仮想カメラのノード）だけで，それ以外は ROS 非依存です．

## 構成

`include/sobits_intball2_gnc_cpp/`（公開ヘッダ）と `src/`（実装）は同じ並びです．ただし `common/` はヘッダオンリーのため `include/sobits_intball2_gnc_cpp/common/` のみに配置されており，`src/common/` は存在しません．

```text
gnc_cpp/
├── include/sobits_intball2_gnc_cpp/, src/
│   ├── common/            # ヘッダオンリー（src/common/ なし）：so3.hpp（回転ベクトルまわり），trace.hpp（環境変数で有効になる診断出力）
│   ├── mapping/           # occupancy_grid（静的層＋深度で更新する層の占有格子），octomap_io（OctoMapの読み込み・切り出し）
│   ├── perception/        # depth_renderer（占有格子から深度画像を生成），mesh_voxels（.daeメッシュのボクセル化），
│   │                      # virtual_camera_node（仮想深度カメラのROSノード）
│   ├── guidance/
│   │   ├── common/        # 局所ソルバ共通部品（corridor_builder，ヘッダオンリーの minco_utils・osqp_helper）
│   │   ├── minco/         # MINCO軌道生成（minco_planner，制約点，時間配分，wrench envelope）
│   │   ├── gcopter_minco/ # 安全飛行回廊＋6-DoF MINCO ソルバ（gcopter_minco_solver）
│   │   ├── scp_gusto/     # GuSTO SCP ソルバ（scp_gusto_solver，OSQP 任意依存）
│   │   ├── ct_scvx/       # 連続時間 SCvx ソルバ（ct_scvx_solver，OSQP 任意依存）
│   │   ├── corridor_qp/   # SFC＋Minimum-Snap/Jerk QP ソルバ（corridor_qp_solver，OSQP 任意依存）
│   │   ├── astrobee_qp/   # Astrobee 方式 QP 軌道最適化ソルバ（astrobee_qp_solver，OSQP 任意依存）
│   │   ├── dynus/         # DYNUS 方式動的障害物対応プランナ（dynus_solver，OSQP 任意依存）
│   │   ├── dial_mpc/      # 拡散アニーリング型サンプリングベース MPC（dial_mpc_solver，MPPI プリセット含む）
│   │   ├── ipc_mpc/       # 統合計画・制御 MPC ソルバ（ipc_mpc_solver，OSQP 任意依存）
│   │   ├── rebound/       # 衝突した区間を押し出す rebound（EGO-Planner系）
│   │   ├── search/        # global_a_star（出発前の共通経路），local_a_star（reboundの誘導経路）
│   │   └── rrt_star/      # 局所経路計画（OMPL RRT*，任意依存．install_scripts/ompl_rrt.sh で導入）
│   └── control/           # JAXA制御器（位置・姿勢・推力配分）の移植
├── python/                # pybind11バインディング（bindings.cpp，array_conversion.hpp，gcopter_minco_bindings.cpp，
│                          # rrt_star_planner_bindings.cpp，scp_gusto_bindings.cpp，ct_scvx_bindings.cpp，
│                          # corridor_qp_bindings.cpp，astrobee_qp_bindings.cpp，dynus_bindings.cpp，
│                          # dial_mpc_bindings.cpp，ipc_mpc_bindings.cpp）
├── config/                # wrench_envelope.csv
├── cmake/                 # config.hpp.in
├── test/                  # C++の単体テストと実験用実行ファイル
└── third_party/           # GCOPTER（install.shで取得），OSQP（任意依存，install_scripts/osqp.shで取得）
```

## Python から使う

`python/` のバインディングが Python モジュール `sobits_intball2_gnc_cpp` として公開します．`gnc_py` 側は `import sobits_intball2_gnc_cpp` で使います．公開シンボルは `python/*.cpp` を参照してください．

- OMPL（`ros-humble-ompl`）は任意依存です．未導入でも `sobits_intball2_gnc_cpp` 本体はビルド・動作し（`HAS_OMPL = False`），`replan_rrt_star` を使う場合のみ `bash install_scripts/ompl_rrt.sh` を実行してから `sobits_intball2_gnc_cpp` を再ビルドします．
- OSQP（v0.6.3）も任意依存です．未導入でも `sobits_intball2_gnc_cpp` 本体はビルド・動作し（`HAS_OSQP = False`），`replan_gusto`・`replan_ct_scvx`・`direct_ipc`・`replan_corridor_qp`・`replan_astrobee_qp`・`replan_dynus` を使う場合のみ `bash install_scripts/osqp.sh` を実行して `gnc_cpp/third_party/osqp/install` にビルドしてから `sobits_intball2_gnc_cpp` を再ビルドします（CMake オプション `-DGNC_ENABLE_OSQP=AUTO|ON|OFF`，既定 `AUTO`）．

## 仮想カメラ（シム専用）

機体のカメラから見える深度を，既知の地図（`jem_octomap.bt`）と Gazebo に置いた障害物から幾何で作り，実物の深度カメラと同じ形（`32FC1` の深度画像＋`CameraInfo`，光学座標，REP 117 の ±inf）で出力します．

### 起動と障害物配置

`gnc_bringup.launch.py`（TF）が動いている状態で仮想カメラを起動します．

```sh
ros2 launch sobits_intball2_gnc virtual_camera.launch.py
```

障害物は見た目のみで衝突はありません．リポジトリルートから `spawn_obstacle.py` で操作します．`add` は ISS に対して位置を保ち続けるためバックグラウンドで実行します．

箱を置きます（メインカメラの前 1.5 m に `0.5×0.3×1.7 m` の箱）．

```sh
python3 gnc_py/tools/gazebo/spawn_obstacle.py add --ahead 1.5 &
```

人を置きます（`iss_body` 座標で指定）．

```sh
python3 gnc_py/tools/gazebo/spawn_obstacle.py add --at 11.0 -6.4 5.0 --model float_blue --id 1 &
```

配置中の障害物の一覧を見ます．

```sh
python3 gnc_py/tools/gazebo/spawn_obstacle.py list
```

置いた障害物を全削除します（`add` のプロセスも止めます）．

```sh
python3 gnc_py/tools/gazebo/spawn_obstacle.py clear
```

- 箱は `vbox_<幅>x<奥行>x<高さ>_<id>`，メッシュは `<モデル名>_<id>` という名前で置かれ，仮想カメラは名前から形を決めます（`/gazebo/model_states` は形を流さないため）．`intball2_programs` の `spawn_model` で名前を省略して置いた人・CTB も描かれます．
- RViz の `gnc.rviz` には仮想カメラの視野の錐・障害物・点群（奥行きで色分け，近い＝赤・遠い＝青，0〜3 m）・深度画像の表示があります（深度画像・`spawn_model` のマーカー・本物のステレオの点群は初期状態で非表示）．

### 出力トピック

| 出力トピック | 内容 |
| --- | --- |
| `/virtual_camera/<カメラ>/depth` | `32FC1` の深度画像（光軸方向の距離 [m]，何も当たらない・`max_range` より先は `+inf`，`min_range` より近いと `-inf`） |
| `/virtual_camera/<カメラ>/camera_info` | 内部パラメータ（歪みなし） |
| `/virtual_camera/<カメラ>/points` | 深度から作った点群（`publish_points: true` かつ購読者があるときのみ生成，確認用） |
| `/virtual_camera/<カメラ>/frustum` | 視野の錐（`min_range`〜`max_range`） |
| `/virtual_camera/obstacles` | 仮想カメラが描いている障害物（人はメッシュ，箱は直方体，`iss_body`） |

### 主なパラメータと負荷

設定ファイルは [gnc_py/config/virtual_camera.yaml](../gnc_py/config/virtual_camera.yaml) です．

| パラメータ | 既定値 | 内容 |
| --- | --- | --- |
| `virtual_camera.enabled_cameras` | `[main]` | 描くカメラ（`stereo`＝左カメラ 1 台，`main`）．`[stereo, main]` で 2 台を同じ姿勢・同じ障害物配置・同じスタンプで出力．`<カメラ>` はこの名前 |
| `virtual_camera.downsample` | `4` | 描く解像度＝カメラの仕様÷n（`1` で 800×800，`2` で 400×400，`4` で 200×200）．視野角は不変．解像度を変えるときはこれのみ変更 |
| `virtual_camera.rate_hz` | `10.0` | 周期（sim 時間） |
| `virtual_camera.min_range` / `max_range` | `0.25` / `3.0` | 検出距離 [m]．ステレオの実測に合わせた値（0.25 m 未満は計測不可，3 m までは誤差の 90% 点が約 0.3 m） |
| `virtual_camera.threads` | `4` | 描画のスレッド数 |
| `virtual_camera.publish_points` | `true` | 確認用の点群を出力する（購読者があるときのみ生成） |
| `virtual_camera.points_stride` | `4` | 点群生成時の間引き間隔（u・v ともに n 画素おき．200×200 → 50×50 点，約 30 KB/フレーム） |

- `virtual_camera.cameras.<stereo|main>.width/height/horizontal_fov` は本物のカメラ（Gazebo）の仕様（800×800，80°）で，焦点距離と `camera_info` の計算に使用します．カメラ自体が変わらない限り変更しないでください．
- 計算負荷: 200×200（既定の `downsample: 4`）・10 Hz で約 0.4 コア（2 台 `[stereo, main]` で約 0.6 コア）．800×800（`downsample: 1`）では約 3.8 コアとなり，シムの RTF が目に見えて下がります．
- 実物のノイズ特性（近すぎると奥に出る・穴・距離誤差など）は未実装の理想カメラです．

## 外部由来のコード

`control/jaxa_*`（JAXA Int-Ball2 simulator 移植），`guidance/minco/`・`guidance/rebound/`・`guidance/gcopter_minco/`・`third_party/gcopter`（GCOPTER・EGO-Planner-v2 由来），および `third_party/osqp`（OSQP 任意依存）の出典とライセンス一覧は，ルート [README.md](../README.md#第三者コードとライセンス) を参照してください．
