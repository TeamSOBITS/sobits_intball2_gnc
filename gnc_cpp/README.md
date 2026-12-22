# gnc_cpp（パッケージ `sobits_intball2_gnc_cpp`）

`gnc_py`（`sobits_intball2_gnc`）から呼ぶ計算部分の C++ 実装と，その pybind11 拡張です．ROS に依存するのは `perception/virtual_camera_node.cpp`（仮想カメラのノード）だけで，それ以外は ROS 非依存です．

## 構成

`include/sobits_intball2_gnc_cpp/`（公開ヘッダ）と `src/`（実装）は同じ並びです．ただし `common/` および `mapping/esdf_view.hpp` はヘッダオンリーのため `include/` のみに配置しています．

```text
gnc_cpp/
├── include/sobits_intball2_gnc_cpp/, src/
│   ├── common/            # ヘッダオンリー（src/common/ なし）：so3.hpp（回転ベクトル演算），trace.hpp（診断出力）
│   ├── mapping/           # occupancy_grid（静的層＋深度更新層，単調 lastSeenMs_ TTL，allow_free_clear 付きマルチ深度統合，壁面ゲート，非対称膨張），
│   │                      # esdf_view（ヘッダオンリー：EsdfView / EsdfStorage 静的 ESDF ビュー），octomap_io（OctoMap 読み込み・切り出し）
│   ├── perception/        # depth_renderer（占有格子から深度画像を生成），mesh_voxels（.dae メッシュのボクセル化），
│   │                      # virtual_camera_node（仮想深度カメラの ROS ノード）
│   ├── guidance/
│   │   ├── common/        # 局所ソルバ共通部品：corridor_builder（box / emvp / firi 切替式 SFC 生成＋人体ハードフロア），
│   │   │                  # backup_trajectory（SafetyGatekeeper 用補助停止軌道生成），ヘッダオンリーの minco_utils・osqp_helper・sdlp
│   │   ├── minco/         # MINCO 軌道生成（minco_planner，制約点，時間配分，wrench envelope）
│   │   ├── gcopter_minco/ # 安全飛行回廊＋6-DoF MINCO ソルバ（gcopter_minco_solver）
│   │   ├── scp_gusto/     # GuSTO SCP ソルバ（scp_gusto_solver，OSQP 任意依存）
│   │   ├── scvx/          # FOH-SCvx ソルバ（scvx_solver，OSQP 任意依存）
│   │   ├── dial_mpc/      # 拡散アニーリング型サンプリングベース MPC（dial_mpc_solver）
│   │   ├── ipc_mpc/       # 統合計画・制御 MPC ソルバ（ipc_mpc_solver，OSQP 任意依存）
│   │   ├── rebound/       # 衝突区間を押し出す rebound（EGO-Planner 系）
│   │   ├── search/        # global_a_star（出発前の共通経路＋クリアランス考慮コスト GlobalAStarClearanceConfig），local_a_star（rebound 誘導経路）
│   │   └── rrt_star/      # 局所経路計画（OMPL RRT*，任意依存．install_scripts/ompl_rrt.sh で導入）
│   └── control/           # JAXA 制御器（位置・姿勢・推力配分）の移植
├── python/                # pybind11 バインディング（bindings.cpp，array_conversion.hpp，gcopter_minco_bindings.cpp，
│                          # rrt_star_planner_bindings.cpp，scp_gusto_bindings.cpp，scvx_bindings.cpp，
│                          # dial_mpc_bindings.cpp，ipc_mpc_bindings.cpp）
├── config/                # wrench_envelope.csv
├── cmake/                 # config.hpp.in
├── test/                  # C++ 単体テスト（backup_trajectory・corridor_builder・occupancy_grid マルチ深度/壁面ゲート・各ソルバ等）
└── third_party/           # GCOPTER（install.sh で取得），OSQP（任意依存，install_scripts/osqp.sh で取得）
```

## Python から使う

`python/` のバインディングが Python モジュール `sobits_intball2_gnc_cpp` として公開します．`gnc_py` 側は `import sobits_intball2_gnc_cpp` で利用します（公開シンボルは `python/*.cpp` を参照）．

- **マルチ深度統合（`OccupancyGrid::integrateDepth`）**: `stamp_s` による単調増加 `lastSeenMs_` 管理と `allow_free_clear` 引数を備え，副カメラの深度統合時に主カメラで観測した占有ボクセルを誤消去しない構成に対応します．
- **OMPL（`ros-humble-ompl`・任意依存）**: 未導入でもビルド・動作し（`HAS_OMPL = False`），`replan_rrt_star` を使う場合のみ `bash install_scripts/ompl_rrt.sh` 実行後に `sobits_intball2_gnc_cpp` を再ビルドします．
- **OSQP（v0.6.3・任意依存）**: 未導入でもビルド・動作し（`HAS_OSQP = False`），`replan_gusto`・`replan_scvx`・`direct_ipc` を使う場合のみ `bash install_scripts/osqp.sh` 実行後に再ビルドします（CMake オプション `-DGNC_ENABLE_OSQP=AUTO|ON|OFF`，既定 `AUTO`）．

## 仮想カメラ（シム専用）

機体のカメラから見える深度を，既知の地図（`jem_octomap.bt`）と Gazebo に置いた障害物から幾何で作り，実物の深度カメラと同じ形式（`32FC1` 深度画像＋`CameraInfo`，光学座標，REP 117 の ±inf）で出力します．

### 起動と障害物配置

`gnc_bringup.launch.py`（TF）が動いている状態で仮想カメラを起動します．

```sh
ros2 launch sobits_intball2_gnc virtual_camera.launch.py
```

障害物は見た目のみで衝突はありません．リポジトリルートから `spawn_obstacle.py` で操作します（`add` は ISS に対して位置を保ち続けるためバックグラウンドで実行します）．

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

置いた障害物を全削除します（`add` のプロセスも停止します）．

```sh
python3 gnc_py/tools/gazebo/spawn_obstacle.py clear
```

- 箱は `vbox_<幅>x<奥行>x<高さ>_<id>`，メッシュは `<モデル名>_<id>` で配置され，仮想カメラはモデル名から形状を判定します（`intball2_programs` の `spawn_model` で配置した人・CTB にも対応）．
- `gnc.rviz` には仮想カメラの視野錐・障害物・点群（奥行き色分け 0〜3 m）・深度画像表示を含みます（深度画像・`spawn_model` マーカー・実ステレオ点群は初期状態で非表示）．

### 出力トピック

| 出力トピック | 内容 |
| --- | --- |
| `/virtual_camera/<カメラ>/depth` | `32FC1` の深度画像（光軸方向の距離 [m]，何も当たらない・`max_range` 超は `+inf`，`min_range` 未満は `-inf`） |
| `/virtual_camera/<カメラ>/camera_info` | 内部パラメータ（歪みなし） |
| `/virtual_camera/<カメラ>/points` | 深度から作った点群（`publish_points: true` かつ購読者があるときのみ生成） |
| `/virtual_camera/<カメラ>/frustum` | 視野の錐（`min_range`〜`max_range`） |
| `/virtual_camera/obstacles` | 仮想カメラが描いている障害物（人はメッシュ，箱は直方体，`iss_body`） |

### 主なパラメータと負荷

設定ファイルは [gnc_py/config/virtual_camera.yaml](../gnc_py/config/virtual_camera.yaml) です．

| パラメータ | 既定値 | 内容 |
| --- | --- | --- |
| `virtual_camera.enabled_cameras` | `[main]` | 描くカメラ（`stereo`＝左カメラ 1 台，`main`）．`[stereo, main]` で 2 台を同時刻・同姿勢で出力 |
| `virtual_camera.downsample` | `4` | 描く解像度＝仕様÷n（`1`: 800×800，`2`: 400×400，`4`: 200×200，視野角不変） |
| `virtual_camera.rate_hz` | `10.0` | 周期（sim 時間） |
| `virtual_camera.min_range` / `max_range` | `0.25` / `3.0` | 検出距離 [m]（ステレオ実測に合わせた範囲） |
| `virtual_camera.threads` | `4` | 描画のスレッド数 |
| `virtual_camera.publish_points` | `true` | 確認用の点群を出力（購読者があるときのみ生成） |
| `virtual_camera.points_stride` | `4` | 点群生成時の間引き間隔（u・v ともに n 画素おき．200×200 → 50×50 点） |

- `virtual_camera.cameras.<stereo|main>.width/height/horizontal_fov` は Gazebo カメラ仕様（800×800，80°）で，焦点距離と `camera_info` の算出に使用するため通常は変更しません．
- 計算負荷の目安：200×200（既定）・10 Hz で約 0.4 コア（2 台で約 0.6 コア），800×800（`downsample: 1`）では約 3.8 コアとなり RTF が低下します．ノイズ特性は未実装の理想カメラです．

## 外部由来のコード

`control/jaxa_*`（JAXA Int-Ball2 simulator 移植），`guidance/minco/`・`guidance/rebound/`・`guidance/gcopter_minco/`・`guidance/common/sdlp.hpp`・`third_party/gcopter`（GCOPTER・EGO-Planner-v2 由来），および `third_party/osqp`（OSQP 任意依存）の出典とライセンス一覧は，ルート [README_ja.md](../README_ja.md#第三者コードとライセンス) を参照してください．
