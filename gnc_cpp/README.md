# gnc_cpp（パッケージ `sobits_intball2_gnc_cpp`）

`gnc_py`（`sobits_intball2_gnc`）から呼ぶ計算部分の C++ 実装と，その pybind11 拡張です．ROS に依存するのは `perception/virtual_camera_node.cpp`（仮想カメラのノード）だけで，それ以外は ROS 非依存です．

## 構成

`include/sobits_intball2_gnc_cpp/`（公開ヘッダ）と `src/`（実装）は同じ並びです．

```text
gnc_cpp/
├── include/sobits_intball2_gnc_cpp/, src/
│   ├── common/        # so3.hpp（回転ベクトルまわり），trace.hpp（環境変数で有効になる診断出力）
│   ├── mapping/       # occupancy_grid（静的層＋深度で更新する層の占有格子），octomap_io（OctoMapの読み込み・切り出し）
│   ├── perception/    # depth_renderer（占有格子から深度画像を生成），mesh_voxels（.daeメッシュのボクセル化），
│   │                  # virtual_camera_node（仮想深度カメラのROSノード）
│   ├── guidance/
│   │   ├── minco/     # MINCO軌道生成（minco_planner，制約点，時間配分，wrench envelope）
│   │   ├── rebound/   # 衝突した区間を押し出す rebound（EGO-Planner系）
│   │   ├── search/    # global_a_star（出発前の共通経路），local_a_star（reboundの誘導経路）
│   │   └── rrt_star/  # 局所経路計画（OMPL RRT*，任意依存。install_scripts/ompl_rrt.sh で導入）
│   └── control/       # JAXA制御器（位置・姿勢・推力配分）の移植
├── python/            # pybind11バインディング（bindings.cpp，rrt_star_planner_bindings.cpp）
├── config/            # wrench_envelope.csv
├── cmake/             # config.hpp.in
├── test/              # C++の単体テストと実験用実行ファイル
└── third_party/       # GCOPTER（install.shで取得）
```

## Python から使う

`python/` のバインディングが Python モジュール `sobits_intball2_gnc_cpp` として公開します．`gnc_py` 側は `import sobits_intball2_gnc_cpp` で使います．公開シンボルは `python/*.cpp` を参照してください．

OMPL（`ros-humble-ompl`）は任意依存です．未導入でも `sobits_intball2_gnc_cpp` 本体はビルド・動作し，`replan_rrt_star` を使う場合のみ `bash install_scripts/ompl_rrt.sh` を実行してから `sobits_intball2_gnc_cpp` を再ビルドします．

## 仮想カメラ（シム専用）

機体のカメラから見える深度を，既知の地図（`jem_octomap.bt`）と Gazebo に置いた障害物から幾何で作り，実物の深度カメラと同じ形（`32FC1` の深度画像＋`CameraInfo`，光学座標，REP 117 の ±inf）で出力します．

1. `gnc_bringup.launch.py`（TF）が動いている状態で仮想カメラを起動します．
   ```sh
   ros2 launch sobits_intball2_gnc virtual_camera.launch.py
   ```
   | 出力トピック | 内容 |
   | --- | --- |
   | `/virtual_camera/<カメラ>/depth` | `32FC1` の深度画像（光軸方向の距離 [m]，何も当たらない・`max_range` より先は `+inf`，`min_range` より近いと `-inf`） |
   | `/virtual_camera/<カメラ>/camera_info` | 内部パラメータ（歪みなし） |
   | `/virtual_camera/<カメラ>/points` | 深度から作った点群（`publish_points: true` のときのみ，確認用） |
   | `/virtual_camera/<カメラ>/frustum` | 視野の錐（`min_range`〜`max_range`） |
   | `/virtual_camera/obstacles` | 仮想カメラが描いている障害物（人はメッシュ，箱は直方体，`iss_body`） |
2. 障害物を置きます（見た目のみ，衝突なし）．`add` は ISS に対して位置を保ち続けるため起動したままになるので，バックグラウンドで実行します．
   ```sh
   cd gnc_py/tools/gazebo
   python3 spawn_obstacle.py add --ahead 1.5 &                                  # メインカメラの前1.5mに箱（0.5x0.3x1.7m）
   python3 spawn_obstacle.py add --at 11.0 -6.4 5.0 --model float_blue --id 1 & # 人（iss_body座標）
   python3 spawn_obstacle.py list
   python3 spawn_obstacle.py clear                                              # 置いた物を全部消す（addのプロセスも止める）
   ```
   箱は `vbox_<幅>x<奥行>x<高さ>_<id>`，メッシュは `<モデル名>_<id>` という名前で置かれ，仮想カメラは名前から形を決めます（`/gazebo/model_states` は形を流さないため）．`intball2_programs` の `spawn_model` で名前を省略して置いた人・CTB も描かれます．
3. RViz の `gnc.rviz` に仮想カメラの視野の錐・障害物・点群（奥行きで色分け，近い＝赤・遠い＝青，0〜3m）・深度画像の表示があります（深度画像・`spawn_model` のマーカー・本物のステレオの点群は初期状態で非表示）．

主なパラメータ（`gnc_py/config/virtual_camera.yaml`）:

| パラメータ | 既定値 | 内容 |
| --- | --- | --- |
| `virtual_camera.enabled_cameras` | `[main]` | 描くカメラ（`stereo`＝左カメラ1台，`main`）．`[stereo, main]` で2台を同じ姿勢・同じ障害物配置で同時に描き，同じスタンプで出力．`<カメラ>` はこの名前 |
| `virtual_camera.downsample` | `4` | 描く解像度＝カメラの仕様÷n（`1` で 800×800，`2` で 400×400，`4` で 200×200）．視野角は変わらない．解像度を変えるときはこれだけを変更 |
| `virtual_camera.rate_hz` | `10.0` | 周期（sim 時間） |
| `virtual_camera.min_range` / `max_range` | `0.25` / `3.0` | 検出距離 [m]．ステレオの実測に合わせた値（0.25m 未満は計測不可，3m までは誤差の 90% 点が約 0.3m） |
| `virtual_camera.threads` | `4` | 描画のスレッド数 |
| `virtual_camera.publish_points` | `false` | 確認用の点群を出力する |

- `virtual_camera.cameras.<stereo|main>.width/height/horizontal_fov` は本物のカメラ（Gazebo）の仕様（800×800，80°）で，焦点距離と `camera_info` の計算に使用します．カメラ自体が変わらない限り変更しないでください．
- 点群（`/virtual_camera/<カメラ>/points`）は深度画像の有限画素を 3 次元に戻したもので，点数は最大で解像度の画素数です．点間隔は `downsample: 4` で 1m 先 0.8cm・4m 先 3.4cm です．
- 計算負荷: 200×200（既定の `downsample: 4`）・10Hz で約 0.4 コア（2 台 `[stereo, main]` で約 0.6 コア）．800×800（`downsample: 1`）では約 3.8 コアとなり，シムの RTF が目に見えて下がります．
- 実物の効果（近すぎると奥に出る・穴・距離の誤差など）はまだ入っていない理想カメラです．

## 外部由来のコード

- `control/jaxa_*` は [JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator)（Apache-2.0）の `ctl_only`・`fsm` の移植です．ROS 型を外し，パラメータはコンストラクタで受けます．
- `guidance/minco/` と `guidance/rebound/` は GCOPTER（MIT）と EGO-Planner-v2 の考え方に基づきます．GCOPTER のヘッダは `third_party/gcopter` に置きます．
- 出典とライセンスの一覧はルートの [README.md](../README.md#第三者コードとライセンス) にあります．
