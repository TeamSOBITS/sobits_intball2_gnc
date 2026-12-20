# Navigation

自己位置推定本体は外部（シミュレータ TF または別パッケージの ORB-SLAM3 等の SLAM）に委譲し，このモジュールは目的地 TF・環境マップ配信と航法インターフェースを担います．自機位置は外部が配信する TF（`iss_body <- body`）を `control/`・`guidance/` 側が消費します．

```text
navigation/
├── location_broadcaster.py      # maps/iss_location.yaml の登録地点を TF として配信（10Hz）
├── octomap_marker_publisher.py  # OctoMap（.bt）を RViz 用の Marker として 1 回配信
└── location_setting.py          # ロケーション登録 GUI（Tkinter + Zenity）
```

## 地点登録方法

1. YAML に登録された地点を TF としてパブリッシュします．
   ```sh
   ros2 run sobits_intball2_gnc location_broadcaster
   ```
   - `maps/iss_location.yaml` の地点を `iss_body` 座標系の TF フレームとして 10Hz で配信します．
   - YAML ファイルの変更をリアルタイムで検知し，再起動なしに反映します．

2. ロケーション登録 GUI を起動します．
   ```sh
   ros2 run sobits_intball2_gnc location_setting
   ```
   - Zenity のファイル選択ダイアログが開きます（デフォルト：[maps/iss_location.yaml](../../maps/iss_location.yaml)）．
   - シミュレータ内でロボットを登録したい地点・姿勢に移動させ，GUI で地点名を入力して **SNAP CURRENT POS** を押すと登録されます．
   - 登録済みの地点の削除・リネームも GUI から行えます．

## 地図配信方法

`octomap_marker_publisher` を単体起動して OctoMap を RViz へ配信します（`gnc_bringup.launch.py` では既定 OFF です．起動する場合は `use_octomap_marker:=true` を指定します）．

```sh
ros2 run sobits_intball2_gnc octomap_marker_publisher
```

- [maps/jem_octomap.bt](../../maps/jem_octomap.bt)（JEM を切り出した OctoMap）を，占有ボクセルの cube list Marker として `octomap_marker` に 1 回だけ配信します．
- QoS は `RELIABLE` + `TRANSIENT_LOCAL` のため，後から起動した RViz でも受信できます．
- `iss_body` 座標系に `frame_locked` で置くので，ISS が動いても RViz 上で追従します．
- パラメータ：`map_file`（別の `.bt` を指定），`frame_id`（既定 `iss_body`）．
- RViz で見るためだけのノードで，障害物判定などの計画側は別に地図を読み込みます．

## 既知の制約（実機化に向けて）

現状の自己位置はシミュレータが配信する TF（`iss_body <- body`）に依存しています．これは**シミュレータ限定の近似真値**で，実機には存在しません．実機で IMU 単独（他センサーなし）で自己位置・姿勢を求める場合，以下の原理的な制約に注意が必要です．

- **並進位置の推定**（加速度計の二重積分）は，誤差が時間の **2 乗**で発散するため，外部参照（カメラ・マーカー・超音波等）なしでの長時間の精度維持は現実的に困難です．
- **姿勢の推定**（ジャイロの一重積分）は誤差が時間に**比例**するため相対的に現実的ですが，無重力環境（ISS 内）では加速度計による重力方向の検知ができず，地上のロボットで一般的な「重力を基準にした傾き補正」が使えません．

将来，自前の姿勢推定器・自己位置推定器（相補フィルタ／Kalman フィルタ等）を実装する場合は，このディレクトリに `navigation/utils/`（ROS 非依存の pure function レイヤー）を新設し，`control/utils/` と同じ設計方針（素値コンストラクタ・単体テスト可能）を踏襲することを想定しています．
