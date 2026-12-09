# Navigation
**今の範囲**: Navigationが持つのは、「名前の付いた地点をTFとして配信する」機能と、「OctoMapをRVizのMarkerとして配信する」機能です。狭義の自己位置推定（機体の位置・姿勢をセンサーから推定すること）は扱いません。機体の位置には、シミュレータが真値として配信するTF（`iss_body`<-`body`）をそのまま使います（使うのは`control/`側です）。

```
navigation/
├── location_broadcaster.py  # maps/iss_location.yaml の登録地点を TF として配信（10Hz）
├── octomap_marker_publisher.py  # OctoMap（.bt）を RViz 用の Marker として1回配信
└── location_setting.py      # ロケーション登録 GUI（Tkinter + Zenity）
```

## 地点登録方法

1. YAML に登録した地点を、TF として配信します。
   ```sh
   ros2 run sobits_intball2_gnc location_broadcaster
   ```
   - `maps/iss_location.yaml` の地点を、`iss_body` 座標系の TF フレームとして 10Hz で配信します。
   - YAML ファイルを変更すると、再起動しなくても、すぐに反映されます。

2. 地点を登録する GUI を起動します。
   ```sh
   ros2 run sobits_intball2_gnc location_setting
   ```
   - Zenity のファイル選択ダイアログが開きます（既定: [maps/iss_location.yaml](../../maps/iss_location.yaml)）。
   - シミュレータの中で、登録したい地点・姿勢まで機体を動かします。GUI で地点名を入力して **SNAP CURRENT POS** を押すと、今の位置・姿勢が登録されます。
   - 登録した地点の削除や名前の変更も、GUI からできます。

## 地図配信方法

```sh
ros2 run sobits_intball2_gnc octomap_marker_publisher
```

- [maps/jem_octomap.bt](../../maps/jem_octomap.bt)（JEM を切り出した OctoMap）を、占有ボクセルの cube list の Marker として、`octomap_marker` に1回だけ配信します。RELIABLE + TRANSIENT_LOCAL なので、あとから起動した RViz も受け取れます。
- Marker は `iss_body` 座標系に `frame_locked` で置くので、ISS が動いても、RViz の上で一緒に動きます。
- パラメータ: `map_file`（別の `.bt` を指定する）、`frame_id`（既定は `iss_body`）
- このノードは、RViz で見るためだけのものです。障害物の判定など、計画の側は、別に地図を読み込みます。
- このノードは、`gnc_bringup.launch.py` が自動で起動します。

## 既知の制約（実機化に向けて）

Navigationは、自己位置を、シミュレータが配信するTF（`iss_body`<-`body`）に頼っています。このTFは**シミュレータでだけ使える近似的な真値**で、実機にはありません。実機でIMUだけ（ほかのセンサーなし）を使って自己位置・姿勢を求める場合は、次の原理的な制約に注意が必要です。

- **並進位置の推定**（加速度計の二重積分）では、誤差が時間の**2乗**で大きくなります。そのため、外部の参照（カメラ・マーカー・超音波など）なしで、長い時間精度を保つのは、現実的には困難です。
- **姿勢の推定**（ジャイロの一重積分）では、誤差は時間に**比例**して大きくなるので、並進よりは現実的です。ただし、無重力環境（ISS の中）では、加速度計で重力の向きを検知できません。そのため、地上のロボットでよく使う「重力を基準にした傾きの補正」が使えません。

将来、姿勢推定器や自己位置推定器（相補フィルタ、カルマンフィルタなど）を自前で実装する場合は、このディレクトリに `navigation/utils/`（ROSに依存しない純粋関数の層）を作ることを想定しています。設計方針は `control/utils/` と同じにします（コンストラクタは素の値を受け取る、単体テストができる）。
