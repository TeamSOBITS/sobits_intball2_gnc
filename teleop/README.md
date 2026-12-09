# teleop （パッケージ `sobits_intball2_teleop`）

キーボードや Joy-Con で、機体を今の位置から相対的に動かすためのパッケージです（C++・ament_cmake）。入力から目標の基準を作る backend ノード、RViz の Panel と Tool、Joy-Con の入力ノードからなります。backend ノードには、壁に近づく速さを弱める Shared Control も入っています。

起動の方法・操作・設定は、トップの [README.md](../README.md#キーボードテレオペ) を参照してください。

## 構成

```
teleop/
├── include/sobits_intball2_teleop/, src/   # 公開ヘッダと実装（同じ並び）
│   ├── core/      # ROS・Qt に依存しない処理（基準の生成、誤差の上限、入力の排他など）
│   ├── codec/     # backend と Panel が std_msgs/String で交換する JSON 形式
│   ├── backend/   # teleop ノード
│   ├── rviz/      # RViz の Panel・Tool とキー入力
│   ├── joycon/    # Joy-Con の入力（ROS 非依存の処理は core/、ノードは nodes/）
│   └── shared_control/  # Shared Control の計算（ROS・Qt に依存しない。距離の表の読み込みと CBF）
├── launch/        # teleop.launch.py、joycon.launch.py
├── config/        # RViz の設定（teleop.rviz）、Joy-Con の設定（joycon_*.yaml、teleop_bridge.yaml）、
│                  # Shared Control の設定（shared_control.yaml）
├── test/          # 単体・結合テスト、期待値の CSV（test/data）、手動の確認（test/manual）
└── rviz_plugins.xml
```

## Joy-Con

Joy-Con（左右 1 本ずつ、縦持ち）で操作できます。Joy-Con の入力は、このパッケージの 3 つのノードが処理します。デバイスの読み取りには `linux/input.h` を直接使うので、追加の依存はありません。

```
Joy-Con → joycon_driver → joycon_input → teleop_bridge → /gnc/teleop/key_state → teleop_node
```

起動（teleop_node を先に起動しておく）:

```sh
ros2 launch sobits_intball2_teleop joycon.launch.py
```

| 操作 | ボタン |
| --- | --- |
| 前後・左右 | R スティック |
| 上・下 | `ZR`・`R` |
| 回転（ジャイロ） | `ZL` を押している間、L を傾ける |
| 回転（スティック） | L スティック（ピッチ・ヨー）、`ZL`・`L`（ロール） |
| 回転の方式の切り替え（ジャイロ ⇄ スティック） | `CAPTURE`（L のスクショボタン） |
| 開始・終了 | `+` |
| 非常停止 | `−`（操作の権利がなくても効く） |
| 速度の段階 | 十字キー 上・下 |
| 加速度の段階 | 十字キー 右・左 |
| 入力元の切り替え（Joy-Con ⇄ キーボード） | R の `HOME` を 1 秒長押し |

- 今の回転の方式は、RViz の Panel の回転の欄に表示されます（`GYRO MODE` / `STICK MODE`）。Panel は、この値を `/joycon/rotation_mode`（`std_msgs/String`、`gyro` か `stick`、reliable + transient_local）から受け取ります。
- Shared Control が速度を弱めている間は、弱めた割合に応じて R の Joy-Con が振動します。振動するのは Joy-Con で操作しているとき（Joy-Con が操作の権利を持ち、`+` で開始したあと）だけで、キーボードで操作しているときは振動しません。
- Joy-Con のデバイスを読むには、ホストに udev の規則が必要です。手順はトップの [README.md](../README.md#joy-conを使う場合任意) にあります。
- テストは `test_joycon`（gtest）です。Python で作っていたころの出力を記録した CSV（`test/data/joycon_*_golden.csv`）と比べています。

## Shared Control

壁に近づく速さを弱める機能です。teleop ノードの中にあるので、キーボードと Joy-Con のどちらの入力にも効きます（どちらの入力も `/gnc/teleop/key_state` を通ります）。teleop ノードを起動したときは OFF で、OFF の間は Shared Control がないときと同じように動きます。

### 仕組み

制御バリア関数（CBF）を使い、並進の速度指令のうち壁に向かう成分だけを制限します。距離の表（ESDF）と CBF を組み合わせる考え方は、Zhang et al.（arXiv:2606.01605。トップの [参考文献](../README.md#参考文献)）を参考にしています。

1. 起動時に、壁までの距離の表（ESDF、`gnc_py/maps/jem_esdf.*`）を読み込みます。
2. 毎周期、機体の位置（TF `iss_body` ← `body`）での壁までの距離 d と、一番近い壁から離れる向き n を、表から求めます。
3. 安全な境界までの残り h = d − r − m − τ·max(s, 0) を計算します。r は機体の半径、m はマージン、s は操作者の指令が壁に近づく速さ、τ は指令から実際の動きまでの遅れです。
4. 壁に近づいてよい速さを s_max = min(α·h, √(2·a·h)) とします。a はブレーキの加速度で、今の加速度の段階での一番弱い軸の値を使います。h が負のときは s_max = α·h（負）になり、壁から離れる指令しか通りません。
5. s が s_max を超えるときだけ、指令 v_op を v = v_op + (s − s_max)·n に直します。

壁に沿う動き、壁から離れる動き、回転は変えません。機体が地図の外にいるときや壁の向きが求まらないときは、並進を止めます（回転はそのまま）。この機能が制限するのは速度の指令です。機体が指令に追従することを前提にしているので、衝突しないことを保証するものではありません。

### 使い方と表示

- Panel 右上の `SHARED CTRL` ボタン、またはサービス `/gnc/teleop/set_shared_control`（`std_srvs/SetBool`）で ON・OFF を切り替えます。ボタンの表示は teleop ノードの状態に従うので、teleop ノードが受け付けなければ元に戻ります。
- Panel の TRANSLATION の見出しの右に、今の状態が表示されます。

| 表示 | 色 | 意味 |
| --- | --- | --- |
| `SHARED CTRL OFF` | 灰 | OFF |
| `SHARED CTRL ON · wall 0.42 m · assist 0%` | 緑 | ON。指令は変えていない |
| `SHARED CTRL ON · wall 0.25 m · assist 40%` | 黄 | ON。指令を弱めている |
| `SHARED CTRL: NO MAP` | 灰 | 距離の表を読み込めなかったので、ON にできない |

- `wall` は、表から求めた壁までの距離です（機体の中心から、一番近い壁のボクセルの中心まで）。`assist` は、指令を変えた量を速度の上限に対する割合で表したものです（0〜100%）。

### 設定

`config/shared_control.yaml` に書きます。`teleop.launch.py` がこのファイルを teleop ノードに渡し、teleop ノードは起動時に読みます。

| パラメータ | 既定値 | 内容 |
| --- | --- | --- |
| `shared_control.enabled` | `false` | 起動したときに ON にするか |
| `shared_control.alpha` | `0.5` | α [1/s]。小さくすると、早めにゆるやかに減速する |
| `shared_control.robot_radius` | `0.15` | 機体の半径 r [m]（実測していない） |
| `shared_control.margin` | `0.05` | マージン m [m]。大きくすると、壁から遠くで止まる |
| `shared_control.lag_time` | `0.0` | 遅れ τ [s]。大きくすると、速く近づくときに早めに減速する |
| `shared_control.esdf_file` | `jem_esdf.json` | 距離の表。相対パスは `share/sobits_intball2_gnc/maps/` から探す |

`enabled: true` でも、距離の表を読み込めなければ OFF で起動し、警告を出します。その場合も、teleop 自体はふつうに動きます。

### 他のノードとのやりとり

- サービス `/gnc/teleop/set_shared_control`（`std_srvs/SetBool`）: `true` で ON、`false` で OFF にします。距離の表がないときは、ON にしようとすると失敗が返ります。
- `/gnc/teleop/state` に、次の 4 つの項目が入っています。

| 項目 | 内容 |
| --- | --- |
| `shared_control` | 今 ON か |
| `shared_control_ready` | 距離の表を読み込んだか（ON にできるか） |
| `assist` | 指令を変えた量（0〜1。OFF の間は 0） |
| `wall_distance` | 壁までの距離 [m]。求まらないときは −1。OFF の間も計算する |

### 地図

距離の表は、元の地図 `jem_octomap.bt` と並べて `gnc_py/maps/` に置いてあります。地図を作り直す方法は [gnc_py/tools/README.md](../gnc_py/tools/README.md) を参照してください。

## テスト

テストもビルドするには、`--cmake-args -DBUILD_TESTING=ON` を付けます（付けないと、古いテストのバイナリが残ります）。

```sh
cd ~/colcon_ws
colcon build --packages-select sobits_intball2_teleop --cmake-args -DBUILD_TESTING=ON
```

テストのバイナリは `build/sobits_intball2_teleop/` にできます。

| テスト | 対象 |
| --- | --- |
| `test_core` | 基準の生成、誤差の上限、入力の排他など（ROS 不要） |
| `test_transport` | backend と Panel が交換する JSON 形式 |
| `test_shared_control` | 距離の表の読み込みと CBF（Python で作っていたころの出力と比べる） |
| `test_joycon` | Joy-Con の入力とブリッジ（Python で作っていたころの出力と比べる） |
| `test_backend` | teleop ノード（ROS の通信を使う） |
| `test_panel` | Panel と teleop ノードの結合（ROS の通信と Qt を使う） |

`test_backend` と `test_panel` は ROS の通信を使います。シミュレータと別の `ROS_DOMAIN_ID` で、1 つずつ実行してください。同じドメインで同時に実行すると、テスト同士のトピックが混ざり、失敗することがあります。

```sh
cd ~/colcon_ws/build/sobits_intball2_teleop
ROS_DOMAIN_ID=93 ./test_backend
ROS_DOMAIN_ID=93 QT_QPA_PLATFORM=offscreen ./test_panel
```
