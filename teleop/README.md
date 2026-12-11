# teleop（パッケージ `sobits_intball2_teleop`）

キーボードまたは Joy-Con で機体を今の位置からの相対で動かすためのパッケージです（C++・ament_cmake）．入力から目標の基準を作る backend ノードと，RViz の Panel/Tool，Joy-Con の入力ノードで構成します．backend ノードには，壁に近づく速さを弱める [Shared Control](#shared-control) も入っています．

## 構成

```text
teleop/
├── include/sobits_intball2_teleop/, src/   # 公開ヘッダと実装（同じ並び）
│   ├── core/      # ROS・Qt に依存しない処理（基準の生成，誤差の上限，入力の排他など）
│   ├── codec/     # backend と Panel が std_msgs/String で交換する JSON 形式
│   ├── backend/   # teleop ノード
│   ├── rviz/      # RViz の Panel・Tool とキー入力
│   ├── joycon/    # Joy-Con の入力（ROS 非依存の処理は core/，ノードは nodes/）
│   └── shared_control/  # Shared Control の計算（ROS・Qt に依存しない．距離の表の読み込みと CBF）
├── launch/        # teleop.launch.py，joycon.launch.py
├── config/        # RViz の設定（teleop.rviz），Joy-Con の設定（joycon_*.yaml，teleop_bridge.yaml），
│                  # Shared Control の設定（shared_control.yaml）
├── test/          # 単体・結合テスト，期待値の CSV（test/data），手動の確認（test/manual）
└── rviz_plugins.xml
```

## キーボードテレオペ

1. `gnc_bringup.launch.py` を起動します（統合制御ノード `jaxa_control_node` も起動します）．テレオペ側の RViz を使うため，こちらの RViz は止めます．
   ```sh
   ros2 launch sobits_intball2_gnc gnc_bringup.launch.py use_rviz:=false
   ```
2. [teleop.launch.py](launch/teleop.launch.py) を起動します．teleop ノードと，機体の真後ろ斜め上から見る RViz（[teleop.rviz](config/teleop.rviz)）が開きます．
   ```sh
   ros2 launch sobits_intball2_teleop teleop.launch.py
   ```
3. RViz の 3D 画面をクリックし，`Enter` で開始します．もう一度 `Enter` で終了です．

<p align="center">
  <img src="../docs/images/teleop_tracking.png" alt="テレオペのRViz画面（キーボードで前進中）．左が機体の後方斜め上からの3D表示，右がPanel（入力元の切り替え・並進・回転・速度と加速度・誤差・8基のファンの指令duty）" width="840">
</p>

| 操作 | キー |
| --- | --- |
| 前後・左右・上下 | `W`/`S`・`A`/`D`・`R`/`F` |
| ピッチ・ヨー・ロール | `↑`/`↓`・`←`/`→`・`Q`/`E` |
| 開始・終了 | `Enter` |
| 非常停止 | `Esc`・`Space`（そのあとは `Enter` 1回で再開） |
| 速度の段階 | `[` / `]`（動いている最中でも変更可能） |
| 加速度の段階 | `,` / `.`（動いている最中でも変更可能） |
| NO CONTROL（ファン停止で漂流）と制御復帰 | `N`（押すたびに切り替え）．`Esc`・`Space` でも復帰 |
| 入力元の切り替え（キーボード ⇄ Joy-Con） | `J`（詳細は次節） |

### 入力元の切り替え（キーボード ⇄ Joy-Con）

- `J` キー，Panel 右上の「KEYBOARD」「JOY-CON」ボタン，または Joy-Con（R）の `HOME` 長押し（1 秒）で切り替えます．
- 現在の入力元は `/gnc/teleop/input_source`（`std_msgs/String`，値: `keyboard` / `joycon`，`reliable + transient_local`）で共有し，未受信時は `keyboard` です．
- `joycon` 選択時は Panel から `/gnc/teleop/key_state` を送らず，キー表示が Joy-Con のボタン名（`R↑`・`ZR`・`ZL`・`▲` など）に変わります．キーボードは `Esc`・`Space`（非常停止，約 0.5 秒だけ `estop` を送信）と `J` のみ有効です．
- 切り替えると機体は減速して停止し，切り替え先は待機状態から始まります（`Enter` または Joy-Con の `+` で開始）．

### RViz Panel の見方と内部挙動

**画面の見方**

- **一番上の行**: 現在の入力元と切り替えボタン（「KEYBOARD」「JOY-CON」，現在の入力元が青）．
- **上のバナー**: 状態（`TRACKING`・`STALLED`・`DISCONNECTED`・`NO CONTROL` など），操作のヒント（白），入力元の切り替え方（黄）．
- **速度と加速度**: 現在の段階表示．走行中でも変更でき，即座に反映されます．
- **位置と向きのずれ**: 基準と機体の差を表示し，上限に近づくと黄→赤に変化します．
- **8 基のファン配置と指令 duty（0〜100%）**: 機体を斜め後方・右上から見た図．手前側は塗りつぶし，奥側は破線，黄色の輪は前方カメラの目印です．

**内部挙動と設定**

- 速度は加速度上限に従って滑らかに変化します．減速中は完了まで誤差上限を元の値のまま保つため，速度を下げただけで `STALL` することはありません（加速度を下げると停止距離が長くなります）．
- ずれが上限を超えると基準はその場で止まって機体を待ちます（バナーが黄色）．2 秒経過しても追いつかなければ（壁衝突など）自動で停止し（バナーが `STALL_STOPPED`），`Enter` で再開します．
- 速度・加速度の段階や誤差上限などは [gnc_py/config/gnc_params.yaml](../gnc_py/config/gnc_params.yaml) の `teleop:` で変更できます．

## Joy-Con

Joy-Con（左右 1 本ずつ，縦持ち）で操作できます．Joy-Con の入力はパッケージ内の 3 つのノードが処理します（evdev は `linux/input.h` を直接使うため追加の依存はありません）．

```text
Joy-Con -> joycon_driver -> joycon_input -> teleop_bridge -> /gnc/teleop/key_state -> teleop_node
```

起動（`teleop_node` を先に起動しておく）:

```sh
ros2 launch sobits_intball2_teleop joycon.launch.py
```

| 操作 | ボタン |
| --- | --- |
| 前後・左右 | R スティック |
| 上・下 | `ZR`・`R` |
| 回転（ジャイロ） | `ZL` を押している間，L を傾ける |
| 回転（スティック） | L スティック（ピッチ・ヨー），`ZL`・`L`（ロール） |
| 回転の方式の切り替え（ジャイロ ⇄ スティック） | `CAPTURE`（L のスクショボタン） |
| 開始・終了 | `+` |
| 非常停止 | `−`（操作の権利がなくても効く） |
| 速度の段階 | 十字キー 上・下 |
| 加速度の段階 | 十字キー 右・左 |
| 入力元の切り替え（Joy-Con ⇄ キーボード） | R の `HOME` を 1 秒長押し |

- 回転の方式は RViz の Panel の回転の欄に表示されます（`GYRO MODE` / `STICK MODE`）．`/joycon/rotation_mode`（`std_msgs/String`，`gyro` または `stick`，reliable + transient_local）から受け取ります．
- Shared Control が速度を弱めている間は，弱めた割合に応じて R の Joy-Con が振動します．振動するのは Joy-Con で操作しているとき（Joy-Con が操作の権利を持ち，`+` で開始したあと）だけで，キーボード操作中は振動しません．
- Joy-Con のデバイスを読むためにホストに udev ルールが必要です（`/etc/udev/rules.d/99-joycon.rules`，vendor `057e`・product `2006`/`2007` の event を `0666`）．手順はトップの [README.md](../README.md#joy-conを使う場合任意) を参照してください．

## Shared Control

テレオペで壁に近づく速さを弱め，機体を壁の手前で止める機能です．teleop ノードの中にあるので，キーボードと Joy-Con のどちらの入力にも効きます（どちらも `/gnc/teleop/key_state` を通ります）．teleop ノード起動時は OFF で，OFF の間は Shared Control がないときと同じ動きです．

### 仕組み

制御バリア関数（CBF）を使い，並進の速度指令のうち壁に向かう成分だけを制限します．距離の表（ESDF）と CBF を組み合わせる考え方は Zhang et al.（arXiv:2606.01605，トップの [参考文献](../README.md#参考文献)）を参考にしています．

1. 起動時に，壁までの距離の表（ESDF，`gnc_py/maps/jem_esdf.*`）を読み込みます．
2. 毎周期，機体の位置（TF `iss_body` ← `body`）での壁までの距離 d と，一番近い壁から離れる向き n を表から求めます．
3. 安全な境界までの残り h = d − r − m − τ·max(s, 0) を計算します．r は機体の半径，m はマージン，s は操作者の指令が壁に近づく速さ，τ は指令から実際の動きまでの遅れです．
4. 壁に近づいてよい速さを s_max = min(α·h, √(2·a·h)) とします．a はブレーキの加速度で，現在の加速度の段階での一番弱い軸の値を使います．h が負のときは s_max = α·h（負）となり，壁から離れる指令しか通りません．
5. s が s_max を超えるときだけ，指令 v_op を v = v_op + (s − s_max)·n に直します．

壁に沿う動き・壁から離れる動き・回転は変えません．機体が地図の外にいるときや壁の向きが求まらないときは，並進を止めます（回転はそのまま）．制限するのは速度指令であり，機体が指令に追従することを前提にしているため，衝突しないことを保証するものではありません．

### 使い方と表示

- Panel 右上の `SHARED CTRL` ボタン，またはサービス `/gnc/teleop/set_shared_control`（`std_srvs/SetBool`）で ON・OFF を切り替えます．ボタンの表示は teleop ノードの状態に従うので，teleop ノードが受け付けなければ元に戻ります．
  ```sh
  ros2 service call /gnc/teleop/set_shared_control std_srvs/srv/SetBool "{data: true}"
  ```
- Panel の TRANSLATION の見出しの右に，現在の状態が表示されます．

| 表示 | 色 | 意味 |
| --- | --- | --- |
| `SHARED CTRL OFF` | 灰 | OFF |
| `SHARED CTRL ON · wall 0.42 m · assist 0%` | 緑 | ON．指令は変えていない |
| `SHARED CTRL ON · wall 0.25 m · assist 40%` | 黄 | ON．指令を弱めている |
| `SHARED CTRL: NO MAP` | 灰 | 距離の表を読み込めなかったので ON にできない |

- `wall` は表から求めた壁までの距離です（機体の中心から，一番近い壁のボクセルの中心まで）．`assist` は指令を変えた量を速度の上限に対する割合で表したものです（0〜100%）．

### 設定

[config/shared_control.yaml](config/shared_control.yaml) に書きます．`teleop.launch.py` がこのファイルを teleop ノードに渡し（`shared_control_params_file:=<path>` で差し替え可能），teleop ノードは起動時に読みます．

| パラメータ | 既定値 | 内容 |
| --- | --- | --- |
| `shared_control.enabled` | `false` | 起動時に ON にするか |
| `shared_control.alpha` | `0.5` | α [1/s]．小さくすると早めにゆるやかに減速する |
| `shared_control.robot_radius` | `0.15` | 機体の半径 r [m]（実測していない） |
| `shared_control.margin` | `0.05` | マージン m [m]．大きくすると壁から遠くで止まる |
| `shared_control.lag_time` | `0.0` | 遅れ τ [s]．大きくすると速く近づくときに早めに減速する |
| `shared_control.esdf_file` | `jem_esdf.json` | 距離の表．相対パスは `share/sobits_intball2_gnc/maps/` から探す |

`enabled: true` でも，距離の表を読み込めなければ OFF で起動して警告を出します．その場合も teleop 自体は通常どおり動きます．

### 他のノードとのやりとり

- サービス `/gnc/teleop/set_shared_control`（`std_srvs/SetBool`）: `true` で ON，`false` で OFF．距離の表がないときに ON にしようとすると失敗が返ります．
- `/gnc/teleop/state` に次の 4 項目が入っています．

| 項目 | 内容 |
| --- | --- |
| `shared_control` | 現在 ON か |
| `shared_control_ready` | 距離の表を読み込んだか（ON にできるか） |
| `assist` | 指令を変えた量（0〜1．OFF の間は 0） |
| `wall_distance` | 壁までの距離 [m]．求まらないときは −1．OFF の間も計算する |

### 地図

距離の表は，元の地図 `jem_octomap.bt` と並べて `gnc_py/maps/` に置いてあります．地図を作り直す方法は [gnc_py/tools/README.md](../gnc_py/tools/README.md) を参照してください．

## テスト

テストもビルドするには `--cmake-args -DBUILD_TESTING=ON` を付けます（付けないと古いテストのバイナリが残ります）．

ワークスペースのルートへ移動します．

```sh
cd ~/colcon_ws
```

テスト有効で `sobits_intball2_teleop` をビルドします．

```sh
colcon build --packages-select sobits_intball2_teleop --cmake-args -DBUILD_TESTING=ON
```

テストのバイナリは `build/sobits_intball2_teleop/` にできます．

| テスト | 対象 |
| --- | --- |
| `test_core` | 基準の生成，誤差の上限，入力の排他など（ROS 不要） |
| `test_transport` | backend と Panel が交換する JSON 形式 |
| `test_shared_control` | 距離の表の読み込みと CBF（Python 実装の出力と比較） |
| `test_joycon` | Joy-Con の入力とブリッジ（Python 実装の出力を記録した `test/data/joycon_*_golden.csv` と比較） |
| `test_backend` | teleop ノード（ROS の通信を使う） |
| `test_panel` | Panel と teleop ノードの結合（ROS の通信と Qt を使う） |

`test_backend` と `test_panel` は ROS の通信を使います．シミュレータと別の `ROS_DOMAIN_ID` で 1 つずつ実行してください．同じドメインで同時に実行すると，テスト同士のトピックが混ざって失敗することがあります．

ビルドディレクトリへ移動します．

```sh
cd ~/colcon_ws/build/sobits_intball2_teleop
```

`test_backend` を実行します．

```sh
ROS_DOMAIN_ID=93 ./test_backend
```

`test_panel` をオフスクリーンモードで実行します．

```sh
ROS_DOMAIN_ID=93 QT_QPA_PLATFORM=offscreen ./test_panel
```
