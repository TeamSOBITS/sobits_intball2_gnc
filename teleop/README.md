# teleop（パッケージ `sobits_intball2_teleop`）

キーボードまたは Joy-Con で機体を現在位置からの相対移動で操作するパッケージです（C++・ament_cmake）．入力から目標基準を生成する backend ノード，RViz の Panel/Tool，Joy-Con 入力ノード，および壁への接近速度を制限する [Shared Control](#shared-control) で構成します．

## 構成

```text
teleop/
├── include/sobits_intball2_teleop/, src/   # 公開ヘッダと実装（同じ並び）
│   ├── core/            # ROS・Qt 非依存の処理（基準生成，誤差上限，入力排他など）
│   ├── codec/           # backend と Panel が std_msgs/String で交換する JSON 形式
│   ├── backend/         # teleop ノード
│   ├── rviz/            # RViz の Panel・Tool とキー入力
│   ├── joycon/          # Joy-Con 入力（ROS 非依存処理は core/，ノードは nodes/）
│   └── shared_control/  # Shared Control の計算（ROS・Qt 非依存．ESDF 読込と CBF）
├── launch/              # teleop.launch.py，joycon.launch.py
├── config/              # teleop.rviz，joycon_*.yaml，teleop_bridge.yaml，shared_control.yaml
├── test/                # 単体・結合テスト，期待値 CSV（test/data），手動確認（test/manual）
└── rviz_plugins.xml
```

## キーボードテレオペ

1. `gnc_bringup.launch.py` を起動します（テレオペ側の RViz を使うため `use_rviz:=false` を指定）．
   ```sh
   ros2 launch sobits_intball2_gnc gnc_bringup.launch.py use_rviz:=false
   ```
2. [teleop.launch.py](launch/teleop.launch.py) を起動し，teleop ノードと専用 RViz（[teleop.rviz](config/teleop.rviz)）を立ち上げます．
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
| 非常停止 | `Esc`・`Space`（そのあとは `Enter` 1 回で再開） |
| 速度の段階 | `[` / `]`（動いている最中でも変更可能） |
| 加速度の段階 | `,` / `.`（動いている最中でも変更可能） |
| NO CONTROL（ファン停止で漂流）と制御復帰 | `N`（押すたびに切り替え）．`Esc`・`Space` でも復帰 |
| 入力元の切り替え（キーボード ⇄ Joy-Con） | `J` |

<details>
<summary>入力元の切り替えと RViz Panel の見方・内部挙動</summary>

### 入力元の切り替え（キーボード ⇄ Joy-Con）

- `J` キー，Panel 右上の「KEYBOARD」「JOY-CON」ボタン，または Joy-Con（R）の `HOME` 長押し（1 秒）で切り替えます．
- 現在の入力元は `/gnc/teleop/input_source`（`std_msgs/String`，値：`keyboard` / `joycon`，`reliable + transient_local`）で共有し，未受信時は `keyboard` です．
- `joycon` 選択時は Panel から `/gnc/teleop/key_state` を送らず，キー表示が Joy-Con のボタン名（`R↑`・`ZR`・`ZL`・`▲` など）に変わります．キーボードは `Esc`・`Space`（非常停止）と `J` のみ有効です．
- 切り替えると機体は減速して停止し，切り替え先は待機状態から始まります（`Enter` または Joy-Con の `+` で開始）．

### RViz Panel の見方と内部挙動

- **最上段・バナー**: 現在の入力元ボタン（青）と状態（`TRACKING`・`STALLED`・`DISCONNECTED`・`NO CONTROL` 等）を表示します．
- **速度・加速度・誤差・ファン duty**: 速度・加速度段階は走行中も即時変更可能で，誤差が上限に近づくと黄→赤に変化します．8 基のファン配置図では手前側を塗りつぶし，奥側を破線，前方カメラを黄色の輪で表示します．
- **ストール保護と設定**: ずれが上限を超えると基準がその場で待機し（黄），2 秒経過しても追いつかなければ自動停止（`STALL_STOPPED`，`Enter` で再開）します．段階や上限は [gnc_py/config/gnc_params.yaml](../gnc_py/config/gnc_params.yaml) の `teleop:` で変更できます．

</details>

## Joy-Con

Joy-Con（左右 1 本ずつ，縦持ち）で操作できます（evdev は `linux/input.h` を直接使うため追加依存なし）．事前準備の udev ルールはトップの [README_ja.md](../README_ja.md#joy-conを使う場合任意) を参照してください．

```text
Joy-Con -> joycon_driver -> joycon_input -> teleop_bridge -> /gnc/teleop/key_state -> teleop_node
```

`teleop_node` を起動した状態で Joy-Con ノードを起動します．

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

- 回転方式は `/joycon/rotation_mode`（`gyro` / `stick`）経由で Panel に表示されます．Shared Control が速度を弱めている間は，Joy-Con 操作時のみ弱めた割合に応じて R の Joy-Con が振動します．

## Shared Control

テレオペで壁に近づく速さを弱め，機体を壁の手前で止める機能です（キーボード・Joy-Con 共通，起動時は OFF）．

Panel 右上の `SHARED CTRL` ボタン，またはサービス `/gnc/teleop/set_shared_control`（`std_srvs/SetBool`）で ON・OFF を切り替えます．

```sh
ros2 service call /gnc/teleop/set_shared_control std_srvs/srv/SetBool "{data: true}"
```

| 表示 | 色 | 意味 |
| --- | --- | --- |
| `SHARED CTRL OFF` | 灰 | OFF |
| `SHARED CTRL ON · wall 0.42 m · assist 0%` | 緑 | ON．指令は変えていない |
| `SHARED CTRL ON · wall 0.25 m · assist 40%` | 黄 | ON．指令を弱めている |
| `SHARED CTRL: NO MAP` | 灰 | 距離の表を読み込めなかったので ON にできない |

<details>
<summary>Shared Control の仕組み・設定パラメータ・トピック仕様</summary>

### 仕組み

制御バリア関数（CBF）を使い，並進速度指令のうち壁に向かう成分だけを制限します（Zhang et al.，arXiv:2606.01605，トップの [参考文献](../README_ja.md#参考文献) を参照）．壁に沿う動き・離れる動き・回転は変えず，地図外や勾配不定時は並進のみ停止します（追従遅れによる衝突非発生を保証するものではありません）．

1. 起動時に静的距離場（ESDF，`gnc_py/maps/jem_esdf.*`）を読み込みます．地図の再生成手順は [guidance/README.md（静的 ESDF 生成ツール）](../gnc_py/sobits_intball2_gnc/guidance/README.md#static-esdf-tools) を参照してください．
2. 毎周期，機体位置（TF `iss_body <- body`）での壁距離 d と離反単位法線 n を取得します．
3. 安全余裕 h = d − r − m − τ·max(s, 0) を計算し，許容接近速度を s_max = min(α·h, √(2·a·h)) とします（h < 0 時は s_max = α·h）．
4. s > s_max のときのみ，指令 v_op を v = v_op + (s − s_max)·n へ射影します．

### 設定（[config/shared_control.yaml](config/shared_control.yaml)）

`teleop.launch.py` から渡します（`shared_control_params_file:=<path>` で差し替え可能，ESDF 読込失敗時は警告を出して OFF 起動）．

| パラメータ | 既定値 | 内容 |
| --- | --- | --- |
| `shared_control.enabled` | `false` | 起動時に ON にするか |
| `shared_control.alpha` | `0.5` | α [1/s]．小さくすると早めにゆるやかに減速する |
| `shared_control.robot_radius` | `0.15` | 機体の半径 r [m]（実測していない） |
| `shared_control.margin` | `0.05` | マージン m [m]．大きくすると壁から遠くで止まる |
| `shared_control.lag_time` | `0.0` | 遅れ τ [s]．大きくすると速く近づくときに早めに減速する |
| `shared_control.esdf_file` | `jem_esdf.json` | 距離の表．相対パスは `share/sobits_intball2_gnc/maps/` から探す |

### 状態項目（`/gnc/teleop/state`）

| 項目 | 内容 |
| --- | --- |
| `shared_control` | 現在 ON か |
| `shared_control_ready` | 距離の表を読み込んだか（ON にできるか） |
| `assist` | 指令を変えた量（0〜1．OFF の間は 0） |
| `wall_distance` | 壁までの距離 [m]．求まらないときは −1．OFF の間も計算する |

</details>

## テスト

<details>
<summary>C++ 単体・結合テストのビルドと実行手順</summary>

テストを含めてビルドするには `--cmake-args -DBUILD_TESTING=ON` を指定します．

ワークスペースのルートへ移動します．

```sh
cd ~/colcon_ws
```

テスト有効で `sobits_intball2_teleop` をビルドします．

```sh
colcon build --packages-select sobits_intball2_teleop --cmake-args -DBUILD_TESTING=ON
```

| テスト | 対象 |
| --- | --- |
| `test_core` | 基準の生成，誤差の上限，入力の排他など（ROS 不要） |
| `test_transport` | backend と Panel が交換する JSON 形式 |
| `test_shared_control` | 距離の表の読み込みと CBF（Python 実装の出力と比較） |
| `test_joycon` | Joy-Con の入力とブリッジ（`test/data/joycon_*_golden.csv` と比較） |
| `test_backend` | teleop ノード（ROS 通信あり） |
| `test_panel` | Panel と teleop ノードの結合（ROS 通信＋Qt） |

`test_backend` と `test_panel` はシミュレータと別の `ROS_DOMAIN_ID` で 1 つずつ実行してください．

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

</details>
