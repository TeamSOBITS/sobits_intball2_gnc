# teleop（パッケージ `sobits_intball2_teleop`）

キーボードまたは Joy-Con で機体を今の位置からの相対で動かすためのパッケージです（C++・ament_cmake）．入力から目標の基準を作る backend ノードと，RViz の Panel/Tool，Joy-Con の入力ノードで構成します．

## 構成

```text
teleop/
├── include/sobits_intball2_teleop/, src/   # 公開ヘッダと実装（同じ並び）
│   ├── core/      # ROS・Qt に依存しない処理（基準の生成，誤差の上限，入力の排他など）
│   ├── codec/     # backend と Panel が std_msgs/String で交換する JSON 形式
│   ├── backend/   # teleop ノード
│   ├── rviz/      # RViz の Panel・Tool とキー入力
│   └── joycon/    # Joy-Con の入力（ROS 非依存の処理は core/，ノードは nodes/）
├── launch/        # teleop.launch.py，joycon.launch.py
├── config/        # RViz の設定（teleop.rviz），Joy-Con の設定（joycon_*.yaml，teleop_bridge.yaml）
├── test/          # 単体・結合テスト，期待値の CSV（test/data），手動の確認（test/manual）
└── rviz_plugins.xml
```

## キーボードテレオペ

1. `gnc_bringup.launch.py` を起動します（`control` も起動します）．テレオペ側の RViz を使うため，こちらの RViz は止めます．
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
| 入力元の切り替え（キーボード ⇄ Joy-Con） | `J`（押すたびに切り替え）．Panel 右上の「KEYBOARD」「JOY-CON」ボタン，Joy-Con（R）の `HOME` 長押し（1秒）でも切り替え可能 |

### 入力元の切り替え（キーボード ⇄ Joy-Con）

- 現在の入力元はトピック `/gnc/teleop/input_source`（`std_msgs/String`，値は `keyboard` または `joycon`，reliable + transient_local）で共有します．値が届くまでは `keyboard` です．
- `joycon` のとき，Panel は `/gnc/teleop/key_state` を送らず（操作の権利を取らず），キー表示が Joy-Con のボタン名（`R↑`・`ZR`・`ZL`・`▲` など）に変わります．キーボードの操作キーは効かず，`Esc`・`Space`（非常停止，約 0.5 秒だけ `estop` を送信）と `J` だけ効きます．
- 切り替えると機体は減速して止まり，切り替え先は待機から始まります（`Enter` または Joy-Con の `+` で開始）．

### RViz Panel の表示と設定

- 一番上の行: 現在の入力元と切り替えボタン（「KEYBOARD」「JOY-CON」，現在の入力元が青）．
- 上のバナー: 状態（TRACKING・STALLED・DISCONNECTED・NO CONTROL など）．その下に操作のヒント（白）と入力元の切り替え方（黄）．
- 速度と加速度: 段階表示．動いている最中に変えても即反映されます．速度は加速度上限に従って滑らかに変化し，速度を下げたときは減速が終わるまで誤差上限を元の値のまま保つため変えただけで STALL することはありません．加速度を下げると停止距離が長くなります．
- 位置と向きのずれ: 機体が向かう基準と機体の差．上限に近づくと黄→赤に変化し，上限を超えると基準はその場で止まって機体を待ちます（バナーが黄色）．2 秒たっても機体が追いつかなければ（壁にぶつかったときなど）自動で停止します（バナーが「STALL_STOPPED」，再開は `Enter`）．
- 8 基のファン配置とそれぞれの指令 duty（0〜100%）: 機体を斜め後方・右上から見た図で，手前側は塗りつぶし，奥側は破線，黄色の輪は前方カメラの目印です．
- 速度・加速度の段階や誤差上限などは `gnc_py/config/gnc_params.yaml` の `teleop:` で変更できます．

## Joy-Con

Joy-Con（左右 1 本ずつ，縦持ち）で操作できます．パッケージ内の 4 つのノードで構成します（evdev は `linux/input.h` を直接使うため追加の依存はありません）．

```text
Joy-Con -> joycon_driver -> joycon_input -> shared_control -> teleop_bridge -> /gnc/teleop/key_state -> teleop_node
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
- Joy-Con のデバイスを読むためにホストに udev ルールが必要です（`/etc/udev/rules.d/99-joycon.rules`，vendor `057e`・product `2006`/`2007` の event を `0666`）．
- テストは `test_joycon`（gtest）です．Python 実装の出力を記録した CSV（`test/data/joycon_*_golden.csv`）と比較しています．
