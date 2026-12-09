<a name="readme-top"></a>

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![License][license-shield]][license-url]

# sobits_intball2_gnc

<!-- 目次 -->
<details>
  <summary>目次</summary>
  <ol>
    <li>
      <a href="#概要">概要</a>
    </li>
    <li>
      <a href="#パッケージ構成">パッケージ構成</a>
    </li>
    <li>
      <a href="#セットアップ">セットアップ</a>
      <ul>
        <li><a href="#環境条件">環境条件</a></li>
        <li><a href="#インストール方法">インストール方法</a></li>
        <li><a href="#joy-conを使う場合任意">Joy-Conを使う場合（任意）</a></li>
      </ul>
    </li>
    <li><a href="#実行方法">実行方法</a></li>
    <li><a href="#キーボードテレオペ">キーボードテレオペ</a></li>
    <li><a href="#shared-control壁に近づく速さを弱める">Shared Control（壁に近づく速さを弱める）</a></li>
    <li><a href="#gncの枠組み">GNCの枠組み</a></li>
    <li><a href="#仮想カメラシム専用">仮想カメラ（シム専用）</a></li>
    <li><a href="#マイルストーン">マイルストーン</a></li>
    <li><a href="#第三者コードとライセンス">第三者コードとライセンス</a></li>
    <li><a href="#参考文献">参考文献</a></li>
  </ol>
</details>

## 概要

Int-Ball2 シミュレータで，機体を自律移動させたり，キーボードやJoy-Conで操作（テレオペ）したりするためのリポジトリです．
ROS2 Humble に対応しています．

<p align="center">
  <img src="docs/minco_obstacle_avoidance.gif" alt="MINCOによる宇宙飛行士の回避（2倍速）" width="640">
</p>

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>


### パッケージ構成

```
sobits_intball2_gnc/                 # gitリポジトリのルート（colconパッケージを3つ含む）
├── gnc_py/                          # パッケージ sobits_intball2_gnc: メインパッケージ（ament_python）
│   ├── config/
│   │   ├── gnc_params.yaml          # GNC パラメータ（ROS2 param 形式：ファン配置・推力モデル・制御ゲイン）
│   │   └── virtual_camera.yaml      # 仮想カメラのパラメータ（カメラ・解像度・距離・メッシュ対応表）
│   ├── maps/
│   │   ├── iss_location.yaml        # 登録済みロケーション一覧（27地点）
│   │   ├── jem_octomap.bt           # JEM の地図（OctoMap）
│   │   └── jem_esdf.npy, .json      # jem_octomap.bt から作った壁までの距離の表（ESDF）．Shared Control が使う
│   ├── sobits_intball2_gnc/
│   │   ├── navigation/              # Navigation（N）: 詳細は navigation/README.md
│   │   ├── control/                 # Control（C）: 詳細は control/README.md
│   │   └── guidance/                # Guidance（G）: 詳細は guidance/README.md
│   ├── test/                        # 各ロジックの単体テスト（ROS 不要）
│   ├── tools/                       # ESDF を作るツール（Python．ビルド・インストールはしない．tools/README.md）
│   ├── package.xml
│   ├── setup.py
│   └── setup.cfg
├── teleop/                          # パッケージ sobits_intball2_teleop: キーボード・Joy-Conのテレオペ（C++・ament_cmake）．基準の生成・backendノード・RVizのPanel・Joy-Conのノード・Shared Control
└── gnc_cpp/                         # パッケージ sobits_intball2_gnc_cpp: C++実装とそのpybind11拡張（ament_cmake）
    ├── package.xml
    ├── CMakeLists.txt
    ├── include/sobits_intball2_gnc_cpp/  # 公開ヘッダ（common/ mapping/ guidance/ perception/）
    ├── src/                         # 実装（includeと同じ並び）．perception/virtual_camera_node.cppは仮想カメラのROSノード
    ├── python/                      # pybind11バインディング
    └── config/                      # wrench envelope CSV
```


<p align="right">(<a href="#readme-top">上に戻る</a>)</p>


## セットアップ

### 環境条件

まず，以下の環境を整えてから，次のインストール方法に進んでください．

| System  | Version |
| --- | --- |
| Ubuntu | 22.04 (Jammy Jellyfish) |
| ROS    | Humble Hawksbill |
| Python | 3.10 |

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### インストール方法

1. ROS2 ワークスペースの `src` フォルダに移動します．
   ```sh
   cd ~/colcon_ws/src/
   ```
2. このリポジトリをクローンします．
   ```sh
   git clone -b humble-devel https://github.com/TeamSOBITS/sobits_intball2_gnc.git
   ```
3. リポジトリの中へ移動します．
   ```sh
   cd sobits_intball2_gnc
   ```
4. 依存パッケージをインストールします．
   ```sh
   bash install.sh
   ```
5. パッケージをビルドします．
   ```sh
   cd ~/colcon_ws/
   colcon build --packages-select sobits_intball2_gnc_cpp sobits_intball2_gnc sobits_intball2_teleop
   source ~/colcon_ws/install/setup.bash
   ```

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### Joy-Conを使う場合（任意）

Joy-Conで操作するには，Joy-ConをつなぐPC（コンテナを使う場合はホスト）で，次の準備を1回だけ行います．Joy-ConはLとRを1本ずつ使います．

1. LとRのJoy-ConをBluetoothでペアリングします．
2. udevの規則を置きます．規則がないと，Joy-Conのデバイス（`/dev/input/eventN`）はrootと`input`グループしか読めません．
    ```sh
    echo 'SUBSYSTEM=="input", KERNEL=="event*", ATTRS{id/vendor}=="057e", ATTRS{id/product}=="2006|2007", MODE="0666"' | sudo tee /etc/udev/rules.d/99-joycon.rules
    sudo udevadm control --reload-rules && sudo udevadm trigger
    ```
3. Joy-Conをつなぎ直してから，認識されたことと権限を確かめます．
    ```sh
    grep -H Joy-Con /sys/class/input/event*/device/name   # Joy-Con (L)・Joy-Con (L) (IMU)・Joy-Con (R)・Joy-Con (R) (IMU) の4つが出る
    ls -l /dev/input/eventN                               # 上で出た番号Nごとに，crw-rw-rw- になっていればよい
    ```
4. コンテナの中で使う場合は，Joy-Conをつないだあとでコンテナを起動します．コンテナからは，起動したときにあったデバイスしか見えないためです．Joy-Conをつなぎ直してデバイスの番号が変わったときも，コンテナを再起動してください．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## 実行方法

1.  [gnc_bringup.launch.py](gnc_py/launch/gnc_bringup.launch.py)を起動します．
    - このlaunchは，今の位置・姿勢の保持，移動先の地点の配信，地図の配信などを行います．
    ```sh
    ros2 launch sobits_intball2_gnc gnc_bringup.launch.py
    ```
2.  [guidance.launch.py](gnc_py/launch/guidance.launch.py)を起動します．目標軌道を生成して機体を追従させるAction Serverが立ち上がります．
    ```sh
    ros2 launch sobits_intball2_gnc guidance.launch.py
    ```
- 今いる位置から相対的に移動させるには，`move_relative_client`（[move_relative.py](gnc_py/sobits_intball2_gnc/guidance/move_relative.py)）を実行します．
  - 移動量は`-x`・`-y`・`-z`[m]で，回転は`-r`・`-p`・`-w`（ロール・ピッチ・ヨー）[deg]で指定します．
  ```sh
  ros2 run sobits_intball2_gnc move_relative_client -x 0.3 -w 90
  ```
- 決まった地点へ移動させるには，`move_to_client`（[move_to.py](gnc_py/sobits_intball2_gnc/guidance/move_to.py)）に行き先のTFフレーム名を指定して実行します．
  ```sh
  ros2 run sobits_intball2_gnc move_to_client nav_entry
  ```
  - 移動の仕方は，`guidance.motion_profile`で選びます．
    - `fast`：TOPP-RAで移動します．姿勢は固定したままで，到着したときの姿勢合わせはしません．
    - `avoidance`：進行方向を向きながら，障害物を避けて移動します（`replan_minco`）．
    - `min_snap`：比較用です．minimum snap軌道で移動します．姿勢は固定したままで，到着したときに姿勢を合わせます．
    ```sh
    ros2 param set /guidance_node guidance.motion_profile fast
    ros2 param set /guidance_node guidance.motion_profile avoidance
    ros2 param set /guidance_node guidance.motion_profile min_snap
    ```
  - profileを選んだあとで個別の設定を変えると，次のgoalからはその値がprofileの値より優先されます．profileを選び直すと，個別の設定は解除されます．
  - `avoidance`を使うには，起動時に深度画像か仮想障害物の入力を設定しておく必要があります．新しい深度画像が届いていないときは，guidanceがgoalをabortします．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### キーボードテレオペ
1. `gnc_bringup.launch.py`を起動します．制御のノードも一緒に起動します（既定は`jaxa_control_node`．`controller:=sobits`にすると`control_node`）．テレオペではteleopのRVizを使うので，`use_rviz:=false`でgnc側のRVizは起動しないようにします．
    ```sh
    ros2 launch sobits_intball2_gnc gnc_bringup.launch.py use_rviz:=false
    ```
2. [teleop.launch.py](teleop/launch/teleop.launch.py)を起動します．teleopノードが起動し，機体を真後ろの斜め上から見るRViz（[teleop.rviz](teleop/config/teleop.rviz)）が開きます．
    ```sh
    ros2 launch sobits_intball2_teleop teleop.launch.py
    ```
3. RVizの3D画面をクリックしてからEnterを押すと，操作が始まります．もう一度Enterを押すと終わります．

<p align="center">
  <img src="docs/images/teleop_tracking.png" alt="テレオペのRViz画面（キーボードで前進中）．左が機体の後方斜め上からの3D表示，右がPanel（入力元の切り替え・並進・回転・速度と加速度・誤差・8基のファンの指令duty）" width="840">
</p>

| 操作 | キー |
| --- | --- |
| 前後・左右・上下 | `W`/`S`・`A`/`D`・`R`/`F` |
| ピッチ・ヨー・ロール | `↑`/`↓`・`←`/`→`・`Q`/`E` |
| 開始・終了 | `Enter` |
| 非常停止 | `Esc`・`Space`（そのあとはEnter 1回で再開） |
| 速度の段階 | `[` / `]`（動いている最中でも変えられる） |
| 加速度の段階 | `,` / `.`（動いている最中でも変えられる） |
| NO CONTROL（ファンを止めて漂流させる）と，制御への復帰 | `N`（押すたびに切り替え）．`Esc`・`Space`でも制御に戻る |
| 入力元の切り替え（キーボード ⇄ Joy-Con） | `J`（押すたびに切り替え）．Panel右上の「KEYBOARD」「JOY-CON」ボタン，Joy-Con（R）のHOME長押し（1秒）でも切り替えられる |

- 入力元の切り替え（キーボード ⇄ Joy-Con）
  - PanelとJoy-Conのノードは，今の入力元をトピック`/gnc/teleop/input_source`（`std_msgs/String`，値は`keyboard`か`joycon`，reliable + transient_local）で共有します．値が届くまでは，入力元は`keyboard`として扱われます．
  - 入力元が`joycon`のとき，Panelは`/gnc/teleop/key_state`を送らず（操作の権利を取らず），キーの表示をJoy-Conのボタン名（`R↑`・`ZR`・`ZL`・`▲`など）に変えます．キーボードの操作キーは効かず，効くのは`Esc`・`Space`（非常停止）と`J`だけです．
  - 入力元を切り替えると，機体は減速して止まります．切り替えた先の入力は待機の状態から始まるので，Enter（Joy-Conでは`+`）で開始します．
  - 入力元が`joycon`のときも，`Esc`・`Space`は効きます（Panelが約0.5秒だけ`estop`を送ります）．
- RVizのPanelの表示
  - 一番上の行：今の入力元と，切り替えのボタン（「KEYBOARD」「JOY-CON」）．今の入力元のボタンが青くなります．
  - 上のバナー：状態（TRACKING・STALLED・DISCONNECTED・NO CONTROLなど）．その下に，操作のヒント（白）と入力元の切り替え方（黄）が出ます．
  - 速度と加速度：今の段階．動いている最中に変えても，すぐに反映されます．
    - 速度は，加速度の上限に従って滑らかに変わります．
    - 速度を下げたときは，減速が終わるまで誤差の上限を元の値のまま保ちます．そのため，速度を変えただけで止まる（STALL）ことはありません．
    - 加速度を下げると，止まるまでの距離が長くなります．
  - 位置と向きのずれ：機体が向かう基準と，実際の機体との差．上限に近づくと，黄→赤に変わります．
    - ずれが上限を超えると，基準はその場で止まって機体を待ちます（バナーが黄色になります）．
    - **2秒たっても機体が追いつかないとき（壁にぶつかったときなど）は，自動で停止します**（バナーは「STALL_STOPPED」）．再開するにはEnterを押します．
  - 8基のファンの配置と，それぞれの**指令duty（0～100%）**．
    - 機体を斜め後方・右上から見た図です．手前側のファンは塗りつぶし，奥側のファンは破線で描きます．黄色の輪は前方カメラの目印です．

速度・加速度の段階や誤差の上限などは，`config/gnc_params.yaml`の`teleop:`で変えられます．

Joy-Conでも操作できます．準備は[Joy-Conを使う場合](#joy-conを使う場合任意)，ボタンの割り当てと回転の方式の切り替えは[teleop/README.md](teleop/README.md#joy-con)を参照してください．
teleopノードを起動したあとで，Joy-Conのノードを起動します．
```sh
ros2 launch sobits_intball2_teleop joycon.launch.py
```

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### Shared Control（壁に近づく速さを弱める）

Shared Controlは，テレオペで機体が壁に近づくときに壁に向かう速さを弱め，機体を壁の手前で止める機能です．キーボードとJoy-Conのどちらで操作していても効きます．teleopノードを起動したときはOFFです．

- ONにするには，Panel右上の「SHARED CTRL」ボタンを押します．サービスでも切り替えられます．
    ```sh
    ros2 service call /gnc/teleop/set_shared_control std_srvs/srv/SetBool "{data: true}"
    ```
- ONの間は，Panelの「TRANSLATION」の右に，壁までの距離と速度を弱めた割合が表示されます（例：`SHARED CTRL ON · wall 0.42 m · assist 40%`）．Joy-Conで操作しているときは，弱めた割合に応じて右のJoy-Conが振動します．
- 弱めるのは，並進のうち壁に向かう成分だけです．壁に沿う動き，壁から離れる動き，回転は変わりません．
- 距離の表（`gnc_py/maps/jem_esdf.*`）を読み込めないときはONにできず，Panelに`SHARED CTRL: NO MAP`と表示されます．

仕組み・設定・地図の作り直しは[teleop/README.md](teleop/README.md#shared-control)を参照してください．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

### GNCの枠組み

詳しくは，各部分のREADMEを参照してください．

| 役割 | 内容 |
|---|---|
| **[Guidance](gnc_py/sobits_intball2_gnc/guidance/README.md)** | 経路と目標軌道を生成する（障害物の回避を含む） |
| **[Navigation](gnc_py/sobits_intball2_gnc/navigation/README.md)** | 移動先の地点のTFと地図を配信する（自己位置の推定は扱わない．自己位置にはシミュレータのTFを使う） |
| **[Control](gnc_py/sobits_intball2_gnc/control/README.md)** | 位置・姿勢を保持し，目標軌道に追従させる |
| **[C++実装](gnc_cpp/README.md)** | 軌道生成・地図・制御などの計算部分（Pythonから呼び出す） |
| **[Teleop](teleop/README.md)** | キーボード・Joy-Conによる相対移動，壁に近づく速さを弱めるShared Control |

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>


### 仮想カメラ（シム専用）

仮想カメラは，機体のカメラから見える深度を，既知の地図（`jem_octomap.bt`）とGazeboに置いた障害物から幾何計算で作ります．出力は，実物の深度カメラと同じ形（`32FC1`の深度画像＋`CameraInfo`，光学座標，REP 117の±inf）です．

1. `gnc_bringup.launch.py`（TF）が動いている状態で，仮想カメラを起動します．
    ```sh
    ros2 launch sobits_intball2_gnc virtual_camera.launch.py
    ```
    | 出力トピック | 内容 |
    | --- | --- |
    | `/virtual_camera/<カメラ>/depth` | `32FC1`の深度画像（光軸方向の距離[m]，何も当たらない・`max_range`より先は`+inf`，`min_range`より近いと`-inf`） |
    | `/virtual_camera/<カメラ>/camera_info` | 内部パラメータ（歪みなし） |
    | `/virtual_camera/<カメラ>/points` | 深度から作った点群（`publish_points: true`のときだけ，確認用） |
    | `/virtual_camera/<カメラ>/frustum` | 視野の錐（`min_range`〜`max_range`） |
    | `/virtual_camera/obstacles` | 仮想カメラが描いている障害物（人はメッシュ，箱は直方体，`iss_body`） |
2. 障害物を置きます（見た目だけで，機体とは衝突しません）．`add`は，障害物のISSに対する位置を保つために動き続けるので，バックグラウンドで実行します．
    ```sh
    cd gnc_py/tools/gazebo
    python3 spawn_obstacle.py add --ahead 1.5 &                          # メインカメラの前1.5mに箱（0.5×0.3×1.7m）
    python3 spawn_obstacle.py add --at 11.0 -6.4 5.0 --model float_blue --id 1 &   # 人（iss_body座標）
    python3 spawn_obstacle.py list
    python3 spawn_obstacle.py clear                                     # 置いた物を全部消す（addのプロセスも止める）
    ```
    箱は`vbox_<幅>x<奥行>x<高さ>_<id>`，メッシュは`<モデル名>_<id>`という名前で置かれます．`/gazebo/model_states`には形の情報がないので，仮想カメラは名前から形を決めます．
    `intball2_programs`の`spawn_model`で名前を省略して置いた人やCTBも，仮想カメラに描かれます．
3. RVizの`gnc.rviz`では，仮想カメラの視野の錐，障害物，点群（奥行きで色分け．近い＝赤，遠い＝青，0〜3m），深度画像を表示できます．深度画像，`spawn_model`のマーカー，本物のステレオの点群は，初期状態では非表示です．

主なパラメータ（`config/virtual_camera.yaml`）:

| パラメータ | 既定値 | 内容 |
| --- | --- | --- |
| `virtual_camera.enabled_cameras` | `[main]` | 描くカメラ（`stereo`＝左カメラ1台，`main`）．`[stereo, main]`にすると，2台を同じ姿勢・同じ障害物の配置で同時に描き，同じスタンプで出す．トピック名の`<カメラ>`にはこの名前が入る |
| `virtual_camera.downsample` | `4` | 描く解像度＝カメラの仕様÷n（`1`で800×800，`2`で400×400，`4`で200×200）．視野角は変わらない．**解像度を変えるときはこれだけを変える** |
| `virtual_camera.rate_hz` | `10.0` | 描く周期[Hz]（シミュレーションの時間） |
| `virtual_camera.min_range` / `max_range` | `0.25` / `3.0` | 検出距離[m]．ステレオの実測に合わせた値（0.25m未満は測れない，3mまでは誤差の90%点が約0.3m） |
| `virtual_camera.threads` | `4` | 描画のスレッド数 |
| `virtual_camera.publish_points` | `false` | 確認用の点群を出す |

- `virtual_camera.cameras.<stereo|main>.width/height/horizontal_fov`は，本物のカメラ（Gazebo）の仕様（800×800，80°）です．焦点距離と`camera_info`の計算に使うので，カメラ自体が変わらない限り変えないでください．
- 点群（`/virtual_camera/<カメラ>/points`）は，深度画像のうち値が有限の画素を3次元に戻しただけのものです．点の数は，最大で解像度の画素数です．点の間隔は，`downsample: 4`のとき，1m先で0.8cm，4m先で3.4cmです．
- 計算の重さ：200×200（既定の`downsample: 4`）・10Hzで約0.4コア（2台`[stereo, main]`では約0.6コア）です．800×800（`downsample: 1`）では約3.8コアを使い，シミュレータのRTFが目に見えて下がります．
- 理想的なカメラとして描いており，実物で起きる効果（近すぎると奥に出る，穴が開く，距離に誤差があるなど）はまだ入れていません．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## マイルストーン

現時点のバグや，新しい機能の要望は，[Issueページ](https://github.com/TeamSOBITS/sobits_intball2_gnc/issues)で確認できます．

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## 第三者コードとライセンス

このリポジトリのライセンスはBSD-3-Clause（`LICENSE`）です．ただし，次の表の第三者に由来する部分は，元のライセンスに従います．

| 対象 | 出典 | ライセンス |
|---|---|---|
| `gnc_py/sobits_intball2_gnc/common/utils/stopping_profile.py` | [JAXA Int-Ball2 platform works](https://github.com/jaxa/int-ball2_platform_works) `ctl_only`（改変あり） | Apache-2.0（`licenses/Apache-2.0.txt`） |
| `gnc_cpp/{include/sobits_intball2_gnc_cpp,src}/control/jaxa_position_controller.*`・`jaxa_attitude_controller.*`・`jaxa_thrust_allocator.*` | [JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator) `ctl_only`（`pos_controller.cpp`・`att_controller.cpp`）・`fsm`（`thrust_allocator.cpp`・`fsm.cpp`）（改変あり） | Apache-2.0（`licenses/Apache-2.0.txt`） |
| `gnc_py/config/jaxa_control.yaml` | JAXA Int-Ball2 simulator `ctl_only/ctl.yaml` | Apache-2.0 |
| 機体の物理パラメータ（ファン配置・推力係数・質量・慣性，`gnc_params.yaml`・`thrust_allocator.py`），そこから生成した`gnc_cpp/config/wrench_envelope.csv` | JAXA Int-Ball2 の`ctl.yaml`・`sim.yaml` | Apache-2.0 |
| `gnc_py/maps/iss_octomap.bt`・`jem_octomap.bt`，`jem_octomap.bt`から作った`gnc_py/maps/jem_esdf.*` | [JAXA Int-Ball2 simulator](https://github.com/jaxa/int-ball2_simulator)のISSメッシュから生成 | Apache-2.0 |
| GCOPTERヘッダ（`install.sh`で取得し，ビルド成果物に含まれる），`gnc_py/test/experiment_minco_native/main.cpp`の一部 | [GCOPTER](https://github.com/ZJU-FAST-Lab/GCOPTER) | MIT（`licenses/GCOPTER-MIT.txt`） |

<p align="right">(<a href="#readme-top">上に戻る</a>)</p>

## 参考文献

- Pham, Hung, and Quang-Cuong Pham. "A new approach to Time-Optimal Path Parameterization based on Reachability Analysis." *IEEE Transactions on Robotics*, vol. 34, no. 3, 2018, pp. 645-659. ([arXiv:1707.07239](https://arxiv.org/abs/1707.07239), [GitHub](https://github.com/hungpham2511/toppra))
- Wang, Zhepei, Xin Zhou, Chao Xu, and Fei Gao. "Geometrically Constrained Trajectory Optimization for Multicopters." *IEEE Transactions on Robotics* (T-RO), vol. 38, no. 5, 2022, pp. 3259-3278. ([arXiv:2103.00190](https://arxiv.org/abs/2103.00190), [GitHub](https://github.com/ZJU-FAST-Lab/GCOPTER))
- Zhou, Xin, et al. "Swarm of micro flying robots in the wild." *Science Robotics*, vol. 7, no. 66, 2022, eabm5954. ([DOI:10.1126/scirobotics.abm5954](https://www.science.org/doi/10.1126/scirobotics.abm5954), [GitHub](https://github.com/ZJU-FAST-Lab/EGO-Planner-v2))
- Hornung, Armin, Kai M. Wurm, Maren Bennewitz, Cyrill Stachniss, and Wolfram Burgard. "OctoMap: an efficient probabilistic 3D mapping framework based on octrees." *Autonomous Robots*, vol. 34, no. 3, 2013, pp. 189-206. ([DOI:10.1007/s10514-012-9321-0](https://doi.org/10.1007/s10514-012-9321-0))
- Nishishita, Taisei, Daichi Hirano, Shinji Mitani, and Seiko Piotr Yamaguchi. "Dynamic Motion Planning of FPV Camera Free-Flyers for Autonomous Crew Tracking and Collision Avoidance." *International Astronautical Congress (IAC-22)*, 2022, IAC-22,D1,6,2,x69912. ([IAF](https://iafastro.directory/iac/paper/id/69912/summary/))
- Zheng, Han, Zhe Chen, Yiwen Fu, Ming Yang, and Tong Qin. "SCAN-Planner: Spatial Collision-Aware Local Planning for Route-Guided Long-Range Quadruped Navigation." arXiv preprint, 2026. ([arXiv:2606.19555](https://arxiv.org/abs/2606.19555))
- Zhang, Dawei, Nuo Chen, Shuo Liu, Roberto Tron, and Zhiwen Fan. "Embedding Semantic Risk into Distance Fields and CBFs for Online Monocular Safe Control." arXiv preprint, 2026. ([arXiv:2606.01605](https://arxiv.org/abs/2606.01605))

<!-- MARKDOWN LINKS & IMAGES -->
<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->
[contributors-shield]: https://img.shields.io/github/contributors/TeamSOBITS/sobits_intball2_gnc.svg?style=for-the-badge
[contributors-url]: https://github.com/TeamSOBITS/sobits_intball2_gnc/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/TeamSOBITS/sobits_intball2_gnc.svg?style=for-the-badge
[forks-url]: https://github.com/TeamSOBITS/sobits_intball2_gnc/network/members
[stars-shield]: https://img.shields.io/github/stars/TeamSOBITS/sobits_intball2_gnc.svg?style=for-the-badge
[stars-url]: https://github.com/TeamSOBITS/sobits_intball2_gnc/stargazers
[issues-shield]: https://img.shields.io/github/issues/TeamSOBITS/sobits_intball2_gnc.svg?style=for-the-badge
[issues-url]: https://github.com/TeamSOBITS/sobits_intball2_gnc/issues
[license-shield]: https://img.shields.io/github/license/TeamSOBITS/sobits_intball2_gnc.svg?style=for-the-badge
[license-url]: LICENSE
