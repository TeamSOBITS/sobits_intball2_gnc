# tools/gazebo/

Gazebo シミュレータを動かして手動検証を行うスクリプト群です（pytest 対象外・`colcon test` 非実行）．`gnc_bringup.launch.py` でシミュレータと制御ノードを起動した状態で，リポジトリルートから `python3` で直接実行します．

最初に `PYTHONPATH` へ `gnc_py` を追加します．

```sh
export PYTHONPATH="$HOME/colcon_ws/src/sobits_intball2_gnc/gnc_py:$PYTHONPATH"
```

各スクリプトの引数・詳細は `--help` で確認できます．

```sh
python3 gnc_py/tools/gazebo/<script>.py --help
```

## スクリプト一覧

| スクリプト | 用途 |
| --- | --- |
| `move_to_full_analysis.py` | `move_to` 実行時の追従誤差・ファン飽和・指令/実現レンチを一括集計 |
| `move_to_cancel_brake_test.py` | 移動中のキャンセル制動・静定を計測 |
| `move_to_with_disturbance.py` | 外乱付与時の `move_to` 追従を確認 |
| `sim_status.py` | ノード・時計・トピック・自己位置・制御主体を確認（制御主体不在時は FATAL） |
| `get_pose.py` | 現在の自己位置・姿勢（`iss_body <- body`）を表示 |
| `spawn_obstacle.py` | 仮想カメラ・Gazebo 用の箱・人物障害物を配置／一覧／削除 |
| `stop_nodes.py` | 指定ノード名に完全一致するプロセスを SIGINT 停止（`--list` で事前確認，`--force` で SIGKILL，自プロセス・親は除外） |

## `move_to_full_analysis.py` の使い方

追従誤差・ファン飽和率・wrench・直線移動指標を一括集計する基本実行です．

```sh
python3 gnc_py/tools/gazebo/move_to_full_analysis.py nav_entry \
  --set-mode static_minco --out-dir /tmp/trace --tag run1
```

- `look_at` 評価は `--look-at-frame` 指定時のみ有効になり，`<tag>_look_at.csv`・`metrics.json`・`tracked_trajectory.npz` を `--out-dir` へ出力します（実測 TF は `main` が `cameraF_link`，`stereo` が `cameraL_link`）．
- カメラスナップショット（既定無効）を有効にすると，開始時・終了時，および移動距離 0.4 m または姿勢変化 20 deg ごとに生画像とメタデータ JSON を保存します．

<details>
<summary>look_at 評価・カメラスナップショットの実行例</summary>

`look_at` 評価を有効にして実行します．

```sh
python3 gnc_py/tools/gazebo/move_to_full_analysis.py nav_entry \
  --look-at-frame laptop --look-at-camera main --half-fov-deg 40.0 \
  --out-dir /tmp/trace_look_at --tag run1
```

`look_at` 評価とカメラスナップショットを併用して実行します．

```sh
python3 gnc_py/tools/gazebo/move_to_full_analysis.py nav_entry \
  --look-at-frame laptop --look-at-camera main \
  --save-snapshots --snapshot-dist-m 0.4 --snapshot-angle-deg 20.0 \
  --out-dir /tmp/trace_look_at --tag run1
```

</details>

## 守ること

- 自己位置は `TfClient`（`sobits_intball2_gnc/common/ros/tf_client.py`）で取得し，生の `tf2_ros.Buffer` を自前で作らないでください．
- 機体を実際に動かすため，初めて実行するときは短い `timeout` を付けてください．
