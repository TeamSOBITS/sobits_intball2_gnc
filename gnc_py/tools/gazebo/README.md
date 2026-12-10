# tools/gazebo/

シミュレータを動かして手で確認するスクリプト置き場です．pytest のテストではなく，`colcon test` では実行されません．
`gnc_bringup.launch.py` で起動したシミュレータと control が必要で，リポジトリルートから `python3` で直接実行します．

最初に `PYTHONPATH` へ `gnc_py` を追加します．

```sh
export PYTHONPATH="$HOME/colcon_ws/src/sobits_intball2_gnc/gnc_py:$PYTHONPATH"
```

各スクリプトの引数は `--help` で確認できます．

```sh
python3 gnc_py/tools/gazebo/<script>.py --help
```

各スクリプトの目的・引数・出力は，先頭の docstring と `--help` を参照してください．

## 目的別の入口

- `move_to` の検証: `move_to_full_analysis.py`（追従誤差・ファンの飽和・指令と実現の wrench を 1 回で出力），`move_to_cancel_brake_test.py`，`move_to_with_disturbance.py`
- 自己位置の確認・姿勢維持: `get_pose.py`，`hold_checkpoint.py`
- 障害物の配置・可視化: `spawn_obstacle.py`，`virtual_obstacle.py`，`publish_global_astar_bounds.py`
- 基礎診断・ステレオ検証: `measure_pose_stability.py`，`capture_stereo_depth.py`，`compare_stereo_depth_to_octomap.py`

## `move_to_full_analysis.py` の使い方

追従誤差・ファン飽和率・wrench・直線移動指標を一括集計する基本実行です．

```sh
python3 gnc_py/tools/gazebo/move_to_full_analysis.py nav_entry \
  --set-mode static_minco --out-dir /tmp/trace --tag run1
```

- `look_at` 評価は `--look-at-frame` を指定したときのみ有効になります．
- カメラ軸の実測 TF は `main` が `cameraF_link`，`stereo` が `cameraL_link` を使用し，`<tag>_look_at.csv`・`metrics.json`・`tracked_trajectory.npz` を `--out-dir` へ出力します．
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

- 自己位置は `TfClient`（`sobits_intball2_gnc/common/ros/tf_client.py`）で取る．生の `tf2_ros.Buffer` を自前で作らない．
- 機体を実際に動かすので，初めて回すときは短い `timeout` を付ける．
