# tools/gazebo/

シミュレータを動かして手で確認するスクリプト置き場です．pytest のテストではなく，`colcon test` では実行されません．
`gnc_bringup.launch.py` で起動したシミュレータと control が必要で，`python3` で直接実行します．

```sh
export PYTHONPATH="$HOME/colcon_ws/src/sobits_intball2_gnc/gnc_py:$PYTHONPATH"
python3 tools/gazebo/<script>.py --help
```

各スクリプトの目的・引数・出力は，先頭の docstring と `--help` を参照してください．

## 目的別の入口

- `move_to` の検証: `move_to_full_analysis.py`（追従誤差・ファンの飽和・指令と実現の wrench を 1 回で出力），`move_to_cancel_brake_test.py`，`move_to_with_disturbance.py`
- 自己位置の確認・姿勢維持: `get_pose.py`，`hold_checkpoint.py`
- 障害物の配置・可視化: `spawn_obstacle.py`，`virtual_obstacle.py`，`publish_global_astar_bounds.py`
- 基礎診断・ステレオ検証: `measure_pose_stability.py`，`capture_stereo_depth.py`，`compare_stereo_depth_to_octomap.py`

## `move_to_full_analysis.py` の使い方

基本実行（追従誤差・ファン飽和率・wrench・直線移動指標を一括集計）:

```sh
python3 tools/gazebo/move_to_full_analysis.py nav_entry \
  --set-mode static_minco --out-dir /tmp/trace --tag run1
```

`look_at` 評価を有効にする場合（`--look-at-frame` 指定時のみ有効化．`main` は `cameraF_link`，`stereo` は `cameraL_link` の実測 TF を使用し，`<tag>_look_at.csv`・`metrics.json`・`tracked_trajectory.npz` を `--out-dir` に出力）:

```sh
python3 tools/gazebo/move_to_full_analysis.py nav_entry \
  --look-at-frame laptop --look-at-camera main --half-fov-deg 40.0 \
  --out-dir /tmp/trace_look_at --tag run1
```

カメラスナップショットを併用する場合（既定は無効．開始時・終了時・移動距離 0.4 m または姿勢変化 20 deg ごとに生画像とメタデータ JSON を保存）:

```sh
python3 tools/gazebo/move_to_full_analysis.py nav_entry \
  --look-at-frame laptop --look-at-camera main \
  --save-snapshots --snapshot-dist-m 0.4 --snapshot-angle-deg 20.0 \
  --out-dir /tmp/trace_look_at --tag run1
```

## 守ること

- 自己位置は `TfClient`（`sobits_intball2_gnc/common/ros/tf_client.py`）で取る．生の `tf2_ros.Buffer` を自前で作らない．
- 機体を実際に動かすので，初めて回すときは短い `timeout` を付ける．
