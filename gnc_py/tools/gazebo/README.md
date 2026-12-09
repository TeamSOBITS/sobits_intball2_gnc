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

## 守ること

- 自己位置は `TfClient`（`sobits_intball2_gnc/common/ros/tf_client.py`）で取る．生の `tf2_ros.Buffer` を自前で作らない．
- 機体を実際に動かすので，初めて回すときは短い `timeout` を付ける．
