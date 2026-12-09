# 障害物回避のsolveの診断

このフォルダには、`replan_minco` の障害物込みのsolve（`sobits_intball2_gnc_cpp.plan_minco(grid=...)`）が失敗する理由を調べるための道具を置きます。

使う流れ: まず、段階5のJEMの場面（`../experiment_obstacle_stage5_emergency_stop.py`）を動かし、`plan_minco` に渡す引数を保存します。
そのあとは、保存した引数だけで、solveを何度でも再現できます（同じ引数なら、毎回同じ結果になります）。場面を動かすのは、引数を保存するときだけです。

- `capture_*.py`: 場面を回して引数を保存する
- `replay_*.py`、`constraint_points.py`、`free_gaps.py`: 保存した引数から解き直して調べる
- `*_scenario.py`、`repro_run4.py`、`rest_near_box.py`: 場面そのものを再現する
- `diag_common.py`: 共通処理

使い方は、各スクリプトの先頭のdocstringを見てください。保存したJSONはリポジトリに入れず、リポジトリの外に置きます。

## 守ること

- 実行前に `source /root/colcon_ws/install/setup.bash` し、`PYTHONPATH` に `gnc_py/` を入れる。
- 1本ずつ順に動かす。罰則（ペナルティ）の計算はOpenMPの8スレッドに固定しているので、並列に動かすとコアを取り合い、大きく遅くなる。
- C++側の診断は、環境変数 `MINCO_REBOUND_TRACE` と `MINCO_DIAG_*` で切り替える（`gnc_cpp/src/guidance/minco/`）。診断のために既定の動きを変えない。
