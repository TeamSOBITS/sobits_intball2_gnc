# eval

`sobits_intball2_gnc` 向けの評価ハーネス群です．`COLCON_IGNORE` を配置しているため，`colcon build` / `colcon list` の対象からは自動的に除外されます．

| ディレクトリ | 用途 | 前提環境 |
| --- | --- | --- |
| [`headless/`](headless/README.md) | 純 Python 閉ループ評価ハーネス（`nominal` / `realistic`・計算遅延モデル・3D 可視化 / 任意 Rerun） | `sobits_intball2_gnc` / `sobits_intball2_gnc_cpp` のみ（Gazebo 不要） |
| [`gazebo/`](gazebo/README.md) | Gazebo シミュレータ自動バッチ試行ランナー・新配置チェッカー | Gazebo + GNC 各ノード起動済み |
