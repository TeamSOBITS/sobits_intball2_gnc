# esdf: JEM の距離の表（ESDF）

> **置き場所（2026-11-24 に変更）**: 距離の表（`jem_esdf.npy`）とメタデータ（`jem_esdf.json`）は `shared_control/maps/` に置く（`setup.py` で `share/sobits_intball2_shared_control/maps/` にインストールされる）。元の `.bt` は `gnc_py/maps/jem_octomap.bt`。再生成: `python3 tools/make_esdf.py --bt <gnc_py/maps/jem_octomap.bt> --out <shared_control/maps>`（`shared_control/` で実行）。

シェアードコントロール（タスク2）で使う「各点から一番近い壁までの距離」の表を、
`jem_octomap.bt` から**事前に作って保存**し、読み込むためのパッケージです。
ROS には依存しません（Python: numpy + scipy のみ）。
このフォルダは `shared_control/sobits_intball2_shared_control/esdf/`（ROS 非依存）。既存コードは変更していません。
計画: `sobits_intball2_gnc/docs/shared_control_plan.md` の 3 章・6 章の段階 0〜2。

## 1. ファイル

| ファイル | 内容 |
|---|---|
| `maps/jem_esdf.npy` | float32、形状 (74, 213, 78)。一番近い**占有**ボクセルまでの距離 [m] |
| `jem_esdf_known.npy`（省略可。この `.bt` では作らない）| uint8、同じ形状。1 = OctoMap で既知（占有 or 自由）、0 = 未知 |
| `maps/jem_esdf.json` | メタデータ（元の .bt の名前・sha256・サイズ、解像度、原点、範囲、個数、作成条件、ライブラリ版） |
| `maps/jem_esdf_stats.txt` | 統計（`tools/esdf_stats.py` が出力） |
| `esdf/esdf_map.py` | `build_esdf` / `save` / `load` / `EsdfMap` |
| `tools/make_esdf.py` | 変換 CLI |
| `tools/esdf_stats.py` | 統計の出力 |
| `tools/dump_bt_leaves.cpp` | 検証用。公式の liboctomap で .bt の葉を CSV に書き出す（手で g++） |
| `tests/test_esdf_map.py` | pytest（13 項目） |

**なぜ `.npz` ではなく `.npy` + `.json` か**: 計画では `.npz` 1 ファイルでしたが、最終形は C++ です。
`.npy`（ヘッダが単純）と `.json` なら Python からも C++ からも簡単に読めます（5 章）。

## 2. 座標と値の決まり（重要）

- ワールド座標 = **`.bt` の座標系そのまま**（z が上）。
- 配列の軸の順は **(x, y, z)**: `esdf[ix, iy, iz]`。
- 格子点 (ix, iy, iz) の位置 = `origin + resolution * (ix, iy, iz)`。
  **`origin` は「ボクセル [0,0,0] の中心」のワールド座標**（`json` の `origin_voxel0_center_xyz_m`）。
  `.bt` のボクセル中心がそのまま格子点になる。
- 値 = **ボクセル中心どうし**の距離 [m]（`scipy.ndimage.distance_transform_edt`）。占有ボクセルの中は 0。
  壁の**表面**までの距離は、これより約 `resolution/2`（2.5 cm）小さい。
  CBF の h を作るときは、ロボット半径と余裕に加えてこの分も考える。
- **膨らませていない地図**から作る（既存の膨張 0.2 m とは二重にしない）。
- 範囲 = `.bt` の中身全体の外接箱 + **上下左右前後 10 ボクセル（0.5 m）の余白**。
  余白のおかげで、壁の外側でも補間が使え、端の値が 0 にならない。

## 3. 未知領域の扱い

- 距離の計算では**未知 = 自由**として扱う（壁の外の未知を障害物にしない）。
- **重要な発見**: この `jem_octomap.bt` には**占有の葉しか入っていない**（自由の葉 0 個、占有 46096 葉 =
  50653 ボクセル）。そのため `known` マスクは「占有 = 1、それ以外 = 0」になり、`known` では「自由」と「未観測」は区別できない
  （未知の個数 1,178,783 は実際には自由 + 未観測の合計）。`is_known(p)` は「壁として既知か」くらいの意味。
- 格子の外では `distance(p) = d(格子の中の一番近い点) + (p からその点までの距離)`（格子の箱までの距離を足す。実際の距離の下限）。
  勾配は格子の外では中心差分（eps = 1 mm）で、箱から離れる向きになる。

## 4. 使い方

```python
from sobits_intball2_shared_control.esdf import esdf_map
m = esdf_map.load("maps", expected_bt=".../jem_octomap.bt")   # sha256・サイズ・解像度が違えば EsdfMismatchError
d = m.distance([10.9, -5.0, 5.0])        # (3,) -> float、(N,3) -> (N,)
g = m.gradient(points)                    # 三線形補間式の解析的な勾配（壁から離れる向き）、単位 m/m
m.is_known(points)                        # bool
```

- `distance`: 8 近傍の三線形補間。
- `gradient`: 補間式を微分した**解析的な勾配**（格子の内側）。セルの境目で不連続（階段状）で、
  中軸（壁と壁の真ん中）付近や壁の中では長さが 1 にならない。
- 再生成: `python3 tools/make_esdf.py --bt <jem_octomap.bt> --out maps [--padding 10]`
  → `python3 tools/esdf_stats.py --locations <iss_location.yaml>`
- テスト: `python3 -m pytest -q`（このフォルダで。13 項目合格）

## 5. C++ から読む（`.npy` の構造）

1. 先頭 6 バイト `\x93NUMPY`、次の 2 バイトがバージョン（1, 0）。
2. 次の 2 バイト = ヘッダ長 N（uint16、リトルエンディアン）。
3. 続く N バイトは ASCII の辞書 `{'descr': '<f4', 'fortran_order': False, 'shape': (74, 213, 78), }`（改行で終わる）。
4. その後ろが生データ（float32、C 順 = **z が一番速く変わる**）。要素 (ix,iy,iz) の番号 = `(ix*ny + iy)*nz + iz`。
5. 形状・原点・解像度は `.json` から読む（JSON ライブラリ、または単純な文字列処理）。`known` は同じ作りで `'|u1'`。

## 6. 検証と統計（実測。`maps/jem_esdf_stats.txt`）

- `.bt` の解析は**自作の純 Python パーサ**（python の `octomap` は無く、リポジトリの `load_octomap_points` は
  pybind のビルド済みモジュールが要る上に**占有点しか返さない**ため。自由・未知を区別するのに不足）。
- **別の方法との照合**: 公式 liboctomap 1.9 の C++ ツール（`tools/dump_bt_leaves.cpp`）の葉 46096 個と、
  自作パーサの葉（中心・大きさ・占有）が**全て一致**（最大差 2e-15 m）。リポジトリの `load_octomap_points`
  の占有ボクセル数 50653 とも一致。
- 実際の範囲: `.bt` の中身は x 9.60〜12.30、y −11.95〜−2.30、z 3.20〜6.10 m（2.7 × 9.65 × 2.9 m）。
  余白込みの格子は 74 × 213 × 78 = **1,229,436 セル**（float32 で 4.9 MB）。計画の見積り（約 49 万セル）の約 2.5 倍。
- 占有 50653（4.1%）、未知（自由を含む）1,178,783。最大距離 1.76 m（余白の隅）。
  距離の分布: 0.1 m 未満 11.7%（0 を含む）、0.1〜0.3 m 25.4%、0.3〜0.75 m 45.6%、0.75〜1.5 m 17.1%。
- 勾配のなめらかさ: 壁から 0.3 m 以上のランダム点で、`||g|−1| > 0.1` の割合は **約 3%**（中央値 1.000）。
  それ以外はほぼ長さ 1。残りは中軸付近。
- **座標系**: `gnc_params.yaml` の `tf_correction` は `iss_body`（親）→ `body`。`iss_location.yaml` の
  28 個の目標位置（x 10.2〜11.7、y −3.0〜−10.8、z 4.1〜5.8）は**全て格子の内側**で、壁中心までの距離は 0.20〜0.94 m。
  `jaxa_rrt_bounds`（x 9.6〜12.3、y −11.9〜−2.4、z 3.6〜6.0）は `.bt` の範囲と一致する。
  → `.bt` と `iss_location.yaml` と RRT の範囲は**同じ座標系（`iss_body` と思われる）**で整合している。
  **未確認**: ロボットの TF（`iss_body` ← `body`）の値が実際にこの座標と同じか（実機/シミュの TF は読んでいない）。
  `iss_octomap.bt`（ISS 全体）は今回使っていない。

## 7. 既知の制限

- 静的地図のみ。動的障害物（人など）は入らない。
- 値は中心間距離で、解像度 5 cm 分の誤差がある。三線形補間の誤差は壁際・角で最大 0.6 セル程度（テストで確認）。
- 勾配はセル境界で不連続。中軸付近では長さが 1 にならない。必要なら平滑化は利用側で。
- `.bt` に自由の葉が無いので、「地図の外 / 未観測」と「自由」を区別できない。
- 格子の外は距離の下限（箱までの距離を足しただけ）。
- シミュ・実機での確認は未実施。
