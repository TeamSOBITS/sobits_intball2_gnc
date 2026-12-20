#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
INSTALL_EVAL=false

for arg in "$@"; do
    case "$arg" in
        --eval)
            INSTALL_EVAL=true
            ;;
        *)
            echo "Usage: bash install.sh [--eval]" >&2
            exit 1
            ;;
    esac
done

echo "Updating package list..."
sudo apt-get update
rosdep install \
  --from-paths "$SCRIPT_DIR/gnc_cpp" "$SCRIPT_DIR/gnc_py" "$SCRIPT_DIR/teleop" \
  --ignore-src -r -y \
  --skip-keys "intball2_common"
# Optional planners: install_scripts/ompl_rrt.sh (replan_rrt_star), install_scripts/osqp.sh (replan_gusto / replan_scvx / direct_ipc)

# C++実装パッケージ（sobits_intball2_gnc_cpp、本リポジトリ直下のgnc_cpp/に
# gnc_py/と並ぶ別colconパッケージとして配置）のMINCO軌道最適化用gcopterヘッダ取得
# MITライセンス（Copyright Zhepei Wang, Fei Gao）、colcon buildには含めずここで取得のみ行う
GNC_CPP_DIR="$SCRIPT_DIR/gnc_cpp"
GCOPTER_DIR="$GNC_CPP_DIR/third_party/gcopter"
GCOPTER_COMMIT="e0444f6d47b84f972ced91746b05feb36ce1fd4f"

if [ -d "$GNC_CPP_DIR" ] && [ ! -d "$GCOPTER_DIR" ]; then
    git clone https://github.com/ZJU-FAST-Lab/GCOPTER.git "$GCOPTER_DIR"
    git -C "$GCOPTER_DIR" checkout "$GCOPTER_COMMIT"
fi

if [ "$INSTALL_EVAL" = true ]; then
    python3 -m pip install --user -r "$SCRIPT_DIR/eval/requirements.txt"
fi

echo "Installation complete."