#!/usr/bin/env python3
"""Deterministic builder for the compressed float16 JPM airflow NPZ dataset.

Converts a 601-frame subset (0..600000 ms, 1000 ms step) of ASCII PCD v0.7
airflow frames plus force_table_linear.csv into a single compressed,
byte-deterministic .npz archive.

Output arrays:
  - xyz           : float32, shape (1694, 3)       [m]
  - vel           : float16, shape (601, 1694, 3)  [m/s]
  - timestamps_ms : int32,   shape (601,)          [ms]
  - force_table_v : float32, shape (111,)          [m/s]
  - force_table_f : float32, shape (111,)          [N]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np

DEFAULT_PCD_DIR = Path(
    "/working_dir/c_ae6982132cd052ca/refs/int-ball2_simulator/"
    "Int-Ball2_platform_simulator/src/platform_sim/simulation/plugins/"
    "airflow/pcd_mhi_plus_noise"
)
DEFAULT_FORCE_TABLE = Path(
    "/working_dir/c_ae6982132cd052ca/refs/int-ball2_simulator/"
    "Int-Ball2_platform_simulator/src/platform_sim/simulation/plugins/"
    "airflow/force_table/force_table_linear.csv"
)
DEFAULT_OUTPUT = Path(
    "/working_dir/c_ae6982132cd052ca/artifacts/airflow_prebuilt/"
    "jpm_airflow_601f_f16.npz"
)


def parse_ascii_pcd(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse an ASCII PCD v0.7 file with fields (x, y, z, vp_x, vp_y, vp_z)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    data_start = None
    expected_points = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("POINTS "):
            expected_points = int(stripped.split()[1])
        elif stripped.startswith("DATA "):
            mode = stripped.split()[1].lower()
            if mode != "ascii":
                raise ValueError(f"Unsupported PCD DATA mode '{mode}' in {path}")
            data_start = idx + 1
            break

    if data_start is None:
        raise ValueError(f"No DATA header found in {path}")

    rows = [
        line.strip().split()
        for line in lines[data_start:]
        if line.strip()
    ]
    arr = np.asarray(rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"Expected 6 columns in {path}, got shape {arr.shape}")
    if expected_points is not None and arr.shape[0] != expected_points:
        raise ValueError(
            f"Point count mismatch in {path}: header={expected_points}, parsed={arr.shape[0]}"
        )
    return arr[:, :3], arr[:, 3:6]


def parse_force_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse force_table_linear.csv ignoring comment (#) and blank lines."""
    speeds: list[float] = []
    forces: list[float] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Invalid force table row in {path}: {raw_line!r}")
        speeds.append(float(parts[0]))
        forces.append(float(parts[1]))
    return (
        np.asarray(speeds, dtype=np.float32),
        np.asarray(forces, dtype=np.float32),
    )


def save_deterministic_npz(output_path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a compressed .npz archive with fixed ZIP metadata for determinism."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fixed_dt = (1980, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(
        output_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        for name in sorted(arrays.keys()):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            zinfo = zipfile.ZipInfo(filename=f"{name}.npy", date_time=fixed_dt)
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            zinfo.external_attr = 0o644 << 16
            zf.writestr(zinfo, buf.getvalue())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dataset(
    pcd_dir: Path,
    force_table_path: Path,
    output_path: Path,
    start_ms: int = 0,
    end_ms: int = 600_000,
    step_ms: int = 1_000,
) -> dict[str, object]:
    timestamps_ms = np.arange(start_ms, end_ms + 1, step_ms, dtype=np.int32)
    xyz_ref: np.ndarray | None = None
    max_xyz_drift = 0.0
    vel_f64_list: list[np.ndarray] = []

    for ts in timestamps_ms:
        pcd_path = pcd_dir / f"jpm_airflow_{int(ts):08d}.pcd"
        if not pcd_path.is_file():
            raise FileNotFoundError(f"Missing PCD frame: {pcd_path}")
        xyz, vel = parse_ascii_pcd(pcd_path)
        if xyz_ref is None:
            xyz_ref = xyz
        else:
            if xyz.shape != xyz_ref.shape:
                raise ValueError(
                    f"Shape mismatch in {pcd_path}: {xyz.shape} vs {xyz_ref.shape}"
                )
            drift = float(np.max(np.abs(xyz - xyz_ref)))
            if drift > max_xyz_drift:
                max_xyz_drift = drift
        vel_f64_list.append(vel)

    assert xyz_ref is not None
    vel_f64 = np.stack(vel_f64_list, axis=0)
    vel_f16 = vel_f64.astype(np.float16)
    xyz_f32 = xyz_ref.astype(np.float32)

    force_table_v, force_table_f = parse_force_table(force_table_path)

    arrays = {
        "xyz": xyz_f32,
        "vel": vel_f16,
        "timestamps_ms": timestamps_ms,
        "force_table_v": force_table_v,
        "force_table_f": force_table_f,
    }
    save_deterministic_npz(output_path, arrays)

    # Error analysis: float16 vs float64
    vel_back = vel_f16.astype(np.float64)
    abs_err = np.abs(vel_back - vel_f64)
    max_abs_err = float(np.max(abs_err))
    rmse_abs_err = float(np.sqrt(np.mean(abs_err ** 2)))
    p99_abs_err = float(np.percentile(abs_err, 99.0))

    nonzero_mask = vel_f64 != 0.0
    max_rel_err_all = float(np.max(abs_err[nonzero_mask] / np.abs(vel_f64[nonzero_mask])))

    sig_mask = np.abs(vel_f64) >= 1e-3
    max_rel_err_ge_1e3 = float(np.max(abs_err[sig_mask] / np.abs(vel_f64[sig_mask])))

    byte_size = output_path.stat().st_size
    digest = sha256_file(output_path)

    return {
        "output_path": str(output_path),
        "byte_size": byte_size,
        "sha256": digest,
        "shapes": {k: list(v.shape) for k, v in arrays.items()},
        "dtypes": {k: str(v.dtype) for k, v in arrays.items()},
        "max_xyz_drift_m": max_xyz_drift,
        "vel_f64_min": float(np.min(vel_f64)),
        "vel_f64_max": float(np.max(vel_f64)),
        "max_abs_err_mps": max_abs_err,
        "rmse_abs_err_mps": rmse_abs_err,
        "p99_abs_err_mps": p99_abs_err,
        "max_rel_err_all_nonzero": max_rel_err_all,
        "max_rel_err_abs_ge_1e-3": max_rel_err_ge_1e3,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compressed float16 JPM airflow NPZ.")
    parser.add_argument("--pcd-dir", type=Path, default=DEFAULT_PCD_DIR)
    parser.add_argument("--force-table", type=Path, default=DEFAULT_FORCE_TABLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start-ms", type=int, default=0)
    parser.add_argument("--end-ms", type=int, default=600_000)
    parser.add_argument("--step-ms", type=int, default=1_000)
    args = parser.parse_args()

    stats = build_dataset(
        pcd_dir=args.pcd_dir,
        force_table_path=args.force_table,
        output_path=args.output,
        start_ms=args.start_ms,
        end_ms=args.end_ms,
        step_ms=args.step_ms,
    )
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
