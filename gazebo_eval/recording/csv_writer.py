"""Plain CSV writing / loading for trial recordings (numpy only)."""

from __future__ import annotations

import csv
from typing import Dict, List

import numpy as np


class CsvWriter:
    def __init__(self, path, columns):
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(columns)

    def write(self, row):
        self._writer.writerow(row)

    def close(self):
        self._file.close()


def load_numeric_csv(path) -> Dict[str, np.ndarray]:
    """Columns as float arrays keyed by header name; empty file -> empty arrays."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader]
    data = np.array(rows, dtype=float).reshape(len(rows), len(header))
    return {name: data[:, i] for i, name in enumerate(header)}


def load_humans_csv(path) -> Dict[str, Dict[str, np.ndarray]]:
    """Per-obstacle dict: name -> dict of arrays (sim_time + pose columns)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_name: Dict[str, List[dict]] = {}
    for row in rows:
        by_name.setdefault(row["name"], []).append(row)
    return {
        name: {k: np.array([float(r[k]) for r in rs]) for k in rs[0] if k != "name"}
        for name, rs in by_name.items()
    }


def load_direct_force_csv(path) -> Dict[str, object]:
    """Load direct_force.csv with numeric arrays plus string list for ``control_mode``."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {
            "sim_time": np.empty(0, dtype=float),
            "df_fx": np.empty(0, dtype=float),
            "df_fy": np.empty(0, dtype=float),
            "df_fz": np.empty(0, dtype=float),
            "df_valid": np.empty(0, dtype=float),
            "control_mode": [],
        }
    return {
        "sim_time": np.array([float(r["sim_time"]) for r in rows], dtype=float),
        "df_fx": np.array([float(r["df_fx"]) for r in rows], dtype=float),
        "df_fy": np.array([float(r["df_fy"]) for r in rows], dtype=float),
        "df_fz": np.array([float(r["df_fz"]) for r in rows], dtype=float),
        "df_valid": np.array([float(r["df_valid"]) for r in rows], dtype=float),
        "control_mode": [str(r.get("control_mode", "")).strip() for r in rows],
    }
