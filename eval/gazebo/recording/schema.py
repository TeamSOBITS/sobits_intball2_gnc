"""Column layout of the per-trial CSV files written by the recorder and read by metrics."""

from __future__ import annotations

POSE = ["x", "y", "z", "qx", "qy", "qz", "qw"]
N_FANS = 8

# The wrench the controller passes to thrust allocation (/ctl/wrench_total, body frame), last value.
WRENCH_COLUMNS = ["fx", "fy", "fz", "tx", "ty", "tz"]

# Direct-force translational command (/gnc/direct_force_cmd, world frame) numeric columns.
DIRECT_FORCE_NUMERIC_COLUMNS = ["df_fx", "df_fy", "df_fz", "df_valid"]

# iss_body-frame actual pose (TF), setpoint (/gnc/trajectory_setpoint), fan duty, wrench, and direct-force cmd.
CONTROL_CSV = "control.csv"
CONTROL_COLUMNS = (
    ["sim_time"]
    + POSE
    + ["ref_" + c for c in POSE]
    + ["duty%d" % i for i in range(N_FANS)]
    + WRENCH_COLUMNS
    + DIRECT_FORCE_NUMERIC_COLUMNS
)

# Dedicated direct-force & control status log (/gnc/direct_force_cmd + /gnc/control_status_marker).
DIRECT_FORCE_CSV = "direct_force.csv"
DIRECT_FORCE_COLUMNS = ["sim_time", "df_fx", "df_fy", "df_fz", "df_valid", "control_mode"]

# Optional look-at target pose time series (recorded when attitude_mode == 'look_at').
LOOK_AT_CSV = "look_at.csv"
LOOK_AT_COLUMNS = [
    "sim_time",
    "cam_x", "cam_y", "cam_z",
    "cam_qx", "cam_qy", "cam_qz", "cam_qw",
    "tgt_x", "tgt_y", "tgt_z",
    "tgt_valid",
]

# World poses from /gazebo/model_states, for mesh/box distance post-processing.
WORLD_CSV = "world.csv"
WORLD_COLUMNS = ["sim_time"] + ["ib2_" + c for c in POSE] + ["iss_" + c for c in POSE]

HUMANS_CSV = "humans.csv"
HUMANS_COLUMNS = ["sim_time", "name"] + POSE

# The shared pre-departure route (/gnc/global_corridor_astar), one row per vertex, iss_body frame.
GLOBAL_ROUTE_CSV = "global_route.csv"
GLOBAL_ROUTE_COLUMNS = ["x", "y", "z"]

# guidance's `replanning:` INFO lines (the node log keeps WARN and above only).
REPLAN_LOG = "replan.log"

# Structured JSONL telemetry emitted alongside legacy text logs (PR-7b dual-write).
EVENTS_JSONL = "events.jsonl"

# Recording format version written to trial.json and summary.json:
# 2: rosout.log captures WARN/ERROR, global_route.csv preserved, all fallbacks logged.
# 3: fixed ISS oscillation phase spawning (iss_phase.py).
# 4: 13-method support, YAML SSOT patterns (mesh+box), DirectForce (/gnc/direct_force_cmd +
#    /gnc/control_status_marker), and look_at metrics + summary_table.md.
RECORDING_VERSION = 4
