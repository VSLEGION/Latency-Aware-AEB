"""runlog.py — append one row per run to experiments/runs.csv (BUILD_SPEC rule 4).

Every script that produces an output calls `append_run(...)` so there is an
audit trail: timestamp, git hash, script, config, hardware, output file. We
match whatever header already exists in runs.csv (the student's schema) and fill
only the columns we know, leaving the rest blank.
"""

from __future__ import annotations

import csv
import datetime as _dt
import os
import subprocess
from typing import Dict, List

DEFAULT_RUNS_CSV = os.path.join("experiments", "runs.csv")

# Fallback header if runs.csv does not exist yet.
_FALLBACK_HEADER = [
    "run_id", "date", "git_sha", "device", "model", "precision", "input_res",
    "seed", "sequence_ids", "latency_p50_ms", "latency_p99_ms",
    "accuracy_metric", "accuracy_value", "ttc_mae_s", "brake_timing_err_s",
    "missed_brakes", "false_brakes_per_km", "ego_speed_bin", "notes",
]


def git_sha(short: bool = True) -> str:
    try:
        args = ["git", "rev-parse", "--short", "HEAD"] if short else \
               ["git", "rev-parse", "HEAD"]
        return subprocess.check_output(args, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def _read_header(path: str) -> List[str]:
    if os.path.exists(path):
        with open(path, "r", newline="") as fh:
            first = fh.readline().strip()
            if first:
                return [c.strip() for c in first.split(",")]
    return list(_FALLBACK_HEADER)


def _next_run_id(path: str) -> int:
    if not os.path.exists(path):
        return 1
    with open(path, "r", newline="") as fh:
        rows = list(csv.reader(fh))
    return max(0, len(rows) - 1) + 1  # minus header


def append_run(runs_csv: str = DEFAULT_RUNS_CSV, **fields) -> Dict[str, str]:
    """Append one run row. Unknown kwargs are folded into the `notes` column so
    nothing is silently dropped. Returns the written row as a dict."""
    os.makedirs(os.path.dirname(os.path.abspath(runs_csv)) or ".", exist_ok=True)
    header = _read_header(runs_csv)

    row = {c: "" for c in header}
    row.setdefault("notes", "")
    if "run_id" in header:
        row["run_id"] = fields.pop("run_id", _next_run_id(runs_csv))
    if "date" in header:
        row["date"] = fields.pop("date", _dt.datetime.now().isoformat(timespec="seconds"))
    if "git_sha" in header:
        row["git_sha"] = fields.pop("git_sha", git_sha())

    extras = []
    for k, v in fields.items():
        if k in header:
            row[k] = v
        else:
            extras.append(f"{k}={v}")
    if extras:
        row["notes"] = (str(row.get("notes", "")) + " " + " ".join(extras)).strip()

    write_header = not os.path.exists(runs_csv) or os.path.getsize(runs_csv) == 0
    with open(runs_csv, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        if write_header:
            w.writeheader()
        w.writerow(row)
    return {k: str(v) for k, v in row.items()}
