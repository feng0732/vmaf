#!/usr/bin/env python3
"""Verify interval-pooling API results against the JSON quality logs."""
import json
import sys
from pathlib import Path

PT = Path(__file__).resolve().parent
failures = []


def close(a, b, tol=5e-7):
    return abs(a - b) <= tol + 1e-12 * max(1.0, abs(a), abs(b))


# --- parse harness API output ---
api = {}
for line in (PT / "api_results.txt").read_text().splitlines():
    if not line.startswith("CHECK|"):
        continue
    parts = line.split("|")
    kind = parts[1]
    if kind == "model":
        # CHECK|model|<label>|<lo>|<hi>|<method>|<err>|<score>
        label, lo, hi, method, err, score = (
            parts[2], int(parts[3]), int(parts[4]),
            int(parts[5]), int(parts[6]), float(parts[7]))
    else:
        # CHECK|feature|<feature_name>|<label>|<lo>|<hi>|<method>|<err>|<score>
        label, lo, hi, method, err, score = (
            parts[3], int(parts[4]), int(parts[5]),
            int(parts[6]), int(parts[7]), float(parts[8]))
    api[label] = {"kind": kind, "err": err, "score": score,
                  "lo": lo, "hi": hi, "method": method}

log = json.loads((PT / "harness_log.json").read_text())
cli_log = json.loads((PT / "log_sub3.json").read_text())

# 1) only sampled frames appear in the quality log
grid = [f["frameNum"] for f in log["frames"]]
assert grid == [0, 3, 6, 9], grid
assert [f["frameNum"] for f in cli_log["frames"]] == [0, 3, 6, 9]
print("OK  log frames on sampling grid:", grid)

frames = {f["frameNum"]: f["metrics"] for f in log["frames"]}
cli_frames = {f["frameNum"]: f["metrics"] for f in cli_log["frames"]}

method_name = {1: "min", 2: "max", 3: "mean", 4: "harmonic_mean"}

# 2) full-interval API values must equal the log pooled_metrics
for label, metric_key in [
    ("full_mean", "vmaf"), ("full_min", "vmaf"),
    ("full_max", "vmaf"), ("full_hmean", "vmaf"),
    ("adm2_full_mean", "integer_adm2"),
    ("adm2_full_min", "integer_adm2"),
    ("adm2_full_max", "integer_adm2"),
]:
    a = api[label]
    m = method_name[a["method"]]
    logged = log["pooled_metrics"][metric_key][m]
    if a["err"] != 0:
        failures.append(f"{label}: API returned err={a['err']}")
    elif not close(a["score"], logged, tol=5e-7):
        failures.append(f"{label}: API {a['score']!r} != log {logged!r}")
    else:
        print(f"OK  {label}: API == log pooled_metrics[{metric_key}].{m} "
              f"({logged:.6f})")

# 3) arbitrary intervals must pool exactly the grid frames inside them
def pool_frames(nums, key, method):
    vals = [frames[n][key] for n in nums]
    if method == 3:
        return sum(vals) / len(vals)
    if method == 1:
        return min(vals)
    if method == 2:
        return max(vals)
    raise ValueError(method)


interval_expect = [
    ("lo1_hi4_mean", [3], "vmaf"),
    ("lo1_hi4_min", [3], "vmaf"),
    ("lo1_hi4_max", [3], "vmaf"),
    ("lo7_hi11_mean", [9], "vmaf"),
    ("lo6_hi9_mean", [6, 9], "vmaf"),
    ("lo6_hi9_min", [6, 9], "vmaf"),
    ("lo6_hi9_max", [6, 9], "vmaf"),
    ("adm2_offgrid_1_4", [3], "integer_adm2"),
]
for label, nums, key in interval_expect:
    a = api[label]
    expected = pool_frames(nums, key, a["method"])
    if a["err"] != 0:
        failures.append(f"{label}: unexpected err={a['err']}")
    elif not close(a["score"], expected, tol=5.1e-7):
        failures.append(f"{label}: API {a['score']!r} != grid-frame pool "
                        f"{expected!r} over frames {nums}")
    else:
        print(f"OK  {label}: pools exactly frames {nums} -> {a['score']:.6f}")

# 4) windows without a scored frame must report -EINVAL (-22)
for label in ("empty_1_2_mean", "empty_4_5_min", "adm2_empty_1_2"):
    a = api[label]
    if a["err"] != -22:
        failures.append(f"{label}: expected -22 (EINVAL), got err={a['err']}")
    else:
        print(f"OK  {label}: explicitly reports unpoolable window (err=-EINVAL)")

# 5) independent CLI run (built-in model) and API harness (model file) logs
#    must agree on the full-range pooled VMAF values.
for m in ("min", "max", "mean", "harmonic_mean"):
    a = log["pooled_metrics"]["vmaf"][m]
    b = cli_log["pooled_metrics"]["vmaf"][m]
    if not close(a, b, tol=5e-7):
        failures.append(f"CLI vs API-log vmaf.{m}: {a!r} vs {b!r}")
    else:
        print(f"OK  CLI log == API-context log for vmaf.{m}: {b:.6f}")

# 6) per-frame vmaf scores agree between the two independent runs
for n in grid:
    a = frames[n]["vmaf"]
    b = cli_frames[n]["vmaf"]
    if not close(a, b, tol=1e-9):
        failures.append(f"frame {n} vmaf mismatch: {a} vs {b}")
print("OK  per-frame vmaf identical across CLI and API runs")

if failures:
    print("\nFAILURES:")
    for f in failures:
        print(" -", f)
    sys.exit(1)
print("\nALL CONSISTENCY CHECKS PASSED")
