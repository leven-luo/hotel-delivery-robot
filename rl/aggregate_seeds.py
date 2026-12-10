"""Aggregate an evaluate_delivery run: per-seed rates for B/C, then mean +- std across seeds (Table I).

    python -m rl.aggregate_seeds results/summary_<time>.csv results/episodes_<time>.csv results/results_3seeds.md

Controllers named B_<run>_sN / C_<run>_sN are grouped by group letter.
"""
import csv
import re
import sys

import numpy as np

summary_path, episodes_path, out_path = sys.argv[1:4]
rows = list(csv.DictReader(open(episodes_path)))
summ = {r["controller"]: r for r in csv.DictReader(open(summary_path))}


def per_controller(name):
    mine = [r for r in rows if r["controller"] == name]
    b = lambda k, rs: 100.0 * np.mean([r[k] == "True" for r in rs]) if rs else float("nan")
    ok = [float(r["delivery_time"]) for r in mine if r["success"] == "True"]
    blind_ped = [r for r in mine if r["ped_present"] == "True" and r["door_blind"] == "True"]
    s = summ.get(name, {})
    return {
        "success": b("success", mine), "tip": b("tipped", mine), "collision": b("collided", mine),
        "coll_blind_ped": b("collided", blind_ped), "time": float(np.mean(ok)) if ok else float("nan"),
        "v_blind": float(s.get("approach_v_blind_0_1.5m", "nan") or "nan"),
        "v_open": float(s.get("approach_v_open_0_1.5m", "nan") or "nan"),
    }


names = list(dict.fromkeys(r["controller"] for r in rows))
groups = {}
for n in names:
    m = re.match(r"([BC])_group[BC]_s(\d+)", n)
    groups.setdefault(m.group(1) if m else n, []).append(per_controller(n))

keys = ["success", "tip", "collision", "coll_blind_ped", "time", "v_blind", "v_open"]
hdr = ["controller", "seeds", "success %", "tip %", "collision %", "collision % (blind+ped)",
       "time s", "approach v blind", "approach v open"]
lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for g, lst in groups.items():
    cells = [g, str(len(lst))]
    for k in keys:
        v = np.array([d[k] for d in lst], dtype=float)
        if np.all(np.isnan(v)):
            cells.append("-")
            continue
        fmt = "{:.2f}" if k.startswith("v_") else ("{:.1f}")
        cells.append(fmt.format(np.nanmean(v)) + (" ± " + fmt.format(np.nanstd(v)) if len(lst) > 1 else ""))
    lines.append("| " + " | ".join(cells) + " |")
per_seed = ["", "Per seed:", ""] + [f"- {n}: " + ", ".join(f"{k} {v:.2f}" for k, v in per_controller(n).items())
                                   for n in names if re.match(r"[BC]_", n)]
open(out_path, "w").write("\n".join(lines + per_seed) + "\n")
print("\n".join(lines + per_seed))
