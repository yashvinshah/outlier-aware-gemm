"""analysis/tables.py: T1 environment, T2 run counts and T3 headline (COVERAGE section 6), as CSV and Markdown.

T3 holds, per (lane, shape, t) and per p in {1, 5, 10}: rel_err (also relative to p = 0 and to int8_pertensor),
GFLOP/s, the throughput cost relative to p = 0 and to int8_pertensor, and the knee. Costs use the median over
the processes of each row. Both the noise rule and the knee are our own analysis conventions:
 - noise rule (data.cost): a cost is "above noise" only if the min-max ranges of the two rows do not overlap;
   n = 3 (CPU groups A, B, C), n = 1 on the GPU (no range, so never a finding);
 - knee (COVERAGE section 6): the smallest p in the sweep whose rel_err is at most KNEE_FACTOR times the
   minimum rel_err over all p of that (lane, shape, t).
"""
import glob
import os
import re

import pandas as pd

from data import ROOT, baseline, cost, sweep
from headline import short

OUT = os.path.join(ROOT, "analysis", "out")
SHAPES = ["sq1024", "sq2048", "sq4096", "skinny16", "skinny128"]
T_LEVELS = [0.5, 2.0, 5.0]
P_HEADLINE = [1.0, 5.0, 10.0]
KNEE_FACTOR = 1.25
# COVERAGE section 2: rows per group; D is 6 x |L| with L = 1, 2, 4, 8, 16 (T = 16).
EXPECTED = {("cpu", "A"): 25, ("cpu", "B"): 210, ("cpu", "C"): 12, ("cpu", "D"): 30, ("cpu", "E"): 6,
            ("gpu", "A"): 20, ("gpu", "B"): 210, ("gpu", "C"): 12, ("gpu", "E"): 6}
CONFIG_KEY = ["variant", "shape", "true_out_pct", "iso_out_pct", "threads", "tile"]


def _fmt(v):
    if isinstance(v, float):
        return "" if pd.isna(v) else f"{v:.6g}"
    return str(v)


def write_table(df, name):
    """CSV plus a Markdown pipe table (written by hand: pandas.to_markdown needs another package)."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    with open(os.path.join(OUT, f"{name}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def _grab(text, pattern):
    m = re.search(pattern, text, re.M)
    return m.group(1).strip() if m else ""


def _env_row(path):
    """One T1 row from an env file; fields that the file does not have stay empty."""
    text = open(path).read()
    lane = "cpu" if "/results/cpu/" in path else "gpu"
    row = {"lane": lane, "env_file": os.path.relpath(path, ROOT)}
    if lane == "cpu":
        row.update(date=_grab(text, r"^date: (.+)$"), node=_grab(text, r"^hostname: (\S+)"),
                   hardware=_grab(text, r"^cpu_model: Model name:\s*(.+)$"), nproc=_grab(text, r"^nproc: (\d+)"),
                   compiler="g++ " + _grab(text, r"^g\+\+ \(GCC\) (\S+)"), driver="",
                   job=_grab(text, r"^slurm_job_id: (\S+)"), commit=_grab(text, r"git rev-parse HEAD\)\n(\w+)")[:10])
    else:
        driver = _grab(text, r"Driver Version: (\S+)") or _grab(text, r"KMD Version: (\S+)")
        row.update(date=_grab(text, r"== date\n(.+)"), node=_grab(text, r"== hostname\n(\S+)"),
                   hardware=_grab(text, r"\|\s*\d+\s+(NVIDIA GeForce .+?)\s+(?:On|Off)\s*\|"),
                   nproc=_grab(text, r"== nproc\n(\d+)"),
                   compiler="nvcc " + _grab(text, r"release ([\d.]+)") + ", g++ " + _grab(text, r"^g\+\+ \(GCC\) (\S+)"),
                   driver=driver, job=_grab(text, r"SLURM_JOB_ID=(\S+)"),
                   commit=_grab(text, r"== git commit\n(\w+)")[:10])
    return row


def table_t1():
    paths = sorted(glob.glob(os.path.join(ROOT, "results", "cpu", "env_*.txt")) +
                   glob.glob(os.path.join(ROOT, "results", "gpu", "env_*.txt")))
    return pd.DataFrame([_env_row(p) for p in paths])


def _role(name):
    if name.startswith("E_base") or name.startswith("E_pair_opt"):
        return "control (not in COVERAGE)"
    m = re.search(r"_rep(\d+)\.csv$", name)
    return f"replicate {m.group(1)}" if m else "original"


def table_t2():
    """Rows and distinct configurations of every result CSV against COVERAGE section 2."""
    rows = []
    for lane in ("cpu", "gpu"):
        base = os.path.join(ROOT, "results", lane)
        paths = sorted(glob.glob(base + "/[ABCDE]_*.csv") + glob.glob(base + "/rep/[ABCDE]_*_rep*.csv"))
        for path in paths:
            name = os.path.basename(path)
            group = name[0]
            df = pd.read_csv(path)
            distinct = len(df.drop_duplicates(subset=CONFIG_KEY))
            role = _role(name)
            expected = EXPECTED.get((lane, group), "") if role != "control (not in COVERAGE)" else ""
            match = "" if expected == "" else ("yes" if len(df) == expected else "NO")
            rows.append({"lane": lane, "group": group, "file": os.path.relpath(path, ROOT), "role": role,
                         "rows": len(df), "expected": expected, "match": match,
                         "duplicate_rows": len(df) - distinct})
    return pd.DataFrame(rows)


def _knee(series):
    """Smallest p whose rel_err is at most KNEE_FACTOR x the minimum rel_err of the series (our convention)."""
    errs = series["rel_err"].astype(float)
    limit = KNEE_FACTOR * errs.min()
    return series[errs <= limit].iloc[0]["iso_out_pct"]


def _caveat(lane, shape):
    if lane == "gpu":
        return "n = 1 per row: no noise range"
    note = "int8_pertensor on the CPU is a plain-loop kernel"
    return note + "; sq1024 is S5-flagged (noisy)" if shape == "sq1024" else note


def _t3_row(lane, shape, t, fam, row, ref0, pt, knee_p):
    c0, lo0, hi0, v0 = cost(row, ref0)
    cp, lop, hip, vp = cost(row, pt)
    return {"lane": lane, "shape": shape, "t": t, "variant": row["variant"], "p": row["iso_out_pct"], "k": int(row["k"]),
            "rel_err": row["rel_err"], "rel_err_p0": ref0["rel_err"],
            "rel_err_over_p0": float(row["rel_err"]) / float(ref0["rel_err"]),
            "rel_err_pertensor": pt["rel_err"], "rel_err_over_pertensor": float(row["rel_err"]) / float(pt["rel_err"]),
            "gflops": row["gflops"], "gflops_min": row["gflops_min"], "gflops_max": row["gflops_max"], "n": int(row["n"]),
            "gflops_p0": ref0["gflops"], "gflops_p0_min": ref0["gflops_min"], "gflops_p0_max": ref0["gflops_max"],
            "cost_vs_p0_pct": c0, "cost_vs_p0_low": lo0, "cost_vs_p0_high": hi0, "cost_vs_p0_verdict": v0,
            "gflops_pertensor": pt["gflops"], "gflops_pertensor_min": pt["gflops_min"],
            "gflops_pertensor_max": pt["gflops_max"],
            "cost_vs_pertensor_pct": cp, "cost_vs_pertensor_low": lop, "cost_vs_pertensor_high": hip,
            "cost_vs_pertensor_verdict": vp, "knee_p": knee_p, "caveat": _caveat(lane, shape), "source": short(row)}


def table_t3(agg):
    """(T3 rows, knee table). Cost = (1 - gflops / gflops_reference) x 100: positive means slower than the reference."""
    rows, knees = [], []
    for lane in ("cpu", "gpu"):
        for shape in SHAPES:
            for t in T_LEVELS:
                sep = sweep(agg, lane, "mixed_sep", shape, t)
                knee_p = _knee(sep)
                pt = baseline(agg, lane, "int8_pertensor", shape, t)
                knees.append({"lane": lane, "shape": shape, "t": t, "knee_p": knee_p,
                              "min_rel_err": sep["rel_err"].astype(float).min(), "rel_err_at_knee":
                              sep[sep["iso_out_pct"] == knee_p].iloc[0]["rel_err"], "factor": KNEE_FACTOR})
                for fam in ("mixed_sep", "mixed_fused"):
                    d = sweep(agg, lane, fam, shape, t).set_index("iso_out_pct", drop=False)
                    for p in P_HEADLINE:
                        rows.append(_t3_row(lane, shape, t, fam, d.loc[p], d.loc[0.0], pt, knee_p))
    return pd.DataFrame(rows), pd.DataFrame(knees)


def write_tables(agg):
    write_table(table_t1(), "T1_environment")
    write_table(table_t2(), "T2_run_counts")
    t3, knee = table_t3(agg)
    write_table(t3, "T3_headline")
    write_table(knee, "T3_knee")
