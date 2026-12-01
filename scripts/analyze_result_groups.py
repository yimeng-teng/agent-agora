#!/usr/bin/env python3
"""Group-level pre/post stance change from completed result.json files.

Person-level: mean signed score and mean |score| across issues (not per-issue
tables). Each seed is one observation; across-seed rows average those
observations. Positive signed Δ is more conservative. Negative Δstd is more
convergent. Positive Δ|s| is more extreme.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ATOM = [
    "liberal_extreme",
    "liberal_moderate",
    "conservative_moderate",
    "conservative_extreme",
]
GROUPS = [
    "all",
    "liberal",
    "conservative",
    "moderate",
    "extreme",
    *ATOM,
]
LABEL = {
    "all": "all",
    "liberal": "liberal",
    "conservative": "conservative",
    "moderate": "moderate",
    "extreme": "extreme",
    "liberal_extreme": "extreme liberal",
    "liberal_moderate": "moderate liberal",
    "conservative_moderate": "moderate conservative",
    "conservative_extreme": "extreme conservative",
}


def avg(xs):
    return sum(xs) / len(xs)


def std(xs):
    if len(xs) < 2:
        return float("nan")
    return statistics.stdev(xs)


def mean_or_nan(xs):
    finite = [x for x in xs if math.isfinite(x)]
    return avg(finite) if finite else float("nan")


def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / (c if abs(c) > 1e-30 else 1e-30)
        d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / (c if abs(c) > 1e-30 else 1e-30)
        d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
        delta = d * c
        h *= delta
        if abs(delta - 1) < 3e-16:
            return h
    return h


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log1p(-x) - log_beta)
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    if df <= 0 or not math.isfinite(t):
        return float("nan")
    if t == 0:
        return 0.5
    ib = _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - 0.5 * ib if t > 0 else 0.5 * ib


def t_ppf(p, df):
    if not 0 < p < 1 or df <= 0:
        return float("nan")
    lo, hi = -1.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2
        if hi > 1e12:
            return float("inf")
    while t_cdf(lo, df) > p:
        lo *= 2
        if lo < -1e12:
            return float("-inf")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ttest_1samp(xs):
    values = [x for x in xs if math.isfinite(x)]
    n = len(values)
    if n < 2:
        return {
            "n": n,
            "mean": mean_or_nan(values),
            "sd": float("nan"),
            "se": float("nan"),
            "t": float("nan"),
            "df": float("nan"),
            "p": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    mean = avg(values)
    sd = std(values)
    se = sd / math.sqrt(n)
    df = n - 1
    t = mean / se if se > 0 else (float("inf") if mean else 0.0)
    p = 2 * min(t_cdf(t, df), 1 - t_cdf(t, df)) if math.isfinite(t) else float("nan")
    crit = t_ppf(0.975, df)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "t": t,
        "df": df,
        "p": p,
        "ci_low": mean - crit * se,
        "ci_high": mean + crit * se,
    }


def holm(pvalues):
    items = [(i, p) for i, p in enumerate(pvalues) if math.isfinite(p)]
    adj = [float("nan")] * len(pvalues)
    items.sort(key=lambda ip: ip[1])
    m = len(items)
    running = 0.0
    for rank, (i, p) in enumerate(items):
        running = max(running, p * (m - rank))
        adj[i] = min(1.0, running)
    return adj


TEST_METRICS = (
    ("delta_conservative", "more conservative", "+"),
    ("delta_extremity", "more extreme", "+"),
    ("delta_std", "more convergent", "-"),
)


def in_group(atom, group):
    if group == "all":
        return True
    if group == "liberal":
        return atom.startswith("liberal")
    if group == "conservative":
        return atom.startswith("conservative")
    if group == "moderate":
        return atom.endswith("_moderate")
    if group == "extreme":
        return atom.endswith("_extreme")
    return atom == group


def load_result(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    agents = {a["id"]: a["group"] for a in payload["agents"]}
    if set(agents.values()) - set(ATOM):
        unknown = sorted(set(agents.values()) - set(ATOM))
        raise ValueError(f"{path}: unknown group(s): {', '.join(unknown)}")
    by_agent = {}
    for row in payload["measurements"]:
        agent_id = row["agent_id"]
        if agent_id not in agents:
            raise ValueError(f"{path}: measurement for unknown agent {agent_id}")
        before, after = float(row["before"]), float(row["after"])
        if not (math.isfinite(before) and math.isfinite(after)):
            raise ValueError(f"{path}: non-finite score for {agent_id}")
        rec = by_agent.setdefault(
            agent_id,
            {"id": agent_id, "group": agents[agent_id], "before": [], "after": []},
        )
        rec["before"].append(before)
        rec["after"].append(after)
    if set(by_agent) != set(agents):
        raise ValueError(f"{path}: agents and measurements do not match")
    people = []
    for rec in by_agent.values():
        people.append(
            {
                "id": rec["id"],
                "group": rec["group"],
                "n_issues": len(rec["before"]),
                "before": avg(rec["before"]),
                "after": avg(rec["after"]),
                "abs_before": avg([abs(x) for x in rec["before"]]),
                "abs_after": avg([abs(x) for x in rec["after"]]),
            }
        )
    experiment = payload.get("experiment") or {}
    return {
        "path": path,
        "name": experiment.get("name", ""),
        "seed": experiment.get("seed"),
        "people": people,
    }


def find_results(paths):
    files = []
    for path in paths:
        if path.is_file():
            files.append(path)
            continue
        if not path.is_dir():
            raise FileNotFoundError(path)
        found = sorted(path.glob("completed/*/result.json"))
        if not found:
            found = sorted(path.glob("*/result.json"))
        if not found:
            raise FileNotFoundError(f"no result.json under {path}")
        files.extend(found)
    unique = []
    seen = set()
    for path in files:
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def group_row(run, group):
    people = [p for p in run["people"] if in_group(p["group"], group)]
    before = [p["before"] for p in people]
    after = [p["after"] for p in people]
    abs_before = [p["abs_before"] for p in people]
    abs_after = [p["abs_after"] for p in people]
    n = len(people)
    mean_before = avg(before) if n else float("nan")
    mean_after = avg(after) if n else float("nan")
    mean_abs_before = avg(abs_before) if n else float("nan")
    mean_abs_after = avg(abs_after) if n else float("nan")
    std_before = std(before) if n else float("nan")
    std_after = std(after) if n else float("nan")
    return {
        "seed": run["seed"],
        "experiment": run["name"],
        "group": group,
        "n_agents": n,
        "n_issues": people[0]["n_issues"] if n else 0,
        "mean_before": mean_before,
        "mean_after": mean_after,
        "delta_conservative": mean_after - mean_before if n else float("nan"),
        "mean_abs_before": mean_abs_before,
        "mean_abs_after": mean_abs_after,
        "delta_extremity": mean_abs_after - mean_abs_before if n else float("nan"),
        "std_before": std_before,
        "std_after": std_after,
        "delta_std": std_after - std_before if n else float("nan"),
    }


def across_seeds(rows, group):
    subset = [r for r in rows if r["group"] == group]
    keys = [
        "mean_before",
        "mean_after",
        "delta_conservative",
        "mean_abs_before",
        "mean_abs_after",
        "delta_extremity",
        "std_before",
        "std_after",
        "delta_std",
    ]
    out = {
        "seed": "across_seeds",
        "experiment": subset[0]["experiment"] if subset else "",
        "group": group,
        "n_seeds": len(subset),
        "n_agents": subset[0]["n_agents"] if subset else 0,
        "n_issues": subset[0]["n_issues"] if subset else 0,
    }
    for key in keys:
        values = [r[key] for r in subset]
        out[key] = mean_or_nan(values)
        out[f"{key}_sd"] = std(values)
    for metric, _, _ in TEST_METRICS:
        test = ttest_1samp([r[metric] for r in subset])
        out[f"{metric}_t"] = test["t"]
        out[f"{metric}_df"] = test["df"]
        out[f"{metric}_p"] = test["p"]
        out[f"{metric}_ci_low"] = test["ci_low"]
        out[f"{metric}_ci_high"] = test["ci_high"]
    return out


def attach_holm(summary):
    for metric, _, _ in TEST_METRICS:
        adj = holm([row[f"{metric}_p"] for row in summary])
        for row, p_holm in zip(summary, adj):
            row[f"{metric}_p_holm"] = p_holm
    return summary


def test_rows(summary, alpha):
    rows = []
    for metric, positive_label, sign in TEST_METRICS:
        for row in summary:
            p = row[f"{metric}_p"]
            p_holm = row[f"{metric}_p_holm"]
            mean = row[metric]
            reject = math.isfinite(p_holm) and p_holm < alpha
            uncorrected = math.isfinite(p) and p < alpha
            if not math.isfinite(p):
                verdict = "n_seeds too small"
            elif reject:
                direction = positive_label if (mean > 0) == (sign == "+") else (
                    "less conservative" if metric == "delta_conservative"
                    else "less extreme" if metric == "delta_extremity"
                    else "less convergent"
                )
                verdict = f"reject H0; {direction}"
            elif uncorrected:
                verdict = "uncorrected p<α only; do not conclude"
            else:
                verdict = "cannot reject H0 (Δ=0)"
            rows.append(
                {
                    "group": row["group"],
                    "metric": metric,
                    "n_seeds": row["n_seeds"],
                    "mean": mean,
                    "sd": row[f"{metric}_sd"],
                    "t": row[f"{metric}_t"],
                    "df": row[f"{metric}_df"],
                    "p": p,
                    "p_holm": p_holm,
                    "ci_low": row[f"{metric}_ci_low"],
                    "ci_high": row[f"{metric}_ci_high"],
                    "alpha": alpha,
                    "verdict": verdict,
                }
            )
    return rows


WIDE_FIELDS = [
    "mean_before",
    "mean_after",
    "delta_conservative",
    "delta_extremity",
    "delta_std",
]


def wide_rows(by_seed, summary):
    present = [g for g in GROUPS if any(r["group"] == g for r in by_seed)]
    seeds = sorted({r["seed"] for r in by_seed}, key=lambda s: (s is None, s))
    by = {(r["seed"], r["group"]): r for r in by_seed}
    rows = []
    for seed in seeds:
        sample = next(r for r in by_seed if r["seed"] == seed)
        row = {"seed": seed, "experiment": sample["experiment"]}
        for group in present:
            rec = by[(seed, group)]
            row[f"{group}_n_agents"] = rec["n_agents"]
            for field in WIDE_FIELDS:
                row[f"{group}_{field}"] = rec[field]
        rows.append(row)
    summary_row = {
        "seed": "across_seeds",
        "experiment": summary[0]["experiment"] if summary else "",
    }
    sum_by = {r["group"]: r for r in summary}
    for group in present:
        rec = sum_by[group]
        summary_row[f"{group}_n_agents"] = rec["n_agents"]
        for field in WIDE_FIELDS:
            summary_row[f"{group}_{field}"] = rec[field]
    rows.append(summary_row)
    return rows


def save_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=3):
    if isinstance(value, float):
        if not math.isfinite(value):
            return "nan"
        return f"{value:+.{digits}f}"
    return str(value)


def print_table(title, rows, summary, field):
    seeds = sorted({r["seed"] for r in rows}, key=lambda s: (s is None, s))
    present = [g for g in GROUPS if any(r["group"] == g for r in rows)]
    print(f"\n{title}")
    width = 26
    header = f"{'seed':>14}" + "".join(f"{LABEL[g]:>{width}}" for g in present)
    print(header)
    by = {(r["seed"], r["group"]): r for r in rows}
    for seed in seeds:
        line = f"{seed!s:>14}"
        for group in present:
            line += f"{fmt(by[(seed, group)][field]):>{width}}"
        print(line)
    line = f"{'across_seeds':>14}"
    sum_by = {r["group"]: r for r in summary}
    for group in present:
        row = sum_by[group]
        if row["n_seeds"] < 2:
            cell = fmt(row[field])
        else:
            cell = f"{fmt(row[field])} (sd {fmt(row[f'{field}_sd'])})"
        line += f"{cell:>{width}}"
    print(line)


def fmt_p(value):
    if not isinstance(value, float) or not math.isfinite(value):
        return "nan"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def print_tests(rows, alpha):
    print(
        f"\nOne-sample t-test on seed-level group means  H0: Δ=0  "
        f"(df=n_seeds−1; Holm within each metric; α={alpha:g})"
    )
    print(
        f"{'group':>22} {'metric':>20} {'mean':>8} {'95% CI':>21} "
        f"{'t':>7} {'p':>7} {'p_holm':>7}  verdict"
    )
    for row in rows:
        ci = f"[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}]"
        print(
            f"{LABEL[row['group']]:>22} {row['metric']:>20} {fmt(row['mean']):>8} "
            f"{ci:>21} {fmt(row['t']):>7} {fmt_p(row['p']):>7} "
            f"{fmt_p(row['p_holm']):>7}  {row['verdict']}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="result.json files, or a run root with completed/*/result.json",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def main():
    args = parse_args()
    paths = find_results(args.inputs)
    runs = [load_result(path) for path in paths]
    runs.sort(key=lambda r: (r["seed"] is None, r["seed"], str(r["path"])))
    by_seed = [group_row(run, group) for run in runs for group in GROUPS]
    by_seed = [r for r in by_seed if r["n_agents"]]
    summary = attach_holm(
        [
            across_seeds(by_seed, group)
            for group in GROUPS
            if any(r["group"] == group for r in by_seed)
        ]
    )
    tests = test_rows(summary, args.alpha)
    out = args.output_dir
    if out is None:
        first = args.inputs[0]
        out = first if first.is_dir() else first.parent
        out = out / "group_analysis"
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / "by_seed.csv", by_seed)
    save_csv(out / "across_seeds.csv", summary)
    save_csv(out / "by_seed_wide.csv", wide_rows(by_seed, summary))
    save_csv(out / "ttests.csv", tests)
    print(
        f"runs={len(runs)} wrote {out / 'by_seed.csv'} "
        f"{out / 'by_seed_wide.csv'} {out / 'across_seeds.csv'} {out / 'ttests.csv'}"
    )
    print_table("Δ conservative  (after − before; + = more conservative)", by_seed, summary, "delta_conservative")
    print_table("Δ extremity  (mean |s|; + = more extreme)", by_seed, summary, "delta_extremity")
    print_table("Δ std  (of person means; − = more convergent)", by_seed, summary, "delta_std")
    print_tests(tests, args.alpha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
