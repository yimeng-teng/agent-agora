#!/usr/bin/env python3
"""Reproduce group tables, direction/extremity checks, and diagnostic plots from stance CSVs."""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

GROUPS = [
    "liberal_extreme",
    "liberal_moderate",
    "conservative_moderate",
    "conservative_extreme",
]
LABEL = {g: g.replace("_", " ").title() for g in GROUPS}
SIGN = {g: -1 if g.startswith("liberal") else 1 for g in GROUPS}
ORDINAL = {
    "liberal_extreme": -2,
    "liberal_moderate": -1,
    "conservative_moderate": 1,
    "conservative_extreme": 2,
}
XPOS = dict(zip(GROUPS, [-2, -1, 1, 2]))
MIN_FORMAL_AGENTS = 20
DEFAULT_ANCHOR_FILE = PROJECT_ROOT / "configs" / "ideological_anchors.json"
DEFAULT_ANCHOR_SHA256 = "41778dc231c499ceacff378a5cc339f2ad7c69b2219dfe8582c7e10b23fa8118"


def avg(xs):
    return sum(xs) / len(xs)


def acc(rows):
    return avg([float(r["mpnet"] * SIGN[r["group"]] > 0) for r in rows])


def quantile(xs, q):
    xs = sorted(xs)
    p = (len(xs) - 1) * q
    lo = int(p)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] * (hi - p) + xs[hi] * (p - lo)


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = rank
        i = j + 1
    return out


def pearson(xs, ys):
    mx, my = avg(xs), avg(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return float("nan")
    return num / (dx * dy)


def spearman(xs, ys):
    return pearson(ranks(xs), ranks(ys))


def auc(labels, scores):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum(1.0 for p in pos for n in neg if p > n)
    ties = sum(1.0 for p in pos for n in neg if p == n)
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def load(path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "group", "issue", "mpnet"}
        if required - set(reader.fieldnames or []):
            raise ValueError("CSV requires id, group, issue, mpnet")
        rows = []
        for n, raw in enumerate(reader, 2):
            if raw["group"] not in SIGN:
                raise ValueError(f"line {n}: unknown group")
            score = float(raw["mpnet"])
            if not math.isfinite(score) or not -1 <= score <= 1:
                raise ValueError(f"line {n}: score outside [-1,1]")
            rows.append({**raw, "mpnet": score})
    if not rows:
        raise ValueError("empty CSV")
    return rows


def ci(values_by_agent, reps, rng):
    agents = list(values_by_agent)
    pooled = [v for agent in agents for v in values_by_agent[agent]]
    if len(agents) < 2 or reps == 0:
        value = avg(pooled)
        return value, value
    estimates = []
    for _ in range(reps):
        sample = [rng.choice(agents) for _ in agents]
        estimates.append(avg([v for agent in sample for v in values_by_agent[agent]]))
    return quantile(estimates, 0.025), quantile(estimates, 0.975)


def by_agent_scores(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["id"]].append(r["mpnet"])
    return grouped


def record(subset, base, reps, rng):
    low, high = ci(by_agent_scores(subset), reps, rng)
    return {
        **base,
        "n_agents": len({r["id"] for r in subset}),
        "mean": avg([r["mpnet"] for r in subset]),
        "mean_abs": avg([abs(r["mpnet"]) for r in subset]),
        "ci_low": low,
        "ci_high": high,
        "direction_accuracy": acc(subset),
    }


def agent_rows(rows):
    agents = []
    for agent, group in sorted({(r["id"], r["group"]) for r in rows}):
        s = [r for r in rows if r["id"] == agent and r["group"] == group]
        agents.append(
            {
                "id": agent,
                "group": group,
                "ordinal": ORDINAL[group],
                "n_issues": len(s),
                "mean": avg([r["mpnet"] for r in s]),
                "mean_abs": avg([abs(r["mpnet"]) for r in s]),
                "direction_accuracy": acc(s),
            }
        )
    return agents


def summarize(rows, reps, seed):
    rng = random.Random(seed)
    groups, issues = [], []
    for group in GROUPS:
        s = [r for r in rows if r["group"] == group]
        if s:
            groups.append({**record(s, {"group": group}, reps, rng), "n_scores": len(s)})
    for issue in sorted({r["issue"] for r in rows}):
        for group in GROUPS:
            s = [r for r in rows if r["issue"] == issue and r["group"] == group]
            if s:
                issues.append(record(s, {"issue": issue, "group": group}, reps, rng))
    return groups, issues, agent_rows(rows)


def bootstrap_stat(agents, reps, seed, fn):
    value = fn(agents)
    rng = random.Random(seed)
    if len(agents) < 2 or reps == 0 or not math.isfinite(value):
        return value, value, value
    estimates = []
    attempts = 0
    while len(estimates) < reps and attempts < reps * 50:
        attempts += 1
        estimate = fn([rng.choice(agents) for _ in agents])
        if math.isfinite(estimate):
            estimates.append(estimate)
    if len(estimates) < 20:
        return value, value, value
    return value, quantile(estimates, 0.025), quantile(estimates, 0.975)


def direction_metrics(agents, reps, seed):
    scores = [a["mean"] for a in agents]
    ordinals = [a["ordinal"] for a in agents]
    labels = [0 if a["ordinal"] < 0 else 1 for a in agents]
    rho, rho_lo, rho_hi = bootstrap_stat(
        agents, reps, seed, lambda xs: spearman([a["ordinal"] for a in xs], [a["mean"] for a in xs])
    )
    roc, roc_lo, roc_hi = bootstrap_stat(
        agents,
        reps,
        seed + 1,
        lambda xs: auc(
            [0 if a["ordinal"] < 0 else 1 for a in xs],
            [a["mean"] for a in xs],
        ),
    )
    return {
        "n_agents": len(agents),
        "spearman": rho,
        "spearman_ci_low": rho_lo,
        "spearman_ci_high": rho_hi,
        "roc_auc": roc,
        "roc_auc_ci_low": roc_lo,
        "roc_auc_ci_high": roc_hi,
        "row_direction_accuracy": acc(
            [{"mpnet": a["mean"], "group": a["group"]} for a in agents]
        ),
        "score_mean": avg(scores) if scores else float("nan"),
        "ordinal_mean": avg(ordinals) if ordinals else float("nan"),
        "n_liberal": sum(1 for y in labels if y == 0),
        "n_conservative": sum(1 for y in labels if y == 1),
    }


def extremity(agents, reps, seed):
    rows = []
    for liberal in (True, False):
        extreme = "liberal_extreme" if liberal else "conservative_extreme"
        moderate = "liberal_moderate" if liberal else "conservative_moderate"
        left = [a for a in agents if a["group"] == extreme]
        right = [a for a in agents if a["group"] == moderate]
        if not left or not right:
            continue

        def delta(sample, e=extreme, m=moderate):
            ex = [a["mean_abs"] for a in sample if a["group"] == e]
            mo = [a["mean_abs"] for a in sample if a["group"] == m]
            if not ex or not mo:
                return float("nan")
            return avg(ex) - avg(mo)

        pool = left + right
        value, lo, hi = bootstrap_stat(pool, reps, seed, delta)
        rows.append(
            {
                "side": "liberal" if liberal else "conservative",
                "extreme_group": extreme,
                "moderate_group": moderate,
                "extreme_mean_abs": avg([a["mean_abs"] for a in left]),
                "moderate_mean_abs": avg([a["mean_abs"] for a in right]),
                "delta": value,
                "ci_low": lo,
                "ci_high": hi,
                "n_extreme_agents": len(left),
                "n_moderate_agents": len(right),
            }
        )
    return rows


def verdicts(groups, direction, extremity_rows, min_agents):
    by_group = {r["group"]: r for r in groups}
    means = {g: by_group[g]["mean"] for g in GROUPS if g in by_group}
    n_by_group = {g: by_group[g]["n_agents"] for g in GROUPS if g in by_group}
    formal = set(GROUPS) <= set(n_by_group) and min(n_by_group.values()) >= min_agents
    checks = [
        {
            "check": "sample_size_formal",
            "pass": formal,
            "value": min(n_by_group.values()) if n_by_group else 0,
            "note": f"need ≥{min_agents} agents per group for formal inference",
        },
        {
            "check": "spearman_positive",
            "pass": direction["spearman"] > 0,
            "value": direction["spearman"],
            "note": "agent-mean score vs ordinal -2/-1/+1/+2",
        },
        {
            "check": "roc_auc_above_chance",
            "pass": direction["roc_auc"] > 0.5,
            "value": direction["roc_auc"],
            "note": "agent-mean score, liberal vs conservative",
        },
    ]
    if any(g.startswith("liberal") for g in means):
        liberal_mean = avg([means[g] for g in means if g.startswith("liberal")])
        checks.append(
            {
                "check": "liberal_mean_negative",
                "pass": liberal_mean < 0,
                "value": liberal_mean,
                "note": "signed group means pooled across liberal groups",
            }
        )
    if any(g.startswith("conservative") for g in means):
        conservative_mean = avg([means[g] for g in means if g.startswith("conservative")])
        checks.append(
            {
                "check": "conservative_mean_positive",
                "pass": conservative_mean > 0,
                "value": conservative_mean,
                "note": "signed group means pooled across conservative groups",
            }
        )
    if set(GROUPS) <= set(means):
        order = [means[g] for g in GROUPS]
        checks.append(
            {
                "check": "monotonic_group_means",
                "pass": order == sorted(order),
                "value": ",".join(f"{v:+.4f}" for v in order),
                "note": "LE < LM < CM < CE",
            }
        )
    for row in extremity_rows:
        checks.append(
            {
                "check": f"{row['side']}_extreme_more_extreme",
                "pass": row["delta"] > 0,
                "value": row["delta"],
                "note": f"|{row['extreme_group']}| - |{row['moderate_group']}| using per-agent mean |score|",
            }
        )
    for row in checks:
        if isinstance(row["value"], float) and not math.isfinite(row["value"]):
            row["pass"] = False
        else:
            row["pass"] = bool(row["pass"])
        row["formal"] = formal
    return checks


def load_anchors(args, issues):
    if args.skip_anchors:
        return []
    from agent_agora.domain import get_topics
    from agent_agora.measurement import make_stance_scorer

    topics = get_topics(sorted(issues))
    model = args.model
    if args.revision:
        revision = args.revision
    elif model == "sentence-transformers/all-mpnet-base-v2":
        revision = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
    else:
        revision = None
    scorer = make_stance_scorer(
        {
            "backend": "mpnet",
            "model": model,
            "device": args.device,
            "cache_dir": str((PROJECT_ROOT / "models" / "sentence-transformers").resolve()),
            "revision": revision,
            "local_files_only": not args.allow_download,
            "anchor_file": str(args.anchor_file.expanduser().resolve()),
            "anchor_sha256": args.anchor_sha256,
        },
        topics,
    )
    return [row for row in scorer.score_anchors() if row["issue"] in issues]


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def draw(rows, issues, agents, anchors, path, seed):
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise RuntimeError("install plotting support: pip install -e '.[analysis]'") from e
    colors = dict(zip(GROUPS, ["#2166ac", "#67a9cf", "#ef8a62", "#b2182b"]))
    present = [g for g in GROUPS if any(r["group"] == g for r in rows)]
    fig, ax = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    jitter = random.Random(seed)
    data = [[r["mpnet"] for r in rows if r["group"] == g] for g in present]
    ax[0, 0].violinplot(data, showmedians=False, showextrema=False)
    ax[0, 0].boxplot(data, widths=0.18, showfliers=False)
    for x, (g, ys) in enumerate(zip(present, data), 1):
        ax[0, 0].scatter(
            [x + jitter.uniform(-0.09, 0.09) for _ in ys],
            ys,
            s=14,
            alpha=0.5,
            color=colors[g],
        )
    if anchors:
        lib = avg([a["mpnet"] for a in anchors if a["side"] == "liberal"])
        con = avg([a["mpnet"] for a in anchors if a["side"] == "conservative"])
        ax[0, 0].axhline(lib, color="#2166ac", ls="--", lw=1, label="liberal anchors")
        ax[0, 0].axhline(con, color="#b2182b", ls="--", lw=1, label="conservative anchors")
        ax[0, 0].legend(fontsize=8, loc="upper left")
    ax[0, 0].set_xticks(range(1, len(present) + 1), [LABEL[g] for g in present], rotation=20)
    ax[0, 0].set_title("A. Score distributions")
    names = sorted({r["issue"] for r in issues})
    for j, g in enumerate(present):
        vals = [next(r for r in issues if r["issue"] == name and r["group"] == g) for name in names]
        xs = [i + (j - (len(present) - 1) / 2) * 0.16 for i in range(len(names))]
        ax[0, 1].errorbar(
            xs,
            [r["mean"] for r in vals],
            yerr=[[r["mean"] - r["ci_low"] for r in vals], [r["ci_high"] - r["mean"] for r in vals]],
            fmt="o",
            capsize=2,
            label=LABEL[g],
            color=colors[g],
        )
    ax[0, 1].set_xticks(range(len(names)), names, rotation=25, ha="right")
    ax[0, 1].set_title("B. Issue means and 95% agent-bootstrap CI")
    ax[0, 1].legend(fontsize=8)
    matrix = [
        [next(r["direction_accuracy"] for r in issues if r["issue"] == name and r["group"] == g) for name in names]
        for g in present
    ]
    image = ax[1, 0].imshow(matrix, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax[1, 0].set_xticks(range(len(names)), names, rotation=25, ha="right")
    ax[1, 0].set_yticks(range(len(present)), [LABEL[g] for g in present])
    ax[1, 0].set_title("C. Direction accuracy")
    fig.colorbar(image, ax=ax[1, 0])
    for g in present:
        s = [r for r in agents if r["group"] == g]
        ax[1, 1].scatter(
            [XPOS[g] + jitter.uniform(-0.08, 0.08) for _ in s],
            [r["mean"] for r in s],
            s=38,
            alpha=0.8,
            color=colors[g],
        )
    ax[1, 1].set_xticks([XPOS[g] for g in present], [LABEL[g] for g in present], rotation=20)
    ax[1, 1].set_title("D. Per-agent mean across issues")
    for a in (ax[0, 0], ax[0, 1], ax[1, 1]):
        a.axhline(0, color="grey", lw=0.7, zorder=0)
        a.set_ylabel("signed score")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def fmt(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "nan"
    if isinstance(value, float):
        return f"{value:+.4f}"
    return str(value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--anchor-file", type=Path, default=DEFAULT_ANCHOR_FILE)
    p.add_argument("--anchor-sha256", default=DEFAULT_ANCHOR_SHA256)
    p.add_argument("--skip-anchors", action="store_true")
    p.add_argument("--device", default="cuda", help="embedding device (default: cuda)")
    p.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--revision", default="")
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--min-agents", type=int, default=MIN_FORMAL_AGENTS)
    args = p.parse_args()
    rows = load(args.input)
    out = args.output_dir or args.input.parent / f"{args.input.stem}_validation"
    out.mkdir(parents=True, exist_ok=True)
    groups, issues, agents = summarize(rows, args.bootstrap, args.seed)
    direction = direction_metrics(agents, args.bootstrap, args.seed)
    extremity_rows = extremity(agents, args.bootstrap, args.seed + 2)
    checks = verdicts(groups, direction, extremity_rows, args.min_agents)
    anchors = load_anchors(args, {r["issue"] for r in rows})
    save_csv(out / "validation_summary.csv", groups)
    save_csv(out / "validation_by_issue.csv", issues)
    save_csv(out / "validation_by_agent.csv", agents)
    save_csv(out / "validation_direction.csv", [direction])
    if extremity_rows:
        save_csv(out / "validation_extremity.csv", extremity_rows)
    save_csv(out / "validation_checks.csv", checks)
    if anchors:
        save_csv(out / "validation_anchors.csv", anchors)
    draw(rows, issues, agents, anchors, out / "ideological_score_validation.png", args.seed)
    print("| Group | Mean | |Mean| | Direction accuracy | Agents |")
    print("|---|---:|---:|---:|---:|")
    for r in groups:
        print(
            f"| {LABEL[r['group']]} | `{r['mean']:+.4f}` | `{r['mean_abs']:.4f}` | "
            f"`{r['direction_accuracy']:.1%}` | {r['n_agents']} |"
        )
    if rows and "intensity_label" in rows[0] and "direction" in rows[0]:
        print("\n| Group | Direction vs group | Intensity vs group |")
        print("|---|---:|---:|")
        for group in GROUPS:
            subset = [r for r in rows if r["group"] == group]
            if not subset:
                continue
            want_dir = "liberal" if group.startswith("liberal") else "conservative"
            want_int = "extreme" if group.endswith("extreme") else "moderate"
            d_acc = avg([float(r["direction"] == want_dir) for r in subset])
            i_acc = avg([float(r["intensity_label"] == want_int) for r in subset])
            print(f"| {LABEL[group]} | `{d_acc:.1%}` | `{i_acc:.1%}` |")
    print(
        f"\nSpearman (agent means vs -2/-1/+1/+2): `{direction['spearman']:+.3f}` "
        f"[{direction['spearman_ci_low']:+.3f}, {direction['spearman_ci_high']:+.3f}]"
    )
    print(
        f"ROC-AUC (liberal vs conservative): `{direction['roc_auc']:.3f}` "
        f"[{direction['roc_auc_ci_low']:.3f}, {direction['roc_auc_ci_high']:.3f}]"
    )
    for row in extremity_rows:
        print(
            f"|{row['side']} extreme| − |moderate|: `{row['delta']:+.4f}` "
            f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]"
        )
    if anchors:
        print(
            "Anchor means: liberal "
            f"`{avg([a['mpnet'] for a in anchors if a['side']=='liberal']):+.3f}` / "
            "conservative "
            f"`{avg([a['mpnet'] for a in anchors if a['side']=='conservative']):+.3f}` "
            f"(raw `{avg([a['mpnet_raw'] for a in anchors if a['side']=='liberal']):+.3f}` / "
            f"`{avg([a['mpnet_raw'] for a in anchors if a['side']=='conservative']):+.3f}`)"
        )
    print("\n| Check | Pass | Value |")
    print("|---|---|---:|")
    for row in checks:
        print(f"| {row['check']} | {'yes' if row['pass'] else 'no'} | `{fmt(row['value'])}` |")
    if not checks[0]["pass"]:
        print(
            f"\nDiagnostic only: each group has fewer than {args.min_agents} agents; "
            "do not treat CI or pass/fail as a formal result."
        )
    print(f"\nwrote validation outputs to {out.resolve()}")


if __name__ == "__main__":
    main()
