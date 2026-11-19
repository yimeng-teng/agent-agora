#!/usr/bin/env python3
"""Reproduce group tables and diagnostic plots from any stance CSV."""
import argparse, csv, math, random
from collections import defaultdict
from pathlib import Path

GROUPS = ["liberal_extreme", "liberal_moderate", "conservative_moderate", "conservative_extreme"]
LABEL = {g: g.replace("_", " ").title() for g in GROUPS}
SIGN = {g: -1 if g.startswith("liberal") else 1 for g in GROUPS}
XPOS = dict(zip(GROUPS, [-2, -1, 1, 2]))

def avg(xs): return sum(xs) / len(xs)
def acc(rows): return avg([float(r["labse"] * SIGN[r["group"]] > 0) for r in rows])
def quantile(xs, q):
    xs = sorted(xs); p = (len(xs)-1)*q; lo = int(p); hi = min(lo+1, len(xs)-1)
    return xs[lo]*(hi-p) + xs[hi]*(p-lo)

def load(path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f); required = {"id", "group", "issue", "labse"}
        if required - set(reader.fieldnames or []): raise ValueError("CSV requires id, group, issue, labse")
        rows = []
        for n, raw in enumerate(reader, 2):
            if raw["group"] not in SIGN: raise ValueError(f"line {n}: unknown group")
            score = float(raw["labse"])
            if not math.isfinite(score) or not -1 <= score <= 1: raise ValueError(f"line {n}: score outside [-1,1]")
            rows.append({**raw, "labse": score})
    if not rows: raise ValueError("empty CSV")
    return rows

def ci(rows, reps, rng):
    by_agent = defaultdict(list)
    for r in rows: by_agent[r["id"]].append(r["labse"])
    agents = list(by_agent)
    if len(agents) == 1 or reps == 0:
        value = avg([r["labse"] for r in rows]); return value, value
    estimates = []
    for _ in range(reps):
        sample = [rng.choice(agents) for _ in agents]
        estimates.append(avg([v for agent in sample for v in by_agent[agent]]))
    return quantile(estimates, .025), quantile(estimates, .975)

def summarize(rows, reps, seed):
    rng = random.Random(seed); groups=[]; issues=[]; agents=[]
    def record(subset, base):
        low, high = ci(subset, reps, rng)
        return {**base, "n_agents": len({r["id"] for r in subset}), "mean": avg([r["labse"] for r in subset]),
                "ci_low": low, "ci_high": high, "direction_accuracy": acc(subset)}
    for group in GROUPS:
        s=[r for r in rows if r["group"]==group]
        if s: groups.append({**record(s,{"group":group}), "n_scores":len(s)})
    for issue in sorted({r["issue"] for r in rows}):
        for group in GROUPS:
            s=[r for r in rows if r["issue"]==issue and r["group"]==group]
            if s: issues.append(record(s,{"issue":issue,"group":group}))
    for agent, group in sorted({(r["id"],r["group"]) for r in rows}):
        s=[r for r in rows if r["id"]==agent and r["group"]==group]
        agents.append({"id":agent,"group":group,"n_issues":len(s),"mean":avg([r["labse"] for r in s]),"direction_accuracy":acc(s)})
    return groups, issues, agents

def save_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def draw(rows, issues, agents, path, seed):
    try: import matplotlib.pyplot as plt
    except ImportError as e: raise RuntimeError("install plotting support: pip install -e '.[analysis]'") from e
    colors=dict(zip(GROUPS,["#2166ac","#67a9cf","#ef8a62","#b2182b"])); present=[g for g in GROUPS if any(r["group"]==g for r in rows)]
    fig,ax=plt.subplots(2,2,figsize=(14,10),constrained_layout=True); jitter=random.Random(seed)
    data=[[r["labse"] for r in rows if r["group"]==g] for g in present]; ax[0,0].violinplot(data,showmedians=True)
    for x,(g,ys) in enumerate(zip(present,data),1): ax[0,0].scatter([x+jitter.uniform(-.09,.09) for _ in ys],ys,s=14,alpha=.5,color=colors[g])
    ax[0,0].set_xticks(range(1,len(present)+1),[LABEL[g] for g in present],rotation=20); ax[0,0].set_title("A. Score distributions")
    names=sorted({r["issue"] for r in issues})
    for j,g in enumerate(present):
        vals=[next((r for r in issues if r["issue"]==name and r["group"]==g),None) for name in names]; xs=[i+(j-(len(present)-1)/2)*.16 for i in range(len(names))]
        ax[0,1].errorbar(xs,[r["mean"] for r in vals],yerr=[[r["mean"]-r["ci_low"] for r in vals],[r["ci_high"]-r["mean"] for r in vals]],fmt="o",capsize=2,label=LABEL[g],color=colors[g])
    ax[0,1].set_xticks(range(len(names)),names,rotation=25,ha="right"); ax[0,1].set_title("B. Issue means and 95% agent-bootstrap CI"); ax[0,1].legend(fontsize=8)
    matrix=[[next(r["direction_accuracy"] for r in issues if r["issue"]==name and r["group"]==g) for name in names] for g in present]
    image=ax[1,0].imshow(matrix,vmin=0,vmax=1,cmap="RdYlGn",aspect="auto"); ax[1,0].set_xticks(range(len(names)),names,rotation=25,ha="right"); ax[1,0].set_yticks(range(len(present)),[LABEL[g] for g in present]); ax[1,0].set_title("C. Direction accuracy"); fig.colorbar(image,ax=ax[1,0])
    for g in present:
        s=[r for r in agents if r["group"]==g]; ax[1,1].scatter([XPOS[g]+jitter.uniform(-.08,.08) for _ in s],[r["mean"] for r in s],s=38,alpha=.8,color=colors[g])
    ax[1,1].set_xticks([XPOS[g] for g in present],[LABEL[g] for g in present],rotation=20); ax[1,1].set_title("D. Per-agent mean across issues")
    for a in ax.flat: a.axhline(0,color="grey",lw=.7,zorder=0); a.set_ylabel("LaBSE signed score")
    fig.savefig(path,dpi=180); plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("input",type=Path); p.add_argument("--output-dir",type=Path); p.add_argument("--bootstrap",type=int,default=2000); p.add_argument("--seed",type=int,default=42); args=p.parse_args()
    rows=load(args.input); out=args.output_dir or args.input.parent/f"{args.input.stem}_validation"; out.mkdir(parents=True,exist_ok=True)
    groups,issues,agents=summarize(rows,args.bootstrap,args.seed)
    for name,data in [("validation_summary.csv",groups),("validation_by_issue.csv",issues),("validation_by_agent.csv",agents)]: save_csv(out/name,data)
    draw(rows,issues,agents,out/"ideological_score_validation.png",args.seed)
    print("| Group | Mean | Direction accuracy | Agents |\n|---|---:|---:|---:|")
    for r in groups: print(f"| {LABEL[r['group']]} | `{r['mean']:+.4f}` | `{r['direction_accuracy']:.1%}` | {r['n_agents']} |")
    print(f"\nwrote validation outputs to {out.resolve()}")
if __name__ == "__main__": main()
