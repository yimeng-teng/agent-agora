#!/usr/bin/env python3
"""Compare prototype direction vs MPNet axes on existing stance statements."""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_agora.domain import TOPICS, get_topics
from agent_agora.measurement.stance import MpnetStanceScorer, load_anchor_pairs, _cosine

GROUPS = (
    "liberal_extreme",
    "liberal_moderate",
    "conservative_moderate",
    "conservative_extreme",
)
AXES = ("current_10pair", "canonical", "filtered")
DEFAULT_ANCHOR_SHA256 = "41778dc231c499ceacff378a5cc339f2ad7c69b2219dfe8582c7e10b23fa8118"


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("empty CSV")
    required = {"id", "group", "issue", "statement", "mpnet"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"CSV missing {sorted(missing)}")
    return rows


def assigned_sign(group: str) -> int:
    return -1 if group.startswith("liberal") else 1


def sign_of(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def cell(proto: int, score: int, assigned: int) -> str:
    if proto == 0 or score == 0:
        return "tie"
    proto_ok = proto == assigned
    score_ok = score == assigned
    if proto_ok and score_ok:
        return "A_both_ok"
    if proto_ok and not score_ok:
        return "B_proto_ok_score_flip"
    if not proto_ok and score_ok:
        return "C_score_ok_proto_flip"
    return "D_both_flip"


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def acc(scores: list[float], groups: list[str]) -> float:
    return mean([float(s * assigned_sign(g) > 0) for s, g in zip(scores, groups)])


def scorer_kwargs(device: str, allow_download: bool) -> dict:
    return dict(
        model_name=MpnetStanceScorer.DEFAULT_MODEL,
        device=device,
        cache_folder=str((PROJECT_ROOT / "models" / "sentence-transformers").resolve()),
        revision=MpnetStanceScorer.DEFAULT_REVISION,
        local_files_only=not allow_download,
    )


def pair_signs_ok(scorer: MpnetStanceScorer, issue: str, liberal: str, conservative: str) -> bool:
    scored = scorer.score_many_with_raw([(liberal, issue), (conservative, issue)])
    return scored[0][1] < 0 < scored[1][1]


def filter_pairs(
    current: MpnetStanceScorer,
    file_pairs: dict[str, tuple[tuple[str, str], ...]],
    kwargs: dict,
) -> tuple[dict[str, list[tuple[str, str]]], list[dict]]:
    kept: dict[str, list[tuple[str, str]]] = {}
    log = []
    for issue, pairs in file_pairs.items():
        kept[issue] = []
        for index, (liberal, conservative) in enumerate(pairs, start=1):
            on_full = pair_signs_ok(current, issue, liberal, conservative)
            others = [p for i, p in enumerate(pairs) if i != index - 1]
            on_loo = True
            if others:
                loo = MpnetStanceScorer({issue: others}, embedder=current._embedder, **kwargs)
                on_loo = pair_signs_ok(loo, issue, liberal, conservative)
            keep = on_full and on_loo
            if keep:
                kept[issue].append((liberal, conservative))
            log.append(
                {
                    "issue": issue,
                    "pair_index": index,
                    "keep": keep,
                    "ok_on_full_axis": on_full,
                    "ok_on_leave_one_out": on_loo,
                    "liberal": liberal,
                    "conservative": conservative,
                }
            )
        canonical = (TOPICS[issue].liberal_anchor, TOPICS[issue].conservative_anchor)
        if canonical not in kept[issue]:
            kept[issue].insert(0, canonical)
            log.append(
                {
                    "issue": issue,
                    "pair_index": 0,
                    "keep": True,
                    "ok_on_full_axis": pair_signs_ok(current, issue, *canonical),
                    "ok_on_leave_one_out": True,
                    "liberal": canonical[0],
                    "conservative": canonical[1],
                }
            )
    return kept, log


def group_table(rows: list[dict], score_key: str) -> list[dict]:
    out = []
    for group in GROUPS:
        subset = [r for r in rows if r["group"] == group]
        scores = [r[score_key] for r in subset]
        out.append(
            {
                "axis": score_key.replace("score_", ""),
                "group": group,
                "n": len(subset),
                "mean": mean(scores),
                "mean_abs": mean([abs(x) for x in scores]),
                "direction_accuracy": acc(scores, [r["group"] for r in subset]),
            }
        )
    return out


def issue_table(rows: list[dict], score_key: str) -> list[dict]:
    out = []
    issues = sorted({r["issue"] for r in rows})
    for issue in issues:
        for group in GROUPS:
            subset = [r for r in rows if r["issue"] == issue and r["group"] == group]
            scores = [r[score_key] for r in subset]
            out.append(
                {
                    "axis": score_key.replace("score_", ""),
                    "issue": issue,
                    "group": group,
                    "n": len(subset),
                    "mean": mean(scores),
                    "direction_accuracy": acc(scores, [r["group"] for r in subset]),
                }
            )
    return out


def cell_table(rows: list[dict], proto_key: str, score_key: str) -> list[dict]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    n_by_issue: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[(r["issue"], r[f"cell_{score_key}"])] += 1
        n_by_issue[r["issue"]] += 1
    labels = ("A_both_ok", "B_proto_ok_score_flip", "C_score_ok_proto_flip", "D_both_flip", "tie")
    out = []
    for issue in sorted(n_by_issue):
        n = n_by_issue[issue]
        for label in labels:
            k = counts[(issue, label)]
            out.append(
                {
                    "axis": score_key.replace("score_", ""),
                    "issue": issue,
                    "cell": label,
                    "n": k,
                    "share": k / n,
                }
            )
    return out


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_cells(rows: list[dict], axis: str) -> None:
    subset = [r for r in rows if r["axis"] == axis]
    issues = sorted({r["issue"] for r in subset})
    print(f"\n### {axis}: prototype vs this axis")
    print("| Issue | A both ok | B proto ok, score flip | C score ok, proto flip | D both flip |")
    print("|---|---:|---:|---:|---:|")
    for issue in issues:
        by = {r["cell"]: r["share"] for r in subset if r["issue"] == issue}
        print(
            f"| {issue} | {by.get('A_both_ok', 0):.0%} | "
            f"{by.get('B_proto_ok_score_flip', 0):.0%} | "
            f"{by.get('C_score_ok_proto_flip', 0):.0%} | "
            f"{by.get('D_both_flip', 0):.0%} |"
        )


def print_means(rows: list[dict], axis: str) -> None:
    subset = [r for r in rows if r["axis"] == axis]
    means = [next(r["mean"] for r in subset if r["group"] == g) for g in GROUPS]
    ordered = means == sorted(means)
    print(
        f"{axis}: "
        + " < ".join(f"{g.split('_')[0][0].upper()}{g.split('_')[1][0].upper()} {m:+.3f}" for g, m in zip(GROUPS, means))
        + f"  monotonic={'yes' if ordered else 'no'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--anchor-file", type=Path, default=PROJECT_ROOT / "configs" / "ideological_anchors.json")
    parser.add_argument("--anchor-sha256", default=DEFAULT_ANCHOR_SHA256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()

    rows = load_rows(args.input)
    issues = sorted({r["issue"] for r in rows})
    topics = get_topics(issues)
    kwargs = scorer_kwargs(args.device, args.allow_download)
    current = MpnetStanceScorer.from_anchor_file(
        args.anchor_file,
        topics,
        expected_sha256=args.anchor_sha256,
        **kwargs,
    )
    embedder = current._get_embedder()
    kwargs_shared = {**kwargs, "embedder": embedder}
    canonical = MpnetStanceScorer.from_topics(topics, **kwargs_shared)
    file_pairs, _ = load_anchor_pairs(args.anchor_file, issues)
    kept, pair_log = filter_pairs(current, file_pairs, kwargs)
    filtered = MpnetStanceScorer(kept, **kwargs_shared)

    items = [(r["statement"], r["issue"]) for r in rows]
    scored = {
        "current_10pair": current.score_many_with_raw(items),
        "canonical": canonical.score_many_with_raw(items),
        "filtered": filtered.score_many_with_raw(items),
    }

    proto_left = [TOPICS[issue].liberal_anchor for _, issue in items]
    proto_right = [TOPICS[issue].conservative_anchor for _, issue in items]
    vectors = current._encode([text for text, _ in items] + proto_left + proto_right)
    n = len(items)
    stmt_vecs, lib_vecs, cons_vecs = vectors[:n], vectors[n : 2 * n], vectors[2 * n :]

    diagnosed = []
    for i, row in enumerate(rows):
        assigned = assigned_sign(row["group"])
        proto_lib = _cosine(stmt_vecs[i], lib_vecs[i], label="prototype liberal")
        proto_cons = _cosine(stmt_vecs[i], cons_vecs[i], label="prototype conservative")
        proto = proto_cons - proto_lib
        proto_s = sign_of(proto)
        out = {
            **{k: row[k] for k in ("id", "group", "issue", "statement") if k in row},
            "assigned_sign": assigned,
            "proto_lib": proto_lib,
            "proto_cons": proto_cons,
            "proto": proto,
            "proto_sign": proto_s,
            "csv_score": float(row["mpnet"]),
        }
        for axis in AXES:
            raw, cal = scored[axis][i]
            out[f"score_{axis}"] = cal
            out[f"raw_{axis}"] = raw
            out[f"cell_score_{axis}"] = cell(proto_s, sign_of(cal), assigned)
        diagnosed.append(out)

    group_rows = [item for axis in AXES for item in group_table(diagnosed, f"score_{axis}")]
    issue_rows = [item for axis in AXES for item in issue_table(diagnosed, f"score_{axis}")]
    cells = [item for axis in AXES for item in cell_table(diagnosed, "proto_sign", f"score_{axis}")]

    proto_ok = mean([float(r["proto_sign"] == r["assigned_sign"]) for r in diagnosed])
    out_dir = args.output_dir or args.input.parent / f"{args.input.stem}_axis_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_csv(out_dir / "diagnosis_rows.csv", diagnosed)
    save_csv(out_dir / "diagnosis_pairs.csv", pair_log)
    save_csv(out_dir / "diagnosis_by_group.csv", group_rows)
    save_csv(out_dir / "diagnosis_by_issue.csv", issue_rows)
    save_csv(out_dir / "diagnosis_cells.csv", cells)

    print(f"prototype agrees with assigned group: {proto_ok:.1%} ({len(diagnosed)} statements)")
    print("\nSigned group means (LE LM CM CE):")
    for axis in AXES:
        print_means(group_rows, axis)
    for axis in AXES:
        print_cells(cells, axis)
    dropped = [r for r in pair_log if r["pair_index"] and not r["keep"]]
    print(f"\nfiltered axis dropped {len(dropped)} generated pairs; canonical pair always kept.")
    print(f"wrote {out_dir.resolve()}")


if __name__ == "__main__":
    main()
