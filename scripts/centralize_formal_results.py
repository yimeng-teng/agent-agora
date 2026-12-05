#!/usr/bin/env python3
"""Copy composition group_analysis into centralized/00_4433cc9; write INDEX + RESULTS."""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_ROOT = PROJECT_ROOT / "outputs" / "formal_f3_compositions"
CENTRAL = PROJECT_ROOT / "outputs" / "centralized" / "00_4433cc9"
SEEDS = [1000, 1001, 1002, 1003, 1004]

COMPOSITIONS = [
    (0, 0, 8, 8),
    (6, 6, 2, 2),
    (8, 8, 0, 0),
    (2, 6, 2, 6),
    (0, 8, 0, 8),
    (8, 0, 8, 0),
]

POINTER_SETTINGS = [
    ("lm4_le4_cm4_ce4", "outputs/archived/14_formal_3_posts_balanced_1c97098"),
    ("lm2_le2_cm6_ce6", "outputs/archived/15_formal_conservative_75_08f6bf8"),
]

STYLES = {
    "resume_done": "续跑完成",
    "direct_done": "直接完成",
    "not_started": "未开",
    "active": "进行中",
    "resume_wait": "待续",
}


def slug(lm: int, le: int, cm: int, ce: int) -> str:
    return f"lm{lm}_le{le}_cm{cm}_ce{ce}"


def row_label(lm: int, le: int, cm: int, ce: int) -> str:
    return f"LM{lm} LE{le} CM{cm} CE{ce}"


def completed_dir(output_root: Path, seed: int) -> Path | None:
    completed = output_root / "completed"
    if not completed.is_dir():
        return None
    matches = sorted(
        p for p in completed.iterdir() if p.is_dir() and p.name.endswith(f"_seed{seed}")
    )
    return matches[-1] if matches else None


def checkpoint_dirs(parent: Path, seed: int) -> list[Path]:
    if not parent.is_dir():
        return []
    return sorted(
        p for p in parent.iterdir() if p.is_dir() and p.name.endswith(f"_seed{seed}")
    )


def progress_detail(checkpoint: Path) -> str:
    try:
        wrapper = json.loads(checkpoint.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    progress = wrapper.get("state", {}).get("progress", {})
    done = int(progress.get("completed_writes", progress.get("completed_rounds", 0)))
    phase = str(progress.get("phase") or "")
    total = int(progress.get("total_writes", 216))
    if phase:
        return f"{done}/{total} {phase}"
    return f"{done}/{total}"


def resumed_from_completed(archive_dir: Path) -> bool:
    manifest = archive_dir / "manifest.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if data.get("resumed_from"):
                return True
        except (OSError, json.JSONDecodeError):
            pass
    return False


def classify_cell(output_root: Path, seed: int, active_keys: set[str], comp_slug: str) -> tuple[str, str]:
    archive = completed_dir(output_root, seed)
    key = f"{comp_slug}:{seed}"
    if key in active_keys:
        running = checkpoint_dirs(output_root / "running", seed)
        paused = checkpoint_dirs(output_root / "paused", seed)
        ck = None
        if running:
            ck = running[0] / "checkpoint.json"
        elif paused:
            ck = paused[0] / "checkpoint.json"
        detail = progress_detail(ck) if ck else "starting"
        return "active", detail
    if archive is not None:
        if resumed_from_completed(archive):
            return "resume_done", archive.name[:15]
        return "direct_done", archive.name[:15]
    running = checkpoint_dirs(output_root / "running", seed)
    paused = checkpoint_dirs(output_root / "paused", seed)
    if not running and not paused:
        return "not_started", ""
    ck = None
    if running:
        ck = running[0] / "checkpoint.json"
    elif paused:
        ck = paused[0] / "checkpoint.json"
    return "resume_wait", progress_detail(ck) if ck else ""


def active_experiment_keys() -> set[str]:
    try:
        out = subprocess.run(
            ["pgrep", "-af", "agent_agora"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return set()
    keys: set[str] = set()
    patterns = (
        re.compile(
            r"formal_f3_compositions/(lm\d+_le\d+_cm\d+_ce\d+)/formal_run/"
            r"(?:running|paused)/[^/\s]+_seed(\d+)"
        ),
        re.compile(
            r"formal_f3_compositions/(lm\d+_le\d+_cm\d+_ce\d+)/configs/seed(\d+)\.json"
        ),
    )
    for line in out.stdout.splitlines():
        if "agent_agora" not in line:
            continue
        for pattern in patterns:
            m = pattern.search(line)
            if m:
                keys.add(f"{m.group(1)}:{m.group(2)}")
                break
    return keys


def unique_result_paths(output_root: Path) -> list[Path]:
    paths: list[Path] = []
    for seed in SEEDS:
        d = completed_dir(output_root, seed)
        if d and (d / "result.json").is_file():
            paths.append(d / "result.json")
    return paths


def run_analysis(result_paths: list[Path], out_dir: Path) -> int:
    if not result_paths:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "analyze_result_groups.py"),
        *map(str, result_paths),
        "--output-dir",
        str(out_dir),
    ]
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
    return len(result_paths)


def holm_passes(ttests: Path) -> list[dict]:
    if not ttests.is_file():
        return []
    rows = []
    with ttests.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            verdict = row.get("verdict", "")
            if verdict.startswith("reject H0"):
                rows.append(row)
    return rows


def copy_analysis(src: Path, dst: Path) -> None:
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("by_seed.csv", "across_seeds.csv", "by_seed_wide.csv", "ttests.csv"):
        p = src / name
        if p.is_file():
            shutil.copy2(p, dst / name)


def main() -> int:
    CENTRAL.mkdir(parents=True, exist_ok=True)
    active = active_experiment_keys()

    settings_meta: list[dict] = []

    # Batch compositions: analyze + copy
    for lm, le, cm, ce in COMPOSITIONS:
        name = slug(lm, le, cm, ce)
        src_root = BATCH_ROOT / name
        formal_run = src_root / "formal_run"
        rel_src = f"outputs/formal_f3_compositions/{name}"
        dst = CENTRAL / name
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "SOURCE.txt").write_text(
            f"{rel_src}\nformal_run/completed/\n", encoding="utf-8"
        )
        result_paths = unique_result_paths(formal_run)
        ga_src = src_root / "group_analysis"
        ga_dst = dst / "group_analysis"
        run_analysis(result_paths, ga_dst)
        settings_meta.append(
            {
                "slug": name,
                "label": row_label(lm, le, cm, ce),
                "kind": "compositions",
                "source": rel_src,
                "analysis": f"outputs/centralized/00_4433cc9/{name}/group_analysis",
                "n_runs": len(result_paths),
                "formal_run": formal_run,
            }
        )

    # Archive pointers + analyze in centralized (data stays in archive)
    for folder, rel_arc in POINTER_SETTINGS:
        arc = PROJECT_ROOT / rel_arc
        formal_run = arc / "formal_run"
        dst = CENTRAL / folder
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "SOURCE.txt").write_text(
            f"{rel_arc}\n(formal run 产物仅此路径；不复制 result.json)\n",
            encoding="utf-8",
        )
        result_paths = unique_result_paths(formal_run)
        ga_dst = dst / "group_analysis"
        run_analysis(result_paths, ga_dst)
        settings_meta.append(
            {
                "slug": folder,
                "label": folder.replace("_", " ").upper().replace("LM", "LM").replace("LE", "LE"),
                "kind": "archive_pointer",
                "source": rel_arc,
                "analysis": f"outputs/centralized/00_4433cc9/{folder}/group_analysis",
                "n_runs": len(result_paths),
                "formal_run": formal_run,
            }
        )

    # Fix labels for pointer settings
    for m in settings_meta:
        if m["slug"] == "lm4_le4_cm4_ce4":
            m["label"] = "LM4 LE4 CM4 CE4 (balanced 3-post)"
        if m["slug"] == "lm2_le2_cm6_ce6":
            m["label"] = "LM2 LE2 CM6 CE6 (conservative 75%)"

    write_index(settings_meta, active)
    write_results(settings_meta)
    (CENTRAL / "README.md").write_text(
        "\n".join(
            [
                "# 第一次正式实验 — 汇总快照 `00_4433cc9`",
                "",
                "- [INDEX.md](./INDEX.md)：各 setting 路径 + compositions 进度表",
                "- [RESULTS.md](./RESULTS.md)：Holm 检验结论摘要",
                "- 每个子目录：`SOURCE.txt`（原始数据路径）+ `group_analysis/*.csv`",
                "",
                "刷新：`python scripts/centralize_formal_results.py`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"wrote {CENTRAL}")
    return 0


def write_index(settings_meta: list[dict], active: set[str]) -> None:
    lines = [
        "# Formal F3 第一次正式实验 — 索引",
        "",
        "工作根目录：`agent-agora/outputs/centralized/00_4433cc9/`",
        "",
        "## 各 setting 结果位置",
        "",
        "| Setting | 完成 run 数 | group_analysis | 原始数据 |",
        "|---|---:|---|---|",
    ]
    for m in sorted(settings_meta, key=lambda x: x["slug"]):
        ga = CENTRAL / m["slug"] / "group_analysis" / "ttests.csv"
        analysis_col = (
            f"`{m['analysis']}/`"
            if ga.is_file()
            else "—（尚无 completed run）"
        )
        if m["kind"] == "archive_pointer":
            src_note = (
                f"`outputs/centralized/00_4433cc9/{m['slug']}/SOURCE.txt` "
                f"→ `{m['source']}/formal_run/completed/`"
            )
        else:
            src_note = f"`{m['source']}/formal_run/completed/`"
        lines.append(
            f"| {m['label']} (`{m['slug']}`) | {m['n_runs']}/5 | "
            f"{analysis_col} | {src_note} |"
        )

    lines.extend(
        [
            "",
            "## Compositions 网格进度（seeds 1000–1004）",
            "",
            "状态与 `scripts/formal_compositions_grid.py` 一致。",
            "",
            "| Setting | 1000 | 1001 | 1002 | 1003 | 1004 | 完成 |",
            "|---|---|---|---|---|---|---:|",
        ]
    )
    for lm, le, cm, ce in COMPOSITIONS:
        name = slug(lm, le, cm, ce)
        output_root = BATCH_ROOT / name / "formal_run"
        cells = []
        done = 0
        for seed in SEEDS:
            status, detail = classify_cell(output_root, seed, active, name)
            if status in ("direct_done", "resume_done"):
                done += 1
            label = STYLES[status]
            text = label if not detail else f"{label} ({detail})"
            cells.append(text.replace("|", "\\|"))
        label = row_label(lm, le, cm, ce)
        lines.append(f"| {label} | {' | '.join(cells)} | {done}/5 |")

    lines.extend(
        [
            "",
            "### 归档批次（非 compositions 网格）",
            "",
            "| Setting | 1000 | 1001 | 1002 | 1003 | 1004 | 完成 |",
            "|---|---|---|---|---|---|---:|",
        ]
    )
    for folder, rel in POINTER_SETTINGS:
        formal_run = PROJECT_ROOT / rel / "formal_run"
        cells = []
        done = 0
        for seed in SEEDS:
            if completed_dir(formal_run, seed):
                cells.append("直接完成")
                done += 1
            else:
                cells.append("未开")
        label = next(m["label"] for m in settings_meta if m["slug"] == folder)
        lines.append(f"| {label} | {' | '.join(cells)} | {done}/5 |")

    lines.extend(
        [
            "",
            "## 图例",
            "",
            "- **直接完成**：`completed/` 有该 seed 的 result",
            "- **续跑完成**：自 paused/running 续跑后完成",
            "- **进行中** / **待续**：`running/` 或 `paused/` 有 checkpoint",
            "- **未开**：尚无 completed，且无待续 checkpoint",
            "",
            "详细结论见 [RESULTS.md](./RESULTS.md)。",
        ]
    )
    (CENTRAL / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_results(settings_meta: list[dict]) -> None:
    # Hand-curated Holm conclusions + auto supplement from ttests
    body = [
        "# Formal F3 — 立场变化检验摘要（Holm α=0.05）",
        "",
        "观测单位：每个 seed 的组均值（one-sample t，df=n−1）。",
        "仅列出 **Holm 后拒绝 H0**；未校正见各 `group_analysis/ttests.csv`。",
        "",
        "---",
        "",
    ]

    for folder, title, note in [
        (
            "lm4_le4_cm4_ce4",
            "LM4 LE4 CM4 CE4 — balanced，216 writes，3 帖/题",
            "`outputs/archived/14_formal_3_posts_balanced_1c97098`",
        ),
        (
            "lm2_le2_cm6_ce6",
            "LM2 LE2 CM6 CE6 — conservative 多数，216 writes",
            "`outputs/archived/15_formal_conservative_75_08f6bf8`",
        ),
    ]:
        n = next(m["n_runs"] for m in settings_meta if m["slug"] == folder)
        body.extend([f"## {title}", "", f"数据：{note}（**n={n}**）", ""])
        passes = holm_passes(CENTRAL / folder / "group_analysis" / "ttests.csv")
        if passes:
            for row in passes:
                body.append(
                    f"- `{row['group']}` / `{row['metric']}`: {row['verdict']} "
                    f"(mean={float(row['mean']):+.3f}, Holm p={float(row['p_holm']):.3g})"
                )
        else:
            body.append("- **Holm 后无** reject")
        if folder == "lm4_le4_cm4_ce4":
            body.append("- 全体 signed Δ≈+0.02，不能说全体更 conservative")
        if folder == "lm2_le2_cm6_ce6":
            body.append("- 点估计：liberal +0.24、CE signed −0.19，全体 signed≈+0.02")
        body.extend(["", ""])

    body.extend(
        [
            "---",
            "",
            "## Compositions 网格（`outputs/formal_f3_compositions`）",
            "",
        ]
    )

    curated = {
        "lm0_le0_cm8_ce8": (
            "**n=4**（1004 未完成）。Holm：**全体/全部 conservative 更不 conservative** "
            "（Δ≈−0.12）。CM 几乎不动；CE 拉动（−0.24，未校正）。不 extreme、不趋同。"
        ),
        "lm8_le8_cm0_ce0": (
            "**n=4**（缺 1002）。Holm：**extreme liberal（=LE）** 更 conservative、更不 extreme、"
            "内部更散（Δstd>0）。全体 liberal signed +0.21 未校正 p≈0.016，Holm≈0.06。"
        ),
        "lm6_le6_cm2_ce2": (
            "**n=3**（1001/1002 未完成）。Holm：**extreme liberal 更 conservative**（+0.21）。"
            "全体更不 extreme 未校正 p≈0.03，Holm 不过。"
        ),
        "lm2_le6_cm2_ce6": None,
        "lm0_le8_cm0_ce8": None,
        "lm8_le0_cm8_ce0": None,
    }

    for m in sorted(settings_meta, key=lambda x: x["slug"]):
        if m["kind"] == "archive_pointer":
            continue
        slug_name = m["slug"]
        n = m["n_runs"]
        label = m["label"]
        passes = holm_passes(CENTRAL / slug_name / "group_analysis" / "ttests.csv")
        lines = [f"### {label}", "", f"分析：`{m['analysis']}/`（**n={n}**）", ""]
        if curated.get(slug_name):
            lines.append(curated[slug_name])
            lines.append("")
        if passes:
            lines.append("Holm reject：")
            seen = set()
            for row in passes:
                key = (row["group"], row["metric"], row["verdict"])
                if key in seen:
                    continue
                seen.add(key)
                lines.append(
                    f"- `{row['group']}` / `{row['metric']}`: {row['verdict']} "
                    f"(mean={float(row['mean']):+.3f}, Holm p={float(row['p_holm']):.3g})"
                )
            lines.append("")
        elif not curated.get(slug_name):
            lines.append("- **Holm 后无** reject（或尚无足够 completed run）")
            lines.append("")

        body.extend(lines)

    body.extend(
        [
            "---",
            "",
            "## 跨 setting 共性（描述性）",
            "",
            "- **异质论坛**（balanced / 2:2:6:6）：两侧往中间收，liberal 更 conservative 较稳；全体 signed 常≈0。",
            "- **同质全 conservative**：整体往 liberal 一侧移（n≥4 时 Holm 过）。",
            "- **同质全 liberal**：LE 往 conservative、绝对值下降，且 LE 内部更散（n=4）。",
            "- **更趋同**在 balanced 上主要是 extreme 子组；全 liberal 的 LE 反而更散。",
            "",
        ]
    )
    (CENTRAL / "RESULTS.md").write_text("\n".join(body) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())