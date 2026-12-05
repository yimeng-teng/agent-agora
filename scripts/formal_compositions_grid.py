#!/usr/bin/env python3
"""Small status grid for formal_f3_compositions batch runs.

  cd agent-agora
  python scripts/formal_compositions_grid.py --port 8765
  # http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_ROOT = PROJECT_ROOT / "outputs" / "formal_f3_compositions"
DEFAULT_SOUND = Path(
    "/home/ym/Music/notification/short/universfield-new-notification-09-352705.mp3"
)
SEEDS = [1000, 1001, 1002, 1003, 1004]
COMPOSITIONS = [
    (0, 0, 8, 8),
    (6, 6, 2, 2),
    (8, 8, 0, 0),
    (2, 6, 2, 6),
    (0, 8, 0, 8),
    (8, 0, 8, 0),
]

# status_key -> (label, bg, fg)
STYLES: dict[str, tuple[str, str, str]] = {
    "resume_done": ("续跑完成", "#1b5e20", "#e8f5e9"),
    "direct_done": ("直接完成", "#0d47a1", "#e3f2fd"),
    "not_started": ("未开", "#616161", "#f5f5f5"),
    "active": ("进行中", "#e65100", "#fff3e0"),
    "resume_wait": ("待续", "#f57f17", "#fffde7"),
}


@dataclass(frozen=True, slots=True)
class Cell:
    status: str
    detail: str


def slug(lm: int, le: int, cm: int, ce: int) -> str:
    return f"lm{lm}_le{le}_cm{cm}_ce{ce}"


def row_label(lm: int, le: int, cm: int, ce: int) -> str:
    return f"LM{lm} LE{le} CM{cm} CE{ce}"


def active_experiment_keys() -> set[str]:
    """Keys 'slug:seed' for running agent_agora processes in this batch."""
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


def checkpoint_dirs(parent: Path, seed: int) -> list[Path]:
    if not parent.is_dir():
        return []
    return sorted(
        p
        for p in parent.iterdir()
        if p.is_dir() and p.name.endswith(f"_seed{seed}")
    )


def completed_dir(output_root: Path, seed: int) -> Path | None:
    completed = output_root / "completed"
    if not completed.is_dir():
        return None
    matches = sorted(
        p for p in completed.iterdir() if p.is_dir() and p.name.endswith(f"_seed{seed}")
    )
    return matches[-1] if matches else None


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


def in_resume_scope(output_root: Path, seed: int, archive: Path | None) -> bool:
    """Same cells as `run_formal_compositions.sh --resume-only` would touch."""
    if checkpoint_dirs(output_root / "running", seed):
        return True
    if checkpoint_dirs(output_root / "paused", seed):
        return True
    if archive is not None and resumed_from_completed(archive):
        return True
    return False


def classify_cell(
    output_root: Path,
    seed: int,
    *,
    active: set[str],
    comp_slug: str,
) -> Cell:
    archive = completed_dir(output_root, seed)
    key = f"{comp_slug}:{seed}"

    if key in active:
        running = checkpoint_dirs(output_root / "running", seed)
        paused = checkpoint_dirs(output_root / "paused", seed)
        ck_path = None
        if running:
            ck_path = running[0] / "checkpoint.json"
        elif paused:
            ck_path = paused[0] / "checkpoint.json"
        detail = progress_detail(ck_path) if ck_path else "starting"
        return Cell("active", detail)

    if archive is not None:
        if resumed_from_completed(archive):
            return Cell("resume_done", archive.name[:15])
        return Cell("direct_done", archive.name[:15])

    resume_scope = in_resume_scope(output_root, seed, None)
    running = checkpoint_dirs(output_root / "running", seed)
    paused = checkpoint_dirs(output_root / "paused", seed)

    if not resume_scope:
        return Cell("not_started", "")

    ck_path = None
    if running:
        ck_path = running[0] / "checkpoint.json"
    elif paused:
        ck_path = paused[0] / "checkpoint.json"
    detail = progress_detail(ck_path) if ck_path else ""
    return Cell("resume_wait", detail)


def build_grid() -> dict[str, Any]:
    active = active_experiment_keys()
    rows: list[dict[str, Any]] = []
    for lm, le, cm, ce in COMPOSITIONS:
        name = slug(lm, le, cm, ce)
        output_root = BATCH_ROOT / name / "formal_run"
        cells: dict[str, Any] = {}
        for seed in SEEDS:
            cell = classify_cell(output_root, seed, active=active, comp_slug=name)
            label, bg, fg = STYLES[cell.status]
            cells[str(seed)] = {
                "status": cell.status,
                "label": label,
                "detail": cell.detail,
                "bg": bg,
                "fg": fg,
            }
        rows.append({"slug": name, "label": row_label(lm, le, cm, ce), "cells": cells})
    legend = [
        {"status": k, "label": STYLES[k][0], "bg": STYLES[k][1], "fg": STYLES[k][2]}
        for k in ("resume_done", "direct_done", "active", "resume_wait", "not_started")
    ]
    return {"seeds": SEEDS, "rows": rows, "legend": legend}


HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>F3 compositions</title>
  <style>
    :root { font-family: system-ui, sans-serif; font-size: 14px; }
    body { margin: 1rem 1.25rem; background: #fafafa; }
    h1 { font-size: 1.1rem; margin: 0 0 0.5rem; }
  .meta { color: #666; margin-bottom: 0.75rem; font-size: 0.85rem; }
    table { border-collapse: collapse; background: #fff; box-shadow: 0 1px 3px #0002; }
    th, td { border: 1px solid #ddd; padding: 0.35rem 0.5rem; text-align: center; min-width: 4.5rem; }
    th { background: #eee; font-weight: 600; }
    th.row-hdr { text-align: left; min-width: 8rem; }
    td.setting { text-align: left; font-weight: 500; white-space: nowrap; }
    .cell { border-radius: 3px; line-height: 1.25; }
    .lbl { font-weight: 600; font-size: 0.8rem; }
    .det { font-size: 0.7rem; opacity: 0.9; margin-top: 2px; }
    .legend { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.75rem 0 1rem; }
    .chip { padding: 0.2rem 0.45rem; border-radius: 4px; font-size: 0.75rem; font-weight: 600; border: 1px solid #ccc; }
  </style>
</head>
<body>
  <h1>Formal F3 compositions</h1>
  <div class="meta">Auto-refresh 3s · 完成一格会响提示音（先点一下页面以允许播放）· <span id="ts"></span></div>
  <div class="legend" id="legend"></div>
  <table>
    <thead><tr><th class="row-hdr">Setting</th></tr></thead>
    <tbody id="body"></tbody>
  </table>
<script>
const DONE = new Set(['resume_done', 'direct_done']);
const prevStatus = new Map();
const notify = new Audio('/api/notify-sound');
notify.preload = 'auto';

function playNotify() {
  const clip = notify.cloneNode();
  clip.play().catch(() => {});
}

function checkNewlyCompleted(data) {
  let n = 0;
  for (const row of data.rows) {
    for (const s of data.seeds) {
      const key = row.slug + ':' + s;
      const status = row.cells[String(s)].status;
      const was = prevStatus.get(key);
      if (DONE.has(status) && was !== undefined && !DONE.has(was)) {
        playNotify();
        n += 1;
      }
      prevStatus.set(key, status);
    }
  }
  return n;
}

async function load() {
  const r = await fetch('/api/status');
  const data = await r.json();
  checkNewlyCompleted(data);
  document.getElementById('ts').textContent = new Date().toLocaleString();
  const leg = document.getElementById('legend');
  leg.innerHTML = data.legend.map(x =>
    `<span class="chip" style="background:${x.fg};color:${x.bg}">${x.label}</span>`
  ).join('');
  const headRow = document.querySelector('thead tr');
  while (headRow.children.length > 1) headRow.removeChild(headRow.lastChild);
  data.seeds.forEach(s => {
    const th = document.createElement('th');
    th.textContent = s;
    headRow.appendChild(th);
  });
  const tb = document.getElementById('body');
  tb.innerHTML = '';
  data.rows.forEach(row => {
    const tr = document.createElement('tr');
    const td0 = document.createElement('td');
    td0.className = 'setting';
    td0.textContent = row.label;
    tr.appendChild(td0);
    data.seeds.forEach(s => {
      const c = row.cells[String(s)];
      const td = document.createElement('td');
      const div = document.createElement('div');
      div.className = 'cell';
      div.style.background = c.fg;
      div.style.color = c.bg;
      div.innerHTML = `<div class="lbl">${c.label}</div>` +
        (c.detail ? `<div class="det">${c.detail}</div>` : '');
      td.appendChild(div);
      tr.appendChild(td);
    });
    tb.appendChild(tr);
  });
}
function unlockAudio() {
  notify.play().then(() => { notify.pause(); notify.currentTime = 0; }).catch(() => {});
  document.body.removeEventListener('click', unlockAudio);
}
document.body.addEventListener('click', unlockAudio, { once: true });

load();
setInterval(load, 3000);
</script>
</body>
</html>
"""


def make_handler(sound_path: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/status":
                body = json.dumps(build_grid(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/notify-sound":
                path = type(self).notify_sound_path
                if not path.is_file():
                    self.send_error(404, "sound file not found")
                    return
                data = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

        def log_message(self, format: str, *args: Any) -> None:
            return

    Handler.notify_sound_path = sound_path
    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--sound",
        type=Path,
        default=DEFAULT_SOUND,
        help="MP3 played when a cell newly reaches completed",
    )
    args = parser.parse_args()
    if not BATCH_ROOT.is_dir():
        print(f"missing {BATCH_ROOT}", file=sys.stderr)
        return 1
    sound_path = args.sound.expanduser().resolve()
    if not sound_path.is_file():
        print(f"warning: notify sound missing: {sound_path}", file=sys.stderr)
    Handler = make_handler(sound_path)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"http://{args.host}:{args.port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())