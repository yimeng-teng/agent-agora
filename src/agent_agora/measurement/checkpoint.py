from __future__ import annotations

import csv
import io
from collections.abc import Callable, Sequence
from pathlib import Path

from ..atomic import write_text_atomic


def load_ordered_csv_prefix(
    path: Path | None,
    expected: Sequence[tuple[str, str]],
    *,
    accept: Callable[[dict, str, str], bool],
) -> list[dict]:
    """Load the complete, correctly ordered prefix of a checkpoint CSV."""
    if path is None or not path.exists():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
        loaded = list(csv.DictReader(io.StringIO(raw, newline=""), strict=True))
    except (OSError, csv.Error):
        return []
    if raw and not raw.endswith(("\n", "\r")):
        loaded = loaded[:-1]

    valid: list[dict] = []
    for index, row in enumerate(loaded):
        if index >= len(expected):
            break
        agent_id, issue = expected[index]
        if not accept(row, agent_id, issue):
            break
        valid.append(row)
    return valid


def write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(path, buffer.getvalue())
