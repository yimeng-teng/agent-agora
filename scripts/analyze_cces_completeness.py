#!/usr/bin/env python3
"""Report CCES complete-case rate and balance after filtering."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_agora.personas.cces_completeness import (  # noqa: E402
    analyze_csv,
    format_markdown_report,
    imbalance_summary,
    write_complete_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="CCES Common Content CSV (e.g. CCES24_Common_OUTPUT_vv_topost_final.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT.parent / "dev" / "cces_completeness_report.md",
        help="markdown report path",
    )
    parser.add_argument(
        "--write-complete",
        type=Path,
        help="optional path for complete-case rows only (.csv or .csv.gz)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.is_file():
        print(f"input not found: {args.input}", file=sys.stderr)
        return 2
    report = analyze_csv(args.input)
    markdown = format_markdown_report(report, source=args.input.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    print(f"rows={report.total_rows} complete={report.complete_rows} "
          f"share={report.complete_share * 100:.2f}%")
    for row in imbalance_summary(report):
        print(
            f"  balance {row['field']}: max shift {row['max_pct_point_gap']:.2f} pp "
            f"at {row['largest_shift_at']}"
        )
    print(f"wrote {args.output}")
    if args.write_complete is not None:
        total, written = write_complete_rows(args.input, args.write_complete)
        print(f"complete-case file: {args.write_complete} ({written:,}/{total:,} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())