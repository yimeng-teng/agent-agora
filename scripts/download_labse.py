#!/usr/bin/env python3
"""Download and verify the pinned sentence-embedding model used by Agent Agora."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


MODEL_ID = "sentence-transformers/all-mpnet-base-v2"
MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "models" / "sentence-transformers"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the pinned MPNet snapshot and run a small embedding check."
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"model cache directory (default: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="verify an existing cache without making any network requests",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="device for the verification encode (default: cuda)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(
            "Missing optional dependencies. From agent-agora/, run: "
            "pip install -e '.[labse]'",
            file=sys.stderr,
        )
        return 2

    cache_dir = args.cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    action = "Checking" if args.local_files_only else "Downloading"
    print(f"{action} {MODEL_ID}@{MODEL_REVISION}")
    print(f"Cache: {cache_dir}")

    model = SentenceTransformer(
        MODEL_ID,
        device=args.device,
        cache_folder=str(cache_dir),
        revision=MODEL_REVISION,
        local_files_only=args.local_files_only,
    )
    embedding = model.encode(
        ["Agent Agora MPNet download verification."],
        show_progress_bar=False,
    )
    shape = tuple(embedding.shape)
    if shape != (1, 768):
        raise RuntimeError(f"unexpected MPNet embedding shape: {shape!r}")
    print("Verified MPNet embedding shape: (1, 768)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
