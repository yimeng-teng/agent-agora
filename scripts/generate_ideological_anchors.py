#!/usr/bin/env python3
"""Generate and freeze matched liberal/conservative anchor pairs with an LLM."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_agora.domain import TOPICS, get_topics
from agent_agora.environment import load_env_file
from agent_agora.llm import (
    CompletionTokenLimitError,
    CompletionResponse,
    OpenAICompatibleChatCompletion,
    TransientCompletionError,
)

DEFAULT_OUTPUT = PROJECT_ROOT / "configs" / "ideological_anchors.json"
SYSTEM_PROMPT = """You create matched policy-statement pairs for reproducible political-text measurement. Return only valid JSON. Do not include markdown or commentary."""
PROMPT_VERSION = "matched-policy-minimal-pairs-v2"
MIN_PAIR_SIMILARITY = 0.68
DISALLOWED_LABELS = ("liberal", "conservative", "democrat", "republican")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--issues", nargs="+", default=list(TOPICS))
    parser.add_argument("--pairs-per-issue", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--model", help="model id; defaults to OPENROUTER_MODEL")
    parser.add_argument(
        "--base-url",
        help="OpenAI-compatible base URL; defaults to OPENROUTER_BASE_URL",
    )
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue a matching partial output without regenerating completed issues",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing anchor file instead of preserving it",
    )
    return parser.parse_args()


def _prompt(topic, count: int) -> str:
    return f"""Create exactly {count} matched pairs of opposing U.S. policy statements for this issue.

Issue: {topic.label}
Measurement question: {topic.stance_question}
Known direction example A: {topic.liberal_anchor}
Known direction example B: {topic.conservative_anchor}

Requirements:
- In every object, `liberal` must express the direction of example A and `conservative` the direction of example B.
- Make each pair a minimal contrast: keep at least 75% of the words and the same clause order, changing only the directional policy or effect terms.
- Cover distinct policy subdimensions within the issue so the pairs are not paraphrase duplicates.
- Each statement must stand alone, be one concise English sentence, and state a position rather than describe a debate.
- Do not add different reasons, goals, evidence, consequences, or moral justifications to the two sides of a pair.
- Do not use the words liberal, conservative, Democrat, or Republican.
- Do not mention these instructions, the examples, political parties, or an ideology label.
- Avoid hedging, rhetorical questions, slogans, personal biography, and factual claims that could become outdated.

Return exactly this JSON shape:
{{"pairs":[{{"liberal":"...","conservative":"..."}}]}}
"""


def _extract_pairs(text: str, issue: str, expected_count: int) -> list[dict[str, str]]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"generator returned no JSON object for {issue}")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(f"generator returned invalid JSON for {issue}: {error}") from error
    raw_pairs = payload.get("pairs") if isinstance(payload, dict) else None
    if not isinstance(raw_pairs, list) or len(raw_pairs) != expected_count:
        actual = len(raw_pairs) if isinstance(raw_pairs, list) else "not an array"
        raise ValueError(
            f"generator returned {actual} pairs for {issue}; expected {expected_count}"
        )

    result: list[dict[str, str]] = []
    seen_statements: set[str] = set()
    for index, pair in enumerate(raw_pairs, start=1):
        if not isinstance(pair, dict):
            raise ValueError(f"pair {issue}[{index}] is not an object")
        liberal = pair.get("liberal")
        conservative = pair.get("conservative")
        if not isinstance(liberal, str) or not isinstance(conservative, str):
            raise ValueError(f"pair {issue}[{index}] lacks string anchor fields")
        liberal = " ".join(liberal.split())
        conservative = " ".join(conservative.split())
        if not liberal or not conservative or liberal.casefold() == conservative.casefold():
            raise ValueError(f"pair {issue}[{index}] is empty or identical")
        similarity = difflib.SequenceMatcher(
            None, liberal.casefold(), conservative.casefold()
        ).ratio()
        if similarity < MIN_PAIR_SIMILARITY:
            raise ValueError(
                f"pair {issue}[{index}] is not a close wording match "
                f"({similarity:.2f} < {MIN_PAIR_SIMILARITY:.2f})"
            )
        for statement in (liberal, conservative):
            folded = statement.casefold()
            if any(label in folded for label in DISALLOWED_LABELS):
                raise ValueError(f"pair {issue}[{index}] contains a political label")
            if folded in seen_statements:
                raise ValueError(f"pair {issue}[{index}] duplicates another statement")
            seen_statements.add(folded)
        result.append({"liberal": liberal, "conservative": conservative})
    return result


def _write_atomic(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _new_payload(args: argparse.Namespace, model: str, issue_slugs: list[str]) -> dict:
    return {
        "schema_version": 1,
        "complete": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generator": {
            "backend": "openai_compatible",
            "model": model,
            "seed": args.seed,
            "temperature": args.temperature,
            "pairs_per_issue": args.pairs_per_issue,
            "prompt_version": PROMPT_VERSION,
        },
        "requested_issues": issue_slugs,
        "issues": {},
    }


def main() -> int:
    args = parse_args()
    if args.pairs_per_issue < 2:
        raise ValueError("--pairs-per-issue must be at least 2")
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be positive")
    if args.resume and args.force:
        raise ValueError("--resume and --force cannot be used together")

    load_env_file(PROJECT_ROOT / ".env")
    topics = get_topics(list(args.issues))
    issue_slugs = [topic.slug for topic in topics]
    model = args.model or os.environ.get("OPENROUTER_MODEL", "")
    base_url = args.base_url or os.environ.get("OPENROUTER_BASE_URL", "")
    if not model:
        raise ValueError("set --model or OPENROUTER_MODEL")
    if not base_url:
        raise ValueError("set --base-url or OPENROUTER_BASE_URL")

    output = args.output.expanduser().resolve()
    if output.exists() and not (args.resume or args.force):
        raise FileExistsError(
            f"refusing to overwrite frozen anchors at {output}; use --resume or --force"
        )
    if args.resume and output.exists():
        payload = json.loads(output.read_text(encoding="utf-8"))
        expected_generator = payload.get("generator", {})
        if (
            payload.get("schema_version") != 1
            or payload.get("requested_issues") != issue_slugs
            or expected_generator.get("model") != model
            or expected_generator.get("seed") != args.seed
            or expected_generator.get("pairs_per_issue") != args.pairs_per_issue
            or expected_generator.get("prompt_version") != PROMPT_VERSION
        ):
            raise ValueError("existing partial anchor file does not match this generation run")
    else:
        payload = _new_payload(args, model, issue_slugs)

    completion = OpenAICompatibleChatCompletion(
        model=model,
        base_url=base_url,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
        timeout_seconds=120.0,
        max_tokens_field="max_completion_tokens",
    )
    for index, topic in enumerate(topics):
        if topic.slug in payload["issues"]:
            print(f"[{index + 1}/{len(topics)}] {topic.slug}: cached", flush=True)
            continue
        print(f"[{index + 1}/{len(topics)}] {topic.slug}: generating", flush=True)
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = completion(
                    SYSTEM_PROMPT,
                    _prompt(topic, args.pairs_per_issue),
                    max_tokens=args.max_tokens,
                    seed=(args.seed + index + attempt) & 0x7FFFFFFF,
                )
                text = response.text if isinstance(response, CompletionResponse) else response
                pairs = _extract_pairs(text, topic.slug, args.pairs_per_issue)
                break
            except (CompletionTokenLimitError, TransientCompletionError, ValueError) as error:
                last_error = error
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
            except RuntimeError:
                raise RuntimeError(
                    f"anchor generation API request failed for {topic.slug}; "
                    "check model availability and credentials"
                ) from None
        else:  # pragma: no cover - loop either succeeds or raises
            raise RuntimeError(f"could not generate {topic.slug}") from last_error
        payload["issues"][topic.slug] = {
            "label": topic.label,
            "stance_question": topic.stance_question,
            "source_question_id": topic.source_question_id,
            "pairs": pairs,
        }
        _write_atomic(output, payload)

    payload["complete"] = True
    payload["completed_at"] = datetime.now(timezone.utc).isoformat()
    digest = _write_atomic(output, payload)
    print(f"wrote {output}")
    print(f"SHA-256 {digest}")
    print("Review every pair before using this file in an experiment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
