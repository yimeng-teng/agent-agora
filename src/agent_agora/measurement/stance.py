from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from ..domain import DiscussionTopic, OpinionOutcome


class SentenceEmbedder(Protocol):
    """Small subset of the sentence-transformers interface used by the scorer."""

    def encode(self, sentences: list[str], **kwargs: Any) -> Any: ...


class EmbeddedScorePlaceholder:
    """Deterministic scorer retained for offline simulations and unit tests."""

    name = "embedded_score_placeholder"
    requires_generated_statement = False
    _score_pattern = re.compile(r"\[stance=(-?\d+(?:\.\d+)?)\]")

    def score(self, text: str, issue: str) -> float:
        match = self._score_pattern.search(text)
        if not match:
            raise ValueError("the deterministic response does not contain a stance score")
        return max(-1.0, min(1.0, float(match.group(1))))

    def score_many(self, items: Sequence[tuple[str, str]]) -> list[float]:
        return [self.score(text, issue) for text, issue in items]


class MpnetStanceScorer:
    """Project statements onto issue-specific liberal-to-conservative axes.

    For each issue, the axis is the mean of the paired policy differences
    ``embedding(conservative) - embedding(liberal)``. The raw score is the
    statement's cosine similarity with that axis, following Chen, Mizuno, and
    Doi (2024). Because that cosine is not centered at a political midpoint,
    each issue is then affinely calibrated so the mean liberal-anchor
    projection maps to ``-1`` and the mean conservative-anchor projection
    maps to ``+1``. ``score`` / ``score_many`` return the clipped calibrated
    value. Negative values are liberal and positive values conservative.

    The sentence-transformers model is loaded lazily so importing Agent Agora
    never downloads model weights. Tests and callers may inject any object
    implementing :class:`SentenceEmbedder`.
    """

    DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"
    DEFAULT_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
    requires_generated_statement = True

    def __init__(
        self,
        anchor_pairs: Mapping[str, Sequence[tuple[str, str]]],
        *,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        cache_folder: str | None = None,
        revision: str | None = DEFAULT_REVISION,
        local_files_only: bool = False,
        embedder: SentenceEmbedder | None = None,
        anchor_source: str | None = None,
        anchor_sha256: str | None = None,
    ):
        if not anchor_pairs:
            raise ValueError("at least one issue axis is required")
        normalized: dict[str, tuple[tuple[str, str], ...]] = {}
        for issue, pairs in anchor_pairs.items():
            clean_pairs = tuple(
                (liberal.strip(), conservative.strip())
                for liberal, conservative in pairs
            )
            if not clean_pairs:
                raise ValueError(f"issue {issue!r} must have at least one anchor pair")
            if any(
                not liberal or not conservative
                for liberal, conservative in clean_pairs
            ):
                raise ValueError(f"issue {issue!r} contains an empty policy anchor")
            normalized[issue] = clean_pairs
        self.anchor_pairs = normalized
        self.model_name = model_name
        self.device = device
        self.cache_folder = cache_folder
        self.revision = revision
        self.local_files_only = local_files_only
        self.anchor_source = anchor_source
        self.anchor_sha256 = anchor_sha256
        self._embedder = embedder
        self._axes: dict[str, list[float]] | None = None
        self._calibration: dict[str, tuple[float, float]] | None = None
        anchor_label = f":anchors={anchor_sha256[:12]}" if anchor_sha256 else ""
        self.name = f"mpnet_cosine:{model_name}{anchor_label}"

    @classmethod
    def from_topics(
        cls,
        topics: Sequence[DiscussionTopic],
        **kwargs: Any,
    ) -> "MpnetStanceScorer":
        return cls(
            {
                topic.slug: [(topic.liberal_anchor, topic.conservative_anchor)]
                for topic in topics
            },
            **kwargs,
        )

    @classmethod
    def from_anchor_file(
        cls,
        path: str | Path,
        topics: Sequence[DiscussionTopic],
        *,
        expected_sha256: str | None = None,
        **kwargs: Any,
    ) -> "MpnetStanceScorer":
        anchor_pairs, digest = load_anchor_pairs(path, [topic.slug for topic in topics])
        if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
            raise ValueError(
                f"anchor file SHA-256 mismatch: expected {expected_sha256}, got {digest}"
            )
        return cls(
            anchor_pairs,
            anchor_source=str(Path(path).expanduser().resolve()),
            anchor_sha256=digest,
            **kwargs,
        )

    def score(self, text: str, issue: str) -> float:
        return self.score_many([(text, issue)])[0]

    def score_many(self, items: Sequence[tuple[str, str]]) -> list[float]:
        return [calibrated for _, calibrated in self.score_many_with_raw(items)]

    def score_many_with_raw(
        self, items: Sequence[tuple[str, str]]
    ) -> list[tuple[float, float]]:
        if not items:
            return []
        unknown = sorted({issue for _, issue in items if issue not in self.anchor_pairs})
        if unknown:
            raise ValueError(f"no ideological axis for issue(s): {', '.join(unknown)}")
        axes = self._ensure_axes()
        vectors = self._encode([text for text, _ in items])
        return [
            self._pair_from_raw(
                _cosine(vector, axes[issue], label=f"statement for {issue}"),
                issue,
            )
            for vector, (_, issue) in zip(vectors, items)
        ]

    def calibrate_raw(self, raw: float, issue: str) -> float:
        if issue not in self.anchor_pairs:
            raise ValueError(f"no ideological axis for issue(s): {issue}")
        self._ensure_axes()
        return self._apply_calibration(raw, issue)

    def score_anchors(self) -> list[dict[str, Any]]:
        items: list[tuple[str, str, str, int]] = []
        for issue, pairs in self.anchor_pairs.items():
            for index, (liberal, conservative) in enumerate(pairs, start=1):
                items.append((liberal, issue, "liberal", index))
                items.append((conservative, issue, "conservative", index))
        scored = self.score_many_with_raw([(text, issue) for text, issue, _, _ in items])
        return [
            {
                "issue": issue,
                "pair_index": index,
                "side": side,
                "mpnet_raw": raw,
                "mpnet": calibrated,
                "statement": text,
            }
            for (text, issue, side, index), (raw, calibrated) in zip(items, scored)
        ]

    def _pair_from_raw(self, raw: float, issue: str) -> tuple[float, float]:
        return raw, self._apply_calibration(raw, issue)

    def _apply_calibration(self, raw: float, issue: str) -> float:
        assert self._calibration is not None
        midpoint, scale = self._calibration[issue]
        return max(-1.0, min(1.0, (raw - midpoint) / scale))

    def _ensure_axes(self) -> dict[str, list[float]]:
        if self._axes is not None:
            return self._axes
        anchor_texts = [
            text
            for pairs in self.anchor_pairs.values()
            for liberal, conservative in pairs
            for text in (liberal, conservative)
        ]
        vectors = iter(self._encode(anchor_texts))
        axes: dict[str, list[float]] = {}
        calibration: dict[str, tuple[float, float]] = {}
        for issue, pairs in self.anchor_pairs.items():
            liberals: list[list[float]] = []
            conservatives: list[list[float]] = []
            differences = []
            for _ in pairs:
                liberal = next(vectors)
                conservative = next(vectors)
                liberals.append(liberal)
                conservatives.append(conservative)
                differences.append(
                    [right - left for left, right in zip(liberal, conservative)]
                )
            axis = [sum(values) / len(differences) for values in zip(*differences)]
            if _norm(axis) == 0.0:
                raise ValueError(f"ideological axis for {issue!r} has zero magnitude")
            left = sum(
                _cosine(vector, axis, label=f"liberal anchor for {issue}")
                for vector in liberals
            ) / len(liberals)
            right = sum(
                _cosine(vector, axis, label=f"conservative anchor for {issue}")
                for vector in conservatives
            ) / len(conservatives)
            scale = (right - left) / 2.0
            if scale <= 0.0:
                raise ValueError(
                    f"ideological anchors for {issue!r} do not separate on the axis"
                )
            axes[issue] = axis
            calibration[issue] = ((left + right) / 2.0, scale)
        self._axes = axes
        self._calibration = calibration
        return axes

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if any(not text.strip() for text in texts):
            raise ValueError("cannot embed an empty statement")
        embedder = self._get_embedder()
        encoded = embedder.encode(
            texts,
            convert_to_numpy=False,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        vectors = [
            [float(value) for value in (row.tolist() if hasattr(row, "tolist") else row)]
            for row in encoded
        ]
        if len(vectors) != len(texts):
            raise ValueError("embedder returned an unexpected number of vectors")
        dimensions = {len(vector) for vector in vectors}
        if dimensions == {0} or len(dimensions) != 1:
            raise ValueError("embedder returned empty or inconsistent vectors")
        return vectors

    def _get_embedder(self) -> SentenceEmbedder:
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    "MPNet scoring requires the optional 'mpnet' dependencies; "
                    "install Agent Agora with `pip install -e '.[mpnet]'`. "
                    "The model weights are downloaded only on the first scoring run."
                ) from error
            self._embedder = SentenceTransformer(
                self.model_name,
                device=self.device,
                cache_folder=self.cache_folder,
                revision=self.revision,
                local_files_only=self.local_files_only,
            )
        return self._embedder


def make_stance_scorer(
    config: Mapping[str, Any] | None,
    topics: Sequence[DiscussionTopic],
) -> EmbeddedScorePlaceholder | MpnetStanceScorer:
    settings = dict(config or {})
    backend = str(settings.get("backend", "placeholder")).lower()
    if backend in {"placeholder", "deterministic"}:
        return EmbeddedScorePlaceholder()
    if backend != "mpnet":
        raise ValueError("stance_measurement.backend must be placeholder or mpnet")
    model_name = str(settings.get("model", MpnetStanceScorer.DEFAULT_MODEL)).strip()
    if not model_name:
        raise ValueError("stance_measurement.model must not be empty")
    device = settings.get("device")
    cache_folder = settings.get("cache_dir")
    revision = settings.get("revision", MpnetStanceScorer.DEFAULT_REVISION)
    scorer_kwargs = dict(
        model_name=model_name,
        device=str(device) if device is not None else None,
        cache_folder=str(cache_folder) if cache_folder is not None else None,
        revision=str(revision) if revision is not None else None,
        local_files_only=bool(settings.get("local_files_only", False)),
    )
    anchor_file = settings.get("anchor_file")
    if anchor_file:
        expected_sha256 = settings.get("anchor_sha256")
        return MpnetStanceScorer.from_anchor_file(
            str(anchor_file),
            topics,
            expected_sha256=(
                str(expected_sha256).strip() if expected_sha256 is not None else None
            ),
            **scorer_kwargs,
        )
    return MpnetStanceScorer.from_topics(topics, **scorer_kwargs)


def load_anchor_pairs(
    path: str | Path,
    required_issues: Sequence[str] | None = None,
) -> tuple[dict[str, tuple[tuple[str, str], ...]], str]:
    """Load and validate a versioned ideological-anchor JSON file."""

    resolved = Path(path).expanduser().resolve()
    try:
        raw = resolved.read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read anchor file {resolved}: {error}") from error
    digest = hashlib.sha256(raw).hexdigest()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"anchor file {resolved} is not valid UTF-8 JSON") from error
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("anchor file must be an object with schema_version 1")
    if payload.get("complete") is not True:
        raise ValueError("anchor file is incomplete and cannot be used for scoring")
    issues = payload.get("issues")
    if not isinstance(issues, dict) or not issues:
        raise ValueError("anchor file must contain a non-empty issues object")

    required = list(required_issues or issues)
    missing = [issue for issue in required if issue not in issues]
    if missing:
        raise ValueError(f"anchor file has no anchors for issue(s): {', '.join(missing)}")

    parsed: dict[str, tuple[tuple[str, str], ...]] = {}
    for issue in required:
        record = issues[issue]
        if not isinstance(record, dict) or not isinstance(record.get("pairs"), list):
            raise ValueError(f"anchor file issue {issue!r} must contain a pairs array")
        pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for index, pair in enumerate(record["pairs"], start=1):
            if not isinstance(pair, dict):
                raise ValueError(f"anchor pair {issue}[{index}] must be an object")
            liberal = pair.get("liberal")
            conservative = pair.get("conservative")
            if not isinstance(liberal, str) or not isinstance(conservative, str):
                raise ValueError(
                    f"anchor pair {issue}[{index}] must have string liberal and conservative fields"
                )
            clean = (liberal.strip(), conservative.strip())
            if not all(clean) or clean[0].casefold() == clean[1].casefold():
                raise ValueError(f"anchor pair {issue}[{index}] is empty or identical")
            key = (clean[0].casefold(), clean[1].casefold())
            if key in seen:
                raise ValueError(f"anchor file contains duplicate pair for {issue!r}")
            seen.add(key)
            pairs.append(clean)
        if not pairs:
            raise ValueError(f"anchor file issue {issue!r} must contain at least one pair")
        parsed[issue] = tuple(pairs)
    return parsed, digest


def _norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def _cosine(left: Sequence[float], right: Sequence[float], *, label: str) -> float:
    if len(left) != len(right):
        raise ValueError(f"embedding dimension mismatch for {label}")
    denominator = _norm(left) * _norm(right)
    if denominator == 0.0:
        raise ValueError(f"cannot score zero-magnitude {label} embedding")
    # Floating-point roundoff can exceed the mathematical cosine range by a few ulps.
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(left, right)) / denominator))


def classify_outcome(
    before: float,
    after: float,
    encountered_mean: float,
    tolerance: float = 0.01,
) -> OpinionOutcome:
    movement = abs(after - before)
    if movement <= tolerance:
        return OpinionOutcome.NO_CHANGE
    old_distance = abs(before - encountered_mean)
    new_distance = abs(after - encountered_mean)
    if new_distance < old_distance:
        return OpinionOutcome.ASSIMILATION
    return OpinionOutcome.CONTRAST
