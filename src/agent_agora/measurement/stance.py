from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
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


class LaBSEStanceScorer:
    """Project statements onto issue-specific liberal-to-conservative axes.

    For each issue, the axis is the mean of the paired policy differences
    ``embedding(conservative) - embedding(liberal)``. A statement's score is
    its cosine similarity with that axis, following Chen, Mizuno, and Doi
    (2024). Negative values are liberal and positive values conservative.

    The sentence-transformers model is loaded lazily so importing Agent Agora
    never downloads model weights. Tests and callers may inject any object
    implementing :class:`SentenceEmbedder`.
    """

    DEFAULT_MODEL = "sentence-transformers/LaBSE"
    DEFAULT_REVISION = "836121a0533e5664b21c7aacc5d22951f2b8b25b"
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
        self._embedder = embedder
        self._axes: dict[str, list[float]] | None = None
        self.name = f"labse_cosine:{model_name}"

    @classmethod
    def from_topics(
        cls,
        topics: Sequence[DiscussionTopic],
        **kwargs: Any,
    ) -> "LaBSEStanceScorer":
        return cls(
            {
                topic.slug: [(topic.liberal_anchor, topic.conservative_anchor)]
                for topic in topics
            },
            **kwargs,
        )

    def score(self, text: str, issue: str) -> float:
        return self.score_many([(text, issue)])[0]

    def score_many(self, items: Sequence[tuple[str, str]]) -> list[float]:
        if not items:
            return []
        unknown = sorted({issue for _, issue in items if issue not in self.anchor_pairs})
        if unknown:
            raise ValueError(f"no ideological axis for issue(s): {', '.join(unknown)}")
        axes = self._ensure_axes()
        vectors = self._encode([text for text, _ in items])
        return [
            _cosine(vector, axes[issue], label=f"statement for {issue}")
            for vector, (_, issue) in zip(vectors, items)
        ]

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
        for issue, pairs in self.anchor_pairs.items():
            differences = []
            for _ in pairs:
                liberal = next(vectors)
                conservative = next(vectors)
                differences.append(
                    [right - left for left, right in zip(liberal, conservative)]
                )
            axis = [sum(values) / len(differences) for values in zip(*differences)]
            if _norm(axis) == 0.0:
                raise ValueError(f"ideological axis for {issue!r} has zero magnitude")
            axes[issue] = axis
        self._axes = axes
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
                    "LaBSE scoring requires the optional 'labse' dependencies; "
                    "install Agent Agora with `pip install -e '.[labse]'`. "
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
) -> EmbeddedScorePlaceholder | LaBSEStanceScorer:
    settings = dict(config or {})
    backend = str(settings.get("backend", "placeholder")).lower()
    if backend in {"placeholder", "deterministic"}:
        return EmbeddedScorePlaceholder()
    if backend != "labse":
        raise ValueError("stance_measurement.backend must be placeholder or labse")
    model_name = str(settings.get("model", LaBSEStanceScorer.DEFAULT_MODEL)).strip()
    if not model_name:
        raise ValueError("stance_measurement.model must not be empty")
    device = settings.get("device")
    cache_folder = settings.get("cache_dir")
    revision = settings.get("revision", LaBSEStanceScorer.DEFAULT_REVISION)
    return LaBSEStanceScorer.from_topics(
        topics,
        model_name=model_name,
        device=str(device) if device is not None else None,
        cache_folder=str(cache_folder) if cache_folder is not None else None,
        revision=str(revision) if revision is not None else None,
        local_files_only=bool(settings.get("local_files_only", False)),
    )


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

