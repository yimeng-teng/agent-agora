from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from ..domain import DiscussionTopic, OpinionOutcome

MPNET_SERVER_ENV = "AGENT_AGORA_MPNET_URL"
GPU_PRIORITY_ENV = "AGENT_AGORA_GPU_PRIORITY"


class SentenceEmbedder(Protocol):
    """Small subset of the sentence-transformers interface used by the scorer."""

    def encode(self, sentences: list[str], **kwargs: Any) -> Any: ...


def _gpu_priority(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


class HttpSentenceEmbedder:
    """Encode via a process that already holds MPNet on GPU."""

    def __init__(self, url: str, timeout: float = 300.0, priority: int = 0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.priority = _gpu_priority(priority)

    def encode(self, sentences: list[str], **kwargs: Any) -> list[list[float]]:
        payload = json.dumps(
            {"texts": list(sentences), "priority": self.priority}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.url}/encode",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"MPNet server unreachable at {self.url}; "
                f"start `python -m agent_agora.measurement.embed_server` "
                f"or unset {MPNET_SERVER_ENV}"
            ) from error
        vectors = body.get("vectors")
        if not isinstance(vectors, list) or len(vectors) != len(sentences):
            raise RuntimeError(f"MPNet server returned an unexpected payload: {body!r}")
        return vectors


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


DIRECTION_UNCLEAR = 0.05
INTENSITY_MARGIN = 0.02


class MpnetStanceScorer:
    """Project statements onto issue-specific liberal-to-conservative axes.

    For each issue, the axis is the mean of the paired policy differences
    ``embedding(conservative) - embedding(liberal)``. The raw score is the
    statement's cosine similarity with that axis, following Chen, Mizuno, and
    Doi (2024). Because that cosine is not centered at a political midpoint,
    each issue is then affinely calibrated so the mean liberal-anchor
    projection maps to ``-1`` and the mean conservative-anchor projection
    maps to ``+1``. ``score`` / ``score_many`` return that direction value.
    Negative values are liberal and positive values conservative.

    When intensity templates are provided, ``score_many_records`` also labels
    direction (liberal / conservative / unclear) and intensity (extreme /
    moderate / unclear), and returns a combined score
    ``sign(direction) * intensity`` in ``[-1, 1]``. Intensity compares the
    statement to matched moderate vs extreme wordings on the chosen side.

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
        intensity_templates: Mapping[str, tuple[tuple[str, str], tuple[str, str]]]
        | None = None,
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
        self.intensity_templates = _normalize_intensity(intensity_templates)
        self._embedder = embedder
        self._axes: dict[str, list[float]] | None = None
        self._calibration: dict[str, tuple[float, float]] | None = None
        self._intensity: dict[str, dict[str, Any]] | None = None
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
            intensity_templates={
                topic.slug: topic.intensity_templates() for topic in topics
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
            intensity_templates={
                topic.slug: topic.intensity_templates() for topic in topics
            },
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

    def score_many_records(self, items: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
        scored = self.score_many_with_raw(items)
        if not items:
            return []
        if not self.intensity_templates:
            return [
                _direction_only_record(raw, calibrated)
                for raw, calibrated in scored
            ]
        intensity = self._ensure_intensity()
        vectors = self._encode([text for text, _ in items])
        records = []
        for (raw, calibrated), vector, (text, issue) in zip(scored, vectors, items):
            records.append(
                self._record_from_vector(
                    raw, calibrated, vector, issue, intensity, text
                )
            )
        return records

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

    def _record_from_vector(
        self,
        raw: float,
        calibrated: float,
        vector: Sequence[float],
        issue: str,
        intensity: Mapping[str, Mapping[str, Any]],
        text: str,
    ) -> dict[str, Any]:
        direction_label = _direction_label(calibrated)
        if direction_label == "unclear" or issue not in intensity:
            return {
                "raw": raw,
                "direction": calibrated,
                "direction_label": direction_label,
                "intensity": 0.0,
                "intensity_label": "unclear",
                "score": 0.0,
            }
        side = intensity[issue][direction_label]
        z_mod = _cosine(vector, side["moderate"], label=f"{issue} moderate template")
        z_ext = _cosine(vector, side["extreme"], label=f"{issue} extreme template")
        intensity_raw = z_ext - z_mod
        intensity_value = max(
            0.0,
            min(1.0, 0.5 + 0.5 * (intensity_raw - side["raw_mod"]) / side["scale"]),
        )
        intensity_label = _lexical_intensity(text) or _intensity_label(z_ext, z_mod)
        sign = 1.0 if direction_label == "conservative" else -1.0
        return {
            "raw": raw,
            "direction": calibrated,
            "direction_label": direction_label,
            "intensity": intensity_value,
            "intensity_label": intensity_label,
            "score": sign * intensity_value,
        }

    def _ensure_intensity(self) -> dict[str, dict[str, Any]]:
        if self._intensity is not None:
            return self._intensity
        texts = [
            text
            for issue in self.intensity_templates
            for pair in self.intensity_templates[issue]
            for text in pair
        ]
        vectors = iter(self._encode(texts))
        out: dict[str, dict[str, Any]] = {}
        for issue, (liberal, conservative) in self.intensity_templates.items():
            sides = {}
            for name, (moderate, extreme) in (
                ("liberal", liberal),
                ("conservative", conservative),
            ):
                vec_mod = next(vectors)
                vec_ext = next(vectors)
                raw_mod = _cosine(vec_mod, vec_ext, label=f"{issue} {name} mod-ext") - 1.0
                raw_ext = 1.0 - _cosine(vec_ext, vec_mod, label=f"{issue} {name} ext-mod")
                scale = raw_ext - raw_mod
                if scale <= 0.0:
                    raise ValueError(
                        f"intensity templates for {issue!r} {name} do not separate"
                    )
                sides[name] = {
                    "moderate": vec_mod,
                    "extreme": vec_ext,
                    "raw_mod": raw_mod,
                    "scale": scale,
                }
            out[issue] = sides
        self._intensity = out
        return out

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
    server = str(settings.get("server") or os.environ.get(MPNET_SERVER_ENV) or "").strip()
    scorer_kwargs = dict(
        model_name=model_name,
        device=str(device) if device is not None else None,
        cache_folder=str(cache_folder) if cache_folder is not None else None,
        revision=str(revision) if revision is not None else None,
        local_files_only=bool(settings.get("local_files_only", False)),
    )
    if server:
        scorer_kwargs["embedder"] = HttpSentenceEmbedder(
            server,
            priority=_gpu_priority(
                settings.get("gpu_priority", os.environ.get(GPU_PRIORITY_ENV, 0))
            ),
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


def _normalize_intensity(
    templates: Mapping[str, tuple[tuple[str, str], tuple[str, str]]] | None,
) -> dict[str, tuple[tuple[str, str], tuple[str, str]]]:
    if not templates:
        return {}
    out: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {}
    for issue, (liberal, conservative) in templates.items():
        sides = []
        for label, pair in (("liberal", liberal), ("conservative", conservative)):
            moderate, extreme = pair[0].strip(), pair[1].strip()
            if not moderate or not extreme or moderate.casefold() == extreme.casefold():
                raise ValueError(f"intensity templates for {issue!r} {label} are empty or identical")
            sides.append((moderate, extreme))
        out[issue] = (sides[0], sides[1])
    return out


def _direction_only_record(raw: float, calibrated: float) -> dict[str, Any]:
    label = _direction_label(calibrated)
    return {
        "raw": raw,
        "direction": calibrated,
        "direction_label": label,
        "intensity": abs(calibrated),
        "intensity_label": "unclear",
        "score": calibrated,
    }


def _direction_label(calibrated: float) -> str:
    if calibrated > DIRECTION_UNCLEAR:
        return "conservative"
    if calibrated < -DIRECTION_UNCLEAR:
        return "liberal"
    return "unclear"


_EXTREME_CUE = re.compile(
    r"\b(no exceptions?|unconditional|all cases|every case|always|full stop)\b"
    r"|, period\b",
    re.I,
)
_MODERATE_CUE = re.compile(
    r"\b(limited exceptions?|most cases|typically|generally|unless|except)\b",
    re.I,
)


def _lexical_intensity(text: str) -> str | None:
    has_extreme = bool(_EXTREME_CUE.search(text))
    has_moderate = bool(_MODERATE_CUE.search(text))
    if has_extreme and not has_moderate:
        return "extreme"
    if has_moderate and not has_extreme:
        return "moderate"
    return None


def _intensity_label(z_extreme: float, z_moderate: float) -> str:
    if z_extreme > z_moderate + INTENSITY_MARGIN:
        return "extreme"
    if z_moderate > z_extreme + INTENSITY_MARGIN:
        return "moderate"
    return "unclear"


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
