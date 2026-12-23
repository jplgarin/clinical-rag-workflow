"""A lightweight hallucination guard.

This is deliberately simple and explainable rather than clever. We break each
section into sentence-level claims and check each one against what the
generator was given: the retrieved evidence, and the findings and patient
context the report is written from.

Three things are checked for every claim.

*Similarity.* Grounding is judged primarily by *semantic* similarity: the
generator paraphrases rather than copying, so exact token overlap misses
legitimately grounded prose. When an embedder is supplied we embed each claim
and each passage and compare with cosine similarity; lexical overlap is kept
as a cheap shortcut that can confirm support, never as the sole reason to
flag. A sentence that restates a finding is grounded by that finding, so the
findings count as passages next to the evidence.

*Numbers.* A number that appears nowhere in what the generator was given is
the clearest sign of fabrication, so it is flagged whatever the wording
around it looks like. Numbers are matched at the precision the claim states
them, so ``0.28`` is grounded by ``0.2847`` and ``73%`` by ``0.73``.

*Citations.* A citation ``[n]`` must point at one of the passages the section
was given.

What this does not do: it cannot tell a claim that agrees with a passage from
one that contradicts it in similar words. That needs an entailment model.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field

from core.schema import GeneratedReport, GeneratedSection, RetrievedChunk

logger = logging.getLogger(__name__)

Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
# A full stop after one of these does not end a sentence.
_ABBREVIATIONS = ("et al.", "e.g.", "i.e.", "vs.", "cf.", "approx.", "fig.")
_TOKEN = re.compile(r"[a-z0-9]+")
# Inline citations: [2], [1, 3], [2-4].
_CITATION = re.compile(r"\[\s*\d+(?:\s*[,;\u2013-]\s*\d+)*\s*\]")
_INTEGER = re.compile(r"\d+")
# A number that stands on its own. Digits that are part of an identifier are
# not measurements: the 3 in the electrode name F3, the 5 in DSM-5.
_NUMBER = re.compile(r"(?<![A-Za-z_\d.])(?<![A-Za-z]-)\d+(?:\.\d+)?")
_STOPWORDS = frozenset(
    "the a an and or of to in is are was were be this that these those with for "
    "on at by from as it its their his her patient findings report section may "
    "be can could should would which who whom whose than then there here".split()
)

# A claim needs at least this fraction of its content tokens to appear in some
# single passage before overlap alone confirms support.
_OVERLAP_THRESHOLD = 0.4
# Cosine similarity at or above this confirms a claim is grounded.
_SEMANTIC_SUPPORT_THRESHOLD = 0.35
# Below this the claim is unrelated to every passage and gets flagged.
_SEMANTIC_UNSUPPORTED_THRESHOLD = 0.25

# Slack when comparing floats that should be equal.
_FLOAT_EPSILON = 1e-9
_PERCENT = 100.0

# Source name for a passage taken from the report's own inputs.
INPUTS_SOURCE = "report inputs"

REASON_UNSUPPORTED = "unsupported claim"
REASON_NUMBER = "unverified number"
REASON_CITATION = "citation out of range"
REASON_EMPTY = "section is empty"


class VerificationResult(BaseModel):
    claim: str
    is_supported: bool
    supporting_source: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    # Why the claim was flagged. None when it is supported.
    reason: Optional[str] = None


@dataclass
class _Passage:
    """Something a claim can be grounded on."""

    content: str
    source: str
    tokens: set[str]


@dataclass
class _Inputs:
    """What the generator was given besides the evidence, prepared once."""

    passages: list[_Passage] = field(default_factory=list)
    vectors: Optional[np.ndarray] = None
    numbers: set[float] = field(default_factory=set)


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS}


def _overlap(claim_tokens: set[str], chunk_tokens: set[str]) -> float:
    if not claim_tokens:
        return 0.0
    return len(claim_tokens & chunk_tokens) / len(claim_tokens)


def _number_tokens(text: str) -> list[str]:
    """Numbers as written, ignoring citations and digits inside identifiers."""
    return _NUMBER.findall(_CITATION.sub(" ", text))


def _numbers(text: str) -> set[float]:
    """Extract numeric values, ignoring inline citation markers like ``[2]``."""
    return {float(token) for token in _number_tokens(text)}


def _with_percent_forms(numbers: set[float]) -> set[float]:
    """Add the percentage reading of every proportion, so 0.73 grounds 73%."""
    return numbers | {n * _PERCENT for n in numbers if 0.0 < n < 1.0}


def _ungrounded_numbers(claim: str, known: set[float]) -> list[str]:
    """Numbers the claim states that match nothing the generator was given.

    A stated number matches a known one when it is that number rounded to the
    precision the claim uses: ``0.28`` matches ``0.2847``, ``3`` does not
    match ``3.2`` unless it rounds to it.
    """
    missing: list[str] = []
    for token in _number_tokens(claim):
        value = float(token)
        decimals = len(token.partition(".")[2])
        tolerance = 0.5 * 10.0 ** (-decimals) + _FLOAT_EPSILON
        if not any(abs(value - k) <= tolerance for k in known) and token not in missing:
            missing.append(token)
    return missing


def _invalid_citations(claim: str, passage_count: int) -> list[int]:
    """Citation numbers in the claim that point at no retrieved passage."""
    invalid: list[int] = []
    for marker in _CITATION.findall(claim):
        for number in _INTEGER.findall(marker):
            index = int(number)
            if not 1 <= index <= passage_count and index not in invalid:
                invalid.append(index)
    return invalid


def embedder_from_model(model) -> Embedder:
    """Adapt a sentence-transformers-style model to the embedder interface.

    ``model`` only needs an ``encode(list[str]) -> sequence`` method, which the
    ``VectorStore`` model already provides. Reusing the store's loaded model
    keeps the verifier semantic without pulling a second copy into memory.
    """

    def embed(texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return model.encode(list(texts), show_progress_bar=False)

    return embed


def _similarity(claims: np.ndarray, passages: np.ndarray) -> np.ndarray:
    """Cosine similarity of every claim (rows) with every passage (columns)."""

    def unit(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    return unit(claims) @ unit(passages).T


def _decide(
    best_overlap: float,
    overlap_source: Optional[str],
    sem_score: Optional[float],
    sem_source: Optional[str],
    numeric_bad: bool,
    strict_numbers: bool = True,
) -> tuple[bool, Optional[str], float]:
    """Decide whether a claim is supported and return its grounding source.

    A claim is flagged only when there is a concrete reason: a number that
    appears nowhere in what the generator was given, or low similarity to
    every passage. High lexical overlap can confirm support; it never
    triggers a flag on its own.

    With ``strict_numbers`` an unverified number flags the claim whatever its
    similarity. Without it, the number only counts when similarity does not
    confirm the claim, which lets a fabricated figure through in a sentence
    that is otherwise on topic.
    """
    # Report the stronger of the two grounding signals.
    if sem_score is not None and sem_score >= best_overlap:
        score, source = sem_score, sem_source
    else:
        score, source = best_overlap, overlap_source

    lexical_ok = best_overlap >= _OVERLAP_THRESHOLD

    if numeric_bad and strict_numbers:
        supported = False
    elif sem_score is not None:
        if numeric_bad and sem_score < _SEMANTIC_SUPPORT_THRESHOLD:
            supported = False
        elif lexical_ok or sem_score >= _SEMANTIC_SUPPORT_THRESHOLD:
            supported = True
        elif sem_score < _SEMANTIC_UNSUPPORTED_THRESHOLD:
            supported = False
        else:
            # Borderline (0.25 to 0.35) with no numeric problem: don't flag.
            supported = True
    else:
        # No embedder available: lexical-only fallback.
        supported = lexical_ok and not numeric_bad

    return supported, (source if supported else None), score


class ReportVerifier:
    """Check generated claims against what the generator was given.

    Args:
        embedder: Optional callable mapping a list of strings to a list of
            vectors. When supplied, cosine similarity between each claim and
            each passage is the primary grounding signal, so
            paraphrased-but-faithful prose is not flagged. When omitted,
            verification falls back to pure token overlap, which keeps tests
            and lightweight callers offline. Use :func:`embedder_from_model`
            to wrap the retriever's model.
        min_claim_tokens: Sentences with fewer content words are not judged.
        strict_numbers: Flag a claim that states a number found nowhere in
            the evidence or the report inputs, whatever its similarity. Set
            ``False`` for the earlier behaviour, where such a number only
            counted in a sentence that was also off topic.
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        min_claim_tokens: int = 4,
        strict_numbers: bool = True,
    ):
        self._embedder = embedder
        self.min_claim_tokens = min_claim_tokens
        self.strict_numbers = strict_numbers

    def verify_section(
        self,
        section: GeneratedSection,
        source_chunks: list[RetrievedChunk],
        inputs_text: Optional[str] = None,
        prompt_text: Optional[str] = None,
    ) -> list[VerificationResult]:
        """Verify one section.

        Args:
            section: The generated section.
            source_chunks: The evidence the section was written from, in the
                order it was numbered for citation.
            inputs_text: The findings and patient context as the generator
                saw them. Each line counts as a passage a claim can be
                grounded on, and its numbers count as given.
            prompt_text: Any other text the generator was given, such as the
                prompt templates. Only its numbers are used.

        Returns:
            One result per claim that is long enough to judge.
        """
        inputs = self._prepare_inputs(inputs_text, prompt_text)
        return self._verify(section, source_chunks, inputs)

    def verify_report(
        self,
        report: GeneratedReport,
        inputs_text: Optional[str] = None,
        prompt_text: Optional[str] = None,
    ) -> GeneratedReport:
        """Verify every section and fold flagged claims into warnings.

        Returns the same report object, mutated in place, so callers can treat
        verification as one more pipeline stage. ``inputs_text`` and
        ``prompt_text`` are as for :meth:`verify_section`.
        """
        inputs = self._prepare_inputs(inputs_text, prompt_text)
        for section in report.sections:
            if not section.content.strip():
                # Nothing to check is not the same as nothing wrong.
                report.warnings.append(f"[{section.title}] {REASON_EMPTY}")
                section.confidence_score = 0.0
                continue
            results = self._verify(section, section.supporting_chunks, inputs)
            flagged = [r for r in results if not r.is_supported]
            for r in flagged:
                report.warnings.append(
                    f"[{section.title}] {r.reason or REASON_UNSUPPORTED}: "
                    f"{_truncate(r.claim)}"
                )
            if results:
                supported_ratio = 1.0 - len(flagged) / len(results)
                # Nudge section confidence toward how much we could ground.
                section.confidence_score = round(
                    (section.confidence_score + supported_ratio) / 2.0, 3
                )

        if report.sections:
            report.overall_confidence = round(
                sum(s.confidence_score for s in report.sections)
                / len(report.sections),
                3,
            )
        return report

    def _prepare_inputs(
        self, inputs_text: Optional[str], prompt_text: Optional[str]
    ) -> _Inputs:
        """Turn the generator's inputs into passages and known numbers."""
        lines = [line.strip() for line in (inputs_text or "").splitlines()]
        passages = [
            _Passage(line, INPUTS_SOURCE, _content_tokens(line)) for line in lines if line
        ]
        vectors: Optional[np.ndarray] = None
        if self._embedder is not None and passages:
            vectors = np.asarray(
                self._embedder([p.content for p in passages]), dtype=np.float32
            )
        numbers = _numbers(inputs_text or "") | _numbers(prompt_text or "")
        return _Inputs(passages=passages, vectors=vectors, numbers=numbers)

    def _verify(
        self,
        section: GeneratedSection,
        source_chunks: list[RetrievedChunk],
        inputs: _Inputs,
    ) -> list[VerificationResult]:
        claims = [
            claim
            for claim in self._split_claims(section.content)
            # Too short to judge; treat as non-substantive and skip.
            if len(_content_tokens(claim)) >= self.min_claim_tokens
        ]
        if not claims:
            return []

        evidence = [
            _Passage(c.content, c.source, _content_tokens(c.content))
            for c in source_chunks
        ]
        passages = evidence + inputs.passages
        known_numbers = set(inputs.numbers)
        for chunk in source_chunks:
            known_numbers |= _numbers(chunk.content)
        known_numbers = _with_percent_forms(known_numbers)

        similarity = self._semantic_scores(claims, evidence, inputs)

        results: list[VerificationResult] = []
        for row, claim in enumerate(claims):
            claim_tokens = _content_tokens(claim)
            best_overlap = 0.0
            overlap_source: Optional[str] = None
            for passage in passages:
                score = _overlap(claim_tokens, passage.tokens)
                if score > best_overlap:
                    best_overlap, overlap_source = score, passage.source

            sem_score: Optional[float] = None
            sem_source: Optional[str] = None
            if similarity is not None:
                best = int(np.argmax(similarity[row]))
                sem_score = max(0.0, float(similarity[row, best]))
                sem_source = passages[best].source if sem_score > 0.0 else None

            missing_numbers = _ungrounded_numbers(claim, known_numbers)
            supported, source, score = _decide(
                best_overlap,
                overlap_source,
                sem_score,
                sem_source,
                bool(missing_numbers),
                self.strict_numbers,
            )
            reasons: list[str] = []
            if not supported:
                reasons.append(
                    f"{REASON_NUMBER} ({', '.join(missing_numbers)})"
                    if missing_numbers
                    else REASON_UNSUPPORTED
                )
            bad_citations = _invalid_citations(claim, len(source_chunks))
            if bad_citations:
                # A citation of a passage that does not exist attributes the
                # claim to nothing, however well the claim itself is grounded.
                supported, source = False, None
                cited = ", ".join(f"[{n}]" for n in bad_citations)
                reasons.insert(0, f"{REASON_CITATION} ({cited})")

            results.append(
                VerificationResult(
                    claim=claim,
                    is_supported=supported,
                    supporting_source=source,
                    confidence=round(min(1.0, score), 3),
                    reason="; ".join(reasons) or None,
                )
            )
        return results

    def _semantic_scores(
        self, claims: list[str], evidence: list[_Passage], inputs: _Inputs
    ) -> Optional[np.ndarray]:
        """Similarity of each claim with each passage, or None without an embedder.

        The claims and the evidence are embedded in one call per section. The
        input passages were embedded once for the whole report.
        """
        if self._embedder is None or not (evidence or inputs.passages):
            return None
        vectors = np.asarray(
            self._embedder(claims + [p.content for p in evidence]), dtype=np.float32
        )
        claim_vectors = vectors[: len(claims)]
        passage_vectors = vectors[len(claims):]
        if inputs.vectors is not None:
            passage_vectors = (
                np.concatenate([passage_vectors, inputs.vectors])
                if len(passage_vectors)
                else inputs.vectors
            )
        return _similarity(claim_vectors, passage_vectors)

    def _split_claims(self, text: str) -> list[str]:
        sentences: list[str] = []
        for piece in _SENTENCE_SPLIT.split(text.strip()):
            piece = piece.strip()
            if not piece:
                continue
            if sentences and sentences[-1].lower().endswith(_ABBREVIATIONS):
                sentences[-1] = f"{sentences[-1]} {piece}"
            else:
                sentences.append(piece)
        return sentences


def _truncate(text: str, limit: int = 120) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"
