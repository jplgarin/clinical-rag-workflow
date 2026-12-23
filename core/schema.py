"""Domain-agnostic data models for the clinical report pipeline.

Nothing in here knows about a specific clinical domain. Adapters are
responsible for mapping their own raw payloads onto these structures, which
keeps the core pipeline reusable across domains.
"""

from __future__ import annotations

import unicodedata
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Optional

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

# Length limits for the free-text fields that are written into the generation
# prompt. They bound what one finding can add to a prompt.
MAX_NAME_CHARS = 200
MAX_SHORT_TEXT_CHARS = 120

# Unicode categories for control characters and line or paragraph separators.
_LINE_BREAKING_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _single_line(value: str) -> str:
    """Reject line breaks and control characters.

    These fields are placed on one line of the prompt. A value that brings
    its own line breaks could pass text off as a separate instruction.
    """
    if any(unicodedata.category(ch) in _LINE_BREAKING_CATEGORIES for ch in value):
        raise ValueError("must be a single line without control characters")
    return value


NameText = Annotated[
    str, StringConstraints(max_length=MAX_NAME_CHARS), AfterValidator(_single_line)
]
ShortText = Annotated[
    str, StringConstraints(max_length=MAX_SHORT_TEXT_CHARS), AfterValidator(_single_line)
]


class FindingStatus(str, Enum):
    """Clinical interpretation of a single measurement."""

    NORMAL = "normal"
    BORDERLINE = "borderline"
    ABNORMAL = "abnormal"
    CRITICAL = "critical"
    # A measurement placed against a reference that cannot grade it, for
    # example a cohort that is not a healthy population: it has a position,
    # not a verdict. Carry the position in ``ClinicalFinding.label``.
    UNGRADED = "ungraded"


class Sex(str, Enum):
    MALE = "M"
    FEMALE = "F"
    OTHER = "O"
    UNKNOWN = "U"


class ClinicalFinding(BaseModel):
    """A single biomarker, measurement, or derived feature.

    Attributes:
        name: Short identifier for the measurement (e.g. ``"TBR_Fz"``).
        value: Measured value. Kept as ``float`` because the pipeline only
            ever reasons about numeric findings.
        unit: Unit of measure, or ``None`` when the value is dimensionless.
        reference_range: Human-readable normal range, e.g. ``"1.8 - 2.4"``.
        status: Clinical interpretation of the value.
        label: Optional text shown in place of ``status`` where a finding is
            written out for the generator, e.g. ``"ABOVE 2 SD"`` for an
            ``UNGRADED`` finding. ``None`` writes the status.
        confidence: Model or instrument confidence in ``[0, 1]``.
        metadata: Free-form extras an adapter wants to carry through (SHAP
            values, channel names, z-scores, and so on).

    ``name``, ``unit``, ``reference_range`` and ``label`` are written into the
    prompt, so each must be a single line within a length limit.
    """

    # validate_default so a status left at its default is stored as its value
    # too. From Python 3.11 an enum member formats as "FindingStatus.NORMAL",
    # and that is what reached the prompt for a finding with no status given.
    model_config = ConfigDict(use_enum_values=True, validate_default=True)

    name: NameText
    value: float
    unit: Optional[ShortText] = None
    reference_range: Optional[ShortText] = None
    status: FindingStatus = FindingStatus.NORMAL
    label: Optional[ShortText] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ClinicalFindings(BaseModel):
    """A bundle of findings produced by an upstream model or instrument.

    ``summary_stats`` is intentionally untyped beyond ``dict`` so each domain
    can attach whatever aggregate it finds useful without us guessing the
    shape ahead of time.
    """

    domain: str
    findings: list[ClinicalFinding] = Field(default_factory=list)
    summary_stats: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=_utcnow)
    source_model: Optional[str] = None
    version: str = "1.0"

    @property
    def abnormal(self) -> list[ClinicalFinding]:
        """Findings graded anything other than ``normal``.

        ``ungraded`` findings carry no verdict, so they are not abnormal.
        """
        return [
            f
            for f in self.findings
            if f.status not in (FindingStatus.NORMAL.value, FindingStatus.UNGRADED.value)
        ]

    def by_status(self, status: FindingStatus) -> list[ClinicalFinding]:
        return [f for f in self.findings if f.status == status.value]


class PatientContext(BaseModel):
    """Anonymous demographic context.

    No direct identifiers live here by design. ``age_group`` is derived on
    construction when it is not supplied, so callers can pass just an age.
    """

    age: Optional[int] = Field(default=None, ge=0, le=130)
    sex: Sex = Sex.UNKNOWN
    # Written into the prompt, hence a single line within a length limit.
    age_group: Optional[ShortText] = None
    additional_context: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(use_enum_values=True)

    @model_validator(mode="after")
    def _derive_age_group(self) -> "PatientContext":
        if self.age_group is not None or self.age is None:
            return self
        age = self.age
        if age < 6:
            self.age_group = "early_childhood"
        elif age < 13:
            self.age_group = "child"
        elif age < 18:
            self.age_group = "adolescent"
        elif age < 65:
            self.age_group = "adult"
        else:
            self.age_group = "older_adult"
        return self


class ReportContext(BaseModel):
    """Everything the generator needs to write a report."""

    patient: PatientContext
    findings: ClinicalFindings
    report_sections: list[str]
    language: str = "en"
    verbosity_level: str = "standard"  # one of: brief, standard, detailed


class RetrievedChunk(BaseModel):
    """A passage pulled from a knowledge base during retrieval."""

    content: str
    source: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    chunk_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    def citation(self) -> str:
        """Short citation label used for inline references."""
        return self.metadata.get("citation", self.source)


class GeneratedSection(BaseModel):
    """One rendered section of the final report."""

    title: str
    content: str
    supporting_chunks: list[RetrievedChunk] = Field(default_factory=list)
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)


class GeneratedReport(BaseModel):
    """The complete pipeline output."""

    sections: list[GeneratedSection] = Field(default_factory=list)
    overall_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    sources_used: list[str] = Field(default_factory=list)
    generation_metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    def section(self, title: str) -> Optional[GeneratedSection]:
        return next((s for s in self.sections if s.title == title), None)
