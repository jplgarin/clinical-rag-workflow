import numpy as np
import pytest

from core.schema import GeneratedReport, GeneratedSection, RetrievedChunk
from core.verifier import (
    INPUTS_SOURCE,
    ReportVerifier,
    _content_tokens,
    _numbers,
    _similarity,
    _ungrounded_numbers,
    _with_percent_forms,
)


def chunk(content, source="src.txt"):
    return RetrievedChunk(
        content=content, source=source, relevance_score=0.8, chunk_id=f"{source}::0"
    )


def test_content_tokens_drops_stopwords():
    tokens = _content_tokens("The patient has elevated theta activity")
    assert "the" not in tokens
    assert "patient" not in tokens
    assert "elevated" in tokens and "theta" in tokens


def test_supported_claim_via_overlap():
    section = GeneratedSection(
        title="S",
        content="Elevated theta beta ratio is associated with attentional dysregulation.",
    )
    src = [chunk("Elevated theta beta ratio is associated with attentional dysregulation in children.")]
    results = ReportVerifier().verify_section(section, src)
    assert len(results) == 1
    assert results[0].is_supported
    assert results[0].supporting_source == "src.txt"


def test_unsupported_claim_flagged():
    section = GeneratedSection(
        title="S",
        content="The patient requires immediate surgical intervention tomorrow morning.",
    )
    src = [chunk("Theta beta ratio reflects cortical arousal patterns.")]
    results = ReportVerifier().verify_section(section, src)
    assert results[0].is_supported is False
    assert results[0].supporting_source is None


def test_short_claims_skipped():
    section = GeneratedSection(title="S", content="Yes. No.")
    results = ReportVerifier().verify_section(section, [chunk("anything here")])
    assert results == []


def test_verify_report_adds_warnings_and_adjusts_confidence():
    section = GeneratedSection(
        title="Summary",
        content="The patient needs an unrelated fabricated cardiac procedure scheduled.",
        supporting_chunks=[chunk("Theta beta ratio reflects cortical arousal.")],
        confidence_score=0.9,
    )
    report = GeneratedReport(sections=[section], overall_confidence=0.9)
    verified = ReportVerifier().verify_report(report)
    assert verified.warnings
    assert "Summary" in verified.warnings[0]
    # confidence pulled down because nothing was grounded
    assert verified.sections[0].confidence_score < 0.9


def test_semantic_fallback_supports_paraphrase():
    # Embedder maps exact strings to orthonormal-ish vectors; paraphrase shares one.
    space = {
        "claim": [1.0, 1.0, 0.0],
        "evidence": [1.0, 1.0, 0.0],
    }

    def embedder(texts):
        return [space.get("claim" if i == 0 else "evidence", [0.0, 0.0, 1.0]) for i, _ in enumerate(texts)]

    section = GeneratedSection(
        title="S",
        content="Completely different lexical wording with no shared content words zzz.",
    )
    src = [chunk("Totally distinct vocabulary appears in this evidence passage qqq.")]
    verifier = ReportVerifier(embedder=embedder)
    results = verifier.verify_section(section, src)
    assert results[0].is_supported


def test_similarity_edge_cases():
    claims = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    passages = np.array([[1.0, 1.0], [2.0, 0.0]], dtype=np.float32)
    scores = _similarity(claims, passages)
    assert scores[0].tolist() == [0.0, 0.0]  # a zero vector matches nothing
    assert scores[1, 1] == pytest.approx(1.0)


def _pair_embedder(claim_vec, chunk_vec):
    """Embedder returning a fixed vector for the claim and for the chunk."""

    def embed(texts):
        return [claim_vec if i == 0 else chunk_vec for i, _ in enumerate(texts)]

    return embed


def test_numeric_assertion_absent_from_kb_is_flagged():
    # Strong lexical overlap, but the specific number appears in no chunk.
    section = GeneratedSection(
        title="S", content="Theta beta ratio measured 9.9 in this recording."
    )
    src = [chunk("Theta beta ratio reflects cortical arousal patterns.")]
    results = ReportVerifier().verify_section(section, src)
    assert results[0].is_supported is False


def test_grounded_number_is_not_flagged():
    section = GeneratedSection(
        title="S", content="Theta beta ratio measured 9.9 in this recording."
    )
    src = [chunk("A theta beta ratio of 9.9 indicates elevated cortical arousal.")]
    results = ReportVerifier().verify_section(section, src)
    assert results[0].is_supported is True


def test_borderline_similarity_is_not_flagged():
    # Cosine ~0.3 sits in the 0.25-0.35 grey zone: grounded enough not to flag.
    section = GeneratedSection(
        title="S", content="Paraphrased wording with no shared content words zzz."
    )
    src = [chunk("Entirely distinct vocabulary in the evidence passage qqq.")]
    verifier = ReportVerifier(embedder=_pair_embedder([1.0, 0.0], [0.3, 0.9539392]))
    results = verifier.verify_section(section, src)
    assert results[0].is_supported is True


def test_low_similarity_is_flagged():
    section = GeneratedSection(
        title="S", content="Paraphrased wording with no shared content words zzz."
    )
    src = [chunk("Entirely distinct vocabulary in the evidence passage qqq.")]
    verifier = ReportVerifier(embedder=_pair_embedder([1.0, 0.0], [0.1, 0.9949874]))
    results = verifier.verify_section(section, src)
    assert results[0].is_supported is False


FINDINGS = (
    "- adhd_probability: 0.73 (ref 0.0 - 1.0) [abnormal]\n"
    "- F3_theta_rel: 0.2847 [model driver]\n"
    "- TBR_Fz: 3.2 (ref 1.30 - 2.90) [ABOVE 2 SD]\n"
    "age 12, sex male, group child"
)


def verify(content, chunks, verifier=None, **kwargs):
    section = GeneratedSection(title="S", content=content)
    return (verifier or ReportVerifier()).verify_section(section, chunks, **kwargs)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Theta at F3 and P3, see O1 and T7.", set()),
        ("Assessed against DSM-5 and ICD-11 criteria.", set()),
        ("A ratio of 3.2 in the 4-7 Hz band [2].", {3.2, 4.0, 7.0}),
        ("Reported by two groups [1, 3] and [2-4].", set()),
        ("z = -2.75, about 73% of cases, N=72", {2.75, 73.0, 72.0}),
        ("the all-MiniLM-L6-v2 model, version v1.5", set()),
    ],
)
def test_numbers_ignores_identifiers_and_citations(text, expected):
    assert _numbers(text) == expected


def test_electrode_names_do_not_count_as_numbers():
    src = [chunk("Relative theta power was elevated over frontal regions in the child.")]
    results = verify(
        "Relative theta power at F3 was elevated over frontal regions in the child.", src
    )
    assert results[0].is_supported is True


def test_the_patients_own_values_are_grounded_by_the_report_inputs():
    src = [chunk("Children with ADHD showed a higher theta beta ratio than peers.")]
    claim = "The theta beta ratio of 3.2 is higher than in typically developing peers."

    without = verify(claim, src)
    assert without[0].is_supported is False
    assert without[0].reason == "unverified number (3.2)"

    with_inputs = verify(claim, src, inputs_text=FINDINGS)
    assert with_inputs[0].is_supported is True


def test_a_sentence_restating_a_finding_is_grounded_by_that_finding():
    src = [chunk("Topography matters for frontal midline measures.")]
    results = verify(
        "The model estimated an ADHD probability of 0.73.", src, inputs_text=FINDINGS
    )
    assert results[0].is_supported is True
    assert results[0].supporting_source == INPUTS_SOURCE


@pytest.mark.parametrize(
    "claim,missing",
    [
        ("Relative theta at F3 measured 0.28.", []),
        ("Relative theta at F3 measured 0.285.", []),
        ("Relative theta at F3 measured 0.29.", ["0.29"]),
        ("The probability was 73%.", []),
        ("The probability was 74%.", ["74"]),
        ("A 12 year old with a probability of 0.7.", []),
        ("A 13 year old with a probability of 0.8 and 0.8 again.", ["13", "0.8"]),
        ("The ratio was 3, above the range.", []),
        ("The ratio was 4, above the range.", ["4"]),
    ],
)
def test_numbers_match_at_the_precision_the_claim_states(claim, missing):
    known = _with_percent_forms(_numbers(FINDINGS))
    assert _ungrounded_numbers(claim, known) == missing


def test_a_number_given_only_in_the_prompt_templates_is_grounded():
    src = [chunk("Internal validation of the model used cross validation.")]
    claim = "Internal validation of the model gave an AUC of 0.650."
    assert verify(claim, src)[0].is_supported is False
    assert (
        verify(claim, src, prompt_text="Internal validation: AUC 0.650")[0].is_supported
        is True
    )


def test_a_fabricated_number_is_flagged_even_when_the_sentence_is_on_topic():
    src = [chunk("Entirely distinct vocabulary in the evidence passage qqq.")]
    claim = "Paraphrased wording stating that 85 percent show this zzz."
    on_topic = _pair_embedder([1.0, 0.0], [1.0, 0.0])

    strict = verify(claim, src, ReportVerifier(embedder=on_topic))
    assert strict[0].is_supported is False
    assert strict[0].reason == "unverified number (85)"

    # The earlier behaviour: similarity alone let the number through.
    lenient = verify(claim, src, ReportVerifier(embedder=on_topic, strict_numbers=False))
    assert lenient[0].is_supported is True


def test_citation_of_a_passage_that_does_not_exist_is_flagged():
    src = [chunk("Elevated theta beta ratio is associated with attentional dysregulation.")]
    grounded = "Elevated theta beta ratio is associated with attentional dysregulation"

    assert verify(f"{grounded} [1].", src)[0].is_supported is True

    bad = verify(f"{grounded} [1, 7].", src)[0]
    assert bad.is_supported is False
    assert bad.reason == "citation out of range ([7])"
    assert bad.supporting_source is None

    # A section with no evidence at all cannot cite anything.
    assert verify(f"{grounded} [1].", [])[0].reason.startswith("citation out of range ([1])")


def test_warning_names_the_reason():
    section = GeneratedSection(
        title="Summary",
        content="About 85 of every 100 children show an elevated theta beta ratio [4].",
        supporting_chunks=[chunk("An elevated theta beta ratio is seen in some children.")],
        confidence_score=0.8,
    )
    report = ReportVerifier().verify_report(GeneratedReport(sections=[section]))
    assert report.warnings == [
        "[Summary] citation out of range ([4]); unverified number (85, 100): "
        "About 85 of every 100 children show an elevated theta beta ratio [4]."
    ]


def test_an_empty_section_is_a_warning_with_no_confidence():
    section = GeneratedSection(
        title="Recommendations",
        content="  ",
        supporting_chunks=[chunk("Theta beta ratio reflects cortical arousal.")],
        confidence_score=0.8,
    )
    report = ReportVerifier().verify_report(GeneratedReport(sections=[section]))
    assert report.warnings == ["[Recommendations] section is empty"]
    assert report.sections[0].confidence_score == 0.0
    assert report.overall_confidence == 0.0


def test_abbreviations_do_not_split_a_sentence():
    text = (
        "Arns et al. (2013) found that the effect size had declined over time. "
        "This holds for several markers, e.g. the theta beta ratio in children."
    )
    claims = ReportVerifier()._split_claims(text)
    assert len(claims) == 2
    assert claims[0].startswith("Arns et al. (2013) found")


def test_each_section_is_embedded_in_one_call():
    calls = []

    def embedder(texts):
        calls.append(len(texts))
        return [[1.0, 0.0]] * len(texts)

    text = " ".join(f"Sentence {w} about theta beta ratio frontal activity." for w in "abcdefghij")
    src = [chunk("theta beta"), chunk("frontal"), chunk("ratio")]
    section = GeneratedSection(title="S", content=text, supporting_chunks=src)
    report = GeneratedReport(sections=[section, section.model_copy()])

    ReportVerifier(embedder=embedder).verify_report(report, inputs_text=FINDINGS)
    # The four input lines once for the report, then ten claims plus three
    # passages for each section.
    assert calls == [4, 13, 13]
