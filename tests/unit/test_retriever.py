import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from core.retriever import (
    MAX_QUERY_FINDINGS,
    Retriever,
    VectorStore,
    _split_into_chunks,
    case_query,
    default_queries,
)
from core.schema import ClinicalFinding, ClinicalFindings


class FakeModel:
    """Deterministic bag-of-words embedder over a fixed vocabulary."""

    VOCAB = ["theta", "beta", "ratio", "glucose", "insulin", "frontal"]

    def encode(self, texts, show_progress_bar=False):
        vectors = []
        for t in texts:
            low = t.lower()
            vectors.append([float(low.count(w)) for w in self.VOCAB])
        return np.asarray(vectors, dtype=np.float32)


def make_store(texts):
    from core.retriever import _Document

    store = VectorStore(name="test")
    store._model = FakeModel()
    for i, text in enumerate(texts):
        store._documents.append(
            _Document(f"doc::{i}", text, f"doc{i}.txt", {"citation": f"doc{i}"})
        )
    store.embed_documents()
    return store


def test_split_into_chunks_packs_paragraphs():
    text = "a" * 500 + "\n\n" + "b" * 500 + "\n\n" + "c" * 100
    chunks = _split_into_chunks(text, target_chars=800)
    assert len(chunks) == 2


def test_split_ignores_blank_paragraphs():
    assert _split_into_chunks("\n\n  \n\n") == []


def test_search_ranks_by_similarity():
    store = make_store(
        [
            "theta beta ratio frontal",
            "glucose insulin levels",
            "theta theta beta",
        ]
    )
    hits = store.search("theta beta ratio", top_k=2)
    assert len(hits) == 2
    assert hits[0].relevance_score >= hits[1].relevance_score
    assert "theta" in hits[0].content


def test_search_empty_store_returns_nothing():
    store = VectorStore(name="empty")
    store._model = FakeModel()
    assert store.search("anything") == []


def test_save_and_load_index(tmp_path):
    store = make_store(["theta beta ratio", "glucose insulin"])
    path = tmp_path / "idx.pkl"
    store.save_index(path)

    restored = VectorStore()
    restored.load_index(path)
    assert len(restored) == 2
    restored._model = FakeModel()
    assert restored.search("theta")[0].content == "theta beta ratio"


def test_load_index_refuses_a_pickle_without_running_it(tmp_path):
    marker = tmp_path / "executed"

    class Payload:
        def __reduce__(self):
            return (Path.write_text, (marker, "ran"))

    path = tmp_path / "idx.pkl"
    path.write_bytes(pickle.dumps(Payload()))

    with pytest.raises(ValueError, match="not a clinical-rag index"):
        VectorStore().load_index(path)
    assert not marker.exists()


def test_load_index_refuses_files_it_did_not_write(tmp_path):
    garbage = tmp_path / "garbage.npz"
    garbage.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="not a clinical-rag index"):
        VectorStore().load_index(garbage)

    foreign = tmp_path / "foreign.npz"
    with foreign.open("wb") as fh:
        np.savez(fh, embeddings=np.zeros((1, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="not a clinical-rag index"):
        VectorStore().load_index(foreign)


@pytest.mark.parametrize(
    "change",
    [
        {"version": 99},
        {"name": 5},
        {"documents": [{"chunk_id": 1, "content": "c", "source": "s"}]},
        {"documents": [{"chunk_id": "a", "content": "c", "source": "s", "metadata": []}]},
        {"documents": [{"content": "c"}]},
    ],
)
def test_load_index_refuses_a_malformed_description(tmp_path, change):
    meta = {
        "format": "clinical-rag-index",
        "version": 1,
        "name": "kb",
        "model_name": "m",
        "documents": [],
    }
    meta.update(change)
    path = tmp_path / "idx.npz"
    encoded = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    with path.open("wb") as fh:
        np.savez(fh, embeddings=np.zeros((1, 2), dtype=np.float32), meta=encoded)
    with pytest.raises(ValueError, match="not a clinical-rag index"):
        VectorStore().load_index(path)


def test_load_index_refuses_mismatched_embeddings(tmp_path):
    store = make_store(["theta beta ratio", "glucose insulin"])
    store._embeddings = store._embeddings[:1]
    path = tmp_path / "idx.npz"
    store.save_index(path)
    with pytest.raises(ValueError, match="inconsistent"):
        VectorStore().load_index(path)


def test_save_index_writes_to_the_exact_path(tmp_path):
    store = make_store(["theta beta ratio"])
    path = tmp_path / "nested" / "index.bin"
    store.save_index(path)
    assert path.exists()
    assert [p.name for p in path.parent.iterdir()] == ["index.bin"]


def test_chunk_metadata_holds_no_absolute_path(tmp_path):
    (tmp_path / "paper.txt").write_text("theta beta ratio")
    store = VectorStore(name="kb")
    store._model = FakeModel()
    store.load_documents(tmp_path)
    store.embed_documents()

    hit = store.search("theta")[0]
    assert hit.chunk_id == "paper::0"
    assert hit.source == "paper.txt"
    assert hit.metadata["path"] == "paper.txt"
    assert str(tmp_path) not in str(hit.metadata)


def test_chunk_ids_stay_unique_for_files_sharing_a_stem(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "notes.txt").write_text("theta beta ratio")
    (tmp_path / "notes.txt").write_text("glucose insulin")
    (tmp_path / "notes.md").write_text("frontal theta")
    store = VectorStore(name="kb")
    store.load_documents(tmp_path)

    ids = [d.chunk_id for d in store._documents]
    assert len(ids) == len(set(ids)) == 3
    assert "a/notes::0" in ids


def test_split_breaks_an_oversized_paragraph_at_sentences():
    sentence = "Theta power was higher over frontal sites in this sample. "
    chunks = _split_into_chunks(sentence * 40, target_chars=800)
    assert len(chunks) > 1
    assert all(len(c) <= 800 for c in chunks)
    assert all(c.endswith(".") for c in chunks)


def test_split_cuts_text_with_no_sentence_boundary():
    chunks = _split_into_chunks("a" * 2000, target_chars=800)
    assert [len(c) for c in chunks] == [800, 800, 400]


def test_retriever_dedup_keeps_higher_score():
    s1 = make_store(["theta beta ratio frontal"])
    s2 = make_store(["theta beta ratio frontal"])
    retriever = Retriever([s1, s2])
    # identical chunk_id across stores collapses to one entry
    hits = retriever.retrieve("theta beta", top_k=5)
    ids = [h.chunk_id for h in hits]
    assert len(ids) == len(set(ids))


def test_retrieve_for_sections_keys():
    store = make_store(["theta beta", "glucose"])
    retriever = Retriever([store])
    out = retriever.retrieve_for_sections(["A", "B"], top_k=1)
    assert set(out) == {"A", "B"}
    assert all(len(v) <= 1 for v in out.values())


def bundle(*findings):
    return ClinicalFindings(domain="d", findings=list(findings))


def test_case_query_names_flagged_findings_first_in_readable_form():
    findings = bundle(
        ClinicalFinding(name="LDL_cholesterol", value=98, status="normal"),
        ClinicalFinding(name="Fz_theta_beta_ratio", value=3.2, status="abnormal"),
        ClinicalFinding(name="C3_alpha_rel", value=0.2, status="ungraded"),
        ClinicalFinding(name="Fz_theta_beta_ratio", value=3.2, status="borderline"),
    )
    assert case_query(findings) == "Fz theta beta ratio, C3 alpha rel, LDL cholesterol"


def test_case_query_is_bounded_and_empty_without_findings():
    many = bundle(*[ClinicalFinding(name=f"feature_{i}", value=i) for i in range(30)])
    assert len(case_query(many).split(", ")) == MAX_QUERY_FINDINGS
    assert case_query(bundle()) == ""


def test_default_queries_are_the_title_and_the_case():
    findings = bundle(ClinicalFinding(name="TBR_Fz", value=3.2, status="abnormal"))
    assert default_queries("Summary", findings) == ["Summary", "TBR Fz"]
    assert default_queries("Summary", bundle()) == ["Summary"]


def test_retrieve_multi_takes_hits_from_each_query_in_turn():
    store = make_store(
        [
            "theta theta theta",
            "theta beta",
            "glucose glucose glucose",
            "glucose insulin",
            "frontal",
        ]
    )
    retriever = Retriever([store])
    hits = retriever.retrieve_multi(["theta", "glucose"], top_k=4)
    assert [h.content for h in hits] == [
        "theta theta theta",
        "glucose glucose glucose",
        "theta beta",
        "glucose insulin",
    ]


def test_retrieve_multi_keeps_one_copy_with_the_best_score():
    store = make_store(["theta beta ratio", "glucose insulin"])
    retriever = Retriever([store])
    hits = retriever.retrieve_multi(["theta", "theta beta ratio"], top_k=2)
    assert [h.chunk_id for h in hits] == ["doc::0", "doc::1"]
    assert hits[0].relevance_score == max(
        retriever.retrieve("theta", 1)[0].relevance_score,
        retriever.retrieve("theta beta ratio", 1)[0].relevance_score,
    )


def test_retrieve_multi_with_one_query_matches_retrieve():
    store = make_store(["theta beta ratio frontal", "glucose insulin", "theta theta beta"])
    retriever = Retriever([store])
    assert retriever.retrieve_multi(["theta beta"], top_k=2) == retriever.retrieve("theta beta", 2)


def test_retrieve_for_sections_uses_the_given_queries():
    store = make_store(["theta beta", "glucose insulin"])
    retriever = Retriever([store])
    out = retriever.retrieve_for_sections(
        ["A", "B"], top_k=1, queries={"A": ["glucose"], "B": []}
    )
    assert out["A"][0].content == "glucose insulin"
    # No query for B: it falls back to its title.
    assert out["B"] == retriever.retrieve("B", 1)
