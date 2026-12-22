"""Local, dependency-light retrieval over plain-text knowledge bases.

Embeddings are computed with sentence-transformers so the whole thing runs
offline. The vector store is a thin wrapper around a numpy matrix; for the
corpus sizes we expect (a few hundred chunks per domain) a brute-force cosine
search is plenty and saves us a heavyweight vector DB dependency.
"""

from __future__ import annotations

import json
import logging
import re
import zipfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

from core.schema import RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_SUPPORTED_SUFFIXES = {".txt", ".md"}
# Roughly a paragraph. Tuned by eye on the bundled corpora, not sacred.
_CHUNK_TARGET_CHARS = 800
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")

# Marker and layout version written into every saved index.
_INDEX_FORMAT = "clinical-rag-index"
_INDEX_VERSION = 1


def _split_long_paragraph(paragraph: str, target_chars: int) -> list[str]:
    """Break a paragraph that is over budget at sentence boundaries.

    The embedding model truncates its input, so an oversized paragraph would
    be indexed by its opening only. A sentence that is itself over budget is
    cut at the budget, since there is no better boundary to use.
    """
    if len(paragraph) <= target_chars:
        return [paragraph]
    pieces: list[str] = []
    buffer = ""
    for sentence in _SENTENCE_BOUNDARY.split(paragraph):
        while len(sentence) > target_chars:
            if buffer:
                pieces.append(buffer)
                buffer = ""
            pieces.append(sentence[:target_chars])
            sentence = sentence[target_chars:]
        if buffer and len(buffer) + 1 + len(sentence) > target_chars:
            pieces.append(buffer)
            buffer = sentence
        else:
            buffer = f"{buffer} {sentence}" if buffer else sentence
    if buffer:
        pieces.append(buffer)
    return pieces


def _split_into_chunks(text: str, target_chars: int = _CHUNK_TARGET_CHARS) -> list[str]:
    """Split on blank lines, then greedily pack paragraphs up to a budget."""
    paragraphs = [
        piece
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
        for piece in _split_long_paragraph(p.strip(), target_chars)
    ]
    chunks: list[str] = []
    buffer = ""
    for para in paragraphs:
        if buffer and len(buffer) + len(para) > target_chars:
            chunks.append(buffer.strip())
            buffer = para
        else:
            buffer = f"{buffer}\n\n{para}" if buffer else para
    if buffer.strip():
        chunks.append(buffer.strip())
    return chunks


class _Document:
    __slots__ = ("chunk_id", "content", "source", "metadata")

    def __init__(self, chunk_id: str, content: str, source: str, metadata: dict):
        self.chunk_id = chunk_id
        self.content = content
        self.source = source
        self.metadata = metadata


class VectorStore:
    """An in-memory embedded corpus for one knowledge domain.

    The embedding model is loaded lazily so that constructing a store (for
    example to immediately ``load_index``) does not pull sentence-transformers
    into memory unless we actually need to embed.
    """

    def __init__(self, name: str = "default", model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.name = name
        self.model_name = model_name
        self._documents: list[_Document] = []
        self._embeddings: Optional[np.ndarray] = None
        self._model = None

    @property
    def model(self):
        if self._model is None:
            # Imported here so test code can run without the heavy dependency
            # as long as it stubs out embedding.
            from sentence_transformers import SentenceTransformer

            logger.info("loading embedding model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def __len__(self) -> int:
        return len(self._documents)

    def load_documents(self, path: Path) -> None:
        """Read every ``.txt``/``.md`` file under ``path`` and chunk it.

        Args:
            path: Directory to scan recursively. Missing directories raise so
                misconfiguration fails loudly rather than silently retrieving
                nothing.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"knowledge path does not exist: {path}")

        files = sorted(
            p for p in path.rglob("*") if p.suffix.lower() in _SUPPORTED_SUFFIXES
        )
        seen_ids: set[str] = set()
        for file in files:
            # Relative to the knowledge folder: chunk metadata travels with
            # the report, and the server's directory layout must not.
            relative = file.relative_to(path)
            # A top-level file keeps its bare stem as id. Files that share a
            # stem (in different folders, or as .txt and .md) stay distinct.
            file_id = relative.with_suffix("").as_posix()
            if file_id in seen_ids:
                file_id = relative.as_posix()
            seen_ids.add(file_id)
            text = file.read_text(encoding="utf-8")
            for i, chunk in enumerate(_split_into_chunks(text)):
                self._documents.append(
                    _Document(
                        chunk_id=f"{file_id}::{i}",
                        content=chunk,
                        source=file.name,
                        metadata={
                            "path": relative.as_posix(),
                            "citation": file.stem,
                        },
                    )
                )
        logger.info(
            "loaded %d chunks from %d files in %s",
            len(self._documents),
            len(files),
            path,
        )

    def embed_documents(self) -> None:
        """Compute and L2-normalise embeddings for all loaded chunks."""
        if not self._documents:
            logger.warning("embed_documents called with no documents loaded")
            self._embeddings = np.empty((0, 0), dtype=np.float32)
            return
        contents = [d.content for d in self._documents]
        vectors = np.asarray(
            self.model.encode(contents, show_progress_bar=False),
            dtype=np.float32,
        )
        self._embeddings = _normalize(vectors)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return the ``top_k`` most similar chunks by cosine similarity."""
        if self._embeddings is None or self._embeddings.size == 0:
            return []
        query_vec = _normalize(
            np.asarray(self.model.encode([query]), dtype=np.float32)
        )
        scores = (self._embeddings @ query_vec.T).ravel()
        k = min(top_k, len(scores))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [self._to_chunk(i, float(scores[i])) for i in top_idx]

    def save_index(self, path: Path) -> None:
        """Persist documents and embeddings to a single ``.npz`` archive.

        The archive holds the embedding matrix and a JSON description of the
        chunks. Nothing in it is executable, unlike the pickle file earlier
        versions wrote. The file is written to ``path`` exactly as given.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": _INDEX_FORMAT,
            "version": _INDEX_VERSION,
            "name": self.name,
            "model_name": self.model_name,
            "documents": [
                {
                    "chunk_id": d.chunk_id,
                    "content": d.content,
                    "source": d.source,
                    "metadata": d.metadata,
                }
                for d in self._documents
            ],
        }
        embeddings = (
            self._embeddings
            if self._embeddings is not None
            else np.empty((0, 0), dtype=np.float32)
        )
        encoded_meta = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        with path.open("wb") as fh:
            np.savez(fh, embeddings=embeddings, meta=encoded_meta)
        logger.info("saved index '%s' to %s", self.name, path)

    def load_index(self, path: Path) -> None:
        """Restore a previously saved index.

        Raises:
            ValueError: If the file is not an index written by
                :meth:`save_index`. That includes the pickle files earlier
                versions wrote: unpickling runs whatever code the file
                carries, so they are refused and the index must be rebuilt.
        """
        path = Path(path)
        try:
            with np.load(path, allow_pickle=False) as archive:
                embeddings = np.asarray(archive["embeddings"], dtype=np.float32)
                meta = json.loads(archive["meta"].tobytes().decode("utf-8"))
            documents = _documents_from_meta(meta)
        except (ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
            raise ValueError(
                f"{path} is not a clinical-rag index. Indices saved by earlier "
                "versions were pickle files and are no longer loaded; rebuild "
                "the index with load_documents(), embed_documents() and "
                "save_index()."
            ) from exc
        if documents and (embeddings.ndim != 2 or embeddings.shape[0] != len(documents)):
            raise ValueError(
                f"{path} is inconsistent: {len(documents)} chunks but an "
                f"embedding matrix of shape {embeddings.shape}"
            )
        self.name = meta["name"]
        self.model_name = meta["model_name"]
        self._documents = documents
        self._embeddings = embeddings
        logger.info("loaded index '%s' (%d chunks)", self.name, len(self._documents))

    def _to_chunk(self, index: int, score: float) -> RetrievedChunk:
        doc = self._documents[index]
        return RetrievedChunk(
            content=doc.content,
            source=doc.source,
            relevance_score=max(0.0, min(1.0, (score + 1.0) / 2.0)),
            chunk_id=doc.chunk_id,
            metadata={**doc.metadata, "store": self.name},
        )


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _documents_from_meta(meta: Any) -> list[_Document]:
    """Rebuild the chunk list from an index's JSON description.

    Raises:
        ValueError: If the description is not the expected shape.
    """
    if not isinstance(meta, dict) or meta.get("format") != _INDEX_FORMAT:
        raise ValueError("missing index format marker")
    if meta.get("version") != _INDEX_VERSION:
        raise ValueError(f"unsupported index version: {meta.get('version')!r}")
    if not isinstance(meta.get("name"), str) or not isinstance(meta.get("model_name"), str):
        raise ValueError("index name and model name must be strings")
    documents: list[_Document] = []
    for entry in meta["documents"]:
        chunk_id, content, source = entry["chunk_id"], entry["content"], entry["source"]
        metadata = entry.get("metadata") or {}
        if not all(isinstance(v, str) for v in (chunk_id, content, source)):
            raise ValueError("chunk id, content and source must be strings")
        if not isinstance(metadata, dict):
            raise ValueError("chunk metadata must be an object")
        documents.append(_Document(chunk_id, content, source, metadata))
    return documents


class Retriever:
    """Fan-out retrieval across one or more :class:`VectorStore` instances."""

    def __init__(self, stores: Optional[list[VectorStore]] = None):
        self.stores: list[VectorStore] = stores or []

    def add_store(self, store: VectorStore) -> None:
        self.stores.append(store)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Search every store, drop duplicates, and keep the best ``top_k``.

        Dedup is by ``chunk_id``; when the same chunk surfaces from more than
        one store we keep the higher-scoring hit.
        """
        best: dict[str, RetrievedChunk] = {}
        for store in self.stores:
            for chunk in store.search(query, top_k):
                existing = best.get(chunk.chunk_id)
                if existing is None or chunk.relevance_score > existing.relevance_score:
                    best[chunk.chunk_id] = chunk
        ranked = sorted(best.values(), key=lambda c: c.relevance_score, reverse=True)
        return ranked[:top_k]

    def retrieve_for_sections(
        self, sections: list[str], top_k: int = 5
    ) -> dict[str, list[RetrievedChunk]]:
        """Retrieve chunks keyed by report section.

        Each section title doubles as the query. That is deliberately simple;
        an adapter that wants richer per-section queries can compose them
        before calling in.
        """
        return {section: self.retrieve(section, top_k) for section in sections}
