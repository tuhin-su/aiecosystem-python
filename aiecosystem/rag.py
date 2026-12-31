"""High-speed pure-stdlib Hybrid RAG engine (Dense + BM25 + RRF + SQLite persistence)."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import uuid
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from operator import mul
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .types import AIEcosystemError, ChatResult, open_sqlite

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Fast lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


def chunk_text(
    text: str,
    *,
    chunk_size: int = 800,
    overlap: int = 120,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
) -> list[str]:
    """Recursively split text into overlapping chunks preferring natural boundaries."""
    clean = text.strip()
    if not clean:
        return []
    if chunk_size <= 0:
        raise AIEcosystemError("chunk_size must be > 0")
    overlap = max(0, min(overlap, chunk_size - 1))
    if len(clean) <= chunk_size:
        return [clean]

    chunks: list[str] = []
    start = 0
    n = len(clean)
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            split_at = -1
            for sep in separators:
                pos = clean.rfind(sep, start + max(1, chunk_size // 3), end)
                if pos != -1:
                    split_at = pos + len(sep)
                    break
            if split_at > start:
                end = split_at
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = end - overlap
        start = next_start if next_start > start else end
    return chunks


@dataclass
class Document:
    """Input document for RAG ingestion."""

    text: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkRecord:
    """Indexed chunk stored in RAM (and optionally SQLite)."""

    id: str
    doc_id: str
    text: str
    metadata: dict[str, Any]
    vector: tuple[float, ...] | None = None
    tokens: list[str] = field(default_factory=list)


@dataclass
class SearchHit:
    """Single ranked retrieval hit."""

    id: str
    doc_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    dense_score: float = 0.0
    sparse_score: float = 0.0


@dataclass
class RAGAnswer:
    """Grounded answer produced by RAGIndex.query()."""

    text: str
    hits: list[SearchHit]
    chat_result: ChatResult | None = None


def _normalize_float32(vec: Sequence[float]) -> tuple[float, ...]:
    n2 = sum(map(mul, vec, vec))
    if n2 <= 0.0:
        return tuple(0.0 for _ in vec)
    inv = 1.0 / math.sqrt(n2)
    return tuple(array("f", (x * inv for x in vec)))


def _matches_where(
    metadata: dict[str, Any],
    where: dict[str, Any] | Callable[[dict[str, Any]], bool] | None,
) -> bool:
    if where is None:
        return True
    if callable(where):
        return bool(where(metadata))
    for k, v in where.items():
        if metadata.get(k) != v:
            return False
    return True


class BM25Index:
    """In-memory inverted-index BM25 scorer."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._postings: dict[str, dict[int, int]] = defaultdict(dict)
        self._doc_len: dict[int, int] = {}
        self._total_len: int = 0

    @property
    def doc_count(self) -> int:
        return len(self._doc_len)

    def add(self, idx: int, tokens: list[str]) -> None:
        if idx in self._doc_len:
            self.remove(idx)
        self._doc_len[idx] = len(tokens)
        self._total_len += len(tokens)
        counts = Counter(tokens)
        for tok, tf in counts.items():
            self._postings[tok][idx] = tf

    def remove(self, idx: int) -> None:
        old_len = self._doc_len.pop(idx, None)
        if old_len is not None:
            self._total_len -= old_len
        empty_tokens: list[str] = []
        for tok, plist in self._postings.items():
            if idx in plist:
                del plist[idx]
                if not plist:
                    empty_tokens.append(tok)
        for tok in empty_tokens:
            del self._postings[tok]

    def score_all(self, query_tokens: list[str], allowed: set[int] | None = None) -> dict[int, float]:
        n_docs = len(self._doc_len)
        if n_docs == 0 or not query_tokens:
            return {}
        avgdl = self._total_len / n_docs if self._total_len > 0 else 1.0
        scores: dict[int, float] = defaultdict(float)
        for tok in set(query_tokens):
            plist = self._postings.get(tok)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_idx, tf in plist.items():
                if allowed is not None and doc_idx not in allowed:
                    continue
                dl = self._doc_len[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class RAGIndex:
    """Fast local Hybrid RAG index (Dense float32 vectors + BM25 + RRF + SQLite persistence)."""

    def __init__(
        self,
        brain: Any = None,
        *,
        embed_model: str | None = None,
        embed_fn: Callable[[list[str], str], list[list[float]]] | None = None,
        chunk_size: int = 800,
        overlap: int = 120,
        persist_path: str | Path | None = None,
    ) -> None:
        self.brain = brain
        self.embed_model = embed_model
        self._embed_fn = embed_fn
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.persist_path = Path(persist_path) if persist_path is not None else None

        self._chunks: list[ChunkRecord] = []
        self._id_to_idx: dict[str, int] = {}
        self._bm25 = BM25Index()
        self._lock = threading.RLock()

        if self.persist_path is not None and self.persist_path.is_file():
            self.load(self.persist_path)

    def __len__(self) -> int:
        return len(self._chunks)

    def _compute_embeddings(self, texts: list[str], task_type: str) -> list[tuple[float, ...]] | None:
        if not texts:
            return []
        if self._embed_fn is not None:
            vecs = self._embed_fn(texts, task_type)
            return [_normalize_float32(v) for v in vecs]
        if self.brain is not None:
            try:
                res = self.brain.embed(texts, task_type=task_type, model=self.embed_model)
                return [_normalize_float32(v) for v in res.vectors]
            except Exception:
                return None
        return None

    def add_text(
        self,
        text: str,
        *,
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        embed: bool = True,
    ) -> list[str]:
        return self.add_documents(
            [Document(text=text, id=doc_id or uuid.uuid4().hex[:12], metadata=dict(metadata or {}))],
            embed=embed,
        )

    def add_documents(
        self,
        documents: Iterable[Document | str | dict[str, Any]],
        *,
        embed: bool = True,
        batch_size: int = 64,
    ) -> list[str]:
        pending_records: list[ChunkRecord] = []
        for item in documents:
            if isinstance(item, str):
                doc = Document(text=item)
            elif isinstance(item, dict):
                doc = Document(
                    text=str(item.get("text") or ""),
                    id=str(item.get("id") or uuid.uuid4().hex[:12]),
                    metadata=dict(item.get("metadata") or {}),
                )
            else:
                doc = item

            pieces = chunk_text(doc.text, chunk_size=self.chunk_size, overlap=self.overlap)
            for i, piece in enumerate(pieces):
                cid = f"{doc.id}#c{i}"
                meta = dict(doc.metadata)
                meta.setdefault("chunk_index", i)
                meta.setdefault("doc_id", doc.id)
                pending_records.append(
                    ChunkRecord(
                        id=cid,
                        doc_id=doc.id,
                        text=piece,
                        metadata=meta,
                        tokens=tokenize(piece),
                    )
                )

        if embed and pending_records:
            for start in range(0, len(pending_records), batch_size):
                batch = pending_records[start : start + batch_size]
                vecs = self._compute_embeddings([c.text for c in batch], "search_document")
                if vecs is not None and len(vecs) == len(batch):
                    for rec, vec in zip(batch, vecs):
                        rec.vector = vec

        added_ids: list[str] = []
        with self._lock:
            for rec in pending_records:
                if rec.id in self._id_to_idx:
                    idx = self._id_to_idx[rec.id]
                    self._chunks[idx] = rec
                    self._bm25.add(idx, rec.tokens)
                else:
                    idx = len(self._chunks)
                    self._chunks.append(rec)
                    self._id_to_idx[rec.id] = idx
                    self._bm25.add(idx, rec.tokens)
                added_ids.append(rec.id)

            if self.persist_path is not None and added_ids:
                self.save(self.persist_path)
        return added_ids

    def add_file(
        self,
        path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
        ocr_images: bool = False,
        embed: bool = True,
    ) -> list[str]:
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise AIEcosystemError(f"File does not exist: {p}")
        meta = {"source": str(p), "filename": p.name, **(metadata or {})}
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"):
            if not ocr_images or self.brain is None:
                raise AIEcosystemError(f"Image ingestion for {p} requires brain and ocr_images=True")
            text = self.brain.ocr(p).text
        else:
            text = p.read_text(encoding="utf-8", errors="replace")
        return self.add_text(text, doc_id=p.stem, metadata=meta, embed=embed)

    def add_directory(
        self,
        directory: str | Path,
        *,
        glob: str = "**/*",
        extensions: tuple[str, ...] = (".txt", ".md", ".py", ".json", ".toml", ".yaml", ".yml", ".csv"),
        ocr_images: bool = False,
        embed: bool = True,
    ) -> list[str]:
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise AIEcosystemError(f"Directory does not exist: {root}")
        ext_set = {e.lower() for e in extensions}
        docs: list[Document] = []
        for p in sorted(root.glob(glob)):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf in ext_set:
                text = p.read_text(encoding="utf-8", errors="replace")
            elif ocr_images and suf in (".png", ".jpg", ".jpeg", ".webp") and self.brain is not None:
                text = self.brain.ocr(p).text
            else:
                continue
            docs.append(
                Document(
                    text=text,
                    id=str(p.relative_to(root)),
                    metadata={"source": str(p), "filename": p.name},
                )
            )
        return self.add_documents(docs, embed=embed)

    def _make_hit(
        self,
        idx: int,
        score: float,
        *,
        dense_score: float = 0.0,
        sparse_score: float = 0.0,
    ) -> SearchHit:
        rec = self._chunks[idx]
        return SearchHit(
            id=rec.id,
            doc_id=rec.doc_id,
            text=rec.text,
            score=score,
            metadata=dict(rec.metadata),
            dense_score=dense_score,
            sparse_score=sparse_score,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        where: dict[str, Any] | Callable[[dict[str, Any]], bool] | None = None,
        rrf_k: int = 60,
        min_score: float = 0.0,
    ) -> list[SearchHit]:
        if not self._chunks or top_k <= 0:
            return []

        allowed: set[int] | None = None
        if where is not None:
            allowed = {i for i, c in enumerate(self._chunks) if _matches_where(c.metadata, where)}
            if not allowed:
                return []

        use_sparse = mode in ("hybrid", "sparse", "bm25")
        use_dense = mode in ("hybrid", "dense", "vector", "knn")

        sparse_scores: dict[int, float] = {}
        if use_sparse:
            q_tokens = tokenize(query)
            sparse_scores = self._bm25.score_all(q_tokens, allowed=allowed)

        dense_scores: dict[int, float] = {}
        if use_dense:
            q_vecs = self._compute_embeddings([query], "search_query")
            if q_vecs and len(q_vecs[0]) > 0:
                qv = q_vecs[0]
                indices = allowed if allowed is not None else range(len(self._chunks))
                for idx in indices:
                    cv = self._chunks[idx].vector
                    if cv is not None and len(cv) == len(qv):
                        dense_scores[idx] = sum(map(mul, qv, cv))

        if mode in ("sparse", "bm25"):
            ranked = [
                (idx, sc)
                for idx, sc in sorted(sparse_scores.items(), key=lambda x: x[1], reverse=True)
                if sc >= min_score
            ][:top_k]
            return [self._make_hit(idx, sc, sparse_score=sc) for idx, sc in ranked]

        if mode in ("dense", "vector", "knn"):
            ranked = [
                (idx, sc)
                for idx, sc in sorted(dense_scores.items(), key=lambda x: x[1], reverse=True)
                if sc >= min_score
            ][:top_k]
            return [self._make_hit(idx, sc, dense_score=sc) for idx, sc in ranked]

        # Hybrid Reciprocal Rank Fusion (RRF)
        rrf: dict[int, float] = defaultdict(float)
        if dense_scores:
            for rank, (idx, _) in enumerate(sorted(dense_scores.items(), key=lambda x: x[1], reverse=True), start=1):
                rrf[idx] += 1.0 / (rrf_k + rank)
        if sparse_scores:
            for rank, (idx, _) in enumerate(sorted(sparse_scores.items(), key=lambda x: x[1], reverse=True), start=1):
                rrf[idx] += 1.0 / (rrf_k + rank)

        if not rrf:
            return []
        ranked = [
            (idx, sc)
            for idx, sc in sorted(rrf.items(), key=lambda x: x[1], reverse=True)
            if sc >= min_score
        ][:top_k]
        return [
            self._make_hit(
                idx,
                sc,
                dense_score=dense_scores.get(idx, 0.0),
                sparse_score=sparse_scores.get(idx, 0.0),
            )
            for idx, sc in ranked
        ]

    def knn(
        self,
        query: str,
        *,
        k: int = 3,
        min_similarity: float = 0.35,
        where: dict[str, Any] | Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[SearchHit]:
        """k-Nearest Neighbors semantic retrieval with cosine similarity threshold (BM25 fallback if unembedded)."""
        if not self._chunks or k <= 0:
            return []
        hits = self.search(query, top_k=k, mode="knn", where=where, min_score=min_similarity)
        if hits:
            return hits
        # If no dense vectors exist in the index, fall back to positive-score BM25 matches.
        has_vectors = any(c.vector is not None for c in self._chunks)
        if not has_vectors:
            return self.search(query, top_k=k, mode="bm25", where=where, min_score=1e-6)
        return []

    def query(
        self,
        question: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        where: dict[str, Any] | Callable[[dict[str, Any]], bool] | None = None,
        model: str | None = None,
        system: str | None = None,
        **chat_params: Any,
    ) -> RAGAnswer:
        if self.brain is None:
            raise AIEcosystemError("RAGIndex.query() requires a Brain instance")
        hits = self.search(question, top_k=top_k, mode=mode, where=where)
        context_blocks = [
            f"[{i}] (source={h.metadata.get('source', h.doc_id)}, score={h.score:.4f})\n{h.text}"
            for i, h in enumerate(hits, start=1)
        ]
        context = "\n\n".join(context_blocks) if context_blocks else "(no matching context)"
        sys_prompt = system or (
            "Answer the user question using the provided context. "
            "Cite sources like [1], [2] when applicable, and state clearly if context is insufficient."
        )
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}"
        res = self.brain.chat(user_prompt, model=model, system=sys_prompt, **chat_params)
        return RAGAnswer(text=res.text, hits=hits, chat_result=res)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open_sqlite(target) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    idx INTEGER PRIMARY KEY,
                    id TEXT UNIQUE NOT NULL,
                    doc_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    vector BLOB
                )
                """
            )
            conn.execute("DELETE FROM chunks")
            rows = [
                (
                    i,
                    c.id,
                    c.doc_id,
                    c.text,
                    json.dumps(c.metadata),
                    array("f", c.vector).tobytes() if c.vector is not None else None,
                )
                for i, c in enumerate(self._chunks)
            ]
            conn.executemany(
                "INSERT INTO chunks (idx, id, doc_id, text, metadata, vector) VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
        return target

    def load(self, path: str | Path) -> None:
        src = Path(path)
        if not src.is_file():
            raise AIEcosystemError(f"RAG index file does not exist: {src}")
        self._chunks.clear()
        self._id_to_idx.clear()
        self._bm25 = BM25Index()
        with open_sqlite(src) as conn:
            rows = conn.execute(
                "SELECT idx, id, doc_id, text, metadata, vector FROM chunks ORDER BY idx ASC"
            ).fetchall()
        for idx, cid, doc_id, text, meta_json, vec_blob in rows:
            vec: tuple[float, ...] | None = None
            if vec_blob:
                arr = array("f")
                arr.frombytes(vec_blob)
                vec = tuple(arr)
            tokens = tokenize(text)
            rec = ChunkRecord(
                id=cid,
                doc_id=doc_id,
                text=text,
                metadata=json.loads(meta_json),
                vector=vec,
                tokens=tokens,
            )
            pos = len(self._chunks)
            self._chunks.append(rec)
            self._id_to_idx[cid] = pos
            self._bm25.add(pos, tokens)
