"""Fast Knowledge Graph and GraphRAG engine (pure stdlib + optional SQLite persistence)."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .rag import RAGAnswer, RAGIndex, SearchHit, tokenize
from .types import AIEcosystemError


@dataclass
class Entity:
    id: str
    kind: str = "concept"
    attributes: dict[str, Any] = field(default_factory=dict)
    observations: list[str] = field(default_factory=list)


@dataclass
class Relation:
    source: str
    predicate: str
    target: str
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class KnowledgeGraph:
    """In-memory adjacency-indexed Knowledge Graph with multi-hop traversal and SQLite persistence."""

    def __init__(self, persist_path: str | Path | None = None) -> None:
        self.persist_path = Path(persist_path) if persist_path is not None else None
        self._lock = threading.RLock()
        self.entities: dict[str, Entity] = {}
        self.out_edges: dict[str, list[Relation]] = defaultdict(list)
        self.in_edges: dict[str, list[Relation]] = defaultdict(list)
        if self.persist_path is not None and self.persist_path.is_file():
            self.load(self.persist_path)

    def add_entity(
        self,
        entity_id: str,
        *,
        kind: str = "concept",
        attributes: dict[str, Any] | None = None,
        observations: list[str] | None = None,
    ) -> Entity:
        eid = entity_id.strip()
        if not eid:
            raise AIEcosystemError("entity_id cannot be empty")
        existing = self.entities.get(eid)
        if existing is None:
            ent = Entity(
                id=eid,
                kind=kind,
                attributes=dict(attributes or {}),
                observations=list(observations or []),
            )
            self.entities[eid] = ent
        else:
            if kind and kind != "concept":
                existing.kind = kind
            if attributes:
                existing.attributes.update(attributes)
            if observations:
                for obs in observations:
                    if obs not in existing.observations:
                        existing.observations.append(obs)
            ent = existing
        if self.persist_path is not None:
            self.save(self.persist_path)
        return ent

    def add_relation(
        self,
        source: str,
        predicate: str,
        target: str,
        *,
        weight: float = 1.0,
        metadata: dict[str, Any] | None = None,
        auto_create: bool = True,
        _persist: bool = True,
    ) -> Relation:
        src = source.strip()
        pred = predicate.strip()
        tgt = target.strip()
        if not src or not pred or not tgt:
            raise AIEcosystemError("source, predicate, and target must be non-empty")
        with self._lock:
            if auto_create:
                if src not in self.entities:
                    self.entities[src] = Entity(id=src)
                if tgt not in self.entities:
                    self.entities[tgt] = Entity(id=tgt)
            for rel in self.out_edges[src]:
                if rel.predicate == pred and rel.target == tgt:
                    rel.weight = weight
                    if metadata:
                        rel.metadata.update(metadata)
                    if _persist and self.persist_path is not None:
                        self.save(self.persist_path)
                    return rel
            rel = Relation(
                source=src,
                predicate=pred,
                target=tgt,
                weight=float(weight),
                metadata=dict(metadata or {}),
            )
            self.out_edges[src].append(rel)
            self.in_edges[tgt].append(rel)
            if _persist and self.persist_path is not None:
                self.save(self.persist_path)
            return rel

    def add_triples(self, triples: list[tuple[str, str, str]]) -> list[Relation]:
        with self._lock:
            rels = [self.add_relation(s, p, t, _persist=False) for s, p, t in triples]
            if rels and self.persist_path is not None:
                self.save(self.persist_path)
            return rels

    def query_triples(
        self,
        *,
        source: str | None = None,
        predicate: str | None = None,
        target: str | None = None,
    ) -> list[Relation]:
        if source is not None:
            candidates = self.out_edges.get(source, [])
        elif target is not None:
            candidates = self.in_edges.get(target, [])
        else:
            candidates = [r for rels in self.out_edges.values() for r in rels]
        out: list[Relation] = []
        for r in candidates:
            if source is not None and r.source != source:
                continue
            if predicate is not None and r.predicate != predicate:
                continue
            if target is not None and r.target != target:
                continue
            out.append(r)
        return out

    def neighbors(self, entity_id: str, *, direction: str = "both") -> list[Relation]:
        rels: list[Relation] = []
        if direction in ("out", "both"):
            rels.extend(self.out_edges.get(entity_id, []))
        if direction in ("in", "both"):
            rels.extend(self.in_edges.get(entity_id, []))
        return rels

    def bfs_subgraph(
        self,
        seeds: list[str],
        *,
        max_hops: int = 2,
        max_nodes: int = 50,
    ) -> tuple[list[Entity], list[Relation]]:
        visited: set[str] = set()
        q: deque[tuple[str, int]] = deque()
        for s in seeds:
            if s in self.entities and s not in visited:
                visited.add(s)
                q.append((s, 0))
        rels: list[Relation] = []
        seen_rel: set[tuple[str, str, str]] = set()
        while q and len(visited) < max_nodes:
            node, depth = q.popleft()
            if depth >= max_hops:
                continue
            for r in self.neighbors(node, direction="both"):
                key = (r.source, r.predicate, r.target)
                if key not in seen_rel:
                    seen_rel.add(key)
                    rels.append(r)
                nxt = r.target if r.source == node else r.source
                if nxt not in visited and len(visited) < max_nodes:
                    visited.add(nxt)
                    q.append((nxt, depth + 1))
        ents = [self.entities[eid] for eid in visited if eid in self.entities]
        return ents, rels

    def shortest_path(self, source: str, target: str) -> list[Relation] | None:
        if source not in self.entities or target not in self.entities:
            return None
        if source == target:
            return []
        visited: set[str] = {source}
        q: deque[tuple[str, list[Relation]]] = deque([(source, [])])
        while q:
            node, path = q.popleft()
            for r in self.out_edges.get(node, []):
                if r.target == target:
                    return [*path, r]
                if r.target not in visited:
                    visited.add(r.target)
                    q.append((r.target, [*path, r]))
        return None

    def search_entities(self, query: str, *, top_k: int = 10) -> list[Entity]:
        q_low = query.strip().lower()
        q_toks = set(tokenize(query))
        scored: list[tuple[float, Entity]] = []
        for ent in self.entities.values():
            eid_low = ent.id.lower()
            score = 0.0
            if q_low and q_low == eid_low:
                score += 10.0
            elif q_low and q_low in eid_low:
                score += 5.0
            elif eid_low in q_low:
                score += 4.0
            ent_toks = set(tokenize(f"{ent.id} {ent.kind} {' '.join(ent.observations)}"))
            overlap = len(q_toks & ent_toks)
            if overlap:
                score += float(overlap)
            if score > 0.0:
                scored.append((score, ent))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:top_k]]

    def extract_from_text(
        self,
        brain: Any,
        text: str,
        *,
        model: str | None = None,
    ) -> tuple[list[Entity], list[Relation]]:
        """Use Brain LLM to extract entities and (source, predicate, target) triples from text."""
        prompt = (
            "Extract key entities and relationships from the text below.\n"
            'Return ONLY valid JSON: {"entities": [{"id": "...", "kind": "...", "observations": ["..."]}], '
            '"relations": [{"source": "...", "predicate": "...", "target": "..."}]}.\n\n'
            f"Text:\n{text}"
        )
        res = brain.chat(
            prompt,
            model=model,
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        try:
            data = json.loads(res.text)
        except Exception as exc:
            raise AIEcosystemError(f"Failed to parse extracted knowledge JSON: {exc}") from exc

        added_ents: list[Entity] = []
        for e in data.get("entities") or []:
            if isinstance(e, dict) and e.get("id"):
                added_ents.append(
                    self.add_entity(
                        str(e["id"]),
                        kind=str(e.get("kind") or "concept"),
                        observations=[str(o) for o in (e.get("observations") or [])],
                    )
                )
        added_rels: list[Relation] = []
        for r in data.get("relations") or []:
            if isinstance(r, dict) and r.get("source") and r.get("predicate") and r.get("target"):
                added_rels.append(
                    self.add_relation(
                        str(r["source"]),
                        str(r["predicate"]),
                        str(r["target"]),
                    )
                )
        return added_ents, added_rels

    def to_mermaid(self) -> str:
        def _safe_id(raw: str) -> str:
            return re.sub(r"[^A-Za-z0-9_]", "_", raw) or "node"

        lines = ["graph LR"]
        for eid, ent in self.entities.items():
            safe_id = _safe_id(eid)
            label = eid.replace('"', "'")
            lines.append(f'    {safe_id}["{label} ({ent.kind})"]')
        for rels in self.out_edges.values():
            for r in rels:
                s = _safe_id(r.source)
                t = _safe_id(r.target)
                pred = r.predicate.replace('"', "'")
                lines.append(f'    {s} -->|"{pred}"| {t}')
        return "\n".join(lines)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(target)) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS entities (id TEXT PRIMARY KEY, kind TEXT, attributes TEXT, observations TEXT)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS relations (source TEXT, predicate TEXT, target TEXT, weight REAL, metadata TEXT)"
            )
            conn.execute("DELETE FROM entities")
            conn.execute("DELETE FROM relations")
            conn.executemany(
                "INSERT INTO entities (id, kind, attributes, observations) VALUES (?, ?, ?, ?)",
                [
                    (e.id, e.kind, json.dumps(e.attributes), json.dumps(e.observations))
                    for e in self.entities.values()
                ],
            )
            conn.executemany(
                "INSERT INTO relations (source, predicate, target, weight, metadata) VALUES (?, ?, ?, ?, ?)",
                [
                    (r.source, r.predicate, r.target, r.weight, json.dumps(r.metadata))
                    for rels in self.out_edges.values()
                    for r in rels
                ],
            )
            conn.commit()
        return target

    def load(self, path: str | Path) -> None:
        src = Path(path)
        if not src.is_file():
            raise AIEcosystemError(f"KnowledgeGraph file does not exist: {src}")
        self.entities.clear()
        self.out_edges.clear()
        self.in_edges.clear()
        with sqlite3.connect(str(src)) as conn:
            for eid, kind, attrs_j, obs_j in conn.execute(
                "SELECT id, kind, attributes, observations FROM entities"
            ):
                self.entities[eid] = Entity(
                    id=eid,
                    kind=kind or "concept",
                    attributes=json.loads(attrs_j or "{}"),
                    observations=json.loads(obs_j or "[]"),
                )
            for s, p, t, w, meta_j in conn.execute(
                "SELECT source, predicate, target, weight, metadata FROM relations"
            ):
                rel = Relation(
                    source=s,
                    predicate=p,
                    target=t,
                    weight=float(w),
                    metadata=json.loads(meta_j or "{}"),
                )
                self.out_edges[s].append(rel)
                self.in_edges[t].append(rel)


class KnowledgeBase:
    """Unified GraphRAG combining Hybrid RAGIndex with KnowledgeGraph traversal."""

    def __init__(
        self,
        brain: Any = None,
        *,
        rag: RAGIndex | None = None,
        graph: KnowledgeGraph | None = None,
    ) -> None:
        self.brain = brain
        self.rag = rag if rag is not None else RAGIndex(brain)
        self.graph = graph if graph is not None else KnowledgeGraph()

    def ingest(
        self,
        text: str,
        *,
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        extract_graph: bool = False,
        embed: bool = True,
    ) -> list[str]:
        chunk_ids = self.rag.add_text(text, doc_id=doc_id, metadata=metadata, embed=embed)
        if extract_graph and self.brain is not None:
            self.graph.extract_from_text(self.brain, text)
        return chunk_ids

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        hops: int = 2,
        mode: str = "hybrid",
    ) -> tuple[list[SearchHit], list[Entity], list[Relation]]:
        hits = self.rag.search(query, top_k=top_k, mode=mode)
        seed_entities = [e.id for e in self.graph.search_entities(query, top_k=5)]
        for h in hits:
            for e in self.graph.search_entities(h.text, top_k=2):
                if e.id not in seed_entities:
                    seed_entities.append(e.id)
        ents, rels = self.graph.bfs_subgraph(seed_entities, max_hops=hops)
        return hits, ents, rels

    def query(
        self,
        question: str,
        *,
        top_k: int = 5,
        hops: int = 2,
        model: str | None = None,
        **chat_params: Any,
    ) -> RAGAnswer:
        if self.brain is None:
            raise AIEcosystemError("KnowledgeBase.query() requires a Brain instance")
        hits, ents, rels = self.retrieve(question, top_k=top_k, hops=hops)
        doc_ctx = "\n\n".join(f"[{i}] {h.text}" for i, h in enumerate(hits, start=1))
        kg_lines = [f"- ({r.source}) -[{r.predicate}]-> ({r.target})" for r in rels]
        for e in ents:
            if e.observations:
                kg_lines.append(f"- {e.id} ({e.kind}): {'; '.join(e.observations)}")
        kg_ctx = "\n".join(kg_lines) if kg_lines else "(none)"
        prompt = (
            f"Knowledge Graph Facts:\n{kg_ctx}\n\n"
            f"Retrieved Documents:\n{doc_ctx or '(none)'}\n\n"
            f"Question: {question}"
        )
        res = self.brain.chat(
            prompt,
            model=model,
            system="Answer using both the Knowledge Graph facts and Retrieved Documents.",
            **chat_params,
        )
        return RAGAnswer(text=res.text, hits=hits, chat_result=res)
