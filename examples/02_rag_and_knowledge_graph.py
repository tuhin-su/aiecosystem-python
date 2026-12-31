"""Example 02: Hybrid RAG (Dense + BM25 + RRF + SQLite) and KnowledgeGraph / GraphRAG."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from _demo_backend import get_brain
from aiecosystem import Document, KnowledgeBase, KnowledgeGraph, RAGIndex


def main() -> None:
    brain = get_brain(live="--live" in sys.argv)

    with tempfile.TemporaryDirectory() as tmp:
        rag_db = Path(tmp) / "rag.sqlite"
        kg_db = Path(tmp) / "kg.sqlite"

        # 1. Hybrid RAGIndex with SQLite persistence
        rag = RAGIndex(brain, chunk_size=300, overlap=50, persist_path=rag_db)
        rag.add_documents(
            [
                Document(
                    id="doc_ipc",
                    text="AIEcosystem communicates with aieco-brain over local AF_UNIX sockets.",
                    metadata={"domain": "ipc"},
                ),
                Document(
                    id="doc_rag",
                    text="RAGIndex combines float32 dense vectors with BM25 via Reciprocal Rank Fusion.",
                    metadata={"domain": "rag"},
                ),
            ]
        )
        hits = rag.search("AF_UNIX sockets", top_k=2, mode="hybrid")
        print("RAG top hit:", hits[0].id, f"score={hits[0].score:.4f}")
        knn_hits = rag.knn("AF_UNIX sockets", k=2, min_similarity=0.35)
        print("RAG kNN hits:", [(h.id, round(h.score, 4)) for h in knn_hits])
        print("RAG query:", rag.query("How does AIEcosystem communicate?", top_k=2).text)

        # 2. KnowledgeGraph + GraphRAG (KnowledgeBase)
        kg = KnowledgeGraph(persist_path=kg_db)
        kg.add_entity("AIEcosystem", kind="sdk", observations=["Pure stdlib Python"])
        kg.add_triples(
            [
                ("AIEcosystem", "connects_to", "aieco-brain"),
                ("aieco-brain", "runs", "Qwen3"),
            ]
        )
        print("Shortest path:", [(r.source, r.predicate, r.target) for r in (kg.shortest_path("AIEcosystem", "Qwen3") or [])])
        print("Mermaid:\n" + kg.to_mermaid())

        kb = KnowledgeBase(brain, rag=rag, graph=kg)
        kb.ingest("OrderService connects to PostgresPool.", extract_graph=True)
        ans = kb.query("What does OrderService connect to?", top_k=2, hops=2)
        print("GraphRAG answer:", ans.text)


if __name__ == "__main__":
    main()
