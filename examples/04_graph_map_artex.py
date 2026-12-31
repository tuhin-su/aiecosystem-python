"""Example 04: Artex-Style GraphMap (Parallel Supersteps, Cycles, Reducers, Checkpoints & Exports)."""

from __future__ import annotations

import sys
import tempfile

from _demo_backend import get_brain
from aiecosystem import Agent, GraphMap


def main() -> None:
    brain = get_brain(live="--live" in sys.argv)
    writer = Agent(brain, name="writer")

    g = GraphMap("artex_demo", reducers={"trace_log": lambda old, new: [*old, *new]})
    g.add_node("ingest", lambda s: {"attempt": s.get("attempt", 0) + 1, "trace_log": ["ingest"]})
    g.add_node("branch_a", lambda s: {"a": "done", "trace_log": ["branch_a"]})
    g.add_node("branch_b", lambda s: {"b": "done", "trace_log": ["branch_b"]})
    g.add_node("writer", writer)

    g.set_entry_point("ingest")
    g.add_conditional_edges(
        "ingest",
        lambda s: "retry" if s["attempt"] < 2 else "fanout",
        {"retry": "ingest", "fanout": "branch_a"},
    )
    g.add_parallel_edges("branch_a", ["branch_b", "writer"])
    g.set_finish_point("branch_b")
    g.set_finish_point("writer")

    compiled = g.compile()
    with tempfile.TemporaryDirectory() as tmp:
        result = compiled.invoke({"input": "Summarize Artex GraphMap", "trace_log": []}, checkpoint_dir=tmp)
        print("Final state:", result.state["trace_log"], "elapsed_ms:", result.elapsed_ms)
        print("Writer output:", result.state["output"])
        print("\nASCII Map:\n" + compiled.to_ascii())
        print("\nMermaid Map:\n" + compiled.to_mermaid(result.trace))


if __name__ == "__main__":
    main()
