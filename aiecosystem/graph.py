"""Artex-style GraphMap workflow engine: StateGraph, parallel supersteps, cycles, tracing, and map export."""

from __future__ import annotations

import copy
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from .types import AIEcosystemError

START = "__start__"
END = "__end__"


@dataclass
class GraphNode:
    name: str
    fn: Callable[[dict[str, Any]], dict[str, Any]]
    kind: str = "task"
    description: str = ""


@dataclass
class GraphEdge:
    source: str
    target: str | None = None
    condition: Callable[[dict[str, Any]], str] | None = None
    path_map: dict[str, str] | None = None
    parallel_targets: list[str] | None = None


@dataclass
class GraphTraceStep:
    step: int
    node: str
    elapsed_ms: float
    updated_keys: list[str] = field(default_factory=list)
    next_nodes: list[str] = field(default_factory=list)


@dataclass
class GraphRunResult:
    state: dict[str, Any]
    trace: list[GraphTraceStep] = field(default_factory=list)
    steps_executed: int = 0
    elapsed_ms: float = 0.0


def _adapt_node_callable(target: Any) -> tuple[Callable[[dict[str, Any]], dict[str, Any]], str]:
    if hasattr(target, "run") and hasattr(target, "tools") and hasattr(target, "brain"):
        def _agent_node(state: dict[str, Any]) -> dict[str, Any]:
            prompt = str(state.get("input") or state.get("prompt") or state.get("output") or "")
            res = target.run(prompt)
            return {"output": res.text, "last_agent": getattr(target, "name", "agent")}

        return _agent_node, "agent"
    if callable(target):
        def _fn_node(state: dict[str, Any]) -> dict[str, Any]:
            out = target(state)
            if out is None:
                return {}
            if isinstance(out, dict):
                return out
            return {"output": out}

        return _fn_node, "function"
    raise AIEcosystemError(f"Unsupported graph node target: {type(target)!r}")


class GraphMap:
    """Directed StateGraph / Artex-style GraphMap supporting cycles, conditional routing, and parallel fan-out."""

    def __init__(
        self,
        name: str = "graph_map",
        *,
        reducers: dict[str, Callable[[Any, Any], Any]] | None = None,
    ) -> None:
        self.name = name
        self.reducers: dict[str, Callable[[Any, Any], Any]] = dict(reducers or {})
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []

    def add_node(
        self,
        name: str,
        target: Any,
        *,
        kind: str | None = None,
        description: str = "",
    ) -> GraphMap:
        if name in (START, END):
            raise AIEcosystemError(f"Cannot register reserved node name '{name}'")
        fn, inferred_kind = _adapt_node_callable(target)
        self.nodes[name] = GraphNode(
            name=name,
            fn=fn,
            kind=kind or inferred_kind,
            description=description,
        )
        return self

    def add_edge(self, source: str, target: str) -> GraphMap:
        self.edges.append(GraphEdge(source=source, target=target))
        return self

    def add_conditional_edges(
        self,
        source: str,
        condition: Callable[[dict[str, Any]], str],
        path_map: dict[str, str] | None = None,
    ) -> GraphMap:
        self.edges.append(GraphEdge(source=source, condition=condition, path_map=path_map))
        return self

    def add_parallel_edges(self, source: str, targets: list[str]) -> GraphMap:
        if not targets:
            raise AIEcosystemError("parallel_targets cannot be empty")
        self.edges.append(GraphEdge(source=source, parallel_targets=list(targets)))
        return self

    def set_entry_point(self, node: str) -> GraphMap:
        return self.add_edge(START, node)

    def set_finish_point(self, node: str) -> GraphMap:
        return self.add_edge(node, END)

    def compile(self) -> CompiledGraph:
        for edge in self.edges:
            if edge.source != START and edge.source not in self.nodes:
                raise AIEcosystemError(f"Edge source '{edge.source}' is not a registered node")
            if edge.target is not None and edge.target != END and edge.target not in self.nodes:
                raise AIEcosystemError(f"Edge target '{edge.target}' is not a registered node")
            if edge.parallel_targets:
                for t in edge.parallel_targets:
                    if t != END and t not in self.nodes:
                        raise AIEcosystemError(f"Parallel edge target '{t}' is not a registered node")
            if edge.path_map:
                for t in edge.path_map.values():
                    if t != END and t not in self.nodes:
                        raise AIEcosystemError(f"Conditional target '{t}' is not a registered node")

        entry_targets = [e.target for e in self.edges if e.source == START and e.target]
        if not entry_targets:
            raise AIEcosystemError("GraphMap has no entry point (call set_entry_point or add_edge(START, ...))")
        return CompiledGraph(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "nodes": [
                {"name": n.name, "kind": n.kind, "description": n.description}
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "conditional": e.condition is not None,
                    "path_map": e.path_map,
                    "parallel_targets": e.parallel_targets,
                }
                for e in self.edges
            ],
        }

    def to_mermaid(self, trace: list[GraphTraceStep] | None = None) -> str:
        def _mid(raw: str) -> str:
            if raw in (START, END):
                return raw
            return re.sub(r"[^A-Za-z0-9_]", "_", raw) or "node"

        lines = ["flowchart TD"]
        lines.append(f'    {START}(["START"])')
        lines.append(f'    {END}(["END"])')
        executed_nodes = {t.node for t in (trace or [])}
        for n in self.nodes.values():
            label = f"{n.name} ({n.kind})".replace('"', "'")
            lines.append(f'    {_mid(n.name)}["{label}"]')
        for e in self.edges:
            src = _mid(e.source)
            if e.target is not None:
                lines.append(f"    {src} --> {_mid(e.target)}")
            elif e.parallel_targets:
                for t in e.parallel_targets:
                    lines.append(f"    {src} -. parallel .-> {_mid(t)}")
            elif e.condition is not None:
                if e.path_map:
                    for key, tgt in e.path_map.items():
                        lines.append(f'    {src} -->|"{key}"| {_mid(tgt)}')
                else:
                    lines.append(f"    {src} -. conditional .-> {END}")
        if executed_nodes:
            for node_name in sorted(executed_nodes):
                if node_name in self.nodes:
                    lines.append(f"    style {_mid(node_name)} fill:#1f6feb,color:#ffffff")
        return "\n".join(lines)

    def to_dot(self) -> str:
        lines = [f'digraph "{self.name}" {{', "    rankdir=TB;"]
        for n in self.nodes.values():
            lines.append(f'    "{n.name}" [label="{n.name}\\n({n.kind})"];')
        for e in self.edges:
            if e.target is not None:
                lines.append(f'    "{e.source}" -> "{e.target}";')
            elif e.parallel_targets:
                for t in e.parallel_targets:
                    lines.append(f'    "{e.source}" -> "{t}" [style=dashed,label="parallel"];')
            elif e.path_map:
                for k, t in e.path_map.items():
                    lines.append(f'    "{e.source}" -> "{t}" [label="{k}"];')
        lines.append("}")
        return "\n".join(lines)

    def to_ascii(self) -> str:
        lines = [f"=== GraphMap: {self.name} ==="]
        for e in self.edges:
            if e.target is not None:
                lines.append(f"  [{e.source}] ---> [{e.target}]")
            elif e.parallel_targets:
                tgts = ", ".join(f"[{t}]" for t in e.parallel_targets)
                lines.append(f"  [{e.source}] ==parallel==> {tgts}")
            elif e.path_map:
                for k, t in e.path_map.items():
                    lines.append(f"  [{e.source}] --({k})--> [{t}]")
            else:
                lines.append(f"  [{e.source}] --(cond)--> ?")
        return "\n".join(lines)


def _safe_copy_state(state: dict[str, Any] | None) -> dict[str, Any]:
    raw = state or {}
    try:
        return copy.deepcopy(raw)
    except TypeError:
        return dict(raw)


class CompiledGraph:
    """Executable compiled GraphMap with parallel supersteps, state reducers, and tracing."""

    def __init__(self, graph: GraphMap) -> None:
        self.graph = graph
        self._out_edges: dict[str, list[GraphEdge]] = {}
        for e in graph.edges:
            self._out_edges.setdefault(e.source, []).append(e)

    def _next_nodes(self, source: str, state: dict[str, Any]) -> list[str]:
        nxt: list[str] = []
        for edge in self._out_edges.get(source, []):
            if edge.target is not None:
                if edge.target != END:
                    nxt.append(edge.target)
            elif edge.parallel_targets:
                for t in edge.parallel_targets:
                    if t != END:
                        nxt.append(t)
            elif edge.condition is not None:
                key = str(edge.condition(state))
                resolved = edge.path_map.get(key, key) if edge.path_map else key
                if resolved != END:
                    nxt.append(resolved)
        # Preserve order while deduplicating within a superstep
        seen: set[str] = set()
        deduped: list[str] = []
        for n in nxt:
            if n not in seen:
                seen.add(n)
                deduped.append(n)
        return deduped

    def _merge_update(self, state: dict[str, Any], update: dict[str, Any]) -> list[str]:
        updated_keys: list[str] = []
        for k, v in update.items():
            if k in self.graph.reducers and k in state:
                state[k] = self.graph.reducers[k](state[k], v)
            else:
                state[k] = v
            updated_keys.append(k)
        return updated_keys

    def _finalize_node(
        self,
        step_num: int,
        node: str,
        dt: float,
        upd: dict[str, Any],
        state: dict[str, Any],
        next_frontier: list[str],
        ckpt_root: Path | None,
    ) -> GraphTraceStep:
        ukeys = self._merge_update(state, upd)
        nxt = self._next_nodes(node, state)
        for item in nxt:
            if item not in next_frontier:
                next_frontier.append(item)
        tr = GraphTraceStep(
            step=step_num,
            node=node,
            elapsed_ms=round(dt, 3),
            updated_keys=ukeys,
            next_nodes=nxt,
        )
        if ckpt_root is not None:
            (ckpt_root / f"step_{step_num:03d}_{node}.json").write_text(
                json.dumps(state, default=str, indent=2),
                encoding="utf-8",
            )
        return tr

    def stream(
        self,
        initial_state: dict[str, Any] | None = None,
        *,
        max_steps: int = 32,
        parallel: bool = True,
        max_workers: int = 4,
        checkpoint_dir: str | Path | None = None,
        start_from: str | None = None,
    ) -> Iterator[tuple[str, dict[str, Any], GraphTraceStep]]:
        state = _safe_copy_state(initial_state)
        frontier = [start_from] if start_from is not None else self._next_nodes(START, state)
        step_num = 0
        ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
        if ckpt_root is not None:
            ckpt_root.mkdir(parents=True, exist_ok=True)

        while frontier:
            for n in frontier:
                if n not in self.graph.nodes:
                    raise AIEcosystemError(f"GraphMap '{self.graph.name}' routed to unknown node '{n}'")
            if step_num >= max_steps:
                raise AIEcosystemError(
                    f"GraphMap '{self.graph.name}' exceeded max_steps={max_steps}"
                )
            next_frontier: list[str] = []
            if parallel and len(frontier) > 1:
                workers = max(1, min(max_workers, len(frontier)))
                snapshots = {n: _safe_copy_state(state) for n in frontier}

                def _run_node(n: str) -> tuple[str, dict[str, Any], float]:
                    t0 = time.perf_counter()
                    upd = self.graph.nodes[n].fn(snapshots[n])
                    dt = (time.perf_counter() - t0) * 1000.0
                    return n, upd, dt

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(_run_node, frontier))

                for n, upd, dt in results:
                    step_num += 1
                    tr = self._finalize_node(step_num, n, dt, upd, state, next_frontier, ckpt_root)
                    yield n, state, tr
            else:
                for n in frontier:
                    step_num += 1
                    t0 = time.perf_counter()
                    upd = self.graph.nodes[n].fn(state)
                    dt = (time.perf_counter() - t0) * 1000.0
                    tr = self._finalize_node(step_num, n, dt, upd, state, next_frontier, ckpt_root)
                    yield n, state, tr
            frontier = next_frontier

    def invoke(
        self,
        initial_state: dict[str, Any] | None = None,
        *,
        max_steps: int = 32,
        parallel: bool = True,
        max_workers: int = 4,
        checkpoint_dir: str | Path | None = None,
    ) -> GraphRunResult:
        t0 = time.perf_counter()
        trace: list[GraphTraceStep] = []
        final_state = _safe_copy_state(initial_state)
        for _node, state_snap, tr in self.stream(
            final_state,
            max_steps=max_steps,
            parallel=parallel,
            max_workers=max_workers,
            checkpoint_dir=checkpoint_dir,
        ):
            final_state = state_snap
            trace.append(tr)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return GraphRunResult(
            state=final_state,
            trace=trace,
            steps_executed=len(trace),
            elapsed_ms=total_ms,
        )

    def resume(
        self,
        checkpoint_path: str | Path,
        *,
        next_node: str | None = None,
        max_steps: int = 32,
        parallel: bool = True,
        max_workers: int = 4,
        checkpoint_dir: str | Path | None = None,
    ) -> GraphRunResult:
        """Resume graph execution from a saved JSON checkpoint file."""
        p = Path(checkpoint_path)
        if not p.is_file():
            raise AIEcosystemError(f"Graph checkpoint not found: {p}")
        saved_state = json.loads(p.read_text(encoding="utf-8"))
        if next_node is None:
            # Infer node name from step_NNN_<node>.json and advance to its outgoing edges.
            parts = p.stem.split("_", 2)
            node_name = parts[2] if len(parts) == 3 else ""
            nxt = self._next_nodes(node_name, saved_state) if node_name else []
            target = nxt[0] if nxt else None
        else:
            target = next_node
        t0 = time.perf_counter()
        trace: list[GraphTraceStep] = []
        final_state = _safe_copy_state(saved_state)
        if target is not None:
            for _node, state_snap, tr in self.stream(
                final_state,
                max_steps=max_steps,
                parallel=parallel,
                max_workers=max_workers,
                checkpoint_dir=checkpoint_dir,
                start_from=target,
            ):
                final_state = state_snap
                trace.append(tr)
        return GraphRunResult(
            state=final_state,
            trace=trace,
            steps_executed=len(trace),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def to_mermaid(self, trace: list[GraphTraceStep] | None = None) -> str:
        return self.graph.to_mermaid(trace=trace)

    def to_dot(self) -> str:
        return self.graph.to_dot()

    def to_ascii(self) -> str:
        return self.graph.to_ascii()

    def to_dict(self) -> dict[str, Any]:
        return self.graph.to_dict()


StateGraph = GraphMap
ArtexGraph = GraphMap
