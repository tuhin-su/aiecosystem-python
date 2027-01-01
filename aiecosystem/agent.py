"""Autonomous Agent framework: @tool schemas, memory, skills, RAG/KG grounding, and multi-agent teams."""

from __future__ import annotations

import inspect
import json
import re
import time
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Union, get_args, get_origin, get_type_hints

from .knowledge import KnowledgeBase, KnowledgeGraph
from .rag import RAGIndex
from .skills import SkillRegistry
from .types import AIEcosystemError, ChatResult, ImageInput


def _python_type_to_json_schema(ann: Any) -> dict[str, Any]:
    if ann is inspect.Parameter.empty or ann is Any:
        return {"type": "string"}
    origin = get_origin(ann)
    if origin is Union or origin is getattr(types, "UnionType", None):
        args = [a for a in get_args(ann) if a is not type(None)]
        if len(args) == 1:
            return _python_type_to_json_schema(args[0])
        return {"anyOf": [_python_type_to_json_schema(a) for a in args]}
    if origin in (list, tuple, set, frozenset):
        args = get_args(ann)
        item_schema = _python_type_to_json_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if origin is dict:
        return {"type": "object"}
    if ann is str or ann is Path:
        return {"type": "string"}
    if ann is int:
        return {"type": "integer"}
    if ann is float:
        return {"type": "number"}
    if ann is bool:
        return {"type": "boolean"}
    if ann is list:
        return {"type": "array"}
    if ann is dict:
        return {"type": "object"}
    return {"type": "string"}


@dataclass
class Tool:
    """Callable tool with OpenAI-compatible JSON Schema."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def invoke(self, arguments: dict[str, Any] | str) -> str:
        if isinstance(arguments, str):
            try:
                kwargs = json.loads(arguments) if arguments.strip() else {}
            except Exception as exc:
                return json.dumps({"error": f"Invalid JSON arguments: {exc}"})
        else:
            kwargs = dict(arguments)
        try:
            res = self.fn(**kwargs)
            if isinstance(res, str):
                return res
            return json.dumps(res, default=str)
        except Exception as exc:
            return json.dumps({"error": str(exc)})


def tool(
    name: str | None = None,
    *,
    description: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator turning a Python function into an Agent Tool with inferred JSON schema."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        sig = inspect.signature(fn)
        try:
            hints = get_type_hints(fn)
        except Exception:
            hints = {}
        props: dict[str, Any] = {}
        required: list[str] = []
        for pname, param in sig.parameters.items():
            if pname in ("self", "cls"):
                continue
            ann = hints.get(pname, param.annotation)
            props[pname] = _python_type_to_json_schema(ann)
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        doc = inspect.getdoc(fn) or ""
        t_name = (name or fn.__name__).strip()
        t_desc = (description or (doc.splitlines()[0] if doc else t_name)).strip()
        schema = {
            "type": "object",
            "properties": props,
            "required": required,
        }
        fn._aieco_tool = Tool(  # type: ignore[attr-defined]
            name=t_name,
            description=t_desc,
            parameters=schema,
            fn=fn,
        )
        return fn

    return _decorator


class ToolRegistry:
    """Fast lookup and parallel execution registry for Agent tools."""

    def __init__(
        self,
        tools: list[Tool | Callable[..., Any]] | None = None,
        *,
        policy: Any = None,
        hooks: Any = None,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self.policy = policy
        self.hooks = hooks
        if tools:
            for t in tools:
                self.register(t)

    def __len__(self) -> int:
        return len(self._tools)

    def register(self, item: Tool | Callable[..., Any]) -> Tool:
        if isinstance(item, Tool):
            t = item
        elif hasattr(item, "_aieco_tool"):
            t = item._aieco_tool  # type: ignore[attr-defined]
        elif callable(item):
            decorated = tool()(item)
            t = decorated._aieco_tool  # type: ignore[attr-defined]
        else:
            raise AIEcosystemError(f"Cannot register tool from {type(item)!r}")
        self._tools[t.name] = t
        return t

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list(self) -> list[Tool]:
        return list(self._tools.values())

    def schemas(self) -> list[dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def execute_one(self, name: str, arguments: dict[str, Any] | str) -> str:
        t = self._tools.get(name)
        if t is None:
            return json.dumps({"error": f"Unknown tool '{name}'"})
        if isinstance(arguments, str):
            try:
                kwargs = json.loads(arguments) if arguments.strip() else {}
            except Exception as exc:
                return json.dumps({"error": f"Invalid JSON arguments: {exc}"})
        else:
            kwargs = dict(arguments)

        if self.policy is not None and not self.policy.authorize(name, kwargs):
            return json.dumps({"error": f"Permission denied for tool '{name}'"})

        if self.hooks is not None:
            kwargs = self.hooks.run_pre_tool(name, kwargs)

        try:
            res = t.fn(**kwargs)
            out = res if isinstance(res, str) else json.dumps(res, default=str)
        except Exception as exc:
            if self.hooks is not None:
                self.hooks.run_error(name, kwargs, exc)
            return json.dumps({"error": str(exc)})

        if self.hooks is not None:
            out = self.hooks.run_post_tool(name, kwargs, out)
        return out

    def execute_batch(
        self,
        calls: list[dict[str, Any]],
        *,
        parallel: bool = True,
        max_workers: int = 4,
    ) -> list[dict[str, Any]]:
        """Execute a list of OpenAI-format tool_calls and return tool response messages."""
        if not calls:
            return []

        def _run_call(tc: dict[str, Any]) -> dict[str, Any]:
            fn_obj = tc.get("function") or {}
            tname = str(fn_obj.get("name") or "")
            args = fn_obj.get("arguments") or "{}"
            out = self.execute_one(tname, args)
            return {
                "role": "tool",
                "tool_call_id": tc.get("id") or tname,
                "name": tname,
                "content": out,
            }

        if not parallel or len(calls) <= 1:
            return [_run_call(tc) for tc in calls]
        workers = max(1, min(max_workers, len(calls)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_run_call, calls))


class AgentMemory:
    """Sliding-window working memory with compaction and checkpoint/restore support."""

    def __init__(self, max_messages: int = 40, *, char_budget: int = 0) -> None:
        self.max_messages = max_messages
        self.char_budget = max(0, char_budget)
        self.history: list[dict[str, Any]] = []

    def add(self, role: str, content: Any) -> None:
        self.history.append({"role": role, "content": content})
        if self.max_messages > 0 and len(self.history) > self.max_messages:
            self.history = self.history[-self.max_messages :]
        if self.char_budget > 0:
            while len(self.history) > 2 and self.total_chars() > self.char_budget:
                self.history.pop(0)

    def total_chars(self) -> int:
        return sum(len(str(m.get("content", ""))) for m in self.history)

    def compact(
        self,
        summarizer: Callable[[str], str] | None = None,
        *,
        keep_recent: int = 6,
    ) -> int:
        """Compact older turns into a single summary entry, keeping the most recent turns."""
        keep = max(0, keep_recent)
        if len(self.history) <= keep + 1:
            return 0
        cutoff = len(self.history) - keep if keep > 0 else len(self.history)
        older = self.history[:cutoff]
        recent = self.history[cutoff:]
        transcript = "\n".join(
            f"{m.get('role', 'user')}: {str(m.get('content', ''))[:240]}" for m in older
        )
        if summarizer is not None:
            summary = summarizer(transcript).strip()
        else:
            bullets = [f"- {m.get('role', 'user')}: {' '.join(str(m.get('content', '')).split())[:120]}" for m in older[-6:]]
            summary = "\n".join(bullets)
        self.history = [{"role": "assistant", "content": f"[Compacted memory]\n{summary}"}] + recent
        return len(older)

    def snapshot(self) -> dict[str, Any]:
        return {"history": [dict(m) for m in self.history]}

    def restore(self, snap: dict[str, Any]) -> None:
        self.history = [dict(m) for m in (snap.get("history") or [])]

    def clear(self) -> None:
        self.history.clear()


@dataclass
class AgentStep:
    step: int
    thought_or_text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AgentResult:
    text: str
    steps: list[AgentStep] = field(default_factory=list)
    tool_calls_made: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    final_chat: ChatResult | None = None
    parsed: Any = None


def _extract_json_value(text: str) -> Any:
    """Extract JSON object/array from raw text or ```json fenced output."""
    s = text.strip()
    if "```" in s:
        m = re.search(r"```(?:json)?\s*\n?(.*?)```", s, re.DOTALL | re.IGNORECASE)
        if m:
            s = m.group(1).strip()
    try:
        return json.loads(s)
    except Exception:
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            i = s.find(open_ch)
            j = s.rfind(close_ch)
            if i != -1 and j > i:
                try:
                    return json.loads(s[i : j + 1])
                except Exception:
                    pass
    raise ValueError("Response is not valid JSON")


def _validate_json_schema(obj: Any, schema: dict[str, Any]) -> str | None:
    expected_type = schema.get("type")
    if expected_type == "object" and not isinstance(obj, dict):
        return f"Expected JSON object, got {type(obj).__name__}"
    if expected_type == "array" and not isinstance(obj, list):
        return f"Expected JSON array, got {type(obj).__name__}"
    if isinstance(obj, dict):
        for req in schema.get("required") or ():
            if req not in obj:
                return f"Missing required key '{req}'"
    return None


class Agent:
    """Autonomous multimodal Brain agent with tools, skills, RAG, KnowledgeGraph, and memory."""

    def __init__(
        self,
        brain: Any,
        *,
        name: str = "agent",
        model: str | None = None,
        system: str = "You are a capable local AI agent.",
        tools: list[Tool | Callable[..., Any]] | None = None,
        skills: SkillRegistry | None = None,
        rag: RAGIndex | None = None,
        knowledge: KnowledgeGraph | KnowledgeBase | None = None,
        memory: AgentMemory | None = None,
        max_steps: int = 8,
        parallel_tool_calls: bool = True,
        enable_multimodal_tools: bool = False,
        container: Any = None,
        mcp_clients: list[Any] | None = None,
        lab: Any = None,
        policy: Any = None,
        hooks: Any = None,
        lazy_tools: bool = False,
        core_tools: list[str] | tuple[str, ...] | None = None,
        recent_tools_limit: int = 5,
        **default_chat_params: Any,
    ) -> None:
        self.brain = brain
        self.name = name
        self.model = model
        self.system = system
        self.policy = policy
        self.hooks = hooks
        self.tools = ToolRegistry(tools, policy=policy, hooks=hooks)
        self.skills = skills
        self.rag = rag
        self.knowledge = knowledge
        self.memory = memory or AgentMemory()
        self.max_steps = max_steps
        self.parallel_tool_calls = parallel_tool_calls
        self.container = container
        self.mcp_clients = list(mcp_clients or [])
        self.lab = lab
        self.lazy_tools = lazy_tools
        self.core_tools = tuple(core_tools or ())
        self.recent_tools_limit = max(0, recent_tools_limit)
        self._recent_tool_names: list[str] = []
        self._discovered_tool_names: list[str] = []
        self.default_chat_params = dict(default_chat_params)
        self._bind_builtin_tools(enable_multimodal_tools)

    def _bind_builtin_tools(self, enable_multimodal_tools: bool) -> None:
        if self.rag is not None and self.tools.get("rag_search") is None:
            rag_ref = self.rag

            @tool(name="rag_search", description="Search the local RAG knowledge index for relevant passages.")
            def rag_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
                hits = rag_ref.search(query, top_k=top_k)
                return [{"id": h.id, "score": round(h.score, 4), "text": h.text, "metadata": h.metadata} for h in hits]

            self.tools.register(rag_search)

        if self.knowledge is not None:
            kg = self.knowledge.graph if isinstance(self.knowledge, KnowledgeBase) else self.knowledge
            if self.tools.get("knowledge_lookup") is None:

                @tool(name="knowledge_lookup", description="Query the Knowledge Graph for entities and multi-hop relationships.")
                def knowledge_lookup(query: str, hops: int = 2) -> dict[str, Any]:
                    seeds = [e.id for e in kg.search_entities(query, top_k=5)]
                    ents, rels = kg.bfs_subgraph(seeds, max_hops=hops)
                    return {
                        "entities": [{"id": e.id, "kind": e.kind, "observations": e.observations} for e in ents],
                        "relations": [{"source": r.source, "predicate": r.predicate, "target": r.target} for r in rels],
                    }

                self.tools.register(knowledge_lookup)

            if self.tools.get("knowledge_remember") is None:

                @tool(name="knowledge_remember", description="Store a (source, predicate, target) fact into the Knowledge Graph.")
                def knowledge_remember(source: str, predicate: str, target: str) -> dict[str, str]:
                    kg.add_relation(source, predicate, target)
                    return {"status": "saved", "triple": f"{source} -[{predicate}]-> {target}"}

                self.tools.register(knowledge_remember)

        if self.skills is not None and self.tools.get("activate_skill") is None:
            reg = self.skills

            @tool(name="activate_skill", description="Load full instructions for a named skill from the SkillRegistry.")
            def activate_skill(name: str) -> str:
                sk = reg.get(name)
                if sk is None:
                    return f"Skill '{name}' not found."
                return sk.to_prompt_block()

            self.tools.register(activate_skill)

        if enable_multimodal_tools and self.brain is not None:
            brain_ref = self.brain

            @tool(name="brain_ocr", description="Extract text from an image file path using local OCR.")
            def brain_ocr(image_path: str) -> str:
                return brain_ref.ocr(image_path).text

            @tool(
                name="brain_generate_image",
                description="Generate or edit an image from a prompt (optional model e.g. qwen_image_edit, optional init_image) and save to output_path.",
            )
            def brain_generate_image(
                prompt: str,
                output_path: str,
                width: int = 512,
                height: int = 512,
                model: str = "",
                init_image: str = "",
            ) -> str:
                kwargs: dict[str, Any] = {"width": width, "height": height}
                if model:
                    kwargs["model"] = model
                if init_image:
                    kwargs["init_image"] = init_image
                img = brain_ref.generate_image(prompt, **kwargs)
                saved = img.save(output_path)
                return str(saved)

            @tool(
                name="brain_models",
                description="List all live AIEcosystem Brain models, capabilities, loaded status, and compatible LoRAs.",
            )
            def brain_models() -> dict[str, Any]:
                topo = brain_ref.topology() if hasattr(brain_ref, "topology") else {}
                ps = brain_ref.ps() if hasattr(brain_ref, "ps") else {}
                loras = brain_ref.loras(compatible_only=True) if hasattr(brain_ref, "loras") else []
                models = [
                    {
                        "id": m.get("id"),
                        "capabilities": m.get("capabilities") or [],
                        "backend": m.get("backend"),
                        "is_primary": bool(m.get("is_primary", False)),
                    }
                    for m in (topo.get("models") or [])
                    if isinstance(m, dict)
                ]
                return {
                    "active_model": ps.get("active_model"),
                    "primary_model": ps.get("primary_model"),
                    "models": models,
                    "loras": [l.get("name") for l in loras if isinstance(l, dict) and l.get("name")],
                }

            @tool(
                name="brain_call_model",
                description="Call another AIEcosystem Brain model by ID (chat, thinking, embeddings, ocr, image_generation, image_editing, upscale, segmentation, visual_features).",
            )
            def brain_call_model(
                model: str,
                prompt: str = "Reply with OK and your model role.",
                image_path: str = "",
                output_path: str = "",
                disable_thinking: bool = True,
            ) -> dict[str, Any]:
                t_start = time.perf_counter()
                models_reg = getattr(brain_ref, "models", None)
                info = models_reg.get(model) if models_reg is not None and hasattr(models_reg, "get") else None
                caps = set(info.capabilities) if info else set()

                if "embeddings" in caps:
                    res = brain_ref.embed(prompt, model=model)
                    return {
                        "model": model,
                        "status": "ok",
                        "ms": round((time.perf_counter() - t_start) * 1000),
                        "dimensions": res.dimensions,
                    }
                if "ocr" in caps and "chat" not in caps:
                    if not image_path:
                        return {"model": model, "status": "skipped", "reason": "ocr requires image_path"}
                    res = brain_ref.ocr(image_path, prompt=prompt, model=model)
                    return {"model": model, "status": "ok", "ms": round((time.perf_counter() - t_start) * 1000), "text": res.text[:500]}
                if "image_generation" in caps or "image_editing" in caps:
                    gen_kwargs: dict[str, Any] = {"model": model, "width": 512, "height": 512}
                    if image_path:
                        gen_kwargs["init_image"] = image_path
                    img = brain_ref.generate_image(prompt, **gen_kwargs)
                    saved_to = str(img.save(output_path)) if output_path else None
                    return {"model": model, "status": "ok", "ms": round((time.perf_counter() - t_start) * 1000), "bytes": len(img.bytes_data), "output_path": saved_to}
                if "upscale" in caps or "image_upscale" in caps:
                    if not image_path:
                        return {"model": model, "status": "skipped", "reason": "upscale requires image_path"}
                    up = brain_ref.upscale(image_path, model=model)
                    saved_to = str(up.save(output_path)) if output_path else None
                    return {"model": model, "status": "ok", "ms": round((time.perf_counter() - t_start) * 1000), "bytes": len(up.bytes_data), "output_path": saved_to}
                if "segmentation" in caps:
                    if not image_path:
                        return {"model": model, "status": "skipped", "reason": "segmentation requires image_path"}
                    seg = brain_ref.segment(image_path, model=model)
                    return {"model": model, "status": "ok", "ms": round((time.perf_counter() - t_start) * 1000), "keys": list(seg.keys())}
                if "visual_features" in caps:
                    if not image_path:
                        return {"model": model, "status": "skipped", "reason": "visual_features requires image_path"}
                    feat = brain_ref.features(image_path, model=model)
                    return {"model": model, "status": "ok", "ms": round((time.perf_counter() - t_start) * 1000), "keys": list(feat.keys())}
                if "text_encoder" in caps or "vae" in caps:
                    return {"model": model, "status": "asset_only", "capabilities": list(caps)}

                imgs = [image_path] if image_path else None
                res = brain_ref.chat(
                    prompt,
                    model=model,
                    images=imgs,
                    internal_brain=False,
                    disable_thinking=disable_thinking,
                    max_tokens=512,
                )
                return {
                    "model": model,
                    "status": "ok",
                    "ms": round((time.perf_counter() - t_start) * 1000),
                    "text": res.text[:1000],
                }

            for bt in (brain_ocr, brain_generate_image, brain_models, brain_call_model):
                t_obj = getattr(bt, "_aieco_tool", bt)
                if self.tools.get(t_obj.name) is None:
                    self.tools.register(bt)

        if self.container is not None and hasattr(self.container, "to_tools"):
            for t in self.container.to_tools():
                if self.tools.get(t.name) is None:
                    self.tools.register(t)

        for mcp in self.mcp_clients:
            if hasattr(mcp, "to_tools"):
                for t in mcp.to_tools():
                    if self.tools.get(t.name) is None:
                        self.tools.register(t)

        if self.lazy_tools and len(self.tools) > 0 and self.tools.get("list_tools") is None:
            agent_ref = self

            @tool(
                name="list_tools",
                description="List available tools with pagination (10 per page) and optional keyword filter; activates listed tools.",
            )
            def list_tools(page: int = 1, page_size: int = 10, query: str = "") -> dict[str, Any]:
                tokens = [tok for tok in query.lower().replace("_", " ").split() if tok and tok not in ("*", "all")]
                all_tools = [t for t in agent_ref.tools.list() if t.name != "list_tools"]
                if tokens:
                    scored: list[tuple[int, Tool]] = []
                    for t in all_tools:
                        hay = f"{t.name.replace('_', ' ')} {t.description}".lower()
                        score = sum(2 if tok in t.name.lower() else (1 if tok in hay else 0) for tok in tokens)
                        if score > 0:
                            scored.append((score, t))
                    scored.sort(key=lambda item: (-item[0], item[1].name))
                    filtered = [t for _, t in scored]
                else:
                    filtered = sorted(all_tools, key=lambda t: t.name)

                psize = max(1, min(int(page_size), 20))
                total = len(filtered)
                total_pages = max(1, (total + psize - 1) // psize)
                pg = max(1, min(int(page), total_pages))
                start = (pg - 1) * psize
                picked = filtered[start : start + psize]
                for t in picked:
                    if t.name not in agent_ref._discovered_tool_names:
                        agent_ref._discovered_tool_names.append(t.name)
                return {
                    "page": pg,
                    "page_size": psize,
                    "total_tools": total,
                    "total_pages": total_pages,
                    "has_next": pg < total_pages,
                    "tools": [{"name": t.name, "description": t.description[:100]} for t in picked],
                }

            self.tools.register(list_tools)

    def _active_tool_schemas(self) -> list[dict[str, Any]] | None:
        if len(self.tools) == 0:
            return None
        if not self.lazy_tools:
            return self.tools.schemas()
        active_names: list[str] = []
        seen: set[str] = set()
        candidates = [
            "list_tools",
            *self.core_tools,
            *self._recent_tool_names[-self.recent_tools_limit :],
            *self._discovered_tool_names,
        ]
        for name in candidates:
            if name in seen:
                continue
            t = self.tools.get(name)
            if t is not None:
                seen.add(name)
                active_names.append(name)
        if not active_names:
            return self.tools.schemas()
        return [self.tools.get(n).to_openai_schema() for n in active_names]  # type: ignore[union-attr]

    def _record_recent_tools(self, tool_calls: list[dict[str, Any]]) -> None:
        if not self.lazy_tools or self.recent_tools_limit <= 0:
            return
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            if not name or name == "list_tools":
                continue
            if name in self._recent_tool_names:
                self._recent_tool_names.remove(name)
            self._recent_tool_names.append(name)
        if len(self._recent_tool_names) > self.recent_tools_limit:
            self._recent_tool_names = self._recent_tool_names[-self.recent_tools_limit :]

    def _build_system_prompt(self, user_prompt: str) -> str:
        parts = [self.system]
        if self.skills is not None and len(self.skills) > 0:
            parts.append(self.skills.system_summary())
        clean_q = user_prompt.strip()
        if self.rag is not None and len(self.rag) > 0 and len(clean_q) >= 4:
            hits = self.rag.knn(clean_q, k=2, min_similarity=0.38)
            if hits:
                ctx_lines: list[str] = []
                budget = 600
                for i, h in enumerate(hits, start=1):
                    snippet = " ".join(h.text.split())[:240]
                    entry = f"[{i}] ({h.score:.2f}) {snippet}"
                    if budget - len(entry) < 0 and ctx_lines:
                        break
                    ctx_lines.append(entry)
                    budget -= len(entry)
                if ctx_lines:
                    parts.append("Relevant RAG Context:\n" + "\n".join(ctx_lines))
        if self.knowledge is not None and len(clean_q) >= 4:
            kg = self.knowledge.graph if isinstance(self.knowledge, KnowledgeBase) else self.knowledge
            seeds = [e.id for e in kg.search_entities(clean_q, top_k=3)]
            if seeds:
                _, rels = kg.bfs_subgraph(seeds, max_hops=1, max_nodes=10)
                if rels:
                    facts = "\n".join(f"- ({r.source}) -[{r.predicate}]-> ({r.target})" for r in rels[:8])
                    parts.append(f"Relevant Knowledge Graph Facts:\n{facts}")
        return "\n\n".join(p for p in parts if p)

    def checkpoint(self) -> dict[str, Any]:
        """Snapshot working memory and recent tool state for rollback."""
        return {
            "memory": self.memory.snapshot(),
            "recent_tools": list(self._recent_tool_names),
        }

    def restore(self, cp: dict[str, Any]) -> None:
        """Restore working memory and recent tool state from a checkpoint."""
        self.memory.restore(cp.get("memory") or {})
        self._recent_tool_names = list(cp.get("recent_tools") or [])

    def run(
        self,
        prompt: str,
        *,
        images: list[ImageInput] | None = None,
        max_steps: int | None = None,
        on_step: Callable[[AgentStep], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        response_schema: dict[str, Any] | None = None,
        cancel_event: Any = None,
        steer_queue: Any = None,
        **chat_params: Any,
    ) -> AgentResult:
        t0 = time.perf_counter()
        sys_prompt = self._build_system_prompt(prompt)
        if response_schema is not None:
            sys_prompt += (
                "\n\nReturn ONLY valid JSON matching this schema:\n"
                + json.dumps(response_schema, separators=(",", ":"))
            )
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        if self.memory.history:
            messages.extend(self.memory.history)
        messages.append({"role": "user", "content": prompt})

        self._discovered_tool_names.clear()
        limit = max_steps if max_steps is not None else self.max_steps
        steps: list[AgentStep] = []
        total_calls = 0
        final_chat: ChatResult | None = None
        merged_params = {**self.default_chat_params, **chat_params}
        last_call_sig: tuple[tuple[str, str], ...] | None = None
        repeat_count = 0
        schema_retried = False

        if on_event:
            on_event({"type": "run_start", "agent": self.name, "prompt": prompt})

        for step_idx in range(1, limit + 1):
            if cancel_event is not None and cancel_event.is_set():
                if on_event:
                    on_event({"type": "cancelled", "step": step_idx})
                break
            if steer_queue is not None:
                while True:
                    try:
                        steer_msg = steer_queue.get_nowait()
                    except Exception:
                        break
                    if steer_msg:
                        messages.append({"role": "user", "content": str(steer_msg)})
                        if on_event:
                            on_event({"type": "steer", "step": step_idx, "message": str(steer_msg)})
            if on_event:
                on_event({"type": "step_start", "step": step_idx})
            call_kwargs: dict[str, Any] = dict(merged_params)
            tool_schemas = self._active_tool_schemas()
            if tool_schemas:
                call_kwargs["tools"] = tool_schemas
            if step_idx == 1 and images:
                call_kwargs["images"] = images
            res = self.brain.chat(messages, model=self.model, **call_kwargs)
            final_chat = res

            if not res.tool_calls:
                parsed_obj: Any = None
                if response_schema is not None:
                    try:
                        parsed_obj = _extract_json_value(res.text)
                        err_msg = _validate_json_schema(parsed_obj, response_schema)
                    except Exception as exc:
                        err_msg = str(exc)
                    if err_msg is not None and not schema_retried and step_idx < limit:
                        schema_retried = True
                        messages.append({"role": "assistant", "content": res.text})
                        messages.append(
                            {
                                "role": "user",
                                "content": f"Invalid JSON ({err_msg}). Return ONLY valid JSON matching the schema.",
                            }
                        )
                        continue

                step = AgentStep(step=step_idx, thought_or_text=res.text)
                steps.append(step)
                if on_step:
                    on_step(step)
                self.memory.add("user", prompt)
                self.memory.add("assistant", res.text)
                out = AgentResult(
                    text=res.text,
                    steps=steps,
                    tool_calls_made=total_calls,
                    messages=messages,
                    final_chat=final_chat,
                    parsed=parsed_obj,
                )
                if on_event:
                    on_event({"type": "run_end", "agent": self.name, "tool_calls": total_calls})
                if self.lab is not None and hasattr(self.lab, "record_agent_result"):
                    self.lab.record_agent_result(
                        self,
                        prompt,
                        out,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                return out

            cur_sig = tuple(
                (
                    str((tc.get("function") or {}).get("name") or ""),
                    str((tc.get("function") or {}).get("arguments") or "{}"),
                )
                for tc in res.tool_calls
            )
            if cur_sig == last_call_sig:
                repeat_count += 1
            else:
                last_call_sig = cur_sig
                repeat_count = 0

            messages.append(
                {
                    "role": "assistant",
                    "content": res.text or "",
                    "tool_calls": res.tool_calls,
                }
            )
            tool_msgs = self.tools.execute_batch(
                res.tool_calls,
                parallel=self.parallel_tool_calls,
            )
            self._record_recent_tools(res.tool_calls)
            total_calls += len(res.tool_calls)
            messages.extend(tool_msgs)
            if on_event:
                on_event({"type": "tool_batch", "step": step_idx, "count": len(res.tool_calls)})
            if repeat_count >= 1:
                if on_event:
                    on_event({"type": "loop_guard", "step": step_idx, "repeats": repeat_count})
                messages.append(
                    {
                        "role": "user",
                        "content": "Duplicate tool call detected; use the previous result or answer directly.",
                    }
                )
                if repeat_count >= 2:
                    step = AgentStep(
                        step=step_idx,
                        thought_or_text=res.text,
                        tool_calls=list(res.tool_calls),
                        tool_outputs=tool_msgs,
                    )
                    steps.append(step)
                    if on_step:
                        on_step(step)
                    break
            step = AgentStep(
                step=step_idx,
                thought_or_text=res.text,
                tool_calls=list(res.tool_calls),
                tool_outputs=tool_msgs,
            )
            steps.append(step)
            if on_step:
                on_step(step)

        last_text = final_chat.text if final_chat else ""
        if on_event:
            on_event({"type": "run_end", "agent": self.name, "tool_calls": total_calls})
        return AgentResult(
            text=last_text,
            steps=steps,
            tool_calls_made=total_calls,
            messages=messages,
            final_chat=final_chat,
        )

    def plan(self, goal: str) -> list[str]:
        """Generate a concise ordered step-by-step plan for a goal."""
        res = self.brain.chat(
            f'Create a concise ordered JSON plan for this goal: "{goal}". '
            'Return ONLY JSON: {"steps": ["step 1", "step 2", ...]}.',
            model=self.model,
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        try:
            data = json.loads(res.text)
            return [str(s) for s in (data.get("steps") or [])]
        except Exception:
            return [line.strip("- 0123456789.") for line in res.text.splitlines() if line.strip()]


class AgentTeam:
    """Multi-agent coordinator allowing a supervisor Agent to delegate to specialist Agents."""

    def __init__(self, supervisor: Agent, specialists: dict[str, Agent] | None = None) -> None:
        self.supervisor = supervisor
        self.specialists: dict[str, Agent] = dict(specialists or {})
        self._bind_delegation()

    def add_specialist(self, name: str, agent: Agent) -> None:
        self.specialists[name] = agent

    def _bind_delegation(self) -> None:
        team_ref = self

        @tool(
            name="delegate_to_agent",
            description="Delegate a subtask to a named specialist agent and get its response.",
        )
        def delegate_to_agent(agent_name: str, task: str) -> str:
            target = team_ref.specialists.get(agent_name)
            if target is None:
                return f"Unknown specialist '{agent_name}'. Available: {list(team_ref.specialists)}"
            return target.run(task).text

        self.supervisor.tools.register(delegate_to_agent)

    def run(self, task: str, **kwargs: Any) -> AgentResult:
        roster = ", ".join(self.specialists.keys()) or "(none)"
        augmented = f"{task}\n\n[Available specialist agents for delegation: {roster}]"
        return self.supervisor.run(augmented, **kwargs)
