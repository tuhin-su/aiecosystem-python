# AIEcosystem Python SDK & Agentic Framework — Production Reference Guide

**AIEcosystem** is a zero-dependency, pure-stdlib Python (`>=3.10`, PEP 561 typed) SDK and agentic framework for **`aieco-brain`**. It communicates directly over the local Unix domain socket (`data/brain.sock` or a custom `sockfile`) with **zero HTTP overhead**, and provides a complete, thread-safe stack for:

1. **Unified Entry Point (`AIEcosystem` / `Ecosystem`)** — Single-import class facade wiring `Brain`, Hybrid RAG, Knowledge Graph, Skills, Tools, Agents, `GraphMap`, and `LargeLab`.
2. **Direct Brain & Multimodal Handles** — `Brain`, `ChatModel`, `OcrModel`, `EmbeddingModel`, `ImageGenModel` (with on-demand LoRAs), `UpscaleModel`, `OnnxModel`, and `ModelSet` RAM-only pipelines.
3. **Hybrid RAG Engine (`RAGIndex`)** — Dense float32 vectors + inverted-index `BM25Index` + Reciprocal Rank Fusion (RRF), metadata filtering, OCR image ingestion, and `sqlite3` persistence.
4. **Knowledge Graph & GraphRAG (`KnowledgeGraph`, `KnowledgeBase`)** — Adjacency-indexed entity-relation graph, multi-hop BFS subgraphs, shortest-path queries, LLM triple extraction, Mermaid export, and `sqlite3` persistence.
5. **Skill System (`SkillRegistry`, `@skill`)** — Progressive-disclosure `SKILL.md` discovery and `@skill` Python handlers.
6. **Autonomous Agents & Teams (`Agent`, `AgentTeam`, `@tool`)** — Automatic JSON Schema generation, parallel tool execution, working/episodic/semantic memory, planning, and supervisor-to-specialist delegation.
7. **Artex-Style Workflow Engine (`GraphMap` / `StateGraph` / `ArtexGraph`)** — Directed state graphs with parallel supersteps, conditional routing, cycles, state reducers, streaming, JSON checkpoints, and Mermaid/DOT/ASCII/dict map exports.
8. **AI LargeLab Central Learning & LoRA Training (`LargeLab`, `CentralLearningHub`)** — Shared SQLite experience store, skill metrics & distillation, evaluation suites, `chatml`/`alpaca`/`sharegpt`/`dpo` dataset curation, and LoRA training + hot-import.

---

## Table of Contents

- [1. Unified Entry Point (`AIEcosystem`)](#1-unified-entry-point-aiecosystem)
- [2. Core `Brain` & Typed Model Handles](#2-core-brain--typed-model-handles)
- [3. Brain Management, Config, Soul, Logs & Catalog](#3-brain-management-config-soul-logs--catalog)
- [4. Hybrid RAG Engine (`RAGIndex`)](#4-hybrid-rag-engine-ragindex)
- [5. Knowledge Graph & GraphRAG (`KnowledgeGraph`, `KnowledgeBase`)](#5-knowledge-graph--graphrag-knowledgegraph-knowledgebase)
- [6. Agent Skill System (`SkillRegistry`, `@skill`)](#6-agent-skill-system-skillregistry-skill)
- [7. Autonomous Agents, Tools & Teams (`Agent`, `AgentTeam`, `@tool`)](#7-autonomous-agents-tools--teams-agent-agentteam-tool)
- [8. Artex-Style GraphMap Engine (`GraphMap`)](#8-artex-style-graphmap-engine-graphmap)
- [9. AI LargeLab Central Learning & LoRA Training (`LargeLab`)](#9-ai-largelab-central-learning--lora-training-largelab)
- [10. Container Sandbox & MCP Integration (`ContainerRuntime`, `MCPClient`)](#10-container-sandbox--mcp-integration-containerruntime-mcpclient)
- [11. Core AGI Agent & OS Capabilities (`AGIAgent`, `SystemToolkit`)](#11-core-agi-agent--os-capabilities-agiagent-systemtoolkit)
- [12. Terminal UI / CI CLI (`agi`), Cron, Policy, Hooks & Web Tools](#12-terminal-ui--ci-cli-agi-cron-policy-hooks--web-tools)
- [13. Production Best Practices & Packaging](#13-production-best-practices--packaging)

---

## 1. Unified Entry Point (`AIEcosystem`)

`AIEcosystem` (aliased as `Ecosystem`) is the recommended production entry point. It initializes and wires a shared `Brain`, `RAGIndex`, `KnowledgeGraph`, `KnowledgeBase`, `SkillRegistry`, `ToolRegistry`, `CentralLearningHub`, and `LargeLab`.

### Constructor

```python
AIEcosystem(
    *,
    home: str | Path | None = None,
    config_path: str | Path | None = None,
    sockfile: str | Path | None = None,
    auto_start: bool = False,
    workspace_dir: str | Path = "data/largelab",
    brain: Any = None,
)
```

| Parameter | Description |
| :--- | :--- |
| `home` | Engine home directory (defaults to `AIECO_HOME`, `/opt/aiecosystem`, or CWD). |
| `config_path` | Path to `config/config.json` (absolute or relative to `home`). |
| `sockfile` | Explicit Unix domain socket path (e.g., `/run/aieco/brain.sock`). |
| `auto_start` | If `True`, spawns `aieco-brain` automatically if the socket is not running. |
| `workspace_dir` | Directory for `central_learning.sqlite`, curated datasets, and LoRA artifacts. |
| `brain` | Optional pre-constructed `Brain` (or compatible backend) instance. |

### Production Example

```python
from aiecosystem import AIEcosystem, EvalCase, LoraTrainingConfig, skill, tool

with AIEcosystem(auto_start=True, workspace_dir="./prod_lab") as ai:
    # 1. Ingest domain knowledge into Hybrid RAG + Knowledge Graph
    ai.learn(
        "OrderService connects to PostgresPool over TLS and emits events to KafkaBus.",
        doc_id="arch_orders",
        metadata={"service": "orders", "env": "prod"},
        extract_graph=True,
    )

    # 2. Register reusable tools and skills
    @tool(description="Look up current service health status.")
    def check_health(service_name: str) -> dict[str, str]:
        return {"service": service_name, "status": "healthy"}

    @skill(name="incident_triage", description="Structured SRE incident triage format.", tags=["sre"])
    def incident_triage() -> str:
        return "Always output: 1) Impact, 2) Root Cause, 3) Mitigation."

    ai.add_tool(check_health)
    ai.add_skill(incident_triage)

    # 3. Create an agent wired to central RAG, KG, Skills, Tools, and LargeLab
    sre_agent = ai.agent("sre_lead", system="You are a senior SRE.")
    res = sre_agent.run("Check OrderService health and summarize its dependencies.")
    print(res.text)

    # 4. Inspect central learning telemetry
    print(ai.stats())
```

---

## 2. Core `Brain` & Typed Model Handles

### Direct `Brain` Calls

```python
from aiecosystem import Brain, LoRAs, Models, Schedulers, TaskTypes

with Brain(sockfile="data/brain.sock", auto_start=True) as brain:
    # Chat & reasoning
    chat_res = brain.chat(
        "Design a zero-copy ring buffer in Rust.",
        model=Models.QWEN3_14B_HEAVY,
        temperature=0.2,
        max_tokens=512,
        include_thinking=True,
    )
    print("Thinking:", chat_res.thinking)
    print("Answer:", chat_res.text)

    # Token streaming
    for token in brain.stream("Summarize Unix domain sockets in 2 sentences."):
        print(token, end="", flush=True)

    # Embeddings with task type
    emb = brain.embed(
        ["Unix socket IPC", "HTTP REST API"],
        model=Models.NOMIC_EMBED,
        task_type=TaskTypes.SEARCH_DOCUMENT,
    )
    print("Cosine similarity:", emb.cosine(0, 1))
    print("Similarity matrix:", emb.cosine_matrix())
```

### RAM-Only Multimodal Pipelines (`ImageGenModel`, `UpscaleModel`, `OnnxModel`, `OcrModel`, `ModelSet`)

All media results (`ImageResult`, `UpscaleResult`, `SegmentResult`, `ChatResult.to_images()`) stay in RAM as bytes and pass directly between models without temporary disk files:

```python
from aiecosystem import Brain, ImageGenModel, LoRAs, OnnxModel, OcrModel, Schedulers, UpscaleModel

brain = Brain(auto_start=True)

# 1. Generate image in RAM with on-demand LoRA weights and scheduler
gen = ImageGenModel(brain).with_params(
    steps=8,
    scheduler=Schedulers.KARRAS,
    loras=[LoRAs.LIGHTNING_8STEPS, (LoRAs.QWEN_EDIT_SKIN, 0.7)],
)
img = gen.generate("Studio portrait of a roboticist, dramatic rim lighting", width=768, height=768)

# 2. Segment subject in RAM (returns SegmentResult with mask_image() / instance_image())
onnx = OnnxModel(brain)
seg = onnx.segment(img)
print("Instances:", seg.instance_count)

# 3. Masked inpainting directly using SegmentResult
inpainted = gen.inpaint(img, seg.mask_image(), "Cyberpunk neon lab background", strength=0.8)

# 4. 4x / 8K upscale in RAM, then save final output
upscaled = UpscaleModel(brain).upscale(inpainted, target_8k=False, repeats=1)
upscaled.save("outputs/final_portrait.png")

# 5. Extract DINOv2 visual features & compare cosine similarity
feat_a = onnx.features(img)
feat_b = onnx.features(inpainted)
print("Visual similarity:", feat_a.cosine(feat_b))

# 6. OCR on image bytes/path
ocr_text = OcrModel(brain).read("invoice.png").text
```

### `ModelSet` Parallel & Coupled Orchestration

```python
models = brain.use(["qwen3_vl_4b_primary", "qwen3_14b_heavy"])

# Run the same prompt concurrently across all chat models in the set
answers = models.ask_all("Compare SQLite WAL vs DELETE journal modes.", parallel=True, max_workers=2)
for model_id, res in answers.items():
    print(f"=== {model_id} ===\n{res.text}\n")

# Deterministic RAM pipeline
pipeline_out = models.pipeline(
    [
        {"model": "qwen_image_edit", "prompt": "Minimalist geometric logo", "width": 512, "height": 512},
        {"model": "ultrasharp_upscale"},
        {"model": "qwen3_vl_4b_primary", "prompt": "Critique the colors and composition of this logo."},
    ]
)
print(pipeline_out[-1].text)
```

---

## 3. Brain Management, Config, Soul, Logs & Catalog

- **Config Flags (`BrainConfigManager`)**: Thread-safe, mtime-cached reads (`read()`) and atomic writes (`write()`). Supports `brain.*`, `api.*`, `log.*`, `storage.*`, `model:<id>`, and top-level flags (`single_model_mode`, `disable_thinking`, etc.).
- **Model Registry (`ModelRegistry`)**: Mtime-cached lookup across `manifest.toml` and `config.json`.
  - `brain.models.scan(path)` / `register_model(path, ...)`
  - `brain.models.set_params(model_id, ctx=16384, gpu_layers=-1, reload_live=True)`
  - `brain.models.import_lora(path, ...)` / `export_xz(...)` / `import_xz(...)`
  - `brain.models.register_external("openrouter", "anthropic/claude-3.5-sonnet", api_key="...", reload_live=True)` (isolates secrets in `config/secrets.json` with `0o600` permissions).
- **Soul (`SoulManager`)**: Persistent `SOUL.md` persona and episodic memories (`brain.soul.get()`, `brain.soul.write(...)`, `brain.soul.remember("User prefers Rust", kind="preference")`).
- **Logs (`LogManager`)**: 5-level runtime logging (`error`, `warn`, `info`, `debug`, `trace`): `brain.logs.set_level("debug")`, `brain.logs.tail(50)`.
- **Catalog (`LiveCatalog`)**: `brain.catalog(live=True)` merges live `topology` + `loras` with offline `manifest.toml` and `hf_minmap.toml`.

---

## 4. Hybrid RAG Engine (`RAGIndex`)

`RAGIndex` provides fast, pure-stdlib hybrid retrieval combining:
- **Dense Retrieval**: Pre-normalized `tuple[float, ...]` vectors in RAM (serialized as compact `array("f")` float32 BLOBs in SQLite).
- **Sparse Retrieval**: Inverted-index `BM25Index` ($k_1=1.5, b=0.75$) for exact keyword, identifier, and symbol matching.
- **Reciprocal Rank Fusion (RRF)**: Merges dense and sparse rankings cleanly—even falling back gracefully to BM25 when no embedding model is attached.

```python
from aiecosystem import Brain, Document, RAGIndex, chunk_text

brain = Brain(auto_start=True)
rag = RAGIndex(
    brain,
    chunk_size=800,
    overlap=120,
    persist_path="data/knowledge_rag.sqlite",
)

# 1. Batch ingest documents with metadata
rag.add_documents([
    Document(id="runbook_1", text="To restart aieco-brain, send SIGTERM and wait 5s.", metadata={"team": "infra"}),
    Document(id="runbook_2", text="LoRA adapters live in models/utils/image_gen/loras.", metadata={"team": "ml"}),
])

# 2. Ingest a directory (optionally running OCR on images)
rag.add_directory("./docs", extensions=(".md", ".txt"), ocr_images=False)

# 3. Search with mode ("hybrid", "dense", "sparse") and metadata filter
hits = rag.search(
    "How do I restart aieco-brain?",
    top_k=3,
    mode="hybrid",
    where={"team": "infra"},  # or a callable: lambda m: m.get("team") in ("infra", "sre")
)
for h in hits:
    print(f"{h.id} (score={h.score:.4f}, dense={h.dense_score:.3f}, sparse={h.sparse_score:.3f}): {h.text}")

# 4. Grounded Q&A with citations
ans = rag.query("How should aieco-brain be restarted?", top_k=3)
print(ans.text)
```

---

## 5. Knowledge Graph & GraphRAG (`KnowledgeGraph`, `KnowledgeBase`)

`KnowledgeGraph` stores typed `Entity` nodes (with `attributes` and `observations`) and weighted `Relation` triples `(source, predicate, target)` with $O(1)$ incoming/outgoing adjacency lists and `sqlite3` persistence.

```python
from aiecosystem import Brain, KnowledgeBase, KnowledgeGraph

brain = Brain(auto_start=True)
kg = KnowledgeGraph(persist_path="data/kg.sqlite")

# Manual structured facts + batched triples (single SQLite transaction)
kg.add_entity("aieco-brain", kind="daemon", observations=["AF_UNIX IPC server", "Manages GPU/RAM slots"])
kg.add_triples([
    ("aieco-brain", "serves", "ChatModel"),
    ("aieco-brain", "serves", "ImageGenModel"),
    ("ImageGenModel", "loads_on_demand", "LoRAs"),
])

# Graph traversal
path = kg.shortest_path("aieco-brain", "LoRAs")
entities, rels = kg.bfs_subgraph(["aieco-brain"], max_hops=2, max_nodes=30)
print(kg.to_mermaid())

# Automatic LLM entity/relation extraction + GraphRAG
kb = KnowledgeBase(brain, graph=kg)
kb.ingest("PaymentWorker reads from OrdersQueue and writes receipts to S3Archive.", extract_graph=True)

hits, kg_ents, kg_rels = kb.retrieve("What writes to S3Archive?", top_k=4, hops=2)
answer = kb.query("Trace the data flow to S3Archive.", top_k=4, hops=2)
print(answer.text)
```

---

## 6. Agent Skill System (`SkillRegistry`, `@skill`)

Skills package domain instructions or Python handlers with **progressive disclosure**: only `name` and `description` are placed in the agent's system prompt; full instructions are loaded only when the agent invokes `activate_skill(name)`.

### `SKILL.md` Format

```markdown
---
name: security_audit
description: Audit Python and Rust code for injection, path traversal, and secret leaks.
tags: [security, audit]
---
1. Check all file path joins against base directory traversal.
2. Verify secrets are written with 0600 permissions.
3. Inspect subprocess calls for shell=True.
```

### Python Registration & Discovery

```python
from aiecosystem import SkillRegistry, skill

@skill(name="release_checklist", description="Verify release readiness.", tags=["release"])
def release_checklist(version: str) -> str:
    return f"Verify tests pass, tag v{version}, and check wheel contents."

registry = SkillRegistry()
registry.register(release_checklist)
registry.discover([".agents/skills", "~/.agents/skills"])

print(registry.match("security path traversal", top_k=3))
print(registry.system_summary())
```

### Persistent `SkillManager` (Create, Update, Fetch & AI Self-Modification)

`SkillManager` persists skills as `skills/<name>/SKILL.md` and exposes `skill_list`, `skill_get`, `skill_create`, `skill_update`, `skill_remove`, and `skill_fetch` to `AGIAgent` and `AIEcosystem` so agents can create, update, and remove their own skills:

```python
from aiecosystem import SkillManager

sm = SkillManager(skills_dir="data/largelab/skills")
sm.create("fast_sql", "Optimize SQLite queries.", "Use indexes and WAL mode.", tags=["sql"])
sm.update("fast_sql", instructions="Use covering indexes, WAL mode, and parameterized queries.")
sm.remove("fast_sql")
```

---

## 7. Autonomous Agents, Tools & Teams (`Agent`, `AgentTeam`, `@tool`)

`@tool` automatically generates OpenAI-compatible JSON Schemas from Python type hints (`str`, `int`, `float`, `bool`, `list[T]`, `dict`, `Optional[T]`, `Union[...]`, `Path`) and docstrings.

```python
from aiecosystem import Agent, AgentMemory, AgentTeam, Brain, KnowledgeGraph, RAGIndex, SkillRegistry, tool

brain = Brain(auto_start=True)

@tool(description="Execute a read-only SQLite query against analytics.db.")
def query_metrics(sql: str, limit: int = 10) -> list[dict]:
    # ... execute safe read-only query ...
    return [{"metric": "p99_ms", "value": 14.2}]

# Specialist agents
analyst = Agent(
    brain,
    name="analyst",
    system="You analyze telemetry metrics.",
    tools=[query_metrics],
    rag=RAGIndex(brain),
    knowledge=KnowledgeGraph(),
    skills=SkillRegistry(),
    memory=AgentMemory(max_messages=30),
    max_steps=6,
    parallel_tool_calls=True,
    enable_multimodal_tools=True,  # Exposes brain_ocr and brain_generate_image
)

# Plan generation
steps = analyst.plan("Investigate p99 latency spikes in the last hour.")
print("Plan:", steps)

# Multi-agent team with supervisor delegation
lead = Agent(brain, name="lead", system="Coordinate specialists to solve complex tasks.")
team = AgentTeam(lead, {"analyst": analyst})
result = team.run("Have the analyst check p99_ms and propose a fix.")
print(result.text)
```

---

## 8. Artex-Style GraphMap Engine (`GraphMap`)

`GraphMap` (also exported as `StateGraph` and `ArtexGraph`) lets you compose Python functions and `Agent` instances into deterministic or cyclic workflows with:
- **Parallel supersteps**: `add_parallel_edges(source, [node_a, node_b])` runs targets concurrently in a `ThreadPoolExecutor` and merges updates via `reducers`.
- **Conditional routing & cycles**: `add_conditional_edges(source, router_fn, path_map)` with `max_steps` protection.
- **Live streaming & checkpointing**: `compiled.stream(..., checkpoint_dir=...)` yields `(node, state, GraphTraceStep)` per step.
- **Visual Map Exports**: `to_mermaid(trace)` (highlights executed nodes), `to_dot()`, `to_ascii()`, and `to_dict()`.

```python
from aiecosystem import Agent, Brain, GraphMap

brain = Brain(auto_start=True)
reviewer = Agent(brain, name="reviewer", system="Review draft answers for accuracy.")

graph = GraphMap(
    "research_and_review",
    reducers={"history": lambda old, new: [*old, *new]},
)

graph.add_node("retrieve", lambda s: {"context": f"Facts about {s['topic']}", "history": ["retrieve"]})
graph.add_node("draft", lambda s: {"draft": f"Draft using {s['context']}", "history": ["draft"]})
graph.add_node("critique", lambda s: {"approved": s.get("attempt", 0) >= 1, "attempt": s.get("attempt", 0) + 1, "history": ["critique"]})
graph.add_node("reviewer", reviewer)

graph.set_entry_point("retrieve")
graph.add_edge("retrieve", "draft")
graph.add_edge("draft", "critique")
graph.add_conditional_edges(
    "critique",
    lambda s: "approve" if s["approved"] else "revise",
    {"approve": "reviewer", "revise": "draft"},
)
graph.set_finish_point("reviewer")

compiled = graph.compile()
run = compiled.invoke({"topic": "Local Unix IPC", "input": "Polish the draft", "history": []}, checkpoint_dir="data/ckpt")

print("Final state:", run.state)
print("Elapsed ms:", run.elapsed_ms)
print(compiled.to_mermaid(run.trace))
print(compiled.to_ascii())
```

---

## 9. AI LargeLab Central Learning & LoRA Training (`LargeLab`)

`LargeLab` and `CentralLearningHub` turn all agents into a **shared self-improving lab**:
1. Every `agent.run()` automatically records an `ExperienceRecord` into `central_learning.sqlite` (prompt, response, messages, tools, skills, reward, latency) and indexes high-reward solutions into the shared `RAGIndex`.
2. `distill_skill()` converts high-reward trajectories into new `Skill`s in the shared `SkillRegistry`.
3. `evaluate_agent()` scores agents against `EvalCase` benchmarks and feeds results back into the hub.
4. `export_dataset()` and `train_lora()` curate deduplicated `chatml`, `alpaca`, `sharegpt`, or `dpo` JSONL datasets, write `training_manifest.json`, run your `trainer_fn` or `trainer_cmd` subprocess, and optionally call `brain.models.import_lora()` to hot-register the trained LoRA into `Brain`.

```python
from pathlib import Path
from aiecosystem import Brain, EvalCase, LargeLab, LoraTrainingConfig

brain = Brain(auto_start=True)
lab = brain.lab(workspace_dir="data/largelab")

coder = lab.create_agent("coder", system="Write clean, fast Python.")
tester = lab.create_agent("tester", system="Write thorough unit tests.")

# 1. Run tasks (automatically recorded to CentralLearningHub + shared RAG)
coder.run("Write an LRU cache with TTL.")
tester.run("Write tests for an LRU cache with TTL.")

# 2. Distill a shared skill from successful trajectories
skill_obj = lab.hub.distill_skill("python_lru_patterns", min_reward=0.7)
print("Distilled skill:", skill_obj.name)

# 3. Evaluate on a benchmark suite
report = lab.evaluate_agent(
    coder,
    [EvalCase(prompt="Implement a thread-safe counter.", expected_substring="Lock")],
)
print(f"Eval pass rate: {report.passed}/{report.total} (avg={report.avg_score})")

# 4. Curate dataset & launch LoRA training
def run_local_trainer(cfg: LoraTrainingConfig, train_file: Path, eval_file: Path | None) -> Path:
    # Invoke your local fine-tuning script (e.g., llama-finetune / unsloth / peft)
    out_lora = train_file.parent / f"{cfg.lora_name}.safetensors"
    # ... training produces out_lora ...
    return out_lora

cfg = LoraTrainingConfig(
    lora_name="largelab_python_v1",
    base_model="primary",
    dataset_format="chatml",  # or "alpaca", "sharegpt", "dpo"
    min_reward=0.7,
    eval_split=0.1,
    rank=16,
    alpha=32,
    epochs=3,
    output_dir="data/largelab/loras",
)
training_run = lab.train_lora(cfg, trainer_fn=run_local_trainer, auto_import=True)
print("Training status:", training_run.status, "Artifact:", training_run.artifact_path)

# 5. Or run the entire loop as an Artex GraphMap pipeline
learning_graph = lab.build_learning_graph(coder, lora_config=cfg, trainer_fn=run_local_trainer).compile()
learning_graph.invoke({"input": "Build an async connection pool."})
```

---

## 10. Container Sandbox & MCP Integration (`ContainerRuntime`, `MCPClient`)

`ContainerRuntime` and `MCPClient` give any `Agent` or `AIEcosystem` instance isolated container execution (`docker`, `podman`, `nerdctl`) and **Model Context Protocol (MCP)** JSON-RPC 2.0 tool calling over `stdio` or `http`.

### `ContainerConfig` Parameters

| Field | Default | Description |
| :--- | :--- | :--- |
| `image` | `"python:3.12-slim"` | Container image to launch. |
| `name` | `None` | Optional container name. |
| `runtime` | `None` | `"docker"`, `"podman"`, or `"nerdctl"` (auto-detected when `None`). |
| `workdir` | `"/workspace"` | Working directory inside the container. |
| `mounts` | `{}` | Mapping of `host_path -> container_path` bind mounts. |
| `env` | `{}` | Environment variables injected into the container. |
| `network` | `None` | Network mode (e.g. `"none"` for offline isolation). |
| `memory_limit` | `None` | Memory cap (e.g. `"1g"`). |
| `cpus` | `None` | CPU limit (e.g. `"2"`). |
| `auto_remove` | `True` | Pass `--rm` when starting the container. |

### Built-In Container Sandbox Tools

Attaching a `ContainerRuntime` exposes four ready-to-use agent tools:
- `container_exec(command, workdir=None, timeout=30)`
- `container_read_file(path)`
- `container_write_file(path, content)`
- `container_list_dir(path=".")`

```python
from aiecosystem import AIEcosystem, ContainerConfig, ContainerRuntime

with ContainerRuntime(
    ContainerConfig(
        image="python:3.12-slim",
        workdir="/workspace",
        network="none",
        memory_limit="1g",
        cpus="2",
    )
) as box:
    ai = AIEcosystem()
    ai.add_container(box)

    coder = ai.agent("sandbox_coder", system="Run and verify code inside the container.")
    res = coder.run("Write /workspace/app.py that prints 2+2 and execute it.")
    print(res.text)
```

### Connecting Any External or Containerized MCP Server (`MCPClient`)

```python
from aiecosystem import Agent, Brain, MCPClient, MCPServerConfig

brain = Brain(auto_start=True)

with MCPClient(
    MCPServerConfig(
        name="filesystem_mcp",
        transport="stdio",
        command=["npx", "-y", "@modelcontextprotocol/server-filesystem", "/workspace"],
    )
) as mcp:
    agent = Agent(brain, name="mcp_agent", mcp_clients=[mcp])
    print(agent.run("List files in /workspace using your MCP tools.").text)
```

You can also expose `ContainerRuntime` itself as a stdio JSON-RPC 2.0 MCP server using `box.mcp_server().serve_streams()`.

---

## 11. Core AGI Agent & OS Capabilities (`AGIAgent`, `SystemToolkit`)

`AGIAgent` (aliased as `AGI`, or `ai.agi()` / `brain.agi()`) is the flagship Claude Code + Hermes-style autonomous agent with:
- **Chat, Streaming & Terminal REPL**: `agi.chat(...)`, `agi.stream(...)`, `agi.repl()`.
- **Slash Commands**: `/help`, `/plan <goal>`, `/rag <query>`, `/kg <query>`, `/skills`, `/distill <name>`, `/stats`, `/sys`, `/clear`.
- **Workspace Coding Tools**: `read_file`, `write_file`, `edit_file`, `list_dir`, `search_code`, `run_shell`.
- **Built-In OS & Hardware Tools (`SystemToolkit`)**: `system_info`, `notify`, `take_screenshot`, `camera_capture`, `mouse_move`, `mouse_click`, `key_press`, `type_text`, `keystroke_detect`, `clipboard_get`, `clipboard_set`, `audio_record`, `play_audio`, `speak`, `list_processes`, `kill_process`, `active_window`, `list_windows`, `screen_resolution`, `network_info`, `open_url`, `which`.
- **Subagents & GraphMap**: `spawn_subagent(role, task)` and `agi.plan_and_execute(goal)`.

```python
from aiecosystem import AIEcosystem

with AIEcosystem(auto_start=True, workspace_dir="data/largelab") as ai:
    agi = ai.agi("lead", workspace=".")
    print(agi.chat("/sys").text)
    print(agi.chat("Inspect the workspace and summarize the main modules.").text)
```

---

## 12. Terminal UI / CI CLI (`agi`), Cron, Policy, Hooks & Web Tools

### Terminal UI & Headless CI Mode

```bash
# Interactive Claude Code / OpenCode style Terminal UI
agi --workspace . --auto-start
python3 -m aiecosystem --ask-tools --restrict-workspace

# Headless / CI mode with JSON output
agi -p "Audit app.py and report issues" --json
echo "Summarize README.md" | agi --plain
```

### Cron Scheduler & Background Task Manager (`CronManager`)

```python
from aiecosystem import CronManager

cm = CronManager(db_path="data/largelab/cron.sqlite", workspace=".")
job = cm.schedule("nightly_check", command="pytest -q", cron="0 2 * * *", metadata={"owner": "ci"})
bg = cm.start_task("worker", command="python3 worker.py", metadata={"env": "prod"})
cm.kill_task(bg.id)
```

### Permission Policy, Workspace Guardrails, Hooks & Web Tools

```python
from aiecosystem import Agent, Brain, HookRegistry, PermissionPolicy, web_tools

brain = Brain(auto_start=True)
policy = PermissionPolicy(workspace=".", restrict_to_workspace=True)
policy.set_rule("run_shell", "ask")
policy.approval_fn = lambda name, args: input(f"Allow {name}? [y/N] ").lower() == "y"

hooks = HookRegistry()
hooks.on_pre_tool(lambda name, args: args)
hooks.on_post_tool(lambda name, args, out: out)

agent = Agent(brain, tools=web_tools(), policy=policy, hooks=hooks)
```

### Plugin Manager & Public Zero-Login Registry Hub (`PluginManager`, `RegistryHub`)

Compatible with Antigravity/Claude `plugin.json` and `SKILL.md` bundles. Downloads and activates public skills/plugins with **zero login**:

```python
from aiecosystem import PluginManager, RegistryHub

hub = RegistryHub(hub_urls=["https://example.com/aieco_hub.json"])
pm = PluginManager(plugins_dir="data/largelab/plugins", skills_dir="data/largelab/skills", hub=hub)

# Search public hub, install from URL or GitHub shorthand (owner/repo), or toggle plugins
print(pm.hub.search("security"))
pm.install_skill("https://raw.githubusercontent.com/owner/repo/main/skills/audit/SKILL.md")
plug = pm.install_plugin("owner/public-plugin@main")
pm.disable_plugin(plug.manifest.name)
pm.enable_plugin(plug.manifest.name)
```

---

## 13. Production Best Practices & Packaging

- **Thread Safety**: `BrainConfigManager`, `ModelRegistry`, `RAGIndex`, `KnowledgeGraph`, and `CentralLearningHub` all use `threading.RLock()` and `sqlite3(..., timeout=30.0)` so parallel `ModelSet.ask_all(parallel=True)`, `ToolRegistry.execute_batch(parallel=True)`, and `GraphMap` supersteps are safe.
- **Secret Isolation**: External provider API keys registered via `brain.models.register_external(..., api_key=...)` are stored in `config/secrets.json` with `0o600` permissions, never in `config.json`.
- **Clean `pip install` Packaging**: `pyproject.toml` (`include = ["aiecosystem*"]`) and `MANIFEST.in` (`prune docs`, `prune tests`) ensure that `docs/` and `tests/` are **never** installed into `site-packages` when users run `pip install`.

---

## 13. Next-Gen Agent, RAG kNN & `agi` CLI Features

### `RAGIndex.knn()` & Lean Context Injection
- `rag.knn(query, k=3, min_similarity=0.35)` performs cosine-similarity kNN retrieval (falling back to positive-score BM25 when unembedded) and filters out low-relevance chunks.
- `Agent._build_system_prompt()` uses `rag.knn(..., k=2, min_similarity=0.38)` and skips trivial queries (`len < 4`), keeping prompts fast and compact for small local models.

### `Agent` Checkpoints, Structured Outputs, Pagination & Loop Guard
- `lazy_tools=True` on `AGIAgent` sends `list_tools(page=1, page_size=10, query="")` + 6 core coding tools + last 5 called tools.
- `agent.run(..., response_schema=..., on_event=...)` extracts/validates JSON outputs into `AgentResult.parsed` (with 1 automatic repair turn) and emits lifecycle events (`run_start`, `step_start`, `tool_batch`, `loop_guard`, `run_end`).
- `agent.checkpoint()` / `agent.restore(cp)` and `agent.memory.compact(keep_recent=6)` support rollback and context compaction.
- `compiled_graph.resume(checkpoint_path)` resumes `GraphMap` workflows from saved `step_*.json` checkpoints.

### `agi` Terminal UI (`~/.agi` Storage & Key Bindings)
- Stores history, SQLite DBs, sessions, skills, plugins, and artifacts in `~/.agi` by default (`--lab-dir` to override) and auto-starts `aieco-brain` (`--no-auto-start` to disable).
- Live popup suggestions as you type `@` (including `@..`, `@../`, `@~/`, `@/`) or `/`, ANSI Markdown rendering, `Ctrl+O` (`/expand`), `Ctrl+G` (`/suggestion`), `Ctrl+T` (`/status`), `Ctrl+C` task cancel, `Ctrl+D` exit, and `/keys` to view all shortcuts.
- Full workflow slash commands: `/goal`, `/teamwork`, `/grill-me`, `/artifact`, `/steps`, `/suggestion` (`/1`..`/3`), `/compact`, `/model`, `/status`, `/diff`, `/policy`, `/keys`.
