---
name: aiecosystem-framework
description: How to use, extend, and operate the AIEcosystem pure-stdlib Python SDK, AGIAgent Terminal UI/CLI, Hybrid RAG, KnowledgeGraph, GraphMap, LargeLab, CronManager, SystemToolkit, Container/MCP, and Plugin/Skill Managers.
tags: [aiecosystem, agi, rag, knowledge-graph, graphmap, largelab, mcp, cron, skills, plugins]
---

# AIEcosystem Framework Skill

Use this skill when building, running, or automating tasks with the `aiecosystem` Python framework (`>=3.10`, pure stdlib, zero runtime dependencies, direct `AF_UNIX` IPC to `aieco-brain`).

## 1. Quick Entry Points

### Unified Class Facade (`AIEcosystem` / `Ecosystem`)
```python
from aiecosystem import AIEcosystem, tool, skill

with AIEcosystem(auto_start=True, workspace_dir="data/largelab") as ai:
    ai.learn("Service architecture facts.", extract_graph=True)
    agent = ai.agent("assistant")
    print(agent.run("Summarize our architecture.").text)
```

### Core AGI Agent (`AGIAgent` / `AGI`) & Terminal UI / CI CLI
```bash
agi --workspace . --auto-start                 # Interactive Terminal UI
agi --workspace . --ask-tools --restrict-workspace
agi -p "Audit app.py" --json                   # Headless CI mode
python3 -m aiecosystem --help
```

CLI slash commands:
- `/help`, `/tools`, `/sys`, `/stats`, `/clear`, `/exit`
- `/plan <goal>`, `/graph <goal>`, `/stream <prompt>`
- `/learn <text|file>`, `/rag <query>`, `/kg <query>`
- `/skill [list|show|create|update|rm|fetch]`
- `/plugin [list|install|enable|disable|rm]`, `/hub [search|install]`
- `/cron [list|tasks|add|run|kill|pause|resume|rm]`
- `/sessions`, `/save [id]`, `/resume <id>`

## 2. Core Components & Imports

| Component | Purpose | Key Import |
| :--- | :--- | :--- |
| `Brain` & Handles | Direct `AF_UNIX` IPC & RAM-only multimodal pipelines | `Brain`, `ChatModel`, `ImageGenModel`, `UpscaleModel`, `OnnxModel`, `OcrModel`, `EmbeddingModel`, `ModelSet` |
| `RAGIndex` | Hybrid dense float32 + BM25 + RRF + SQLite | `RAGIndex`, `Document`, `chunk_text` |
| `KnowledgeGraph` / `KnowledgeBase` | Adjacency KG, BFS, shortest path, GraphRAG | `KnowledgeGraph`, `KnowledgeBase`, `Entity`, `Relation` |
| `SkillManager` & `SkillRegistry` | Persistent `SKILL.md` CRUD, public fetch & AI self-skill tools | `SkillManager`, `SkillRegistry`, `@skill` |
| `PluginManager` & `RegistryHub` | Antigravity/Claude `plugin.json` + zero-login public hub | `PluginManager`, `PluginManifest`, `RegistryHub` |
| `Agent` / `AgentTeam` / `AGIAgent` | Tool-calling loops, memory, subagents & coding/OS tools | `Agent`, `AgentTeam`, `AGIAgent`, `@tool` |
| `GraphMap` (`ArtexGraph`) | Parallel supersteps, cycles, reducers, Mermaid/DOT/ASCII | `GraphMap`, `StateGraph`, `ArtexGraph`, `START`, `END` |
| `LargeLab` / `CentralLearningHub` | Shared SQLite experience store, skill distillation & LoRA training | `LargeLab`, `CentralLearningHub`, `LoraTrainingConfig`, `EvalCase` |
| `ContainerRuntime` & `MCPClient` | Isolated Docker/Podman sandbox & stdio/HTTP JSON-RPC 2.0 MCP | `ContainerRuntime`, `ContainerConfig`, `ContainerMCPServer`, `MCPClient`, `MCPServerConfig` |
| `SystemToolkit` | Screenshot, camera, notify, mouse/key, keystroke detect, audio, process, window, network, coding tools | `SystemToolkit` |
| `CronManager` | 5-field cron & interval scheduler + async task runner/kill | `CronManager`, `CronExpression`, `CronJob`, `RunningTask` |
| `PermissionPolicy` & `HookRegistry` | `allow`/`ask`/`deny` rules, workspace sandboxing, pre/post/error hooks | `PermissionPolicy`, `HookRegistry` |
| `web_tools` | Pure-stdlib HTML-to-text `web_fetch` & `http_request` | `web_fetch`, `http_request`, `web_tools` |

## 3. Persistent Storage Layout (`workspace_dir`, default `data/largelab/`)
- `central_learning.sqlite`: all agent trajectories, rewards & skill metrics
- `rag.sqlite`: shared Hybrid RAG chunks & float32 vectors
- `knowledge_graph.sqlite`: shared Knowledge Graph entities & relations
- `cron.sqlite`: persistent scheduled cron jobs
- `skills/<name>/SKILL.md`: distilled, created, and fetched skills
- `plugins/<name>/plugin.json`: installed plugins
- `sessions/<id>.json`: saved `AGIAgent` conversation sessions
- `loras/<lora_name>_<run_id>/`: curated datasets, `training_manifest.json`, and LoRA artifacts

## 4. Verification Commands
```bash
python3 -m compileall -q aiecosystem tests examples
python3 -W error::ResourceWarning -m unittest discover -s tests -v
```
