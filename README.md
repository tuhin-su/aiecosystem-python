# AIEcosystem Python SDK

[![CI](https://github.com/tuhin-su/aiecosystem-python/actions/workflows/ci.yml/badge.svg)](https://github.com/tuhin-su/aiecosystem-python/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Pure-stdlib Python SDK for **[AIEcosystem](https://github.com/tuhin-su/AIEcosystem)** — communicating directly with `aieco-brain` over its local Unix domain socket (`data/brain.sock` or a custom `sockfile`) with **zero runtime dependencies** and **zero HTTP overhead**.

## Features

- **Pure Python stdlib** — no `requests`, `httpx`, `pydantic`, or heavy runtime dependencies (`dependencies = []`).
- **Direct Unix IPC (`AF_UNIX`)** — connects to `data/brain.sock` or any custom socket path via `sockfile=...`.
- **Unified Multimodal Interface** — chat, streaming, vision, OCR, embeddings, FLUX image generation (with on-demand LoRAs), 4x/8K upscaling, ONNX segmentation, and DINOv2 visual features.
- **Typed Model Handles & Composition** — `ChatModel`, `OcrModel`, `EmbeddingModel`, `ImageGenModel`, `UpscaleModel`, `OnnxModel`, and `ModelSet` pipelines passing RAM buffers directly between models.
- **Agentic Framework (`AIEcosystem` Facade)** — Hybrid `RAGIndex` (dense + BM25 + RRF + `knn()` similarity filtering), `KnowledgeGraph` / `KnowledgeBase` (GraphRAG), `SkillRegistry` & `SkillManager` (AI self-skill CRUD + `SKILL.md` + `@skill`), `Agent` & `AgentTeam` (`@tool`, `response_schema`, `checkpoint()`/`restore()`, `list_tools(page=1)` pagination, loop guard), Artex-style `GraphMap` workflows (with `resume()`), `LargeLab` Central Learning & LoRA training, `ContainerRuntime` + `MCPClient`, `SystemToolkit` OS/desktop tools, `CronManager`, `PermissionPolicy` + `HookRegistry`, `PluginManager` + zero-login `RegistryHub`, and the `agi` Terminal UI / CI CLI.
- **Full Brain Control** — `BrainConfigManager`, `ModelRegistry` (`.xz` export/import, Hugging Face `pull()`, external providers), `SoulManager`, `LogManager`, and `LiveCatalog` autocomplete.
- **PEP 561 Typed** — ships `py.typed` with full type hints and `StrEnum` / `Literal` IDE suggestions.

## Installation

Install directly from GitHub with `pip`:

```bash
pip install git+https://github.com/tuhin-su/aiecosystem-python.git
```

Or clone and install in editable mode for development:

```bash
git clone https://github.com/tuhin-su/aiecosystem-python.git
cd aiecosystem-python
pip install -e .
```

### Global System Install (`/opt/aiecosystem-python`)

To install only the necessary runtime package files into `/opt/aiecosystem-python` (excluding `docs/` and `tests/`) and register `aiecosystem` globally for system Python:

```bash
sudo ./install.sh
```

Custom prefix, interpreter, or uninstall:

```bash
sudo ./install.sh --prefix /opt/aiecosystem-python --python /usr/bin/python3
sudo ./install.sh --uninstall
```

## Quick Start

### Connect via default home or custom `sockfile`

```python
from aiecosystem import Brain, ChatModel

# Default: auto-discovers AIECO_HOME / /opt/aiecosystem / cwd -> data/brain.sock
brain = Brain()
print(brain.chat("Summarize local Unix IPC in one sentence.").text)

# Custom socket file: connect to any specific brain.sock
brain = Brain(sockfile="/path/to/brain.sock")
print(brain.ps())

# Or directly on a model handle:
chat = ChatModel(sockfile="/path/to/brain.sock")
print(chat.ask("Hello!").text)
```

### Terminal UI & CI Mode (`agi` CLI)

```bash
agi                                   # Interactive Terminal UI (auto-starts aieco-brain, stores data in ~/.agi)
agi --workspace . --image shot.png    # Attach images or mention @file / @../path inline
agi -p "Summarize this repo" --json   # Headless CI mode
```

Interactive highlights: live `@file` (including `../`, `~/`, `/`) and `/command` popup menus, ANSI Markdown rendering, `Ctrl+O` (`/expand`) to toggle tool outputs, `Ctrl+C` to stop the current task without exiting, `Ctrl+D` to quit, plus `/goal`, `/teamwork`, `/grill-me`, `/artifact`, `/steps`, `/suggestion`, `/compact`, `/model`, `/status`, `/diff`, `/policy`, and `/keys`.

### Streaming, Vision, and Multimodal Handles

```python
from aiecosystem import Brain, ImageGenModel, UpscaleModel, LoRAs

brain = Brain(auto_start=True)

# Token streaming
for chunk in brain.stream("Write a haiku about local inference."):
    print(chunk, end="", flush=True)

# Image generation + 4x/8K upscale in RAM
gen = ImageGenModel(brain)
img = gen.generate("A serene mountain lake at dawn", loras=[LoRAs.LIGHTNING_4STEPS])
up = UpscaleModel(brain).upscale(img)
up.save("output_upscaled.png")
```

## Documentation & Examples

- Core Brain & Model Handles: [docs/PYTHON_SDK.md](docs/PYTHON_SDK.md)
- Full Framework Guide (`AIEcosystem`, RAG, KnowledgeGraph, Skills, Agents, `GraphMap`, `LargeLab`, `ContainerRuntime` & `MCPClient`): [docs/FRAMEWORK_GUIDE.md](docs/FRAMEWORK_GUIDE.md)
- Runnable Examples: [examples/](examples/) (`01_brain_and_models.py` through `08_cron_plugins_and_cli.py`)

## Testing

```bash
python3 -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
