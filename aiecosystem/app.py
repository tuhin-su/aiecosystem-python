"""Clean, single-import class-based facade for the entire AIEcosystem framework."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterator

from .agent import Agent, AgentTeam, Tool, ToolRegistry
from .brain import Brain
from .container_mcp import ContainerConfig, ContainerRuntime, MCPClient, MCPServerConfig
from .graph import GraphMap
from .knowledge import KnowledgeBase, KnowledgeGraph
from .largelab import (
    CentralLearningHub,
    EvalCase,
    EvalReport,
    LargeLab,
    LoraTrainingConfig,
    TrainingRun,
)
from .rag import RAGAnswer, RAGIndex, SearchHit
from .skills import Skill, SkillRegistry
from .types import (
    ChatResult,
    EmbeddingResult,
    FeaturesResult,
    ImageInput,
    ImageResult,
    SegmentResult,
    UpscaleResult,
)


class AIEcosystem:
    """All-in-one class-based entry point: Brain + RAG + KnowledgeGraph + Skills + Agents + GraphMap + LargeLab.

    Example:
        from aiecosystem import AIEcosystem

        ai = AIEcosystem()
        ai.learn("AIEcosystem uses AF_UNIX IPC.")
        agent = ai.agent("assistant")
        print(agent.run("How does AIEcosystem communicate?").text)
    """

    def __init__(
        self,
        *,
        home: str | Path | None = None,
        config_path: str | Path | None = None,
        sockfile: str | Path | None = None,
        auto_start: bool = False,
        workspace_dir: str | Path = "data/largelab",
        brain: Any = None,
    ) -> None:
        self.brain: Any = (
            brain
            if brain is not None
            else Brain(
                home=home,
                config_path=config_path,
                sockfile=sockfile,
                auto_start=auto_start,
            )
        )
        self.workspace = Path(workspace_dir)
        self.skills = SkillRegistry()
        self.tools = ToolRegistry()
        self.rag = RAGIndex(self.brain)
        self.kg = KnowledgeGraph()
        self.kb = KnowledgeBase(self.brain, rag=self.rag, graph=self.kg)
        self.hub = CentralLearningHub(
            self.brain,
            db_path=self.workspace / "central_learning.sqlite",
            skills=self.skills,
            rag=self.rag,
            knowledge=self.kb,
        )
        self.lab = LargeLab(self.brain, workspace_dir=self.workspace, hub=self.hub)

    def __enter__(self) -> AIEcosystem:
        if hasattr(self.brain, "start") and getattr(self.brain, "_auto_start", False):
            self.brain.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        if hasattr(self.brain, "stop"):
            self.brain.stop()

    # --- Direct Brain Multimodal Shortcuts ---

    def chat(self, prompt_or_messages: str | list[dict[str, Any]], **kwargs: Any) -> ChatResult:
        return self.brain.chat(prompt_or_messages, **kwargs)

    def stream(self, prompt_or_messages: str | list[dict[str, Any]], **kwargs: Any) -> Iterator[str]:
        return self.brain.stream(prompt_or_messages, **kwargs)

    def embed(self, inputs: str | list[str], **kwargs: Any) -> EmbeddingResult:
        return self.brain.embed(inputs, **kwargs)

    def ocr(self, image: ImageInput, **kwargs: Any) -> ChatResult:
        return self.brain.ocr(image, **kwargs)

    def generate_image(self, prompt: str, **kwargs: Any) -> ImageResult:
        return self.brain.generate_image(prompt, **kwargs)

    def upscale(self, image: ImageInput, **kwargs: Any) -> UpscaleResult:
        return self.brain.upscale(image, **kwargs)

    def segment(self, image: ImageInput, **kwargs: Any) -> SegmentResult:
        return self.brain.segment(image, **kwargs)

    def features(self, image: ImageInput, **kwargs: Any) -> FeaturesResult:
        return self.brain.features(image, **kwargs)

    # --- RAG & Knowledge Shortcuts ---

    def learn(
        self,
        text: str,
        *,
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        extract_graph: bool = False,
    ) -> list[str]:
        return self.kb.ingest(
            text,
            doc_id=doc_id,
            metadata=metadata,
            extract_graph=extract_graph,
        )

    def search(self, query: str, *, top_k: int = 5, mode: str = "hybrid") -> list[SearchHit]:
        return self.rag.search(query, top_k=top_k, mode=mode)

    def ask_rag(self, question: str, *, top_k: int = 5, **kwargs: Any) -> RAGAnswer:
        return self.rag.query(question, top_k=top_k, **kwargs)

    def ask_knowledge(self, question: str, *, top_k: int = 5, hops: int = 2, **kwargs: Any) -> RAGAnswer:
        return self.kb.query(question, top_k=top_k, hops=hops, **kwargs)

    # --- Skills & Tools ---

    def add_skill(self, item: Skill | Callable[..., Any]) -> Skill:
        return self.skills.register(item)

    def load_skills(self, directories: str | Path | list[str | Path]) -> list[Skill]:
        return self.skills.discover(directories)

    def add_tool(self, item: Tool | Callable[..., Any]) -> Tool:
        return self.tools.register(item)

    def add_container(self, container: ContainerRuntime | ContainerConfig | None = None) -> ContainerRuntime:
        rt = container if isinstance(container, ContainerRuntime) else ContainerRuntime(container)
        for t in rt.to_tools():
            self.tools.register(t)
        return rt

    def add_mcp(self, server: MCPClient | MCPServerConfig, *, prefix: str = "") -> MCPClient:
        client = server if isinstance(server, MCPClient) else MCPClient(server)
        for t in client.to_tools(prefix=prefix):
            self.tools.register(t)
        return client

    # --- Agents, Teams & Artex GraphMap ---

    def agent(
        self,
        name: str = "assistant",
        *,
        model: str | None = None,
        system: str = "You are a self-improving AI agent.",
        tools: list[Tool | Callable[..., Any]] | None = None,
        **kwargs: Any,
    ) -> Agent:
        combined: list[Tool | Callable[..., Any]] = [*self.tools.list(), *(tools or [])]
        return self.lab.create_agent(
            name,
            model=model,
            system=system,
            tools=combined,
            **kwargs,
        )

    def team(self, supervisor: Agent | str, specialists: dict[str, Agent]) -> AgentTeam:
        sup = self.agent(supervisor) if isinstance(supervisor, str) else supervisor
        return AgentTeam(sup, specialists)

    def graph(self, name: str = "workflow", **kwargs: Any) -> GraphMap:
        return GraphMap(name, **kwargs)

    # --- Central LargeLab Learning & LoRA Training ---

    def evaluate(self, agent: Agent | str, cases: list[EvalCase]) -> EvalReport:
        return self.lab.evaluate_agent(agent, cases)

    def distill_skill(self, name: str, *, min_reward: float = 0.7, agent_name: str | None = None) -> Skill:
        return self.hub.distill_skill(name, min_reward=min_reward, agent_name=agent_name)

    def train_lora(
        self,
        lora_name: str,
        *,
        base_model: str = "primary",
        dataset_format: str = "chatml",
        min_reward: float = 0.7,
        epochs: int = 3,
        trainer_fn: Callable[[LoraTrainingConfig, Path, Path | None], Path | None] | None = None,
        auto_import: bool = True,
    ) -> TrainingRun:
        cfg = LoraTrainingConfig(
            lora_name=lora_name,
            base_model=base_model,
            dataset_format=dataset_format,
            min_reward=min_reward,
            epochs=epochs,
            output_dir=self.workspace / "loras",
        )
        return self.lab.train_lora(cfg, trainer_fn=trainer_fn, auto_import=auto_import)

    def stats(self) -> dict[str, Any]:
        return self.hub.stats()


Ecosystem = AIEcosystem
