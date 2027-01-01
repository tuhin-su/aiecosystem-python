"""Core AGI Agent (Claude Code + Hermes style): chat, slash commands, coding/system tools, subagents & central learning."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator

from .agent import Agent, AgentMemory, AgentResult, AgentStep, Tool, tool
from .cron import CronManager
from .graph import GraphMap
from .largelab import CentralLearningHub, LargeLab
from .plugins import PluginManager
from .policy import HookRegistry, PermissionPolicy
from .skills import SkillManager
from .system import SystemToolkit
from .types import AIEcosystemError, ImageInput
from .web import web_tools


class AGIAgent:
    """Flagship autonomous AGI agent combining chat, slash commands, coding/system tools, RAG/KG, Skills, MCP & LargeLab."""

    def __init__(
        self,
        brain: Any,
        *,
        name: str = "agi",
        model: str | None = None,
        workspace: str | Path = ".",
        lab_dir: str | Path = "data/largelab",
        system_prompt: str | None = None,
        enable_coding_tools: bool = True,
        enable_system_tools: bool = True,
        enable_multimodal_tools: bool = True,
        enable_web_tools: bool = True,
        container: Any = None,
        mcp_clients: list[Any] | None = None,
        hub: CentralLearningHub | None = None,
        system_toolkit: SystemToolkit | None = None,
        cron_manager: CronManager | None = None,
        plugin_manager: PluginManager | None = None,
        skill_manager: SkillManager | None = None,
        policy: PermissionPolicy | None = None,
        hooks: HookRegistry | None = None,
        session_id: str | None = None,
        max_steps: int = 12,
        **chat_params: Any,
    ) -> None:
        self.brain = brain
        self.name = name
        self.workspace = Path(workspace).expanduser().resolve()
        self.lab = LargeLab(brain, workspace_dir=lab_dir, hub=hub)
        self.hub = self.lab.hub
        self.system = system_toolkit or SystemToolkit(workspace=self.workspace)
        self.policy = policy or PermissionPolicy(workspace=self.workspace)
        self.hooks = hooks or HookRegistry()
        self.session_id = session_id or uuid.uuid4().hex[:10]
        self.cron = cron_manager or CronManager(
            db_path=self.lab.workspace / "cron.sqlite",
            workspace=self.workspace,
            agent_executor=lambda p: self.chat(p).text,
        )
        self.plugins = plugin_manager or PluginManager(
            plugins_dir=self.lab.workspace / "plugins",
            skills_dir=self.lab.workspace / "skills",
            skill_registry=self.hub.skills,
        )
        self.skill_manager = skill_manager or SkillManager(
            skills_dir=self.lab.workspace / "skills",
            registry=self.hub.skills,
            hub=self.plugins.hub,
        )

        tools: list[Tool | Callable[..., Any]] = []
        if enable_coding_tools:
            tools.extend(self.system.coding_tools())
        if enable_system_tools:
            tools.extend(self.system.system_tools())
        if enable_web_tools:
            tools.extend(web_tools())
        tools.extend(self.cron.to_tools())
        tools.extend(self.plugins.to_tools())
        tools.extend(self.skill_manager.to_tools())

        @tool(
            name="spawn_subagent",
            description="Spawn an isolated specialist subagent to solve a focused subtask.",
        )
        def spawn_subagent(role: str, task: str) -> str:
            sub = Agent(
                self.brain,
                name=f"{self.name}_{role}",
                model=model,
                system=f"You are a specialist subagent acting as {role}.",
                tools=self.system.coding_tools() if enable_coding_tools else None,
                skills=self.hub.skills,
                rag=self.hub.rag,
                knowledge=self.hub.knowledge,
                lab=self.hub,
                max_steps=6,
            )
            return sub.run(task).text

        @tool(
            name="run_parallel_subagents",
            description="Run multiple {role, task} specialist subagents in parallel and return their outputs.",
        )
        def run_parallel_subagents(tasks: list[dict[str, str]]) -> list[dict[str, str]]:
            from concurrent.futures import ThreadPoolExecutor

            if not tasks:
                return []

            def _run_one(item: dict[str, str]) -> dict[str, str]:
                r = str(item.get("role") or "worker")
                t = str(item.get("task") or "")
                return {"role": r, "output": spawn_subagent(r, t)}

            with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as pool:
                return list(pool.map(_run_one, tasks[:8]))

        self._current_steps: list[dict[str, str]] = []
        self.on_steps: Callable[[list[dict[str, str]]], None] | None = None

        @tool(
            name="update_steps",
            description="Update the live progress checklist of steps ([{title, status}]).",
        )
        def update_steps(steps: list[dict[str, str]]) -> dict[str, Any]:
            cleaned: list[dict[str, str]] = []
            for st in steps[:12]:
                cleaned.append(
                    {
                        "title": str(st.get("title") or "").strip(),
                        "status": str(st.get("status") or "pending").strip(),
                    }
                )
            self._current_steps = cleaned
            if self.on_steps is not None:
                self.on_steps(cleaned)
            return {"ok": True, "count": len(cleaned), "steps": cleaned}

        @tool(
            name="save_artifact",
            description="Save a structured Markdown report or plan artifact to ~/.agi/artifacts/<name>.md.",
        )
        def save_artifact(name: str, content: str) -> str:
            path = self.save_artifact_file(name, content)
            return str(path)

        tools.extend([spawn_subagent, run_parallel_subagents, update_steps, save_artifact])

        prompt = system_prompt or (
            "You are AIEcosystem AGI, a fast local coding and system assistant. "
            f"Working directory (pwd): {self.workspace}. Use relative paths with read_file/write_file/edit_file to read and write files here. "
            "Answer directly when no tool is needed. "
            "Use brain_models() to discover available peer models and brain_call_model(model=..., prompt=...) to delegate tasks to specialist models. "
            f"You have {len(tools)}+ tools available (10 per page): call list_tools(page=1) to browse or filter them."
        )
        self.agent = Agent(
            brain,
            name=name,
            model=model,
            system=prompt,
            tools=tools,
            skills=self.hub.skills,
            rag=self.hub.rag,
            knowledge=self.hub.knowledge,
            memory=AgentMemory(max_messages=60),
            max_steps=max_steps,
            enable_multimodal_tools=enable_multimodal_tools,
            container=container,
            mcp_clients=mcp_clients,
            lab=self.hub,
            policy=self.policy,
            hooks=self.hooks,
            lazy_tools=True,
            core_tools=(
                "read_file",
                "write_file",
                "edit_file",
                "list_dir",
                "search_code",
                "run_shell",
                "brain_models",
                "brain_call_model",
                "brain_generate_image",
                "brain_ocr",
            ),
            recent_tools_limit=5,
            **chat_params,
        )
        self.lab.register_agent(self.agent)

    # --- Session Persistence ---

    def _sessions_dir(self) -> Path:
        return self.lab.workspace / "sessions"

    def save_session(self, session_id: str | None = None) -> Path:
        sid = (session_id or self.session_id).strip()
        sdir = self._sessions_dir()
        sdir.mkdir(parents=True, exist_ok=True)
        path = sdir / f"{sid}.json"
        payload = {
            "session_id": sid,
            "agent": self.name,
            "workspace": str(self.workspace),
            "history": self.agent.memory.history,
        }
        path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
        self.session_id = sid
        return path

    def load_session(self, session_id: str) -> list[dict[str, Any]]:
        path = self._sessions_dir() / f"{session_id.strip()}.json"
        if not path.is_file():
            raise AIEcosystemError(f"Session '{session_id}' not found at {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.session_id = str(data.get("session_id") or session_id)
        self.agent.memory.history = list(data.get("history") or [])
        return self.agent.memory.history

    def list_sessions(self) -> list[str]:
        sdir = self._sessions_dir()
        if not sdir.is_dir():
            return []
        return sorted(p.stem for p in sdir.glob("*.json"))

    # --- Artifact Persistence ---

    def _artifacts_dir(self) -> Path:
        return self.lab.workspace / "artifacts"

    def save_artifact_file(self, name: str, content: str) -> Path:
        safe = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in name.strip()) or "artifact"
        if not safe.endswith(".md"):
            safe += ".md"
        adir = self._artifacts_dir()
        adir.mkdir(parents=True, exist_ok=True)
        path = adir / safe
        path.write_text(content.rstrip() + "\n", encoding="utf-8")
        return path

    def list_artifacts(self) -> list[str]:
        adir = self._artifacts_dir()
        if not adir.is_dir():
            return []
        return sorted(p.name for p in adir.glob("*.md"))

    def read_artifact(self, name: str) -> str:
        safe = name.strip()
        if not safe.endswith(".md"):
            safe += ".md"
        path = self._artifacts_dir() / safe
        if not path.is_file():
            raise AIEcosystemError(f"Artifact '{name}' not found at {path}")
        return path.read_text(encoding="utf-8")

    def run_team(self, goal: str) -> AgentResult:
        """Run a coordinated planner -> executor -> verifier AgentTeam on a goal."""
        from .agent import AgentTeam

        planner = Agent(
            self.brain,
            name="planner",
            model=self.agent.model,
            system="Break down the goal into clear, actionable steps.",
            rag=self.hub.rag,
            knowledge=self.hub.knowledge,
            max_steps=4,
        )
        executor = Agent(
            self.brain,
            name="executor",
            model=self.agent.model,
            system="Execute the plan using workspace tools accurately.",
            tools=self.agent.tools.list(),
            lazy_tools=True,
            core_tools=self.agent.core_tools,
            max_steps=10,
        )
        verifier = Agent(
            self.brain,
            name="verifier",
            model=self.agent.model,
            system="Verify the work, run checks if applicable, and summarize results.",
            tools=self.system.coding_tools(),
            max_steps=6,
        )
        team = AgentTeam(
            self.brain,
            agents=[planner, executor, verifier],
            supervisor_name="supervisor",
            model=self.agent.model,
        )
        return team.run(goal)

    def _handle_slash_command(self, text: str) -> AgentResult | None:
        cmd, _, arg = text.strip().partition(" ")
        cmd_low = cmd.lower()
        arg = arg.strip()

        if cmd_low == "/help":
            help_text = (
                "Available commands:\n"
                "  /plan <goal>      - Generate an ordered execution plan\n"
                "  /rag <query>      - Search central Hybrid RAG\n"
                "  /kg <query>       - Query central Knowledge Graph\n"
                "  /skills           - List available skills\n"
                "  /distill <name>   - Distill recent successes into a Skill\n"
                "  /stats            - Show CentralLearningHub telemetry\n"
                "  /sys              - Show OS/CPU/RAM/disk telemetry\n"
                "  /clear            - Clear working conversation memory"
            )
            return AgentResult(text=help_text)
        if cmd_low == "/plan":
            steps = self.agent.plan(arg or "Summarize next steps")
            return AgentResult(text="\n".join(f"{i}. {s}" for i, s in enumerate(steps, start=1)))
        if cmd_low == "/rag":
            hits = self.hub.rag.search(arg, top_k=5)
            lines = [f"[{i}] ({h.score:.4f}) {h.text[:160]}" for i, h in enumerate(hits, start=1)]
            return AgentResult(text="\n".join(lines) if lines else "No RAG matches.")
        if cmd_low == "/kg":
            kg = self.hub.knowledge.graph
            ents = kg.search_entities(arg, top_k=5)
            _, rels = kg.bfs_subgraph([e.id for e in ents], max_hops=2)
            lines = [f"({r.source}) -[{r.predicate}]-> ({r.target})" for r in rels]
            return AgentResult(text="\n".join(lines) if lines else "No Knowledge Graph matches.")
        if cmd_low == "/skills":
            return AgentResult(text=self.hub.skills.system_summary() or "No skills registered.")
        if cmd_low == "/distill":
            sk = self.hub.distill_skill(arg or f"{self.name}_skill", min_reward=0.5)
            return AgentResult(text=f"Distilled skill '{sk.name}': {sk.description}")
        if cmd_low == "/stats":
            return AgentResult(text=str(self.hub.stats()))
        if cmd_low == "/sys":
            return AgentResult(text=str(self.system.system_info()))
        if cmd_low == "/clear":
            self.agent.memory.clear()
            return AgentResult(text="Working memory cleared.")
        return None

    def chat(
        self,
        message: str,
        *,
        images: list[ImageInput] | None = None,
        on_step: Callable[[AgentStep], None] | None = None,
        **chat_params: Any,
    ) -> AgentResult:
        """Send a chat message or slash command to the AGI agent."""
        if message.lstrip().startswith("/"):
            slash_res = self._handle_slash_command(message)
            if slash_res is not None:
                return slash_res
        return self.agent.run(message, images=images, on_step=on_step, **chat_params)

    def stream(self, message: str, **chat_params: Any) -> Iterator[str]:
        """Stream a direct chat response using the AGI system prompt, memory, and RAG/KG context."""
        sys_prompt = self.agent._build_system_prompt(message)
        messages: list[dict[str, Any]] = []
        if self.agent.memory.history:
            messages.extend(self.agent.memory.history)
        messages.append({"role": "user", "content": message})

        chunks: list[str] = []
        for chunk in self.brain.stream(messages, model=self.agent.model, system=sys_prompt, **chat_params):
            chunks.append(chunk)
            yield chunk
        full_text = "".join(chunks)
        self.agent.memory.add("user", message)
        self.agent.memory.add("assistant", full_text)

    def plan_and_execute(self, goal: str) -> GraphMap:
        """Build an Artex GraphMap: plan -> execute -> distill_skill."""
        g = GraphMap(f"agi_{self.name}")
        agi_ref = self

        g.add_node("plan", lambda s: {"plan": agi_ref.agent.plan(str(s.get("input") or goal))}, kind="planner")
        g.add_node(
            "execute",
            lambda s: {
                "output": agi_ref.chat(
                    f"Execute this goal: {s.get('input') or goal}\nPlan: {s.get('plan')}"
                ).text
            },
            kind="agent",
        )
        g.set_entry_point("plan")
        g.add_edge("plan", "execute")
        g.set_finish_point("execute")
        return g

    def repl(self, prompt_label: str = "agi> ") -> None:
        """Run an interactive terminal chat loop (type 'exit' or 'quit' to stop)."""
        while True:
            try:
                line = input(prompt_label)
            except (EOFError, KeyboardInterrupt):
                print()
                break
            clean = line.strip()
            if not clean:
                continue
            if clean.lower() in ("exit", "quit", "/exit", "/quit"):
                break
            res = self.chat(clean)
            print(res.text)


AGI = AGIAgent
