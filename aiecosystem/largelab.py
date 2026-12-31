"""AI LargeLab: Central Learning System for all agents, skill distillation, dataset curation, and LoRA training."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .agent import Agent, AgentResult
from .graph import GraphMap
from .knowledge import KnowledgeBase, KnowledgeGraph
from .rag import RAGIndex
from .skills import Skill, SkillRegistry, write_skill_md
from .types import AIEcosystemError, open_sqlite


@dataclass
class ExperienceRecord:
    """One recorded agent/skill/graph execution trajectory in the central learning hub."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    ts: float = field(default_factory=time.time)
    agent_name: str = "agent"
    model: str = ""
    prompt: str = ""
    response: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    skills_used: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    success: bool = True
    reward: float = 1.0
    feedback: str = ""
    elapsed_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillMetrics:
    name: str
    uses: int = 0
    successes: int = 0
    total_reward: float = 0.0

    @property
    def success_rate(self) -> float:
        return (self.successes / self.uses) if self.uses > 0 else 0.0

    @property
    def avg_reward(self) -> float:
        return (self.total_reward / self.uses) if self.uses > 0 else 0.0


@dataclass
class LoraTrainingConfig:
    """Configuration for curating datasets and training a new LoRA adapter."""

    lora_name: str
    base_model: str = "primary"
    dataset_format: str = "chatml"  # chatml | alpaca | sharegpt | dpo
    min_reward: float = 0.7
    only_success: bool = True
    eval_split: float = 0.1
    rank: int = 16
    alpha: int = 32
    learning_rate: float = 2e-4
    epochs: int = 3
    batch_size: int = 4
    output_dir: str | Path = "data/largelab/loras"
    trainer_cmd: list[str] | None = None


@dataclass
class TrainingRun:
    id: str
    lora_name: str
    base_model: str
    train_file: Path
    eval_file: Path | None
    sample_count: int
    status: str  # prepared | running | completed | failed
    artifact_path: Path | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class EvalCase:
    prompt: str
    expected_substring: str | None = None
    scorer: Callable[[str], float] | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    agent_name: str
    total: int
    passed: int
    avg_score: float
    details: list[dict[str, Any]] = field(default_factory=list)


class CentralLearningHub:
    """Shared SQLite-backed learning memory, skill tracker, and knowledge distiller for all agents."""

    def __init__(
        self,
        brain: Any = None,
        *,
        db_path: str | Path | None = None,
        skills_dir: str | Path | None = None,
        skills: SkillRegistry | None = None,
        rag: RAGIndex | None = None,
        knowledge: KnowledgeGraph | KnowledgeBase | None = None,
    ) -> None:
        self.brain = brain
        self.db_path = Path(db_path) if db_path is not None else None
        self.skills_dir = Path(skills_dir) if skills_dir is not None else None
        self.skills = skills if skills is not None else SkillRegistry()
        if self.skills_dir is not None and self.skills_dir.is_dir():
            self.skills.discover(self.skills_dir)
        base_dir = self.db_path.parent if self.db_path is not None else None
        self.rag = rag if rag is not None else RAGIndex(
            brain,
            persist_path=(base_dir / "rag.sqlite") if base_dir is not None else None,
        )
        if isinstance(knowledge, KnowledgeBase):
            self.knowledge = knowledge
        else:
            kg = knowledge if knowledge is not None else KnowledgeGraph(
                persist_path=(base_dir / "knowledge_graph.sqlite") if base_dir is not None else None,
            )
            self.knowledge = KnowledgeBase(brain, rag=self.rag, graph=kg)

        self.experiences: list[ExperienceRecord] = []
        self.skill_metrics: dict[str, SkillMetrics] = {}
        self._lock = threading.RLock()

        if self.db_path is not None:
            self._init_db()
            if self.db_path.is_file():
                self._load_db()

    def _init_db(self) -> None:
        assert self.db_path is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with open_sqlite(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiences (
                    id TEXT PRIMARY KEY,
                    ts REAL NOT NULL,
                    agent_name TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    messages TEXT NOT NULL,
                    skills_used TEXT NOT NULL,
                    tools_used TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    reward REAL NOT NULL,
                    feedback TEXT NOT NULL,
                    elapsed_ms REAL NOT NULL,
                    metadata TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _load_db(self) -> None:
        assert self.db_path is not None
        self.experiences.clear()
        self.skill_metrics.clear()
        with open_sqlite(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, ts, agent_name, model, prompt, response, messages, "
                "skills_used, tools_used, success, reward, feedback, elapsed_ms, metadata "
                "FROM experiences ORDER BY ts ASC"
            ).fetchall()
        for row in rows:
            rec = ExperienceRecord(
                id=row[0],
                ts=float(row[1]),
                agent_name=row[2],
                model=row[3],
                prompt=row[4],
                response=row[5],
                messages=json.loads(row[6] or "[]"),
                skills_used=json.loads(row[7] or "[]"),
                tools_used=json.loads(row[8] or "[]"),
                success=bool(row[9]),
                reward=float(row[10]),
                feedback=row[11] or "",
                elapsed_ms=float(row[12]),
                metadata=json.loads(row[13] or "{}"),
            )
            self._index_record(rec)

    def _index_record(self, rec: ExperienceRecord) -> None:
        self.experiences.append(rec)
        for sname in rec.skills_used:
            sm = self.skill_metrics.setdefault(sname, SkillMetrics(name=sname))
            sm.uses += 1
            if rec.success:
                sm.successes += 1
            sm.total_reward += rec.reward

    def record(
        self,
        *,
        agent_name: str,
        prompt: str,
        response: str,
        model: str = "",
        messages: list[dict[str, Any]] | None = None,
        skills_used: list[str] | None = None,
        tools_used: list[str] | None = None,
        success: bool = True,
        reward: float = 1.0,
        feedback: str = "",
        elapsed_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
        learn_into_rag: bool = False,
    ) -> ExperienceRecord:
        rec = ExperienceRecord(
            agent_name=agent_name,
            model=model,
            prompt=prompt,
            response=response,
            messages=list(messages or []),
            skills_used=list(skills_used or []),
            tools_used=list(tools_used or []),
            success=bool(success),
            reward=float(reward),
            feedback=feedback,
            elapsed_ms=float(elapsed_ms),
            metadata=dict(metadata or {}),
        )
        with self._lock:
            self._index_record(rec)
            if self.db_path is not None:
                with open_sqlite(self.db_path) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO experiences
                        (id, ts, agent_name, model, prompt, response, messages,
                         skills_used, tools_used, success, reward, feedback, elapsed_ms, metadata)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec.id,
                            rec.ts,
                            rec.agent_name,
                            rec.model,
                            rec.prompt,
                            rec.response,
                            json.dumps(rec.messages, default=str),
                            json.dumps(rec.skills_used),
                            json.dumps(rec.tools_used),
                            1 if rec.success else 0,
                            rec.reward,
                            rec.feedback,
                            rec.elapsed_ms,
                            json.dumps(rec.metadata, default=str),
                        ),
                    )
                    conn.commit()
        if learn_into_rag and rec.success and rec.reward >= 0.7 and rec.response.strip():
            self.rag.add_text(
                f"Task: {rec.prompt}\nSolution ({rec.agent_name}): {rec.response}",
                doc_id=f"exp_{rec.id}",
                metadata={"agent": rec.agent_name, "reward": rec.reward, "type": "experience"},
            )
        return rec

    def record_agent_result(
        self,
        agent: Agent,
        prompt: str,
        result: AgentResult,
        *,
        success: bool = True,
        reward: float = 1.0,
        feedback: str = "",
        elapsed_ms: float = 0.0,
        learn_into_rag: bool = True,
    ) -> ExperienceRecord:
        tools_used: list[str] = []
        skills_used: list[str] = []
        for step in result.steps:
            for tc in step.tool_calls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                if tname and tname not in tools_used:
                    tools_used.append(tname)
                if tname == "activate_skill":
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                        sname = str(args.get("name") or "").strip()
                        if sname and sname not in skills_used:
                            skills_used.append(sname)
                    except Exception:
                        pass
        return self.record(
            agent_name=agent.name,
            model=agent.model or (result.final_chat.model if result.final_chat else ""),
            prompt=prompt,
            response=result.text,
            messages=result.messages,
            skills_used=skills_used,
            tools_used=tools_used,
            success=success,
            reward=reward,
            feedback=feedback,
            elapsed_ms=elapsed_ms,
            learn_into_rag=learn_into_rag,
        )

    def add_feedback(self, experience_id: str, *, success: bool, reward: float, feedback: str = "") -> ExperienceRecord:
        for rec in self.experiences:
            if rec.id == experience_id:
                rec.success = bool(success)
                rec.reward = float(reward)
                rec.feedback = feedback
                if self.db_path is not None:
                    with open_sqlite(self.db_path) as conn:
                        conn.execute(
                            "UPDATE experiences SET success = ?, reward = ?, feedback = ? WHERE id = ?",
                            (1 if rec.success else 0, rec.reward, rec.feedback, rec.id),
                        )
                        conn.commit()
                return rec
        raise AIEcosystemError(f"Experience '{experience_id}' not found")

    def distill_skill(
        self,
        name: str,
        *,
        min_reward: float = 0.8,
        agent_name: str | None = None,
        limit: int = 10,
    ) -> Skill:
        """Distill high-performing experiences into a reusable Skill in the central SkillRegistry."""
        samples = [
            e
            for e in self.experiences
            if e.success
            and e.reward >= min_reward
            and (agent_name is None or e.agent_name == agent_name)
        ][-limit:]
        if not samples:
            raise AIEcosystemError("No qualifying experiences available to distill into a skill")

        if self.brain is not None:
            examples = "\n\n".join(
                f"Prompt: {s.prompt}\nTools: {s.tools_used}\nResponse: {s.response[:400]}"
                for s in samples
            )
            prompt = (
                f"Distill these successful agent trajectories into a concise reusable skill named '{name}'.\n"
                'Return ONLY JSON: {"description": "...", "instructions": "...", "tags": ["..."]}.\n\n'
                f"{examples}"
            )
            try:
                res = self.brain.chat(
                    prompt,
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )
                data = json.loads(res.text)
                sk = self.skills.add(
                    name=name,
                    description=str(data.get("description") or f"Distilled skill {name}"),
                    instructions=str(data.get("instructions") or examples),
                    tags=[str(t) for t in (data.get("tags") or ["distilled"])],
                )
                self.knowledge.graph.add_entity(
                    name,
                    kind="skill",
                    observations=[sk.description],
                )
                self._save_skill_md(sk)
                return sk
            except Exception:
                pass

        # Deterministic offline fallback distillation
        summary_lines = [f"- Task: {s.prompt[:120]} -> Tools: {s.tools_used}" for s in samples]
        sk = self.skills.add(
            name=name,
            description=f"Distilled from {len(samples)} successful agent trajectories",
            instructions="Follow these verified patterns:\n" + "\n".join(summary_lines),
            tags=["distilled"],
        )
        self._save_skill_md(sk)
        return sk

    def _save_skill_md(self, sk: Skill) -> Path | None:
        if self.skills_dir is None:
            return None
        return write_skill_md(self.skills_dir, sk)

    def export_dataset(
        self,
        output_dir: str | Path,
        *,
        dataset_format: str = "chatml",
        min_reward: float = 0.7,
        only_success: bool = True,
        eval_split: float = 0.1,
    ) -> tuple[Path, Path | None, int]:
        """Curate deduplicated training & eval JSONL files from central experiences."""
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        seen_prompts: set[str] = set()
        rows: list[dict[str, Any]] = []
        for rec in self.experiences:
            if only_success and not rec.success:
                continue
            if rec.reward < min_reward:
                continue
            key = rec.prompt.strip()
            if not key or key in seen_prompts:
                continue
            seen_prompts.add(key)

            if dataset_format == "alpaca":
                rows.append(
                    {
                        "instruction": rec.prompt,
                        "input": "",
                        "output": rec.response,
                        "reward": rec.reward,
                    }
                )
            elif dataset_format == "sharegpt":
                rows.append(
                    {
                        "conversations": [
                            {"from": "human", "value": rec.prompt},
                            {"from": "gpt", "value": rec.response},
                        ],
                        "reward": rec.reward,
                    }
                )
            elif dataset_format == "dpo":
                rejected = rec.metadata.get("rejected") or rec.feedback or ""
                rows.append(
                    {
                        "prompt": rec.prompt,
                        "chosen": rec.response,
                        "rejected": rejected,
                    }
                )
            else:  # chatml
                msgs = (
                    rec.messages
                    if rec.messages
                    else [
                        {"role": "user", "content": rec.prompt},
                        {"role": "assistant", "content": rec.response},
                    ]
                )
                rows.append({"messages": msgs, "reward": rec.reward})

        if not rows:
            raise AIEcosystemError("No experiences matched dataset filter criteria")

        n_eval = int(len(rows) * eval_split) if len(rows) >= 4 and eval_split > 0 else 0
        train_rows = rows[:-n_eval] if n_eval > 0 else rows
        eval_rows = rows[-n_eval:] if n_eval > 0 else []

        train_path = out_root / f"train_{dataset_format}.jsonl"
        train_path.write_text(
            "\n".join(json.dumps(r, default=str) for r in train_rows) + "\n",
            encoding="utf-8",
        )
        eval_path: Path | None = None
        if eval_rows:
            eval_path = out_root / f"eval_{dataset_format}.jsonl"
            eval_path.write_text(
                "\n".join(json.dumps(r, default=str) for r in eval_rows) + "\n",
                encoding="utf-8",
            )
        return train_path, eval_path, len(rows)

    def stats(self) -> dict[str, Any]:
        total = len(self.experiences)
        successes = sum(1 for e in self.experiences if e.success)
        avg_reward = (sum(e.reward for e in self.experiences) / total) if total else 0.0
        return {
            "total_experiences": total,
            "success_rate": round(successes / total, 4) if total else 0.0,
            "avg_reward": round(avg_reward, 4),
            "skills_count": len(self.skills),
            "rag_chunks": len(self.rag),
            "kg_entities": len(self.knowledge.graph.entities),
            "skill_metrics": {
                k: {
                    "uses": v.uses,
                    "success_rate": round(v.success_rate, 4),
                    "avg_reward": round(v.avg_reward, 4),
                }
                for k, v in self.skill_metrics.items()
            },
        }


class LargeLab:
    """AI LargeLab orchestrator: manages agents, central learning, evaluations, and LoRA training."""

    def __init__(
        self,
        brain: Any = None,
        *,
        workspace_dir: str | Path = "data/largelab",
        hub: CentralLearningHub | None = None,
    ) -> None:
        self.brain = brain
        self.workspace = Path(workspace_dir)
        self.hub = hub if hub is not None else CentralLearningHub(
            brain,
            db_path=self.workspace / "central_learning.sqlite",
            skills_dir=self.workspace / "skills",
        )
        self.agents: dict[str, Agent] = {}
        self.training_runs: list[TrainingRun] = []

    def create_agent(
        self,
        name: str,
        *,
        model: str | None = None,
        system: str = "You are a self-improving LargeLab agent.",
        tools: list[Any] | None = None,
        max_steps: int = 8,
        **kwargs: Any,
    ) -> Agent:
        agent = Agent(
            self.brain,
            name=name,
            model=model,
            system=system,
            tools=tools,
            skills=self.hub.skills,
            rag=self.hub.rag,
            knowledge=self.hub.knowledge,
            max_steps=max_steps,
            lab=self.hub,
            **kwargs,
        )
        self.agents[name] = agent
        return agent

    def register_agent(self, agent: Agent) -> Agent:
        agent.lab = self.hub
        if agent.skills is None:
            agent.skills = self.hub.skills
        if agent.rag is None:
            agent.rag = self.hub.rag
        if agent.knowledge is None:
            agent.knowledge = self.hub.knowledge
        self.agents[agent.name] = agent
        return agent

    def evaluate_agent(self, agent: Agent | str, cases: list[EvalCase]) -> EvalReport:
        ag = self.agents[agent] if isinstance(agent, str) else agent
        details: list[dict[str, Any]] = []
        passed = 0
        total_score = 0.0
        for case in cases:
            t0 = time.perf_counter()
            res = ag.run(case.prompt)
            dt = (time.perf_counter() - t0) * 1000.0
            if case.scorer is not None:
                score = float(case.scorer(res.text))
            elif case.expected_substring is not None:
                score = 1.0 if case.expected_substring.lower() in res.text.lower() else 0.0
            else:
                score = 1.0 if res.text.strip() else 0.0
            ok = score >= 0.5
            if ok:
                passed += 1
            total_score += score
            self.hub.record_agent_result(
                ag,
                case.prompt,
                res,
                success=ok,
                reward=score,
                elapsed_ms=dt,
                learn_into_rag=ok,
            )
            details.append(
                {
                    "prompt": case.prompt,
                    "score": score,
                    "passed": ok,
                    "elapsed_ms": round(dt, 2),
                }
            )
        n = len(cases)
        return EvalReport(
            agent_name=ag.name,
            total=n,
            passed=passed,
            avg_score=round(total_score / n, 4) if n else 0.0,
            details=details,
        )

    def train_lora(
        self,
        config: LoraTrainingConfig,
        *,
        trainer_fn: Callable[[LoraTrainingConfig, Path, Path | None], Path | None] | None = None,
        auto_import: bool = True,
    ) -> TrainingRun:
        """Curate dataset from central learning experiences, write training manifest, run LoRA trainer, and import."""
        run_id = uuid.uuid4().hex[:10]
        run_dir = Path(config.output_dir) / f"{config.lora_name}_{run_id}"
        train_path, eval_path, count = self.hub.export_dataset(
            run_dir,
            dataset_format=config.dataset_format,
            min_reward=config.min_reward,
            only_success=config.only_success,
            eval_split=config.eval_split,
        )
        manifest = {
            "run_id": run_id,
            "lora_name": config.lora_name,
            "base_model": config.base_model,
            "dataset_format": config.dataset_format,
            "train_file": str(train_path),
            "eval_file": str(eval_path) if eval_path else None,
            "sample_count": count,
            "rank": config.rank,
            "alpha": config.alpha,
            "learning_rate": config.learning_rate,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
        }
        (run_dir / "training_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

        run = TrainingRun(
            id=run_id,
            lora_name=config.lora_name,
            base_model=config.base_model,
            train_file=train_path,
            eval_file=eval_path,
            sample_count=count,
            status="prepared",
        )

        try:
            if trainer_fn is not None:
                run.status = "running"
                art = trainer_fn(config, train_path, eval_path)
                run.artifact_path = Path(art) if art is not None else None
                run.status = "completed"
            elif config.trainer_cmd:
                run.status = "running"
                cmd = [
                    *config.trainer_cmd,
                    "--train-file",
                    str(train_path),
                    "--output-dir",
                    str(run_dir),
                    "--lora-name",
                    config.lora_name,
                    "--rank",
                    str(config.rank),
                    "--epochs",
                    str(config.epochs),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise AIEcosystemError(proc.stderr.strip() or proc.stdout.strip() or "Trainer failed")
                run.status = "completed"
                candidate = run_dir / f"{config.lora_name}.safetensors"
                if candidate.is_file():
                    run.artifact_path = candidate
            else:
                # Prepared state when no external trainer binary/fn is supplied
                run.status = "prepared"

            if (
                auto_import
                and run.status == "completed"
                and run.artifact_path is not None
                and run.artifact_path.is_file()
                and self.brain is not None
                and hasattr(self.brain, "models")
            ):
                try:
                    self.brain.models.import_lora(
                        run.artifact_path,
                        lora_id=config.lora_name,
                        purpose=f"LargeLab trained LoRA ({count} samples)",
                        force=True,
                    )
                    run.metrics["imported_to_brain"] = True
                except Exception as exc:
                    run.metrics["import_warning"] = str(exc)
        except Exception as exc:
            run.status = "failed"
            run.error = str(exc)

        self.training_runs.append(run)
        return run

    def build_learning_graph(
        self,
        agent: Agent,
        *,
        lora_config: LoraTrainingConfig | None = None,
        trainer_fn: Callable[[LoraTrainingConfig, Path, Path | None], Path | None] | None = None,
    ) -> GraphMap:
        """Build an Artex-style GraphMap pipeline: agent_run -> distill_skill -> train_lora."""
        g = GraphMap(f"largelab_{agent.name}")
        lab_ref = self

        def _run_node(state: dict[str, Any]) -> dict[str, Any]:
            prompt = str(state.get("input") or state.get("prompt") or "")
            res = agent.run(prompt)
            return {"output": res.text, "agent_result": res}

        def _distill_node(state: dict[str, Any]) -> dict[str, Any]:
            sk = lab_ref.hub.distill_skill(
                f"{agent.name}_learned",
                min_reward=0.5,
                agent_name=agent.name,
            )
            return {"distilled_skill": sk.name}

        def _train_node(state: dict[str, Any]) -> dict[str, Any]:
            cfg = lora_config or LoraTrainingConfig(
                lora_name=f"{agent.name}_lora",
                output_dir=lab_ref.workspace / "loras",
                min_reward=0.5,
            )
            tr = lab_ref.train_lora(cfg, trainer_fn=trainer_fn, auto_import=True)
            return {"training_run": tr}

        g.add_node("execute", _run_node, kind="agent")
        g.add_node("distill_skill", _distill_node, kind="learning")
        g.add_node("train_lora", _train_node, kind="trainer")
        g.set_entry_point("execute")
        g.add_edge("execute", "distill_skill")
        g.add_edge("distill_skill", "train_lora")
        g.set_finish_point("train_lora")
        return g
