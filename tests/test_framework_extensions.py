from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from aiecosystem import (
    END,
    START,
    AGI,
    AGIAgent,
    AIEcosystem,
    Agent,
    AgentTeam,
    ArtexGraph,
    Brain,
    CentralLearningHub,
    ContainerConfig,
    ContainerMCPServer,
    ContainerRuntime,
    CronExpression,
    CronManager,
    EmbeddingResult,
    EvalCase,
    GraphMap,
    HookRegistry,
    KnowledgeBase,
    KnowledgeGraph,
    LargeLab,
    LoraTrainingConfig,
    MCPClient,
    MCPServerConfig,
    ModelSet,
    PermissionPolicy,
    PluginManager,
    RAGIndex,
    RegistryHub,
    SkillManager,
    SkillRegistry,
    StateGraph,
    SystemToolkit,
    ToolRegistry,
    chunk_text,
    discover_catalog,
    skill,
    tool,
)


class _MockBrain:
    """Fast in-process Brain mock for testing RAG, Knowledge, Agent, and GraphMap."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def embed(self, inputs: str | list[str], *, task_type: str | None = None, model: str | None = None) -> EmbeddingResult:
        items = [inputs] if isinstance(inputs, str) else list(inputs)
        vecs = []
        for text in items:
            low = text.lower()
            vecs.append([
                float(low.count("python") + low.count("sdk") + 0.1),
                float(low.count("graph") + low.count("artex") + 0.1),
                float(low.count("rag") + low.count("vector") + 0.1),
                float(low.count("agent") + low.count("skill") + 0.1),
            ])
        return EmbeddingResult(model=model or "nomic_embed", dimensions=4, vectors=vecs)

    def chat(self, prompt_or_messages: Any, *, model: str | None = None, **kwargs: Any) -> Any:
        from aiecosystem.types import ChatResult

        with self._lock:
            self.calls.append({"messages": prompt_or_messages, "model": model, "kwargs": kwargs})

        if isinstance(prompt_or_messages, str):
            last_user = prompt_or_messages
        else:
            last_user = ""
            for m in reversed(prompt_or_messages):
                if m.get("role") == "user":
                    last_user = str(m.get("content") or "")
                    break

        if isinstance(prompt_or_messages, list) and any(m.get("role") == "tool" for m in prompt_or_messages):
            tool_out = [m["content"] for m in prompt_or_messages if m.get("role") == "tool"]
            return ChatResult(model=model or "primary", text=f"FINAL_WITH_TOOLS: {' | '.join(tool_out)}")

        if kwargs.get("tools") and "USE_TOOL:" in last_user:
            _, _, rest = last_user.partition("USE_TOOL:")
            first_line = rest.strip().splitlines()[0]
            tname, _, arg_json = first_line.partition(" ")
            return ChatResult(
                model=model or "primary",
                text="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": tname.strip(), "arguments": arg_json.strip() or "{}"},
                    }
                ],
            )

        if kwargs.get("response_format", {}).get("type") == "json_object":
            if "Extract key entities" in last_user:
                return ChatResult(
                    model=model or "primary",
                    text=json.dumps({
                        "entities": [
                            {"id": "AIEcosystem", "kind": "framework", "observations": ["Local Unix IPC SDK"]},
                            {"id": "Artex", "kind": "engine", "observations": ["Graph map workflow"]},
                        ],
                        "relations": [
                            {"source": "AIEcosystem", "predicate": "supports", "target": "Artex"}
                        ],
                    }),
                )
            return ChatResult(model=model or "primary", text=json.dumps({"steps": ["Gather context", "Execute tool", "Verify"]}))

        return ChatResult(model=model or "primary", text=f"ECHO[{model or 'primary'}]: {last_user[:120]}")


class TestFrameworkExtensions(unittest.TestCase):
    def test_registry_and_catalog_caching_and_cosine_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            (root / "config").mkdir()
            (root / "models/m.gguf").write_bytes(b"gguf")
            (root / "models/manifest.toml").write_text(
                '[lifecycle]\nprimary_model = "m1"\n\n[[models]]\nid = "m1"\npath = "models/m.gguf"\ncapabilities = ["chat"]\n',
                encoding="utf-8",
            )
            (root / "config/config.json").write_text(
                json.dumps({"manifest_path": "models/manifest.toml"}),
                encoding="utf-8",
            )
            brain = Brain(home=root)
            for _ in range(50):
                info = brain.models.get("m1")
                self.assertIsNotNone(info)
                self.assertTrue(info.is_primary)  # type: ignore[union-attr]
            c1 = discover_catalog(root)
            c2 = discover_catalog(root)
            self.assertIs(c1, c2)

            emb = EmbeddingResult(
                model="test",
                dimensions=3,
                vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            )
            mat = emb.cosine_matrix()
            self.assertAlmostEqual(mat[0][0], 1.0, places=5)
            self.assertAlmostEqual(mat[0][1], 0.0, places=5)
            self.assertAlmostEqual(mat[0][2], mat[2][0], places=5)

    def test_rag_hybrid_search_filtering_and_sqlite_persistence(self) -> None:
        mock_brain = _MockBrain()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "rag.sqlite"
            rag = RAGIndex(mock_brain, chunk_size=120, overlap=20, persist_path=db_path)
            rag.add_text(
                "Python SDK uses pure stdlib AF_UNIX sockets for local inference. "
                "Vector search and BM25 hybrid retrieval work together.",
                doc_id="doc_sdk",
                metadata={"topic": "sdk"},
            )
            rag.add_text(
                "Artex GraphMap orchestrates parallel supersteps and conditional routing.",
                doc_id="doc_graph",
                metadata={"topic": "graph"},
            )
            self.assertTrue(db_path.is_file())
            self.assertGreaterEqual(len(rag), 2)

            hits = rag.search("AF_UNIX hybrid retrieval", top_k=2, mode="hybrid")
            self.assertEqual(hits[0].doc_id, "doc_sdk")

            filtered = rag.search("parallel routing", top_k=5, where={"topic": "graph"})
            self.assertTrue(all(h.metadata["topic"] == "graph" for h in filtered))

            # kNN mode & min_similarity threshold filter out unrelated chunks
            knn_hits = rag.knn("python vector", k=2, min_similarity=0.5)
            self.assertTrue(len(knn_hits) >= 1)
            self.assertEqual(rag.knn("python vector", k=2, min_similarity=0.9999), [])

            ag = Agent(mock_brain, rag=rag)
            sys_short = ag._build_system_prompt("hi")
            self.assertNotIn("Relevant RAG Context:", sys_short)
            sys_rel = ag._build_system_prompt("python vector search")
            self.assertIn("Relevant RAG Context:", sys_rel)

            ans = rag.query("How does SDK connect?", top_k=1)
            self.assertIn("ECHO", ans.text)
            self.assertEqual(len(ans.hits), 1)

            # Reload from SQLite
            rag2 = RAGIndex(mock_brain, persist_path=db_path)
            self.assertEqual(len(rag2), len(rag))
            hits2 = rag2.search("Artex GraphMap", top_k=1, mode="sparse")
            self.assertEqual(hits2[0].doc_id, "doc_graph")

    def test_knowledge_graph_and_graphrag(self) -> None:
        mock_brain = _MockBrain()
        with tempfile.TemporaryDirectory() as tmp:
            kg_path = Path(tmp) / "kg.sqlite"
            kg = KnowledgeGraph(persist_path=kg_path)
            kg.add_entity("Brain", kind="daemon", observations=["Runs on brain.sock"])
            kg.add_triples([
                ("Brain", "routes_to", "ChatModel"),
                ("ChatModel", "uses", "Qwen3"),
                ("Brain", "integrates", "RAGIndex"),
            ])
            path = kg.shortest_path("Brain", "Qwen3")
            self.assertIsNotNone(path)
            self.assertEqual(len(path), 2)  # type: ignore[arg-type]
            self.assertIn("graph LR", kg.to_mermaid())

            kg2 = KnowledgeGraph(persist_path=kg_path)
            self.assertIn("Qwen3", kg2.entities)

            kb = KnowledgeBase(mock_brain, graph=kg2)
            kb.ingest("AIEcosystem supports Artex graph workflows.", extract_graph=True)
            self.assertIn("Artex", kb.graph.entities)
            ans = kb.query("What does AIEcosystem support?", top_k=2, hops=2)
            self.assertIn("Knowledge Graph Facts", ans.chat_result.text if ans.chat_result else "")

    def test_skills_discovery_and_decorator(self) -> None:
        @skill(name="fast_math", description="Perform quick arithmetic.", tags=["math"])
        def fast_math(a: int, b: int) -> int:
            """Add two integers."""
            return a + b

        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "my-skill"
            sdir.mkdir()
            (sdir / "SKILL.md").write_text(
                "---\nname: code_review\ndescription: Review Python code for bugs\ntags: [review, python]\n---\nCheck edge cases and types.",
                encoding="utf-8",
            )
            reg = SkillRegistry()
            reg.register(fast_math)
            reg.discover(tmp)
            self.assertIn("fast_math", reg)
            self.assertIn("code_review", reg)
            self.assertEqual(reg.get("fast_math").run(2, 3), 5)  # type: ignore[union-attr]
            matched = reg.match("python bugs")
            self.assertEqual(matched[0].name, "code_review")
            self.assertIn("code_review", reg.system_summary())

    def test_agent_tools_memory_and_team(self) -> None:
        mock_brain = _MockBrain()

        @tool(description="Multiply two numbers.")
        def multiply(a: int, b: int) -> int:
            return a * b

        rag = RAGIndex(mock_brain)
        rag.add_text("The secret project codename is ORION.", doc_id="secret")
        kg = KnowledgeGraph()
        kg.add_relation("ORION", "status", "active")
        skills = SkillRegistry()
        skills.add("ops_guide", "Operations checklist", "Always verify health.")

        agent = Agent(
            mock_brain,
            name="lead",
            tools=[multiply],
            rag=rag,
            knowledge=kg,
            skills=skills,
        )
        res = agent.run('USE_TOOL:multiply {"a": 6, "b": 7}')
        self.assertEqual(res.tool_calls_made, 1)
        self.assertIn("42", res.text)
        self.assertEqual(len(agent.memory.history), 2)

        plan_steps = agent.plan("Deploy local RAG")
        self.assertEqual(len(plan_steps), 3)

        specialist = Agent(mock_brain, name="researcher")
        team = AgentTeam(agent, {"researcher": specialist})
        team_res = team.run('USE_TOOL:delegate_to_agent {"agent_name": "researcher", "task": "Check ORION"}')
        self.assertIn("ECHO", team_res.text)

        # Next-gen agent features: checkpoint/restore, memory compaction, response_schema, events, loop guard
        cp = agent.checkpoint()
        for i in range(6):
            agent.memory.add("user", f"msg {i}")
            agent.memory.add("assistant", f"reply {i}")
        compacted_n = agent.memory.compact(keep_recent=2)
        self.assertGreater(compacted_n, 0)
        self.assertIn("[Compacted memory]", agent.memory.history[0]["content"])
        agent.restore(cp)
        self.assertEqual(len(agent.memory.history), len(cp["memory"]["history"]))

        # Structured output + on_event
        from aiecosystem.types import ChatResult

        class _SchemaBrain:
            def __init__(self) -> None:
                self.calls = 0

            def chat(self, prompt_or_messages: Any, **kwargs: Any) -> ChatResult:
                self.calls += 1
                if self.calls == 1:
                    return ChatResult(model="test", text="not json")
                return ChatResult(model="test", text='```json\n{"answer": "ok", "score": 1}\n```')

        events: list[dict[str, Any]] = []
        s_agent = Agent(_SchemaBrain(), name="struct")
        s_res = s_agent.run(
            "Return status",
            response_schema={"type": "object", "required": ["answer", "score"]},
            on_event=events.append,
        )
        self.assertEqual(s_res.parsed, {"answer": "ok", "score": 1})
        self.assertEqual(events[0]["type"], "run_start")
        self.assertEqual(events[-1]["type"], "run_end")

        # Duplicate-tool-call loop guard
        class _LoopBrain:
            def chat(self, prompt_or_messages: Any, **kwargs: Any) -> ChatResult:
                return ChatResult(
                    model="test",
                    text="",
                    tool_calls=[
                        {"id": "tc1", "type": "function", "function": {"name": "multiply", "arguments": '{"a": 2, "b": 3}'}}
                    ],
                )

        loop_events: list[dict[str, Any]] = []
        loop_agent = Agent(_LoopBrain(), name="looper", tools=[multiply], max_steps=10)
        loop_res = loop_agent.run("loop", on_event=loop_events.append)
        self.assertLess(len(loop_res.steps), 10)
        self.assertTrue(any(ev["type"] == "loop_guard" for ev in loop_events))

        # Live steering (steer_queue) & cooperative cancellation (cancel_event)
        import queue as _queue
        import threading as _threading

        steer_q: _queue.Queue[str] = _queue.Queue()
        cancel_ev = _threading.Event()
        steer_events: list[dict[str, Any]] = []

        class _SteerBrain:
            def __init__(self) -> None:
                self.step = 0

            def chat(self, prompt_or_messages: Any, **kwargs: Any) -> ChatResult:
                self.step += 1
                if self.step == 1:
                    steer_q.put("focus on security")
                    return ChatResult(
                        model="test",
                        text="",
                        tool_calls=[
                            {"id": "s1", "type": "function", "function": {"name": "multiply", "arguments": '{"a": 2, "b": 2}'}}
                        ],
                    )
                if self.step == 2:
                    cancel_ev.set()
                    return ChatResult(
                        model="test",
                        text="",
                        tool_calls=[
                            {"id": "s2", "type": "function", "function": {"name": "multiply", "arguments": '{"a": 3, "b": 3}'}}
                        ],
                    )
                return ChatResult(model="test", text="unreachable")

        st_agent = Agent(_SteerBrain(), name="steerer", tools=[multiply], max_steps=8)
        st_res = st_agent.run("start", steer_queue=steer_q, cancel_event=cancel_ev, on_event=steer_events.append)
        self.assertTrue(any(ev["type"] == "steer" and ev["message"] == "focus on security" for ev in steer_events))
        self.assertTrue(any(ev["type"] == "cancelled" for ev in steer_events))
        self.assertTrue(any(m.get("content") == "focus on security" for m in st_res.messages))

    def test_graph_map_parallel_cycles_and_exports(self) -> None:
        mock_brain = _MockBrain()
        agent = Agent(mock_brain, name="writer")

        g = GraphMap("artex_demo", reducers={"log": lambda old, new: [*old, *new]})
        self.assertIs(StateGraph, GraphMap)
        self.assertIs(ArtexGraph, GraphMap)

        g.add_node("ingest", lambda s: {"count": s.get("count", 0) + 1, "log": ["ingest"]})
        g.add_node("branch_a", lambda s: {"a": "ok", "log": ["a"]})
        g.add_node("branch_b", lambda s: {"b": "ok", "log": ["b"]})
        g.add_node("agent_step", agent)

        g.set_entry_point("ingest")
        g.add_conditional_edges(
            "ingest",
            lambda s: "loop" if s["count"] < 2 else "fanout",
            {"loop": "ingest", "fanout": "branch_a"},
        )
        g.add_parallel_edges("branch_a", ["branch_b", "agent_step"])
        g.set_finish_point("branch_b")
        g.set_finish_point("agent_step")

        compiled = g.compile()
        with tempfile.TemporaryDirectory() as tmp:
            result = compiled.invoke({"input": "Hello Artex", "log": []}, checkpoint_dir=tmp)
            self.assertEqual(result.state["count"], 2)
            self.assertEqual(result.state["b"], "ok")
            self.assertIn("ECHO", result.state["output"])
            self.assertGreaterEqual(result.steps_executed, 4)
            ckpts = sorted(Path(tmp).glob("step_*.json"))
            self.assertTrue(ckpts)
            resumed = compiled.resume(ckpts[0], next_node="branch_b")
            self.assertEqual(resumed.state.get("b"), "ok")

        mermaid = compiled.to_mermaid(result.trace)
        self.assertIn("flowchart TD", mermaid)
        self.assertIn("style ingest", mermaid)
        self.assertIn("digraph", compiled.to_dot())
        self.assertIn("GraphMap: artex_demo", compiled.to_ascii())
        self.assertEqual(len(compiled.to_dict()["nodes"]), 4)

    def test_largelab_central_learning_skill_distillation_and_lora_training(self) -> None:
        mock_brain = _MockBrain()
        with tempfile.TemporaryDirectory() as tmp:
            lab = LargeLab(mock_brain, workspace_dir=tmp)
            coder = lab.create_agent("coder")
            reviewer = lab.create_agent("reviewer")

            coder.run("Write a fast Python cache")
            reviewer.run("Review the Python cache")
            coder.run("Optimize AF_UNIX socket buffer")
            reviewer.run("Verify socket error handling")

            self.assertEqual(len(lab.hub.experiences), 4)
            self.assertGreaterEqual(len(lab.hub.rag), 4)

            # Reload from SQLite to verify persistence
            hub2 = CentralLearningHub(mock_brain, db_path=Path(tmp) / "central_learning.sqlite")
            self.assertEqual(len(hub2.experiences), 4)

            # Distill a shared skill from recorded experiences
            distilled = lab.hub.distill_skill("coding_patterns", min_reward=0.5)
            self.assertIn("coding_patterns", lab.hub.skills)
            self.assertTrue(distilled.description)
            self.assertTrue((Path(tmp) / "skills" / "coding_patterns" / "SKILL.md").is_file())

            # Evaluate agent
            report = lab.evaluate_agent(
                coder,
                [EvalCase(prompt="Hello LargeLab", expected_substring="ECHO")],
            )
            self.assertEqual(report.passed, 1)
            self.assertEqual(report.avg_score, 1.0)

            # Curate dataset and run LoRA training with custom trainer_fn
            def _fake_trainer(cfg: LoraTrainingConfig, train_file: Path, eval_file: Path | None) -> Path:
                self.assertTrue(train_file.is_file())
                out = train_file.parent / f"{cfg.lora_name}.safetensors"
                out.write_bytes(b"fake-lora")
                return out

            cfg = LoraTrainingConfig(
                lora_name="largelab_coder_lora",
                base_model="primary",
                dataset_format="chatml",
                output_dir=Path(tmp) / "loras",
                eval_split=0.25,
            )
            tr = lab.train_lora(cfg, trainer_fn=_fake_trainer, auto_import=False)
            self.assertEqual(tr.status, "completed")
            self.assertIsNotNone(tr.artifact_path)
            self.assertTrue(tr.artifact_path.is_file())  # type: ignore[union-attr]
            self.assertTrue((tr.train_file.parent / "training_manifest.json").is_file())

            # GraphMap learning pipeline
            lg = lab.build_learning_graph(coder, lora_config=cfg, trainer_fn=_fake_trainer).compile()
            gres = lg.invoke({"input": "Build graph pipeline"})
            self.assertIn("distilled_skill", gres.state)
            self.assertEqual(gres.state["training_run"].status, "completed")

    def test_aiecosystem_class_facade_easy_import(self) -> None:
        mock_brain = _MockBrain()
        with tempfile.TemporaryDirectory() as tmp:
            ai = AIEcosystem(brain=mock_brain, workspace_dir=tmp)
            ai.learn("AIEcosystem provides a unified class-based SDK.")
            self.assertEqual(len(ai.search("unified class-based", top_k=1)), 1)

            @tool(description="Double a number.")
            def double(x: int) -> int:
                return x * 2

            ai.add_tool(double)
            ag = ai.agent("helper")
            res = ag.run('USE_TOOL:double {"x": 21}')
            self.assertIn("42", res.text)
            self.assertEqual(ai.stats()["total_experiences"], 1)

            g = ai.graph("simple")
            g.add_node("helper", ag)
            g.set_entry_point("helper")
            g.set_finish_point("helper")
            out = g.compile().invoke({"input": "Hi"})
            self.assertIn("ECHO", out.state["output"])

    def test_anomaly_regressions_concurrency_mermaid_and_unpicklable_state(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from aiecosystem import AIEcosystemError

        mock_brain = _MockBrain()
        with tempfile.TemporaryDirectory() as tmp:
            ai = AIEcosystem(brain=mock_brain, workspace_dir=tmp)

            # Concurrent RAG + Hub writes under ThreadPoolExecutor
            def _worker(i: int) -> None:
                ai.hub.record(
                    agent_name=f"w{i}",
                    prompt=f"Task {i}",
                    response=f"Done {i}",
                    learn_into_rag=True,
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(_worker, range(12)))
            self.assertEqual(len(ai.hub.experiences), 12)
            self.assertEqual(len(ai.rag), 12)

            # KnowledgeGraph Mermaid sanitization with hyphens/parens
            ai.kg.add_entity("aieco-brain (v1)", kind="daemon")
            ai.kg.add_relation("aieco-brain (v1)", "connects-to", "data/brain.sock")
            mmd = ai.kg.to_mermaid()
            self.assertIn("aieco_brain__v1_", mmd)

            # GraphMap with unpicklable lock in initial_state + hyphenated node name + unknown node error
            lock = threading.Lock()
            g = GraphMap("edge-case-graph")
            g.add_node("step-1", lambda s: {"ok": True})
            g.add_node("step-2", lambda s: {"done": True})
            g.set_entry_point("step-1")
            g.add_parallel_edges("step-1", ["step-2"])
            g.set_finish_point("step-2")
            compiled = g.compile()
            res = compiled.invoke({"lock": lock})
            self.assertTrue(res.state["done"])
            self.assertIn("step_1", compiled.to_mermaid(res.trace))

            g_bad = GraphMap("bad_route")
            g_bad.add_node("start_node", lambda s: {})
            g_bad.set_entry_point("start_node")
            g_bad.add_conditional_edges("start_node", lambda s: "nonexistent")
            with self.assertRaises(AIEcosystemError):
                g_bad.compile().invoke({})

    def test_container_sandbox_and_mcp_stdio_integration(self) -> None:
        import sys

        mock_brain = _MockBrain()
        files: dict[str, str] = {}
        seen_cmds: list[list[str]] = []

        def _fake_runner(args: list[str], stdin_text: str | None, timeout: float) -> tuple[int, str, str]:
            seen_cmds.append(args)
            if args[1] == "run":
                return 0, "cid_12345\n", ""
            if args[1] == "rm":
                return 0, "", ""
            if args[1] == "exec":
                shell_cmd = args[-1]
                if "cat >" in shell_cmd:
                    path = shell_cmd.split("cat >", 1)[1].strip().strip("'\"")
                    files[path] = stdin_text or ""
                    return 0, "", ""
                if shell_cmd.startswith("cat "):
                    path = shell_cmd[4:].strip().strip("'\"")
                    if path in files:
                        return 0, files[path], ""
                    return 1, "", "No such file"
                if shell_cmd.startswith("ls -1a "):
                    return 0, ".\n..\n" + "\n".join(files.keys()) + "\n", ""
                return 0, f"RAN:{shell_cmd}", ""
            return 1, "", "unsupported"

        with tempfile.TemporaryDirectory() as tmp, ContainerRuntime(
            ContainerConfig(image="python:3.12-slim"), runner_fn=_fake_runner
        ) as box:
            ai = AIEcosystem(brain=mock_brain, workspace_dir=tmp)
            ai.add_container(box)
            ag = ai.agent("box_agent")
            res = ag.run('USE_TOOL:container_exec {"command": "python3 --version"}')
            self.assertIn("RAN:python3 --version", res.text)
            box.write_file("/workspace/hello.txt", "hello-container")
            self.assertEqual(box.read_file("/workspace/hello.txt"), "hello-container")

            # Test in-process ContainerMCPServer JSON-RPC handling
            srv = box.mcp_server()
            init_resp = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "aiecosystem-container-mcp")  # type: ignore[index]
            list_resp = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            tool_names = [t["name"] for t in list_resp["result"]["tools"]]  # type: ignore[index]
            self.assertIn("container_exec", tool_names)

        # Test real stdio MCPClient <-> subprocess MCP server
        srv_script = (
            "import sys; "
            "from aiecosystem import ContainerConfig, ContainerRuntime; "
            "rt = ContainerRuntime(ContainerConfig(), runner_fn=lambda a, s, t: (0, 'ok_exec', '')); "
            "rt.container_id = 'cid_sub'; "
            "rt.mcp_server().serve_streams(sys.stdin, sys.stdout)"
        )
        with MCPClient(
            MCPServerConfig(
                name="sub_container",
                transport="stdio",
                command=[sys.executable, "-c", srv_script],
            )
        ) as mcp:
            mcp_tools = mcp.list_tools()
            self.assertTrue(any(t.name == "container_exec" for t in mcp_tools))
            mcp_agent = Agent(mock_brain, name="mcp_runner", mcp_clients=[mcp])
            mres = mcp_agent.run('USE_TOOL:container_exec {"command": "echo hi"}')
            self.assertIn("ok_exec", mres.text)

    def test_system_toolkit_and_agi_agent(self) -> None:
        mock_brain = _MockBrain()
        seen_sys_cmds: list[list[str]] = []

        def _fake_sys_runner(cmd: list[str], stdin_text: str | None, timeout: float) -> tuple[int, str, str]:
            seen_sys_cmds.append(cmd)
            name = Path(cmd[0]).name
            if name in ("grim", "scrot", "gnome-screenshot", "import", "screencapture"):
                Path(cmd[-1]).write_bytes(b"PNGDATA")
                return 0, "", ""
            if name in ("ffmpeg", "fswebcam"):
                Path(cmd[-1]).write_bytes(b"JPGDATA")
                return 0, "", ""
            if name == "xinput":
                return 0, "Virtual core keyboard\tid=3", ""
            if name in ("wl-paste", "xclip", "xsel", "pbpaste"):
                return 0, "copied-text", ""
            if name == "ps":
                return 0, "  PID  PPID COMMAND         %CPU %MEM\n  101     1 python3          1.2  0.5\n", ""
            if name == "xdotool" and "getactivewindow" in cmd:
                return 0, "Terminal - bash", ""
            if name in ("wmctrl", "xrandr", "ss"):
                return 0, "ok-output", ""
            if name in ("arecord", "parecord"):
                Path(cmd[-1]).write_bytes(b"WAVDATA")
                return 0, "", ""
            return 0, "ok", ""

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            lab_dir = Path(tmp) / "lab"

            sys_tk = SystemToolkit(workspace=ws, runner_fn=_fake_sys_runner)
            self.assertGreaterEqual(sys_tk.system_info()["cpu_count"], 1)
            self.assertEqual(sys_tk.notify("Alert", "Build finished")["status"], "sent")
            self.assertEqual(sys_tk.screenshot("shot.png").to_bytes(), b"PNGDATA")
            self.assertEqual(sys_tk.camera_capture("cam.jpg").to_bytes(), b"JPGDATA")
            self.assertEqual(sys_tk.mouse_move(100, 200)["x"], 100)
            self.assertEqual(sys_tk.mouse_click("left", x=10, y=20)["status"], "clicked")
            self.assertEqual(sys_tk.key_press("Return")["key"], "Return")
            self.assertEqual(sys_tk.type_text("hello")["length"], 5)
            self.assertIn("Virtual core keyboard", sys_tk.keystroke_detect()["events"][0])
            self.assertEqual(sys_tk.clipboard_get(), "copied-text")
            self.assertEqual(sys_tk.clipboard_set("abc")["status"], "copied")
            self.assertTrue(sys_tk.audio_record("mic.wav", duration_sec=1.0).is_file())
            self.assertEqual(sys_tk.play_audio("mic.wav")["status"], "played")
            self.assertEqual(sys_tk.speak("hello world")["status"], "spoken")
            self.assertEqual(sys_tk.list_processes()[0]["command"], "python3")
            self.assertEqual(sys_tk.active_window(), "Terminal - bash")
            self.assertEqual(sys_tk.list_windows(), ["ok-output"])
            self.assertEqual(sys_tk.screen_resolution(), "ok-output")
            self.assertIn("hostname", sys_tk.network_info())
            self.assertEqual(sys_tk.open_url("https://example.com")["status"], "opened")
            self.assertIsNotNone(sys_tk.which("python3"))

            # Coding tools
            sys_tk.write_file("hello.py", "print('hello')\n")
            sys_tk.edit_file("hello.py", "hello", "world")
            self.assertIn("world", sys_tk.read_file("hello.py"))
            self.assertEqual(len(sys_tk.search_code("world")), 1)

            # AGIAgent (Claude Code + Hermes style)
            self.assertIs(AGI, AGIAgent)
            agi = AGIAgent(mock_brain, workspace=ws, lab_dir=lab_dir, system_toolkit=sys_tk)
            self.assertIn("Available commands", agi.chat("/help").text)
            self.assertIn("1.", agi.chat("/plan Build a CLI").text)
            self.assertIn("cpu_count", agi.chat("/sys").text)

            r_tool = agi.chat('USE_TOOL:read_file {"path": "hello.py"}')
            self.assertIn("world", r_tool.text)

            r_write = agi.chat('USE_TOOL:write_file {"path": "pwd_out.txt", "content": "written_to_pwd"}')
            self.assertIn("written", r_write.text)
            self.assertEqual((ws / "pwd_out.txt").read_text(encoding="utf-8"), "written_to_pwd")
            self.assertIn(str(ws.resolve()), agi.agent.system)

            r_sub = agi.chat('USE_TOOL:spawn_subagent {"role": "reviewer", "task": "Review hello.py"}')
            self.assertIn("ECHO", r_sub.text)

            # Lazy tools: only list_tools + core_tools + recent tools are sent, not all 55+
            initial_tools = agi.agent._active_tool_schemas()
            self.assertIsNotNone(initial_tools)
            initial_names = [t["function"]["name"] for t in initial_tools]  # type: ignore[index]
            self.assertEqual(initial_names[0], "list_tools")
            self.assertLessEqual(len(initial_names), 14)
            self.assertIn("brain_models", initial_names)
            self.assertIn("brain_call_model", initial_names)
            self.assertIn("spawn_subagent", agi.agent._recent_tool_names)

            # model -> agent -> model delegation via brain_call_model
            r_peer = agi.chat('USE_TOOL:brain_call_model {"model": "specialist_8b", "prompt": "Ping peer"}')
            self.assertIn("specialist_8b", r_peer.text)
            self.assertIn("Ping peer", r_peer.text)

            # list_tools supports pagination (10 per page) and keyword filtering
            page1 = agi.agent.tools.get("list_tools").fn(page=1, page_size=10)  # type: ignore[union-attr]
            self.assertEqual(page1["page"], 1)
            self.assertEqual(len(page1["tools"]), 10)
            self.assertGreater(page1["total_pages"], 1)
            self.assertTrue(page1["has_next"])

            agi.chat('USE_TOOL:list_tools {"query": "screenshot"}')
            after_search = [t["function"]["name"] for t in (agi.agent._active_tool_schemas() or [])]
            self.assertIn("take_screenshot", after_search)

            g_res = agi.plan_and_execute("Audit workspace").compile().invoke({"input": "Audit workspace"})
            self.assertIn("ECHO", g_res.state["output"])

    def test_agi_terminal_ui_and_ci_cli_modes(self) -> None:
        import io
        from aiecosystem import cli_main

        mock_brain = _MockBrain()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            (ws / "demo.txt").write_text("hello cli", encoding="utf-8")
            lab_dir = Path(tmp) / "lab"

            # 1. CI / Headless --json mode
            out_json = io.StringIO()
            rc = cli_main(
                ["--workspace", str(ws), "--lab-dir", str(lab_dir), "--json", "-p", 'USE_TOOL:read_file {"path": "demo.txt"}'],
                brain=mock_brain,
                stdout=out_json,
            )
            self.assertEqual(rc, 0)
            parsed = json.loads(out_json.getvalue())
            self.assertIn("hello cli", parsed["text"])
            self.assertEqual(parsed["tool_calls_made"], 1)

            # 2. Interactive Terminal UI REPL mode
            fake_in = io.StringIO("/help\n/tools\n/graph Audit demo\nHello AGI\n/exit\n")
            fake_out = io.StringIO()
            rc2 = cli_main(
                ["--workspace", str(ws), "--lab-dir", str(lab_dir), "--plain", "-i"],
                brain=mock_brain,
                stdin=fake_in,
                stdout=fake_out,
            )
            self.assertEqual(rc2, 0)
            rendered = fake_out.getvalue()
            self.assertIn("AIEcosystem AGI Terminal", rendered)
            self.assertIn("Active tools", rendered)
            self.assertIn("GraphMap:", rendered)
            self.assertIn("ECHO", rendered)

            # 3. Readline prompt ANSI wrapping & workspace path completion helpers
            from aiecosystem.cli import _complete_workspace_paths, TerminalUI, _Ansi, build_parser

            self.assertTrue(build_parser().parse_args([]).auto_start)
            self.assertFalse(build_parser().parse_args(["--no-auto-start"]).auto_start)
            self.assertEqual(build_parser().parse_args([]).lab_dir, str(Path.home() / ".agi"))

            (ws / "subdir").mkdir()
            (ws / "subdir" / "app.py").write_text("print(1)", encoding="utf-8")
            self.assertEqual(_complete_workspace_paths("dem", ws), ["demo.txt"])
            self.assertEqual(_complete_workspace_paths("sub", ws), ["subdir/"])
            self.assertEqual(_complete_workspace_paths("@subdir/", ws), ["@subdir/app.py"])
            self.assertIn("@../", _complete_workspace_paths("@..", ws))
            self.assertIn("@../ws/", _complete_workspace_paths("@../", ws))
            self.assertIn("@../../", _complete_workspace_paths("@../..", ws))
            self.assertTrue(any(m.startswith("@/") for m in _complete_workspace_paths("@/", ws)))

            color_ui = TerminalUI(out=io.StringIO(), plain=False)
            color_ui.color = True
            rl_prompt = color_ui._c(_Ansi.BLUE, "you> ", for_readline=True)
            self.assertTrue(rl_prompt.startswith("\001"))
            self.assertIn("\002you> \001", rl_prompt)
            self.assertTrue(rl_prompt.endswith("\002"))

            # 4. Ctrl+C (KeyboardInterrupt) stops current task without exiting; EOF exits cleanly
            orig_chat = mock_brain.chat
            calls = {"n": 0}

            def _interrupt_once(*args: Any, **kwargs: Any) -> Any:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise KeyboardInterrupt()
                return orig_chat(*args, **kwargs)

            mock_brain.chat = _interrupt_once  # type: ignore[method-assign]
            try:
                fake_in2 = io.StringIO("first\nafter cancel\n")
                fake_out2 = io.StringIO()
                rc3 = cli_main(
                    ["--workspace", str(ws), "--lab-dir", str(lab_dir), "--plain", "-i"],
                    brain=mock_brain,
                    stdin=fake_in2,
                    stdout=fake_out2,
                )
                self.assertEqual(rc3, 0)
                out2 = fake_out2.getvalue()
                self.assertIn("(Task stopped)", out2)
                self.assertIn("after cancel", out2)
            finally:
                mock_brain.chat = orig_chat  # type: ignore[method-assign]

            # 5. /suggestion (n+n) & /suggestion <n> & /suggestion on|off
            fake_in3 = io.StringIO("/suggestion on\nHello\n/suggestion\n/suggestion 1\n/suggestion off\n/exit\n")
            fake_out3 = io.StringIO()
            rc4 = cli_main(
                ["--workspace", str(ws), "--lab-dir", str(lab_dir), "--plain", "-i"],
                brain=mock_brain,
                stdin=fake_in3,
                stdout=fake_out3,
            )
            self.assertEqual(rc4, 0)
            out3 = fake_out3.getvalue()
            self.assertIn("Auto next-step suggestions enabled.", out3)
            self.assertIn("Suggestions:", out3)
            self.assertIn("[1]", out3)
            self.assertIn("Running suggestion [1]:", out3)
            self.assertIn("Auto next-step suggestions disabled.", out3)

            # 6. agy-parity commands (/status, /model, /compact, /goal, /policy, /1) & @file/@image
            (ws / "pic.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            from aiecosystem.cli import _resolve_at_mentions

            resolved_txt, imgs = _resolve_at_mentions("Check @demo.txt and @pic.png", ws)
            self.assertIn('<attached_file path="demo.txt">', resolved_txt)
            self.assertIn("hello cli", resolved_txt)
            self.assertEqual([p.name for p in imgs], ["pic.png"])

            self.assertEqual(build_parser().parse_args(["--image", "a.png"]).image, ["a.png"])

            fake_in4 = io.StringIO(
                "/status\n/model fast_4b\n/policy ask run_shell\n/policy\n/goal Verify demo\n/compact\n/suggestion\n/1\n/exit\n"
            )
            fake_out4 = io.StringIO()
            rc5 = cli_main(
                ["--workspace", str(ws), "--lab-dir", str(lab_dir), "--plain", "-i"],
                brain=mock_brain,
                stdin=fake_in4,
                stdout=fake_out4,
            )
            self.assertEqual(rc5, 0)
            out4 = fake_out4.getvalue()
            self.assertIn("Model       :", out4)
            self.assertIn("Switched model to 'fast_4b'.", out4)
            self.assertIn("Policy updated: run_shell -> ask", out4)
            self.assertIn("Compacted", out4)
            self.assertIn("Running suggestion [1]:", out4)

            # 7. ANSI Markdown rendering (bold, bullets, headings, code blocks)
            from aiecosystem.cli import _render_markdown

            md_in = "### Title\nI am **AIEcosystem** with `fast` tools.\n- item one\n```python\nx = 1\n```"
            md_color = _render_markdown(md_in, color=True)
            self.assertIn("\033[1mAIEcosystem\033[0m", md_color)
            self.assertIn("\033[36mfast\033[0m", md_color)
            self.assertIn("•", md_color)
            self.assertIn("┌─ python", md_color)
            self.assertIn("└─", md_color)
            self.assertEqual(_render_markdown(md_in, color=False), md_in)

            tbl_in = "| Tool | Desc |\n| --- | --- |\n| read_file | Read lines |"
            tbl_out = _render_markdown(tbl_in, color=True)
            self.assertIn("─┼─", tbl_out)
            self.assertIn("read_file", tbl_out)

            # Wrapped prompt cursor row/col math for long inputs
            from aiecosystem.cli import _InteractiveLineEditor

            self.assertEqual(_InteractiveLineEditor._row_col(2, "a" * 80, 80, 40), (2, 2))
            self.assertEqual(_InteractiveLineEditor._row_col(2, "a" * 80, 40, 40), (1, 2))
            self.assertEqual(_InteractiveLineEditor._row_col(2, "hi\nworld", 8, 40), (1, 5))

            # 8. Compact tool step summary & /expand (Ctrl+O) toggle
            fake_in5 = io.StringIO('USE_TOOL:read_file {"path": "demo.txt"}\n/expand\n/expand\n/exit\n')
            fake_out5 = io.StringIO()
            rc6 = cli_main(
                ["--workspace", str(ws), "--lab-dir", str(lab_dir), "--plain", "-i"],
                brain=mock_brain,
                stdin=fake_in5,
                stdout=fake_out5,
            )
            self.assertEqual(rc6, 0)
            out5 = fake_out5.getvalue()
            self.assertIn("(Ctrl+O to expand)", out5)
            self.assertIn("(Expanded tool outputs: ON)", out5)
            self.assertIn("↳ ", out5)
            self.assertIn("Expanded tool outputs: OFF.", out5)

            # 9. /artifact, /steps, /grill-me, /teamwork, update_steps, save_artifact, run_parallel_subagents
            fake_in6 = io.StringIO(
                "/artifact save plan # Plan\\n- step 1\n"
                "/artifact list\n"
                "/artifact show plan\n"
                'USE_TOOL:update_steps {"steps": [{"title": "Step A", "status": "done"}]}\n'
                "/steps\n"
                "/grill-me caching\n"
                "/teamwork Build summary\n"
                'USE_TOOL:run_parallel_subagents {"tasks": [{"role": "a", "task": "t1"}, {"role": "b", "task": "t2"}]}\n'
                "/exit\n"
            )
            fake_out6 = io.StringIO()
            rc7 = cli_main(
                ["--workspace", str(ws), "--lab-dir", str(lab_dir), "--plain", "-i"],
                brain=mock_brain,
                stdin=fake_in6,
                stdout=fake_out6,
            )
            self.assertEqual(rc7, 0)
            out6 = fake_out6.getvalue()
            self.assertIn("Saved artifact to", out6)
            self.assertIn("plan.md", out6)
            self.assertIn("Step A", out6)
            self.assertIn("Clarifying Questions:", out6)

            # 10. /keys & readline key bindings table
            from aiecosystem.cli import _GNU_READLINE_BINDINGS

            self.assertTrue(any(r'"\C-o"' in b for b in _GNU_READLINE_BINDINGS))
            self.assertTrue(any(r'"\e[1;5C"' in b for b in _GNU_READLINE_BINDINGS))
            fake_in7 = io.StringIO("/keys\n/exit\n")
            fake_out7 = io.StringIO()
            rc8 = cli_main(
                ["--workspace", str(ws), "--lab-dir", str(lab_dir), "--plain", "-i"],
                brain=mock_brain,
                stdin=fake_in7,
                stdout=fake_out7,
            )
            self.assertEqual(rc8, 0)
            self.assertIn("Key bindings:", fake_out7.getvalue())
            self.assertIn("Ctrl+O", fake_out7.getvalue())

            # 11. Live @file and /command popup suggestions as user types
            from aiecosystem.cli import _get_live_suggestions

            ts, te, at_items = _get_live_suggestions("check @", 7, ws)
            self.assertEqual((ts, te), (6, 7))
            self.assertIn("@demo.txt", at_items)
            self.assertIn("@subdir/", at_items)

            _, _, up_items = _get_live_suggestions("@..", 3, ws)
            self.assertIn("@../", up_items)

            _, _, cmd_items = _get_live_suggestions("/st", 3, ws)
            self.assertIn("/status", cmd_items)

            _, _, sub_items = _get_live_suggestions("/skill cr", 9, ws)
            self.assertEqual(sub_items, ["create"])

    def test_cron_manager_scheduler_tasks_kill_and_cli(self) -> None:
        import io
        from datetime import datetime
        from aiecosystem import cli_main

        # CronExpression parsing
        expr = CronExpression("*/15 9-17 * * 1-5")
        self.assertTrue(expr.matches(datetime(2026, 12, 31, 10, 30)))  # Thursday
        self.assertFalse(expr.matches(datetime(2026, 12, 31, 10, 31)))

        mock_brain = _MockBrain()
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cron.sqlite"
            cm = CronManager(db_path=db, workspace=tmp)
            job = cm.schedule(
                "heartbeat",
                command="echo tick_ok",
                interval_seconds=10.0,
                metadata={"owner": "sre", "priority": "high"},
                tags=["health"],
            )
            self.assertEqual(job.metadata["owner"], "sre")

            # Reload from SQLite
            cm2 = CronManager(db_path=db, workspace=tmp)
            self.assertIsNotNone(cm2.get_job(job.id))
            self.assertEqual(cm2.get_job(job.id).metadata["priority"], "high")  # type: ignore[union-attr]

            # Tick due job
            launched = cm2.tick(now=(job.next_run_at or 0.0) + 1.0)
            self.assertEqual(len(launched), 1)
            deadline = time.monotonic() + 2.0
            while launched[0].status == "running" and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(launched[0].status, "completed")
            self.assertIn("tick_ok", launched[0].stdout)

            # Start long-running task & kill it cleanly
            bg = cm2.start_task("sleeper", command="sleep 30", metadata={"env": "test"})
            self.assertEqual(bg.status, "running")
            killed = cm2.kill_task(bg.id)
            self.assertEqual(killed.status, "killed")

            # Pause / resume / remove
            cm2.pause_job(job.id)
            self.assertFalse(cm2.get_job(job.id).enabled)  # type: ignore[union-attr]
            cm2.resume_job(job.id)
            self.assertTrue(cm2.get_job(job.id).enabled)  # type: ignore[union-attr]
            cm2.remove_job(job.id)
            self.assertIsNone(cm2.get_job(job.id))

            # CLI /cron commands
            fake_in = io.StringIO("/cron add 60 ping echo pong\n/cron list\n/cron run bg sleep 10\n/cron tasks\n/exit\n")
            fake_out = io.StringIO()
            rc = cli_main(
                ["--workspace", tmp, "--lab-dir", tmp, "--plain", "-i"],
                brain=mock_brain,
                stdin=fake_in,
                stdout=fake_out,
            )
            self.assertEqual(rc, 0)
            out_txt = fake_out.getvalue()
            self.assertIn("Scheduled job", out_txt)
            self.assertIn("Started task", out_txt)
            # Clean up any still-running background task from CLI test
            for t in cm2.list_tasks(status="running"):
                cm2.kill_task(t.id)

    def test_policy_hooks_web_fetch_diffs_and_sessions(self) -> None:
        import io
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from aiecosystem import AIEcosystemError, cli_main, web_fetch

        mock_brain = _MockBrain()

        # 1. Local HTTPServer for pure-stdlib web_fetch
        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = b"<html><head><title>Test Page</title></head><body><h1>Hello Web</h1><script>bad()</script></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        srv = HTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            fetched = web_fetch(f"http://127.0.0.1:{srv.server_address[1]}/")
            self.assertEqual(fetched["title"], "Test Page")
            self.assertIn("Hello Web", fetched["text"])
            self.assertNotIn("bad()", fetched["text"])
        finally:
            srv.shutdown()
            srv.server_close()

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            lab_dir = Path(tmp) / "lab"

            # 2. PermissionPolicy & HookRegistry & workspace restriction
            policy = PermissionPolicy(workspace=ws, restrict_to_workspace=True)
            policy.set_rule("run_shell", "deny")
            with self.assertRaises(AIEcosystemError):
                policy.check_path("/etc/passwd")

            hooks = HookRegistry()
            hooks.on_post_tool(lambda name, args, out: f"HOOKED:{out}")

            sys_tk = SystemToolkit(workspace=ws, restrict_to_workspace=True)
            sys_tk.write_file("a.py", "x = 1\n")
            edit_res = sys_tk.edit_file("a.py", "x = 1", "x = 2")
            self.assertIn("-x = 1", edit_res["diff"])
            self.assertIn("+x = 2", edit_res["diff"])

            agi = AGIAgent(
                mock_brain,
                workspace=ws,
                lab_dir=lab_dir,
                system_toolkit=sys_tk,
                policy=policy,
                hooks=hooks,
            )
            denied = agi.chat('USE_TOOL:run_shell {"command": "echo hi"}')
            self.assertIn("Permission denied", denied.text)
            hooked = agi.chat('USE_TOOL:read_file {"path": "a.py"}')
            self.assertIn("HOOKED:", hooked.text)

            # 3. Session persistence & CLI /save /sessions /resume
            agi.save_session("s1")
            self.assertIn("s1", agi.list_sessions())
            agi.agent.memory.clear()
            loaded = agi.load_session("s1")
            self.assertGreaterEqual(len(loaded), 2)

            fake_in = io.StringIO("/save s_cli\n/sessions\n/resume s_cli\n/exit\n")
            fake_out = io.StringIO()
            rc = cli_main(
                ["--workspace", str(ws), "--lab-dir", str(lab_dir), "--plain", "-i"],
                brain=mock_brain,
                stdin=fake_in,
                stdout=fake_out,
            )
            self.assertEqual(rc, 0)
            self.assertIn("Resumed session 's_cli'", fake_out.getvalue())

    def test_plugin_manager_and_public_zero_login_registry_hub(self) -> None:
        import io
        import zipfile
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from aiecosystem import cli_main

        # Build an in-memory public plugin.zip
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            zf.writestr(
                "demo_plug/plugin.json",
                json.dumps({"name": "demo_plug", "version": "1.0.0", "description": "Demo public plugin"}),
            )
            zf.writestr(
                "demo_plug/skills/plug_skill/SKILL.md",
                "---\nname: plug_skill\ndescription: Skill inside public plugin\ntags: [demo]\n---\nFollow plugin steps.",
            )
        plugin_zip_bytes = zip_buf.getvalue()
        skill_md_bytes = (
            b"---\nname: public_audit\ndescription: Public zero-login audit skill\ntags: [audit]\n---\nAudit everything."
        )

        class _HubHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                port = self.server.server_address[1]  # type: ignore[attr-defined]
                if self.path == "/hub.json":
                    payload = json.dumps(
                        {
                            "skills": [
                                {
                                    "name": "public_audit",
                                    "description": "Public audit skill",
                                    "url": f"http://127.0.0.1:{port}/public_audit/SKILL.md",
                                }
                            ],
                            "plugins": [
                                {
                                    "name": "demo_plug",
                                    "description": "Demo public plugin",
                                    "url": f"http://127.0.0.1:{port}/demo_plug.zip",
                                }
                            ],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/public_audit/SKILL.md":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(skill_md_bytes)
                elif self.path == "/demo_plug.zip":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(plugin_zip_bytes)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args: object) -> None:
                pass

        srv = HTTPServer(("127.0.0.1", 0), _HubHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        mock_brain = _MockBrain()
        try:
            port = srv.server_address[1]
            with tempfile.TemporaryDirectory() as tmp:
                hub = RegistryHub(hub_urls=[f"http://127.0.0.1:{port}/hub.json"])
                pm = PluginManager(
                    plugins_dir=Path(tmp) / "plugins",
                    skills_dir=Path(tmp) / "skills",
                    hub=hub,
                )
                found = pm.hub.search("audit")
                self.assertEqual(len(found), 1)
                self.assertEqual(found[0]["name"], "public_audit")

                # Install public skill by hub name (zero login)
                sks = pm.install_skill("public_audit")
                self.assertEqual(sks[0].name, "public_audit")
                self.assertIn("public_audit", pm.skill_registry)

                # Install public plugin zip by hub name (zero login)
                plug = pm.install_plugin("demo_plug")
                self.assertEqual(plug.manifest.name, "demo_plug")
                self.assertIn("plug_skill", pm.skill_registry)

                pm.disable_plugin("demo_plug")
                self.assertFalse(pm.plugins["demo_plug"].enabled)
                pm.enable_plugin("demo_plug")
                self.assertTrue(pm.plugins["demo_plug"].enabled)

                # Reload from disk and verify persistence
                pm2 = PluginManager(
                    plugins_dir=Path(tmp) / "plugins",
                    skills_dir=Path(tmp) / "skills",
                )
                self.assertIn("demo_plug", pm2.plugins)
                self.assertIn("public_audit", pm2.skill_registry)

                # CLI /plugin list & /hub install
                fake_in = io.StringIO(
                    f"/hub install http://127.0.0.1:{port}/demo_plug.zip\n/plugin list\n/plugin disable demo_plug\n/plugin rm demo_plug\n/exit\n"
                )
                fake_out = io.StringIO()
                rc = cli_main(
                    ["--workspace", tmp, "--lab-dir", tmp, "--plain", "-i"],
                    brain=mock_brain,
                    stdin=fake_in,
                    stdout=fake_out,
                )
                self.assertEqual(rc, 0)
                out_txt = fake_out.getvalue()
                self.assertIn("Installed public plugin 'demo_plug'", out_txt)
                self.assertIn("Uninstalled plugin 'demo_plug'", out_txt)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_skill_manager_crud_and_ai_self_modification(self) -> None:
        import io
        from aiecosystem import cli_main

        mock_brain = _MockBrain()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            lab_dir = Path(tmp) / "lab"

            sm = SkillManager(skills_dir=lab_dir / "skills")
            sk = sm.create("my_skill", "Initial desc", "Step 1", tags=["v1"])
            self.assertTrue(sk.path is not None and sk.path.is_file())

            sm.update("my_skill", instructions="Step 1 -> Step 2", tags=["v2"])
            self.assertEqual(sm.get("my_skill").instructions, "Step 1 -> Step 2")  # type: ignore[union-attr]

            # AI agent modifying its own skills via tool calls
            agi = AGIAgent(mock_brain, workspace=ws, lab_dir=lab_dir)
            r1 = agi.chat('USE_TOOL:skill_create {"name": "self_skill", "description": "AI created", "instructions": "Do A"}')
            self.assertIn("self_skill", r1.text)
            r2 = agi.chat('USE_TOOL:skill_update {"name": "self_skill", "instructions": "Do A then B"}')
            self.assertIn("self_skill", r2.text)
            self.assertEqual(agi.skill_manager.get("self_skill").instructions, "Do A then B")  # type: ignore[union-attr]
            r3 = agi.chat('USE_TOOL:skill_remove {"name": "self_skill"}')
            self.assertIn("true", r3.text.lower())
            self.assertIsNone(agi.skill_manager.get("self_skill"))

            # CLI /skill commands
            fake_in = io.StringIO(
                "/skill create cli_sk CLI desc :: CLI inst\n/skill update cli_sk Updated inst\n/skill show cli_sk\n/skill rm cli_sk\n/exit\n"
            )
            fake_out = io.StringIO()
            rc = cli_main(
                ["--workspace", str(ws), "--lab-dir", str(lab_dir), "--plain", "-i"],
                brain=mock_brain,
                stdin=fake_in,
                stdout=fake_out,
            )
            self.assertEqual(rc, 0)
            out_txt = fake_out.getvalue()
            self.assertIn("Created skill 'cli_sk'", out_txt)
            self.assertIn("Updated skill 'cli_sk'", out_txt)
            self.assertIn("Updated inst", out_txt)
            self.assertIn("Removed skill 'cli_sk': True", out_txt)


if __name__ == "__main__":
    unittest.main()
