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
    AIEcosystem,
    Agent,
    AgentTeam,
    ArtexGraph,
    Brain,
    CentralLearningHub,
    ContainerConfig,
    ContainerMCPServer,
    ContainerRuntime,
    EmbeddingResult,
    EvalCase,
    GraphMap,
    KnowledgeBase,
    KnowledgeGraph,
    LargeLab,
    LoraTrainingConfig,
    MCPClient,
    MCPServerConfig,
    ModelSet,
    RAGIndex,
    SkillRegistry,
    StateGraph,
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
            self.assertTrue(any(Path(tmp).glob("step_*.json")))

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

        with ContainerRuntime(ContainerConfig(image="python:3.12-slim"), runner_fn=_fake_runner) as box:
            ai = AIEcosystem(brain=mock_brain)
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


if __name__ == "__main__":
    unittest.main()
