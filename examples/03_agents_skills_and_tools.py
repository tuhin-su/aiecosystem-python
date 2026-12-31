"""Example 03: @tool, @skill, SkillRegistry, Agent, AgentMemory, and AgentTeam."""

from __future__ import annotations

import sys

from _demo_backend import get_brain
from aiecosystem import Agent, AgentTeam, KnowledgeGraph, RAGIndex, SkillRegistry, skill, tool


def main() -> None:
    brain = get_brain(live="--live" in sys.argv)

    @tool(description="Compute the sum of two integers.")
    def add_numbers(a: int, b: int) -> int:
        return a + b

    @skill(name="sre_format", description="Format responses as concise SRE summaries.", tags=["sre"])
    def sre_format() -> str:
        return "Respond with Impact, Cause, and Action."

    skills = SkillRegistry()
    skills.register(sre_format)

    rag = RAGIndex(brain)
    rag.add_text("The primary database runs on port 5432.", doc_id="db_info")

    kg = KnowledgeGraph()
    kg.add_relation("API", "depends_on", "Postgres")

    specialist = Agent(
        brain,
        name="math_specialist",
        tools=[add_numbers],
        skills=skills,
        rag=rag,
        knowledge=kg,
    )
    events: list[str] = []
    res = specialist.run(
        'TOOL:add_numbers {"a": 19, "b": 23}',
        on_event=lambda ev: events.append(ev["type"]),
    )
    print("Agent result:", res.text, "events:", events)
    cp = specialist.checkpoint()
    specialist.memory.compact(keep_recent=1)
    specialist.restore(cp)
    print("Agent plan:", specialist.plan("Deploy a local RAG service"))

    lead = Agent(brain, name="lead")
    team = AgentTeam(lead, {"math_specialist": specialist})
    team_res = team.run('TOOL:delegate_to_agent {"agent_name": "math_specialist", "task": "Check DB port"}')
    print("Team result:", team_res.text)


if __name__ == "__main__":
    main()
