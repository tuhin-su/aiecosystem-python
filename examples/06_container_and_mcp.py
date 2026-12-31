"""Example 06: Container Sandbox & MCP (Model Context Protocol) Agent Tool Calling."""

from __future__ import annotations

import sys

from _demo_backend import get_brain
from aiecosystem import AIEcosystem, Agent, ContainerConfig, ContainerRuntime, MCPClient, MCPServerConfig


def main() -> None:
    brain = get_brain(live="--live" in sys.argv)

    # Demo runner_fn (omit runner_fn in production to use real docker/podman/nerdctl)
    def demo_runner(args: list[str], stdin_text: str | None, timeout: float) -> tuple[int, str, str]:
        if args[1] == "run":
            return 0, "demo_container_01\n", ""
        if args[1] == "rm":
            return 0, "", ""
        if args[1] == "exec":
            return 0, f"[container stdout] {args[-1]}", ""
        return 1, "", "unknown"

    with ContainerRuntime(ContainerConfig(image="python:3.12-slim"), runner_fn=demo_runner) as box:
        ai = AIEcosystem(brain=brain)
        ai.add_container(box)
        box_agent = ai.agent("sandbox_agent")
        res = box_agent.run('TOOL:container_exec {"command": "python3 --version"}')
        print("Container agent:", res.text)

    # Real stdio JSON-RPC 2.0 MCPClient <-> subprocess ContainerMCPServer
    srv_script = (
        "import sys; "
        "from aiecosystem import ContainerConfig, ContainerRuntime; "
        "rt = ContainerRuntime(ContainerConfig(), runner_fn=lambda a, s, t: (0, 'mcp_ok', '')); "
        "rt.container_id = 'cid_mcp'; "
        "rt.mcp_server().serve_streams(sys.stdin, sys.stdout)"
    )
    with MCPClient(
        MCPServerConfig(
            name="container_mcp",
            transport="stdio",
            command=[sys.executable, "-c", srv_script],
        )
    ) as mcp:
        print("Discovered MCP tools:", [t.name for t in mcp.list_tools()])
        mcp_agent = Agent(brain, name="mcp_agent", mcp_clients=[mcp])
        mres = mcp_agent.run('TOOL:container_exec {"command": "uname -a"}')
        print("MCP agent:", mres.text)


if __name__ == "__main__":
    main()
