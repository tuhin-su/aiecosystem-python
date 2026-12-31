"""Pure-stdlib Container Sandbox & MCP (Model Context Protocol) integration for AIEcosystem Agents."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, IO

from .agent import Tool
from .types import AIEcosystemError


@dataclass
class MCPServerConfig:
    """Configuration for connecting to an external or containerized MCP server."""

    name: str
    transport: str = "stdio"  # stdio | http
    command: list[str] = field(default_factory=list)
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = 30.0


@dataclass
class MCPToolInfo:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


class MCPClient:
    """Pure-stdlib MCP (JSON-RPC 2.0) client supporting stdio subprocesses and HTTP endpoints."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0
        self._lock = threading.RLock()
        self._initialized = False

    def __enter__(self) -> MCPClient:
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def connect(self) -> dict[str, Any]:
        with self._lock:
            if self.config.transport == "stdio":
                if self._proc is None or self._proc.poll() is not None:
                    cmd = [*self.config.command, *self.config.args]
                    if not cmd:
                        raise AIEcosystemError(f"MCP stdio server '{self.config.name}' has no command")
                    import os

                    env = {**os.environ, **self.config.env} if self.config.env else None
                    self._proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        cwd=self.config.cwd,
                        env=env,
                        bufsize=1,
                    )
            elif self.config.transport == "http":
                if not self.config.url:
                    raise AIEcosystemError(f"MCP HTTP server '{self.config.name}' has no url")
            else:
                raise AIEcosystemError(f"Unsupported MCP transport: {self.config.transport}")

            if not self._initialized:
                res = self._rpc(
                    "initialize",
                    {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "aiecosystem", "version": "0.1.1"},
                    },
                )
                self._notify("notifications/initialized", {})
                self._initialized = True
                return res
            return {}

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=2)
                self._proc = None
            self._initialized = False

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if self.config.transport == "stdio" and self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(json.dumps(msg, separators=(",", ":")) + "\n")
            self._proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            rid = self._next_id()
            req = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
            raw = json.dumps(req, separators=(",", ":"))

            if self.config.transport == "stdio":
                if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                    raise AIEcosystemError(f"MCP stdio client '{self.config.name}' is not connected")
                self._proc.stdin.write(raw + "\n")
                self._proc.stdin.flush()
                while True:
                    line = self._proc.stdout.readline()
                    if not line:
                        err = self._proc.stderr.read() if self._proc.stderr else ""
                        raise AIEcosystemError(
                            f"MCP stdio server '{self.config.name}' closed connection: {err.strip()}"
                        )
                    line = line.strip()
                    if not line:
                        continue
                    resp = json.loads(line)
                    if resp.get("id") == rid:
                        if "error" in resp and resp["error"] is not None:
                            raise AIEcosystemError(f"MCP '{method}' error: {resp['error']}")
                        return dict(resp.get("result") or {})
            else:
                http_req = urllib.request.Request(
                    str(self.config.url),
                    data=raw.encode("utf-8"),
                    headers={"Content-Type": "application/json", **self.config.headers},
                    method="POST",
                )
                with urllib.request.urlopen(http_req, timeout=self.config.timeout) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                if "error" in resp and resp["error"] is not None:
                    raise AIEcosystemError(f"MCP '{method}' error: {resp['error']}")
                return dict(resp.get("result") or {})

    def list_tools(self) -> list[MCPToolInfo]:
        if not self._initialized:
            self.connect()
        res = self._rpc("tools/list", {})
        out: list[MCPToolInfo] = []
        for t in res.get("tools") or []:
            out.append(
                MCPToolInfo(
                    name=str(t["name"]),
                    description=str(t.get("description") or t["name"]),
                    input_schema=dict(t.get("inputSchema") or {"type": "object", "properties": {}}),
                )
            )
        return out

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        if not self._initialized:
            self.connect()
        res = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        content = res.get("content") or []
        texts = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        if texts:
            return "\n".join(texts)
        return json.dumps(res, default=str)

    def list_resources(self) -> list[dict[str, Any]]:
        if not self._initialized:
            self.connect()
        return list(self._rpc("resources/list", {}).get("resources") or [])

    def read_resource(self, uri: str) -> str:
        if not self._initialized:
            self.connect()
        res = self._rpc("resources/read", {"uri": uri})
        contents = res.get("contents") or []
        return "\n".join(str(c.get("text") or "") for c in contents if isinstance(c, dict))

    def to_tools(self, *, prefix: str = "") -> list[Tool]:
        """Expose every MCP tool as an AIEcosystem Agent Tool."""
        tools: list[Tool] = []
        for info in self.list_tools():
            mcp_name = info.name
            tool_name = f"{prefix}{mcp_name}" if prefix else mcp_name

            def _make_fn(target_name: str) -> Callable[..., str]:
                def _call(**kwargs: Any) -> str:
                    return self.call_tool(target_name, kwargs)

                return _call

            tools.append(
                Tool(
                    name=tool_name,
                    description=info.description,
                    parameters=info.input_schema,
                    fn=_make_fn(mcp_name),
                )
            )
        return tools


@dataclass
class ContainerConfig:
    """Configuration for an isolated container sandbox (docker / podman / nerdctl)."""

    image: str = "python:3.12-slim"
    name: str | None = None
    runtime: str | None = None  # auto-detect docker/podman/nerdctl if None
    workdir: str = "/workspace"
    mounts: dict[str, str] = field(default_factory=dict)  # host_path -> container_path
    env: dict[str, str] = field(default_factory=dict)
    network: str | None = None  # e.g. "none" for isolated sandbox
    memory_limit: str | None = None  # e.g. "1g"
    cpus: str | None = None  # e.g. "2"
    auto_remove: bool = True


@dataclass
class ContainerExecResult:
    returncode: int
    stdout: str
    stderr: str
    command: str


class ContainerRuntime:
    """Manage a container sandbox and expose safe execution/file tools to Agents."""

    def __init__(
        self,
        config: ContainerConfig | None = None,
        *,
        runner_fn: Callable[[list[str], str | None, float], tuple[int, str, str]] | None = None,
    ) -> None:
        self.config = config or ContainerConfig()
        self._runner_fn = runner_fn
        self._runtime_bin: str | None = None
        self.container_id: str | None = None
        self._lock = threading.RLock()

    def _detect_runtime(self) -> str:
        if self._runner_fn is not None:
            return self.config.runtime or "docker"
        if self._runtime_bin is not None:
            return self._runtime_bin
        candidates = [self.config.runtime] if self.config.runtime else ["docker", "podman", "nerdctl"]
        for cand in candidates:
            if cand and shutil.which(cand):
                self._runtime_bin = cand
                return cand
        raise AIEcosystemError(
            "No container runtime found (tried docker, podman, nerdctl). Install Docker/Podman or pass runner_fn."
        )

    def _run_host(
        self,
        args: list[str],
        *,
        stdin_text: str | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, str, str]:
        if self._runner_fn is not None:
            return self._runner_fn(args, stdin_text, timeout)
        proc = subprocess.run(
            args,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr

    def __enter__(self) -> ContainerRuntime:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def start(self) -> str:
        with self._lock:
            if self.container_id is not None:
                return self.container_id
            rt = self._detect_runtime()
            cmd = [rt, "run", "-d"]
            if self.config.auto_remove:
                cmd.append("--rm")
            if self.config.name:
                cmd.extend(["--name", self.config.name])
            if self.config.workdir:
                cmd.extend(["-w", self.config.workdir])
            if self.config.network:
                cmd.extend(["--network", self.config.network])
            if self.config.memory_limit:
                cmd.extend(["--memory", self.config.memory_limit])
            if self.config.cpus:
                cmd.extend(["--cpus", self.config.cpus])
            for k, v in self.config.env.items():
                cmd.extend(["-e", f"{k}={v}"])
            for host_p, cont_p in self.config.mounts.items():
                cmd.extend(["-v", f"{Path(host_p).resolve()}:{cont_p}"])
            cmd.extend([self.config.image, "sleep", "infinity"])

            rc, out, err = self._run_host(cmd, timeout=60.0)
            if rc != 0:
                raise AIEcosystemError(f"Failed to start container ({rt}): {err.strip() or out.strip()}")
            self.container_id = out.strip().splitlines()[-1] if out.strip() else (self.config.name or "container")
            return self.container_id

    def stop(self) -> None:
        with self._lock:
            if self.container_id is None:
                return
            rt = self._detect_runtime()
            self._run_host([rt, "rm", "-f", self.container_id], timeout=15.0)
            self.container_id = None

    def exec(
        self,
        command: str,
        *,
        workdir: str | None = None,
        timeout: float = 30.0,
    ) -> ContainerExecResult:
        if self.container_id is None:
            self.start()
        assert self.container_id is not None
        rt = self._detect_runtime()
        cmd = [rt, "exec"]
        if workdir or self.config.workdir:
            cmd.extend(["-w", workdir or self.config.workdir])
        cmd.extend([self.container_id, "sh", "-lc", command])
        rc, out, err = self._run_host(cmd, timeout=timeout)
        return ContainerExecResult(returncode=rc, stdout=out, stderr=err, command=command)

    def read_file(self, path: str) -> str:
        res = self.exec(f"cat {shlex.quote(path)}")
        if res.returncode != 0:
            raise AIEcosystemError(f"Container read_file('{path}') failed: {res.stderr.strip()}")
        return res.stdout

    def write_file(self, path: str, content: str) -> None:
        if self.container_id is None:
            self.start()
        assert self.container_id is not None
        rt = self._detect_runtime()
        parent = str(Path(path).parent)
        cmd = [
            rt,
            "exec",
            "-i",
            self.container_id,
            "sh",
            "-lc",
            f"mkdir -p {shlex.quote(parent)} && cat > {shlex.quote(path)}",
        ]
        rc, _out, err = self._run_host(cmd, stdin_text=content, timeout=30.0)
        if rc != 0:
            raise AIEcosystemError(f"Container write_file('{path}') failed: {err.strip()}")

    def list_dir(self, path: str = ".") -> list[str]:
        res = self.exec(f"ls -1a {shlex.quote(path)}")
        if res.returncode != 0:
            raise AIEcosystemError(f"Container list_dir('{path}') failed: {res.stderr.strip()}")
        return [line for line in res.stdout.splitlines() if line not in (".", "..", "")]

    def to_tools(self) -> list[Tool]:
        """Return built-in container sandbox Tools ready for Agent / ToolRegistry."""

        def container_exec(command: str, workdir: str | None = None, timeout: int = 30) -> dict[str, Any]:
            res = self.exec(command, workdir=workdir, timeout=float(timeout))
            return {
                "returncode": res.returncode,
                "stdout": res.stdout,
                "stderr": res.stderr,
            }

        def container_read_file(path: str) -> str:
            return self.read_file(path)

        def container_write_file(path: str, content: str) -> dict[str, str]:
            self.write_file(path, content)
            return {"status": "written", "path": path}

        def container_list_dir(path: str = ".") -> list[str]:
            return self.list_dir(path)

        return [
            Tool(
                name="container_exec",
                description="Run a shell command inside the isolated container sandbox.",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "workdir": {"type": "string"},
                        "timeout": {"type": "integer"},
                    },
                    "required": ["command"],
                },
                fn=container_exec,
            ),
            Tool(
                name="container_read_file",
                description="Read a UTF-8 file inside the container sandbox.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                fn=container_read_file,
            ),
            Tool(
                name="container_write_file",
                description="Write a UTF-8 file inside the container sandbox.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
                fn=container_write_file,
            ),
            Tool(
                name="container_list_dir",
                description="List files in a directory inside the container sandbox.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": [],
                },
                fn=container_list_dir,
            ),
        ]

    def mcp_server(self) -> ContainerMCPServer:
        """Create an in-process or stdio-servable MCP server exposing this container's tools."""
        return ContainerMCPServer(self)


class ContainerMCPServer:
    """Pure-stdlib JSON-RPC 2.0 MCP server exposing ContainerRuntime tools over stdio."""

    def __init__(self, container: ContainerRuntime) -> None:
        self.container = container
        self._tools: dict[str, Tool] = {t.name: t for t in container.to_tools()}

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = str(msg.get("method") or "")
        rid = msg.get("id")
        params = msg.get("params") or {}

        if rid is None:
            return None  # Notification

        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "aiecosystem-container-mcp", "version": "0.1.1"},
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": t.parameters,
                    }
                    for t in self._tools.values()
                ]
            }
        elif method == "tools/call":
            tname = str(params.get("name") or "")
            args = dict(params.get("arguments") or {})
            t = self._tools.get(tname)
            if t is None:
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "error": {"code": -32601, "message": f"Unknown tool '{tname}'"},
                }
            text = t.invoke(args)
            result = {"content": [{"type": "text", "text": text}]}
        else:
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    def serve_streams(self, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> None:
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for line in inp:
            s = line.strip()
            if not s:
                continue
            msg = json.loads(s)
            resp = self.handle_message(msg)
            if resp is not None:
                out.write(json.dumps(resp, separators=(",", ":")) + "\n")
                out.flush()
