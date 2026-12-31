"""Permission Policy (allow/ask/deny + workspace guardrails) and Lifecycle HookRegistry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .types import AIEcosystemError


@dataclass
class PermissionPolicy:
    """Tool execution policy with per-tool decisions and workspace path guardrails."""

    default_action: str = "allow"  # allow | ask | deny
    rules: dict[str, str] = field(default_factory=dict)  # tool_name -> allow | ask | deny
    restrict_to_workspace: bool = False
    workspace: Path | None = None
    approval_fn: Callable[[str, dict[str, Any]], bool] | None = None

    def set_rule(self, tool_name: str, action: str) -> None:
        act = action.strip().lower()
        if act not in ("allow", "ask", "deny"):
            raise AIEcosystemError(f"Invalid permission action {action!r}; expected allow|ask|deny")
        self.rules[tool_name] = act

    def decision_for(self, tool_name: str) -> str:
        return self.rules.get(tool_name, self.default_action)

    def authorize(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        action = self.decision_for(tool_name)
        if action == "allow":
            return True
        if action == "deny":
            return False
        if self.approval_fn is not None:
            approved = bool(self.approval_fn(tool_name, arguments))
            return approved
        return False

    def check_path(self, target: str | Path) -> Path:
        p = Path(target).expanduser()
        if self.workspace is not None and not p.is_absolute():
            p = self.workspace / p
        resolved = p.resolve()
        if self.restrict_to_workspace and self.workspace is not None:
            ws = self.workspace.resolve()
            try:
                resolved.relative_to(ws)
            except ValueError as exc:
                raise AIEcosystemError(
                    f"Path '{resolved}' escapes restricted workspace '{ws}'"
                ) from exc
        return resolved


class HookRegistry:
    """Lifecycle hooks for tool execution (pre_tool, post_tool, on_error)."""

    def __init__(self) -> None:
        self._pre_tool: list[Callable[[str, dict[str, Any]], dict[str, Any] | None]] = []
        self._post_tool: list[Callable[[str, dict[str, Any], str], str | None]] = []
        self._on_error: list[Callable[[str, dict[str, Any], Exception], None]] = []

    def on_pre_tool(
        self, fn: Callable[[str, dict[str, Any]], dict[str, Any] | None]
    ) -> Callable[[str, dict[str, Any]], dict[str, Any] | None]:
        self._pre_tool.append(fn)
        return fn

    def on_post_tool(
        self, fn: Callable[[str, dict[str, Any], str], str | None]
    ) -> Callable[[str, dict[str, Any], str], str | None]:
        self._post_tool.append(fn)
        return fn

    def on_error(
        self, fn: Callable[[str, dict[str, Any], Exception], None]
    ) -> Callable[[str, dict[str, Any], Exception], None]:
        self._on_error.append(fn)
        return fn

    def run_pre_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        cur = dict(args)
        for fn in self._pre_tool:
            updated = fn(name, cur)
            if isinstance(updated, dict):
                cur = updated
        return cur

    def run_post_tool(self, name: str, args: dict[str, Any], output: str) -> str:
        cur = output
        for fn in self._post_tool:
            updated = fn(name, args, cur)
            if isinstance(updated, str):
                cur = updated
        return cur

    def run_error(self, name: str, args: dict[str, Any], exc: Exception) -> None:
        for fn in self._on_error:
            try:
                fn(name, args, exc)
            except Exception:
                pass
