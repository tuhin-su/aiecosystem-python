"""Claude Code / OpenCode style Terminal UI & CLI for AIEcosystem AGIAgent."""

from __future__ import annotations

import argparse
import json
import queue
import re
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, IO

from .agent import AgentStep
from .agi import AGIAgent
from .brain import Brain
from .container_mcp import ContainerConfig, ContainerRuntime
from .policy import PermissionPolicy
from .system import SystemToolkit


class _Ansi:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITALIC = "\033[3m"
    UNDERLINE = "\033[4m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    MAGENTA = "\033[35m"
    BLUE = "\033[34m"


def _term_width(default: int = 80) -> int:
    try:
        return max(40, min(shutil.get_terminal_size((default, 24)).columns, 120))
    except Exception:
        return default


def _render_inline_md(line: str, *, color: bool) -> str:
    """Render inline Markdown (**bold**, *italic*, `code`, [text](url)) using ANSI escapes."""
    if not color:
        return line

    code_spans: list[str] = []

    def _save_code(m: re.Match[str]) -> str:
        idx = len(code_spans)
        code_spans.append(f"{_Ansi.CYAN}{m.group(1)}{_Ansi.RESET}")
        return f"\x00CODE{idx}\x00"

    out = re.sub(r"`([^`\n]+)`", _save_code, line)
    out = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: f"{_Ansi.UNDERLINE}{_Ansi.CYAN}{m.group(1)}{_Ansi.RESET} {_Ansi.DIM}({m.group(2)}){_Ansi.RESET}",
        out,
    )
    out = re.sub(r"\*\*([^\n*]+?)\*\*", lambda m: f"{_Ansi.BOLD}{m.group(1)}{_Ansi.RESET}", out)
    out = re.sub(r"(?<!\*)\*([^\n*]+?)\*(?!\*)", lambda m: f"{_Ansi.ITALIC}{m.group(1)}{_Ansi.RESET}", out)
    for idx, span in enumerate(code_spans):
        out = out.replace(f"\x00CODE{idx}\x00", span)
    return out


def _render_md_table(table_lines: list[str], *, color: bool) -> list[str]:
    rows: list[list[str]] = []
    for raw in table_lines:
        cells = [c.strip() for c in raw.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2:
        return [_render_inline_md(r, color=color) for r in table_lines]
    # Check if row 1 is a separator like |---|---|
    is_sep = all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in rows[1] if c)
    data_rows = [rows[0]] + rows[2:] if is_sep else rows
    ncols = max(len(r) for r in data_rows)
    widths = [0] * ncols
    for r in data_rows:
        for i in range(ncols):
            cell = r[i] if i < len(r) else ""
            widths[i] = max(widths[i], len(cell))

    out: list[str] = []
    for r_idx, r in enumerate(data_rows):
        padded = []
        for i in range(ncols):
            cell = r[i] if i < len(r) else ""
            rendered_cell = _render_inline_md(cell, color=color)
            pad = " " * max(0, widths[i] - len(cell))
            if color and r_idx == 0 and is_sep:
                padded.append(f"{_Ansi.BOLD}{rendered_cell}{_Ansi.RESET}{pad}")
            else:
                padded.append(f"{rendered_cell}{pad}")
        sep = f" {_Ansi.DIM}│{_Ansi.RESET} " if color else " | "
        out.append(sep.join(padded))
        if r_idx == 0 and is_sep:
            bar = "─┼─".join("─" * w for w in widths)
            out.append(f"{_Ansi.DIM}{bar}{_Ansi.RESET}" if color else bar)
    return out


def _render_markdown(text: str, *, color: bool) -> str:
    """Render Markdown blocks (headings, bullets, tables, blockquotes, rules, fenced code) for terminal UI."""
    if not color:
        return text

    width = min(_term_width(), 72)
    lines = text.splitlines()
    out: list[str] = []
    in_code = False
    i = 0

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            if not in_code:
                in_code = True
                label = f" {lang} " if lang else ""
                out.append(f"{_Ansi.DIM}┌─{label}{'─' * max(4, width - 2 - len(label))}{_Ansi.RESET}")
            else:
                in_code = False
                out.append(f"{_Ansi.DIM}└{'─' * (width - 1)}{_Ansi.RESET}")
            i += 1
            continue

        if in_code:
            out.append(f"{_Ansi.DIM}│{_Ansi.RESET} {_Ansi.CYAN}{raw}{_Ansi.RESET}")
            i += 1
            continue

        if stripped.startswith("|") and stripped.endswith("|") and "|" in stripped[1:-1]:
            tbl: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl.append(lines[i])
                i += 1
            out.extend(_render_md_table(tbl, color=True))
            continue

        if re.match(r"^(?:---+|___+|\*\*\*+)$", stripped):
            out.append(f"{_Ansi.DIM}{'─' * width}{_Ansi.RESET}")
            i += 1
            continue

        hm = re.match(r"^(#{1,4})\s+(.*)$", raw)
        if hm:
            heading = _render_inline_md(hm.group(2).strip(), color=True)
            out.append(f"{_Ansi.BOLD}{_Ansi.CYAN}{heading}{_Ansi.RESET}")
            i += 1
            continue

        bm = re.match(r"^(\s*)[-*]\s+(.*)$", raw)
        if bm:
            indent = bm.group(1)
            body = _render_inline_md(bm.group(2), color=True)
            out.append(f"{indent}{_Ansi.CYAN}•{_Ansi.RESET} {body}")
            i += 1
            continue

        qm = re.match(r"^>\s?(.*)$", raw)
        if qm:
            body = _render_inline_md(qm.group(1), color=True)
            out.append(f"{_Ansi.DIM}│{_Ansi.RESET} {body}")
            i += 1
            continue

        out.append(_render_inline_md(raw, color=True))
        i += 1

    if in_code:
        out.append(f"{_Ansi.DIM}└{'─' * (width - 1)}{_Ansi.RESET}")
    return "\n".join(out)


class TerminalUI:
    """Clean ANSI terminal renderer (auto-disables colors on non-TTY / --plain / NO_COLOR)."""

    def __init__(
        self,
        *,
        out: IO[str] | None = None,
        plain: bool = False,
    ) -> None:
        import os

        self.out = out or sys.stdout
        is_tty = hasattr(self.out, "isatty") and self.out.isatty()
        self.color = (not plain) and is_tty and ("NO_COLOR" not in os.environ)
        self.auto_suggest: bool = False
        self._last_suggestions: list[str] = []
        self.expand_tools: bool = False
        self._last_steps: list[AgentStep] = []
        self._output_lock = threading.RLock()
        self._editor: Any = None

    @contextmanager
    def _coordinated_write(self) -> Iterator[None]:
        with self._output_lock:
            ed = self._editor
            if ed is not None:
                ed.clear_active_line()
            try:
                yield
            finally:
                if ed is not None:
                    ed.redraw_active_line()

    def _c(self, code: str, text: str, *, for_readline: bool = False) -> str:
        if not self.color:
            return text
        if for_readline:
            return f"\001{code}\002{text}\001{_Ansi.RESET}\002"
        return f"{code}{text}{_Ansi.RESET}"

    def banner(self, agi: AGIAgent) -> None:
        stats = agi.hub.stats()
        tools_n = len(agi.agent.tools)
        skills_n = stats["skills_count"]
        rag_n = stats["rag_chunks"]
        kg_n = stats["kg_entities"]
        exp_n = stats["total_experiences"]
        model_label = agi.agent.model or "default"

        header = f"{self._c(_Ansi.CYAN + _Ansi.BOLD, '●')} {self._c(_Ansi.BOLD, 'AIEcosystem AGI Terminal')}"
        meta = self._c(
            _Ansi.DIM,
            f"  {agi.workspace} · model={model_label} · tools={tools_n} · skills={skills_n} · rag={rag_n} · kg={kg_n} · exp={exp_n}",
        )
        hint = self._c(_Ansi.DIM, "  Type a message, /help for commands, or /exit to quit.")
        self.out.write(f"\n{header}\n{meta}\n{hint}\n")
        self.out.flush()

    def _render_step_expanded(self, step: AgentStep) -> None:
        for tc, tout in zip(step.tool_calls, step.tool_outputs):
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "tool")
            args = str(fn.get("arguments") or "{}")
            if len(args) > 120:
                args = args[:117] + "..."
            raw_out = str(tout.get("content") or "")
            preview = raw_out.replace("\n", " ")
            if len(preview) > 220:
                preview = preview[:217] + "..."
            self.out.write(
                f"  {self._c(_Ansi.YELLOW, '●')} {self._c(_Ansi.BOLD, tname)}({self._c(_Ansi.DIM, args)})\n"
            )
            self.out.write(
                f"    {self._c(_Ansi.GREEN, '↳')} {self._c(_Ansi.DIM, preview)}\n"
            )
            if tname == "edit_file" and '"diff"' in raw_out:
                try:
                    diff_txt = json.loads(raw_out).get("diff") or ""
                    if diff_txt:
                        for dline in diff_txt.splitlines()[:14]:
                            color = (
                                _Ansi.GREEN
                                if dline.startswith("+") and not dline.startswith("+++")
                                else (_Ansi.RED if dline.startswith("-") and not dline.startswith("---") else _Ansi.DIM)
                            )
                            self.out.write(f"      {self._c(color, dline)}\n")
                except Exception:
                    pass

    def on_step(self, step: AgentStep) -> None:
        if not step.tool_calls:
            return
        self._last_steps.append(step)
        with self._coordinated_write():
            if self.expand_tools:
                self._render_step_expanded(step)
            else:
                names = [str((tc.get("function") or {}).get("name") or "tool") for tc in step.tool_calls]
                summary = " · ".join(names[:4]) + (" …" if len(names) > 4 else "")
                noun = "tool" if len(names) == 1 else "tools"
                self.out.write(
                    f"  {self._c(_Ansi.YELLOW, '●')} Ran {len(names)} {noun} "
                    f"{self._c(_Ansi.DIM, f'({summary}) (Ctrl+O to expand)')}\n"
                )
            self.out.flush()

    def confirm_tool(self, tool_name: str, args: dict[str, Any], inp: IO[str], policy: PermissionPolicy) -> bool:
        args_preview = json.dumps(args, default=str)
        if len(args_preview) > 120:
            args_preview = args_preview[:117] + "..."
        self.out.write(
            f"  {self._c(_Ansi.YELLOW + _Ansi.BOLD, '? Approve')} {tool_name}({args_preview}) [y/N/always]: "
        )
        self.out.flush()
        ans = inp.readline().strip().lower()
        if ans in ("a", "always"):
            policy.set_rule(tool_name, "allow")
            return True
        return ans in ("y", "yes")

    def render_rule(self) -> None:
        if self.color:
            self.out.write(f"{self._c(_Ansi.DIM, '─' * _term_width())}\n")
            self.out.flush()

    def render_response(self, text: str, *, elapsed_ms: float = 0.0, tool_calls: int = 0) -> None:
        with self._coordinated_write():
            rendered = _render_markdown(text.rstrip(), color=self.color)
            lines = rendered.splitlines() or [""]
            bullet = self._c(_Ansi.CYAN + _Ansi.BOLD, "●")
            self.out.write(f"\n{bullet} {lines[0]}\n")
            for line in lines[1:]:
                self.out.write(f"  {line}\n")
            if elapsed_ms > 0 or tool_calls > 0:
                meta = f"[{elapsed_ms:.0f}ms" + (f", {tool_calls} tools]" if tool_calls else "]")
                self.out.write(f"  {self._c(_Ansi.DIM, meta)}\n")
            self.out.write("\n")
            self.out.flush()

    def render_error(self, msg: str) -> None:
        with self._coordinated_write():
            self.out.write(f"{self._c(_Ansi.RED + _Ansi.BOLD, 'error:')} {msg}\n")
            self.out.flush()

    def render_steps(self, steps: list[dict[str, str]]) -> None:
        if not steps:
            return
        icons = {
            "done": self._c(_Ansi.GREEN, "✓"),
            "in_progress": self._c(_Ansi.CYAN + _Ansi.BOLD, "▶"),
            "failed": self._c(_Ansi.RED, "✗"),
            "skipped": self._c(_Ansi.DIM, "−"),
            "pending": self._c(_Ansi.DIM, "○"),
        }
        with self._coordinated_write():
            self.out.write(self._c(_Ansi.BOLD, "  Steps:") + "\n")
            for st in steps:
                status = str(st.get("status") or "pending").lower()
                icon = icons.get(status, icons["pending"])
                title = str(st.get("title") or "")
                self.out.write(f"    {icon} {title}\n")
            self.out.flush()

    def render_suggestions(self, suggestions: list[str]) -> None:
        self._last_suggestions = list(suggestions)
        with self._coordinated_write():
            if not suggestions:
                self.out.write(self._c(_Ansi.DIM, "No suggestions available.") + "\n\n")
                self.out.flush()
                return
            self.out.write(self._c(_Ansi.MAGENTA + _Ansi.BOLD, "Suggestions:") + "\n")
            for idx, item in enumerate(suggestions, start=1):
                self.out.write(f"  {self._c(_Ansi.CYAN, f'[{idx}]')} {item}\n")
            self.out.write(
                self._c(_Ansi.DIM, "Tip: run /suggestion <n> to execute, or /suggestion on|off for auto.") + "\n\n"
            )
            self.out.flush()


def _parse_suggestions(raw: str, limit: int = 4) -> list[str]:
    import re

    items: list[str] = []
    for line in raw.splitlines():
        clean = line.strip()
        if not clean:
            continue
        clean = re.sub(r"^(?:\d+[.)]\s*|[-*•]\s*|\[\d+\]\s*)", "", clean).strip()
        if clean:
            items.append(clean)
        if len(items) >= limit:
            break
    return items


def _generate_suggestions(agi: AGIAgent, topic: str = "", count: int = 3) -> list[str]:
    recent = agi.agent.memory.history[-4:] if agi.agent.memory.history else []
    ctx_lines = [f"{m.get('role', 'user')}: {str(m.get('content', ''))[:160]}" for m in recent]
    ctx = "\n".join(ctx_lines)
    focus = f"Focus: {topic}\n" if topic else ""
    prompt = (
        f"{focus}"
        f"{'Recent context:\n' + ctx + '\n' if ctx else ''}"
        f"Give {count} short, actionable next-step prompts the user could run next (one per line, numbered 1..{count})."
    )
    res = agi.brain.chat(
        prompt,
        model=agi.agent.model,
        system="Output only a concise numbered list of next-step user prompts.",
    )
    parsed = _parse_suggestions(res.text, limit=count)
    return parsed or ([res.text.strip()] if res.text.strip() else [])


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def _resolve_at_mentions(
    text: str,
    workspace: Path,
    *,
    restrict_to_workspace: bool = False,
) -> tuple[str, list[Path]]:
    """Attach @file text snippets and @image paths (supports relative, ../, ~/, and / paths)."""
    ws = workspace.resolve()
    images: list[Path] = []
    attached_blocks: list[str] = []
    seen: set[Path] = set()

    for m in re.finditer(r"(?<!\S)@([^\s,;'\"]+)", text):
        rel = m.group(1).rstrip(".,:;")
        if not rel:
            continue
        raw_p = Path(rel).expanduser()
        candidate = raw_p.resolve() if raw_p.is_absolute() else (ws / raw_p).resolve()
        if restrict_to_workspace:
            try:
                candidate.relative_to(ws)
            except ValueError:
                continue
        if not candidate.is_file() or candidate in seen:
            continue
        seen.add(candidate)
        if candidate.suffix.lower() in _IMAGE_EXTS:
            images.append(candidate)
        elif len(attached_blocks) < 3 and candidate.stat().st_size <= 16_384:
            try:
                content = candidate.read_text(encoding="utf-8", errors="replace")[:8192]
                attached_blocks.append(f'<attached_file path="{rel}">\n{content}\n</attached_file>')
            except Exception:
                pass

    if not attached_blocks:
        return text, images
    return text + "\n\n" + "\n\n".join(attached_blocks), images


def _run_suggestion_index(agi: AGIAgent, num_str: str, ui: TerminalUI) -> bool:
    idx = int(num_str) - 1
    if not (0 <= idx < len(ui._last_suggestions)):
        ui.render_error(
            f"Suggestion #{num_str} not found. Run /suggestion first to generate suggestions."
        )
        return True
    chosen = ui._last_suggestions[idx]
    ui.out.write(ui._c(_Ansi.DIM, f"▶ Running suggestion [{num_str}]: {chosen}") + "\n")
    ui.out.flush()
    t0 = time.perf_counter()
    res = agi.chat(chosen, on_step=ui.on_step)
    dt = (time.perf_counter() - t0) * 1000.0
    ui.render_response(res.text, elapsed_ms=dt, tool_calls=res.tool_calls_made)
    if ui.auto_suggest:
        ui.render_suggestions(_generate_suggestions(agi))
    return True


def _handle_cli_command(
    agi: AGIAgent,
    line: str,
    ui: TerminalUI,
    *,
    inp: IO[str] | None = None,
) -> bool:
    """Handle CLI-extended slash commands. Returns True if handled."""
    cmd, _, arg = line.strip().partition(" ")
    cmd_low = cmd.lower()
    arg = arg.strip()

    if cmd_low.startswith("/") and cmd_low[1:].isdigit():
        return _run_suggestion_index(agi, cmd_low[1:], ui)

    if cmd_low in ("/keys", "/keybindings"):
        ui.render_response(
            "Key bindings:\n"
            "  Up / Down        - History navigation\n"
            "  Left / Right     - Move cursor\n"
            "  Ctrl+Left/Right  - Jump by word (also Alt+B / Alt+F)\n"
            "  Home / End       - Start / end of line (also Ctrl+A / Ctrl+E)\n"
            "  Tab              - Autocomplete /commands, subcommands & @files\n"
            "  Ctrl+R           - Reverse history search\n"
            "  Ctrl+W / Ctrl+U  - Delete word / clear to start of line\n"
            "  Ctrl+K / Ctrl+Y  - Kill to end of line / paste\n"
            "  Ctrl+L           - Clear screen\n"
            "  Ctrl+O           - Toggle expanded tool outputs (/expand)\n"
            "  Ctrl+G           - Generate next-step suggestions (/suggestion)\n"
            "  Ctrl+T           - Show session & model status (/status)\n"
            "  Ctrl+C           - Cancel current task or clear prompt\n"
            "  Ctrl+D           - Exit agi"
        )
        return True
    if cmd_low in ("/expand", "/o"):
        ui.expand_tools = not ui.expand_tools
        state = "ON" if ui.expand_tools else "OFF"
        if ui.expand_tools and ui._last_steps:
            ui.out.write(ui._c(_Ansi.DIM, f"(Expanded tool outputs: {state})") + "\n")
            for st in ui._last_steps:
                ui._render_step_expanded(st)
            ui.out.write("\n")
            ui.out.flush()
        else:
            ui.render_response(f"Expanded tool outputs: {state}.")
        return True
    if cmd_low == "/tools":
        names = [t.name for t in agi.agent.tools.list()]
        ui.render_response("Active tools (" + str(len(names)) + "):\n  " + ", ".join(names))
        return True
    if cmd_low in ("/status", "/context"):
        active_schemas = agi.agent._active_tool_schemas() or []
        total_tools = len(agi.agent.tools)
        hist_len = len(agi.agent.memory.history)
        model_label = agi.agent.model or "(brain default)"
        ui.render_response(
            f"Workspace   : {agi.workspace}\n"
            f"Model       : {model_label}\n"
            f"Session     : {agi.session_id} ({hist_len} messages)\n"
            f"Tools       : {len(active_schemas)} active / {total_tools} total (lazy={agi.agent.lazy_tools})\n"
            f"Auto-suggest: {'on' if ui.auto_suggest else 'off'}\n"
            f"Sandbox     : {'restricted' if agi.policy.restrict_to_workspace else 'unrestricted'}"
        )
        return True
    if cmd_low == "/model":
        if not arg:
            current = agi.agent.model or "(brain default)"
            extra = ""
            try:
                models = agi.brain.models()
                if models:
                    extra = "\nAvailable: " + ", ".join(str(m.get("id") or m) for m in models[:12])
            except Exception:
                pass
            ui.render_response(f"Current model: {current}{extra}")
            return True
        agi.agent.model = arg
        ui.render_response(f"Switched model to '{arg}'.")
        return True
    if cmd_low == "/compact":
        hist = agi.agent.memory.history
        if not hist:
            ui.render_response("Memory is already empty.")
            return True
        transcript = "\n".join(
            f"{m.get('role', 'user')}: {str(m.get('content', ''))[:300]}" for m in hist
        )
        res = agi.brain.chat(
            f"Summarize the key facts, decisions, and state from this conversation concisely:\n\n{transcript}",
            model=agi.agent.model,
            system="Produce a concise bullet summary preserving important technical facts.",
        )
        agi.agent.memory.clear()
        agi.agent.memory.add("assistant", f"[Compacted context]\n{res.text.strip()}")
        ui.render_response(f"Compacted {len(hist)} messages into summary.")
        return True
    if cmd_low == "/goal":
        if not arg:
            ui.render_error("Usage: /goal <objective>")
            return True
        t0 = time.perf_counter()
        res = agi.chat(
            f"Achieve this goal thoroughly and verify your work before finishing:\n{arg}",
            max_steps=24,
            on_step=ui.on_step,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        ui.render_response(res.text, elapsed_ms=dt, tool_calls=res.tool_calls_made)
        return True
    if cmd_low == "/diff":
        import subprocess

        st = subprocess.run(
            ["git", "status", "-s"],
            cwd=str(agi.workspace),
            capture_output=True,
            text=True,
            timeout=5,
        )
        df = subprocess.run(
            ["git", "diff", "--stat"],
            cwd=str(agi.workspace),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if st.returncode != 0:
            ui.render_error(st.stderr.strip() or "Not a git repository.")
            return True
        out_txt = (st.stdout.strip() or "(clean working tree)")
        if df.stdout.strip():
            out_txt += "\n\n" + df.stdout.strip()
        ui.render_response(out_txt)
        return True
    if cmd_low == "/teamwork":
        if not arg:
            ui.render_error("Usage: /teamwork <goal>")
            return True
        t0 = time.perf_counter()
        res = agi.run_team(arg)
        dt = (time.perf_counter() - t0) * 1000.0
        ui.render_response(res.text, elapsed_ms=dt, tool_calls=res.tool_calls_made)
        return True
    if cmd_low == "/artifact":
        parts = arg.split(maxsplit=1)
        sub = parts[0].lower() if parts else "list"
        rest = parts[1].strip() if len(parts) > 1 else ""
        if sub == "list":
            items = agi.list_artifacts()
            ui.render_response(
                "Artifacts:\n  " + "\n  ".join(items) if items else "No artifacts saved yet."
            )
            return True
        if sub == "show" and rest:
            ui.render_response(agi.read_artifact(rest))
            return True
        if sub == "save" and rest:
            name, _, body = rest.partition(" ")
            p = agi.save_artifact_file(name, body or "# Artifact\n")
            ui.render_response(f"Saved artifact to {p}.")
            return True
        ui.render_error("Usage: /artifact [list|show <name>|save <name> <markdown>]")
        return True
    if cmd_low == "/steps":
        if not agi._current_steps:
            ui.render_response("No active step checklist.")
        else:
            ui.render_steps(agi._current_steps)
        return True
    if cmd_low == "/grill-me":
        topic = arg or "our current task"
        q_res = agi.brain.chat(
            f"Ask 3 short, high-impact clarifying questions (numbered 1..3) to align on: {topic}",
            model=agi.agent.model,
            system="Output only 3 concise numbered clarifying questions.",
        )
        qs = _parse_suggestions(q_res.text, limit=3)
        if not qs:
            ui.render_response(q_res.text)
            return True
        ui.out.write(f"\n{ui._c(_Ansi.MAGENTA + _Ansi.BOLD, 'Clarifying Questions:')}\n")
        for i, q in enumerate(qs, start=1):
            ui.out.write(f"  {ui._c(_Ansi.CYAN, f'[{i}]')} {q}\n")
        ui.out.flush()
        if inp is sys.stdin and hasattr(inp, "isatty") and inp.isatty():
            answers: list[str] = []
            for i, q in enumerate(qs, start=1):
                try:
                    ans = input(ui._c(_Ansi.DIM, f"  Answer [{i}] (or Enter to skip): ", for_readline=True)).strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if ans:
                    answers.append(f"Q: {q}\nA: {ans}")
            if answers:
                agi.agent.memory.add("user", "Clarifications for " + topic + ":\n" + "\n".join(answers))
                ui.render_response("Saved your answers to context. Ready to proceed.")
                return True
        ui.out.write("\n")
        ui.out.flush()
        return True
    if cmd_low == "/policy":
        parts = arg.split()
        if not parts:
            rules = getattr(agi.policy, "rules", {})
            lines = [f"  {k}: {v}" for k, v in sorted(rules.items())] if rules else ["  (default allow)"]
            ui.render_response("Tool policy rules:\n" + "\n".join(lines))
            return True
        if len(parts) == 2 and parts[0].lower() in ("allow", "ask", "deny"):
            mode, tname = parts[0].lower(), parts[1]
            agi.policy.set_rule(tname, mode)
            ui.render_response(f"Policy updated: {tname} -> {mode}")
            return True
        ui.render_error("Usage: /policy [allow|ask|deny <tool_name>]")
        return True
    if cmd_low == "/learn":
        if not arg:
            ui.render_error("Usage: /learn <text or file_path>")
            return True
        p = Path(arg)
        if p.is_file():
            ids = agi.hub.rag.add_file(p)
            ui.render_response(f"Ingested file {p} ({len(ids)} chunks).")
        else:
            ids = agi.hub.knowledge.ingest(arg, extract_graph=False)
            ui.render_response(f"Learned into RAG ({len(ids)} chunks).")
        return True
    if cmd_low == "/graph":
        goal = arg or "Analyze workspace"
        compiled = agi.plan_and_execute(goal).compile()
        res = compiled.invoke({"input": goal})
        ui.render_response(f"{res.state.get('output', '')}\n\n{compiled.to_ascii()}", elapsed_ms=res.elapsed_ms)
        return True
    if cmd_low == "/cron":
        parts = arg.split()
        sub = parts[0].lower() if parts else "list"
        if sub == "list":
            jobs = agi.cron.list_jobs()
            if not jobs:
                ui.render_response("No scheduled cron jobs.")
            else:
                lines = [
                    f"{j.id} | {j.name} | {'enabled' if j.enabled else 'paused'} | "
                    f"spec={j.cron or j.interval_seconds} | runs={j.run_count} | meta={j.metadata}"
                    for j in jobs
                ]
                ui.render_response("\n".join(lines))
        elif sub == "tasks":
            tasks = agi.cron.list_tasks()
            if not tasks:
                ui.render_response("No background tasks.")
            else:
                lines = [
                    f"{t.id} | {t.name} | status={t.status} | pid={t.pid} | rc={t.returncode}"
                    for t in tasks
                ]
                ui.render_response("\n".join(lines))
        elif sub == "add" and len(parts) >= 4:
            spec, jname, jcmd = parts[1], parts[2], " ".join(parts[3:])
            try:
                job = agi.cron.schedule(jname, command=jcmd, interval_seconds=float(spec))
            except ValueError:
                job = agi.cron.schedule(jname, command=jcmd, cron=spec)
            ui.render_response(f"Scheduled job {job.id} ({job.name}).")
        elif sub == "run" and len(parts) >= 3:
            tname, tcmd = parts[1], " ".join(parts[2:])
            t = agi.cron.start_task(tname, command=tcmd)
            ui.render_response(f"Started task {t.id} (pid={t.pid}).")
        elif sub == "kill" and len(parts) >= 2:
            t = agi.cron.kill_task(parts[1])
            ui.render_response(f"Task {t.id} -> {t.status}.")
        elif sub == "pause" and len(parts) >= 2:
            j = agi.cron.pause_job(parts[1])
            ui.render_response(f"Paused job {j.id}.")
        elif sub == "resume" and len(parts) >= 2:
            j = agi.cron.resume_job(parts[1])
            ui.render_response(f"Resumed job {j.id}.")
        elif sub == "rm" and len(parts) >= 2:
            agi.cron.remove_job(parts[1])
            ui.render_response(f"Removed job {parts[1]}.")
        else:
            ui.render_error("Usage: /cron [list|tasks|add <sec> <name> <cmd>|run <name> <cmd>|kill <id>|pause <id>|resume <id>|rm <id>]")
        return True
    if cmd_low == "/sessions":
        sessions = agi.list_sessions()
        ui.render_response(
            f"Current: {agi.session_id}\nSaved sessions: {', '.join(sessions) if sessions else '(none)'}"
        )
        return True
    if cmd_low == "/save":
        p = agi.save_session(arg or None)
        ui.render_response(f"Saved session '{agi.session_id}' to {p}.")
        return True
    if cmd_low == "/resume":
        if not arg:
            ui.render_error("Usage: /resume <session_id>")
            return True
        hist = agi.load_session(arg)
        ui.render_response(f"Resumed session '{agi.session_id}' ({len(hist)} messages).")
        return True
    if cmd_low == "/stream":
        if not arg:
            ui.render_error("Usage: /stream <prompt>")
            return True
        ui.out.write(f"\n{ui._c(_Ansi.CYAN + _Ansi.BOLD, 'agi')} {ui._c(_Ansi.DIM, '[streaming]')}\n")
        for chunk in agi.stream(arg):
            ui.out.write(chunk)
            ui.out.flush()
        ui.out.write("\n\n")
        ui.out.flush()
        return True
    if cmd_low == "/plugin":
        parts = arg.split()
        sub = parts[0].lower() if parts else "list"
        if sub == "list":
            plugs = agi.plugins.list_plugins()
            if not plugs:
                ui.render_response("No plugins installed.")
            else:
                lines = [
                    f"{p.manifest.name} ({p.manifest.version}) | {'enabled' if p.enabled else 'disabled'} | "
                    f"skills={[s.name for s in p.loaded_skills]}"
                    for p in plugs
                ]
                ui.render_response("\n".join(lines))
        elif sub == "install" and len(parts) >= 2:
            plug = agi.plugins.install_plugin(parts[1], name=parts[2] if len(parts) >= 3 else None)
            ui.render_response(
                f"Installed plugin '{plug.manifest.name}' with skills {[s.name for s in plug.loaded_skills]}."
            )
        elif sub == "enable" and len(parts) >= 2:
            plug = agi.plugins.enable_plugin(parts[1])
            ui.render_response(f"Enabled plugin '{plug.manifest.name}'.")
        elif sub == "disable" and len(parts) >= 2:
            plug = agi.plugins.disable_plugin(parts[1])
            ui.render_response(f"Disabled plugin '{plug.manifest.name}'.")
        elif sub == "rm" and len(parts) >= 2:
            agi.plugins.uninstall_plugin(parts[1])
            ui.render_response(f"Uninstalled plugin '{parts[1]}'.")
        else:
            ui.render_error("Usage: /plugin [list|install <url|owner/repo|path>|enable <name>|disable <name>|rm <name>]")
        return True
    if cmd_low == "/hub":
        parts = arg.split()
        sub = parts[0].lower() if parts else "search"
        if sub == "search":
            q = " ".join(parts[1:])
            hits = agi.plugins.hub.search(q)
            if not hits:
                ui.render_response("No matching public hub entries (add hub URLs to agi.plugins.hub.hub_urls or pass a direct URL / owner/repo).")
            else:
                lines = [f"[{h['kind']}] {h.get('name')} - {h.get('description', '')} ({h.get('url', '')})" for h in hits]
                ui.render_response("\n".join(lines))
        elif sub == "install" and len(parts) >= 2:
            src = parts[1]
            if src.lower().endswith(".md"):
                sks = agi.plugins.install_skill(src)
                ui.render_response(f"Installed public skill(s): {[s.name for s in sks]}.")
            else:
                plug = agi.plugins.install_plugin(src)
                ui.render_response(f"Installed public plugin '{plug.manifest.name}'.")
        else:
            ui.render_error("Usage: /hub [search <query>|install <url|owner/repo|name>]")
        return True
    if cmd_low == "/skill":
        parts = arg.split()
        sub = parts[0].lower() if parts else "list"
        if sub == "list":
            sks = agi.skill_manager.list()
            if not sks:
                ui.render_response("No skills registered.")
            else:
                lines = [f"{s.name} | {s.description} | tags={s.tags}" for s in sks]
                ui.render_response("\n".join(lines))
        elif sub == "show" and len(parts) >= 2:
            sk = agi.skill_manager.get(parts[1])
            ui.render_response(sk.to_prompt_block() if sk else f"Skill '{parts[1]}' not found.")
        elif sub == "create" and len(parts) >= 3:
            sname = parts[1]
            rest = " ".join(parts[2:])
            desc, _, inst = rest.partition("::")
            sk = agi.skill_manager.create(sname, desc.strip(), inst.strip() or desc.strip())
            ui.render_response(f"Created skill '{sk.name}' at {sk.path}.")
        elif sub == "update" and len(parts) >= 3:
            sname = parts[1]
            inst = " ".join(parts[2:])
            sk = agi.skill_manager.update(sname, instructions=inst)
            ui.render_response(f"Updated skill '{sk.name}'.")
        elif sub == "rm" and len(parts) >= 2:
            ok = agi.skill_manager.remove(parts[1])
            ui.render_response(f"Removed skill '{parts[1]}': {ok}.")
        elif sub == "fetch" and len(parts) >= 2:
            sks = agi.skill_manager.fetch(parts[1], name=parts[2] if len(parts) >= 3 else None)
            ui.render_response(f"Fetched skill(s): {[s.name for s in sks]}.")
        else:
            ui.render_error("Usage: /skill [list|show <name>|create <name> <desc> :: <inst>|update <name> <inst>|rm <name>|fetch <url|owner/repo>]")
        return True
    if cmd_low in ("/suggestion", "/suggestions", "/suggest"):
        low_arg = arg.lower()
        if low_arg == "on":
            ui.auto_suggest = True
            ui.render_response("Auto next-step suggestions enabled.")
            return True
        if low_arg == "off":
            ui.auto_suggest = False
            ui.render_response("Auto next-step suggestions disabled.")
            return True
        if arg.isdigit():
            return _run_suggestion_index(agi, arg, ui)
        ui.render_suggestions(_generate_suggestions(agi, topic=arg))
        return True
    if cmd_low == "/help":
        base = agi.chat("/help").text
        extra = (
            "\n  /tools            - List all registered agent tools\n"
            "  /learn <text|file>- Ingest knowledge into shared RAG\n"
            "  /graph <goal>     - Run Artex GraphMap plan & execute\n"
            "  /cron <subcmd>    - Manage cron jobs & background tasks\n"
            "  /plugin <subcmd>  - Manage Antigravity/Claude plugins\n"
            "  /skill <subcmd>   - Create, update, fetch & remove skills\n"
            "  /hub <subcmd>     - Search & install public skills/plugins (no login)\n"
            "  /sessions         - List saved chat sessions\n"
            "  /save [id]        - Save current chat session\n"
            "  /resume <id>      - Resume a saved chat session\n"
            "  /stream <prompt>  - Stream response tokens live\n"
            "  /suggestion [n|on|off] - Next-step suggestions (n+n) & /1../3 quick run\n"
            "  /goal <objective> - Autonomous multi-step goal execution\n"
            "  /teamwork <goal>  - Run planner/executor/verifier AgentTeam\n"
            "  /grill-me <topic> - Clarifying interview to align on requirements\n"
            "  /artifact <subcmd>- List, show, or save Markdown artifacts\n"
            "  /steps            - Show current task step checklist\n"
            "  /compact          - Summarize memory to free context window\n"
            "  /model [id]       - Show or switch active model\n"
            "  /status           - Show workspace, model, tools & session info\n"
            "  /diff             - Show workspace git status & diff summary\n"
            "  /policy [mode tool] - View or set tool permissions (allow|ask|deny)\n"
            "  /expand (Ctrl+O)  - Toggle expanded tool call outputs\n"
            "  /queue [clear]    - View or clear queued messages\n"
            "  /steer <msg>      - Send live steering input to running agent (or !<msg>)\n"
            "  /keys             - Show all keyboard shortcuts\n"
            "  /exit             - Quit terminal UI"
        )
        ui.render_response(base + extra)
        return True
    return False


_CLI_COMMANDS = [
    "/help", "/tools", "/keys", "/expand", "/queue", "/steer", "/status", "/context", "/model", "/compact",
    "/goal", "/teamwork", "/grill-me", "/artifact", "/steps", "/diff", "/policy",
    "/learn", "/graph", "/cron", "/plugin", "/skill", "/hub",
    "/sessions", "/save", "/resume", "/stream", "/suggestion", "/suggest",
    "/plan", "/rag", "/kg", "/skills", "/distill", "/stats", "/sys", "/clear", "/exit",
]

_CLI_SUBCOMMANDS: dict[str, list[str]] = {
    "/skill": ["list", "show", "create", "update", "rm", "fetch"],
    "/plugin": ["list", "install", "enable", "disable", "rm"],
    "/hub": ["search", "install"],
    "/cron": ["list", "tasks", "add", "run", "kill", "pause", "resume", "rm"],
    "/artifact": ["list", "show", "save"],
    "/suggestion": ["on", "off", "1", "2", "3"],
    "/suggest": ["on", "off", "1", "2", "3"],
    "/policy": ["allow", "ask", "deny"],
    "/queue": ["clear"],
}


def _complete_workspace_paths(text: str, workspace: Path) -> list[str]:
    try:
        prefix_at = "@" if text.startswith("@") else ""
        clean = text[1:] if prefix_at else text
        if clean.startswith("~/"):
            home = Path.home()
            rest = clean[2:]
            if "/" in rest:
                parent_str, _, partial = rest.rpartition("/")
                search_dir = (home / parent_str).resolve()
                dir_prefix = "~/" + parent_str + "/"
            else:
                search_dir = home
                partial = rest
                dir_prefix = "~/"
        elif "/" in clean:
            parent_str, _, partial = clean.rpartition("/")
            if clean.startswith("/"):
                search_dir = Path(parent_str or "/").resolve()
                dir_prefix = (parent_str or "") + "/"
            else:
                search_dir = (workspace / parent_str).resolve()
                dir_prefix = parent_str + "/"
        else:
            search_dir = workspace.resolve()
            partial = clean
            dir_prefix = ""

        if not search_dir.is_dir():
            return []

        matches: list[str] = []
        if partial in (".", ".."):
            matches.append(f"{prefix_at}{dir_prefix}../")
            if partial == ".":
                matches.append(f"{prefix_at}{dir_prefix}./")

        for entry in sorted(search_dir.iterdir(), key=lambda p: p.name):
            if entry.name.startswith(".") and not partial.startswith("."):
                continue
            if entry.name.startswith(partial):
                suffix = "/" if entry.is_dir() else ""
                matches.append(f"{prefix_at}{dir_prefix}{entry.name}{suffix}")
        return matches[:50]
    except Exception:
        return []


_GNU_READLINE_BINDINGS = (
    "set editing-mode emacs",
    "set show-all-if-ambiguous on",
    "set completion-ignore-case on",
    "tab: complete",
    r'"\e[A": previous-history',
    r'"\e[B": next-history',
    r'"\eOA": previous-history',
    r'"\eOB": next-history',
    r'"\e[C": forward-char',
    r'"\e[D": backward-char',
    r'"\eOC": forward-char',
    r'"\eOD": backward-char',
    r'"\e[H": beginning-of-line',
    r'"\e[F": end-of-line',
    r'"\eOH": beginning-of-line',
    r'"\eOF": end-of-line',
    r'"\e[1~": beginning-of-line',
    r'"\e[4~": end-of-line',
    r'"\e[3~": delete-char',
    r'"\e[1;5C": forward-word',
    r'"\e[1;5D": backward-word',
    r'"\e[5C": forward-word',
    r'"\e[5D": backward-word',
    r'"\C-l": clear-screen',
    r'"\C-r": reverse-search-history',
    r'"\C-w": unix-word-rubout',
    r'"\C-u": unix-line-discard',
    r'"\C-k": kill-line',
    r'"\C-y": yank',
    r'"\C-o": "\C-u/expand\n"',
    r'"\C-g": "\C-u/suggestion\n"',
    r'"\C-t": "\C-u/status\n"',
)


def _get_live_suggestions(buf: str, cursor: int, workspace: Path) -> tuple[int, int, list[str]]:
    """Return (tok_start, tok_end, suggestions) for live @file or /command popups."""
    left = buf[:cursor]
    ws_idx = max(left.rfind(" "), left.rfind("\t"), left.rfind("\n"))
    tok_start = ws_idx + 1
    tok_end = cursor
    token = left[tok_start:tok_end]
    before = left[:tok_start].strip()

    if token.startswith("@"):
        return tok_start, tok_end, _complete_workspace_paths(token, workspace)[:8]
    if not before and token.startswith("/"):
        return tok_start, tok_end, [c for c in _CLI_COMMANDS if c.startswith(token)][:8]
    if before:
        parts = before.split()
        if len(parts) == 1 and parts[0].lower() in _CLI_SUBCOMMANDS:
            subs = _CLI_SUBCOMMANDS[parts[0].lower()]
            return tok_start, tok_end, [s for s in subs if s.startswith(token)][:8]
    return 0, 0, []


class _InteractiveLineEditor:
    """Pure-stdlib raw-TTY line editor with live @file and /command popup suggestions."""

    def __init__(
        self,
        *,
        out: IO[str],
        workspace: Path,
        history_path: Path | None = None,
        color: bool = True,
    ) -> None:
        self.out = out
        self.workspace = workspace.resolve()
        self.history_path = history_path
        self.color = color
        self.history: list[str] = []
        self._kill_buf = ""
        self._lock = threading.RLock()
        self._active_render: tuple[str, str, str, int, list[str], int] | None = None
        self._prev_cursor_row = 0
        self._load_history()

    def _load_history(self) -> None:
        if self.history_path is not None and self.history_path.is_file():
            try:
                lines = self.history_path.read_text(encoding="utf-8", errors="replace").splitlines()
                self.history = [ln for ln in lines if ln.strip()][-1000:]
            except Exception:
                pass

    def save_history(self) -> None:
        if self.history_path is None:
            return
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            self.history_path.write_text("\n".join(self.history[-1000:]) + "\n", encoding="utf-8")
        except Exception:
            pass

    def _read_key(self, fd: int) -> str:
        import os
        import select

        b = os.read(fd, 1)
        if not b:
            return ""
        if b == b"\x1b":
            r, _, _ = select.select([fd], [], [], 0.04)
            if not r:
                return "\x1b"
            seq = bytearray(b)
            while True:
                r2, _, _ = select.select([fd], [], [], 0.01)
                if not r2:
                    break
                nxt = os.read(fd, 1)
                if not nxt:
                    break
                seq.extend(nxt)
                if len(seq) >= 2 and (64 <= nxt[0] <= 126) and not (len(seq) == 2 and nxt[0] in (ord("["), ord("O"))):
                    break
                if len(seq) > 12:
                    break
            return seq.decode("utf-8", errors="replace")
        # Decode multi-byte UTF-8 character
        first = b[0]
        need = 0
        if (first & 0b11100000) == 0b11000000:
            need = 1
        elif (first & 0b11110000) == 0b11100000:
            need = 2
        elif (first & 0b11111000) == 0b11110000:
            need = 3
        if need:
            buf = bytearray(b)
            for _ in range(need):
                buf.extend(os.read(fd, 1))
            return buf.decode("utf-8", errors="replace")
        return b.decode("utf-8", errors="replace")

    @staticmethod
    def _row_col(prompt_len: int, text: str, pos: int, cols: int) -> tuple[int, int]:
        """Compute 0-based (row, col) of character index `pos` with terminal wrapping."""
        width = max(1, cols)
        row = 0
        col = prompt_len
        while col >= width:
            row += 1
            col -= width
        for ch in text[:pos]:
            if ch == "\n":
                row += 1
                col = 0
            else:
                col += 1
                if col >= width:
                    row += 1
                    col = 0
        return row, col

    def _move_to_origin_and_clear(self) -> None:
        if self._prev_cursor_row > 0:
            self.out.write(f"\033[{self._prev_cursor_row}A")
            self._prev_cursor_row = 0
        self.out.write("\r\033[J")

    def _render(
        self,
        prompt_plain: str,
        prompt_styled: str,
        buf: str,
        cursor: int,
        suggestions: list[str],
        sel_idx: int,
    ) -> None:
        with self._lock:
            self._active_render = (prompt_plain, prompt_styled, buf, cursor, suggestions, sel_idx)
            cols = max(20, shutil.get_terminal_size((80, 24)).columns)
            self._move_to_origin_and_clear()
            display_buf = buf.replace("\n", "\r\n")
            self.out.write(f"{prompt_styled}{display_buf}")
            end_row, end_col = self._row_col(len(prompt_plain), buf, len(buf), cols)
            # If the last character landed exactly on the right edge, keep cursor on end_row
            if end_col == 0 and end_row > 0 and (not buf or buf[-1] != "\n"):
                self.out.write(" \b")
            if suggestions:
                for i, item in enumerate(suggestions):
                    if i == sel_idx:
                        marker = f"\033[36;1m› {item}\033[0m" if self.color else f"> {item}"
                    else:
                        marker = f"\033[2m  {item}\033[0m" if self.color else f"  {item}"
                    self.out.write(f"\r\n  {marker[: max(10, cols - 3)]}")
                self.out.write(f"\033[{len(suggestions)}A")
            cur_row, cur_col = self._row_col(len(prompt_plain), buf, cursor, cols)
            up_rows = end_row - cur_row
            if up_rows > 0:
                self.out.write(f"\033[{up_rows}A")
            self.out.write("\r" + (f"\033[{cur_col}C" if cur_col > 0 else ""))
            self._prev_cursor_row = cur_row
            self.out.flush()

    def clear_active_line(self) -> None:
        with self._lock:
            if self._active_render is not None:
                self._move_to_origin_and_clear()
                self.out.flush()

    def redraw_active_line(self) -> None:
        with self._lock:
            if self._active_render is not None:
                self._render(*self._active_render)

    def read_line(self, prompt_plain: str = "> ", prompt_styled: str | None = None) -> str:
        import termios
        import tty

        p_styled = prompt_styled if prompt_styled is not None else prompt_plain
        fd = sys.stdin.fileno()
        old_attrs = termios.tcgetattr(fd)
        buf = ""
        cursor = 0
        hist_idx = len(self.history)
        draft = ""
        sel_idx = 0
        dismissed_token: str | None = None

        try:
            tty.setraw(fd)
            raw_attrs = termios.tcgetattr(fd)
            raw_attrs[1] = old_attrs[1]  # keep OPOST/ONLCR so \n -> \r\n for background writes
            termios.tcsetattr(fd, termios.TCSANOW, raw_attrs)
            while True:
                t_start, t_end, suggestions = _get_live_suggestions(buf, cursor, self.workspace)
                cur_tok = buf[t_start:t_end] if suggestions else ""
                if dismissed_token is not None and cur_tok == dismissed_token:
                    suggestions = []
                else:
                    dismissed_token = None
                if sel_idx >= len(suggestions):
                    sel_idx = 0

                self._render(prompt_plain, p_styled, buf, cursor, suggestions, sel_idx)
                key = self._read_key(fd)
                if not key:
                    raise EOFError()

                if key in ("\r", "\n"):
                    with self._lock:
                        self._active_render = None
                        self._move_to_origin_and_clear()
                        self.out.write(p_styled + buf.replace("\n", "\r\n") + "\r\n")
                        self.out.flush()
                    if buf.strip() and (not self.history or self.history[-1] != buf):
                        self.history.append(buf)
                    return buf

                if key == "\x03":  # Ctrl+C
                    with self._lock:
                        self._active_render = None
                        self._move_to_origin_and_clear()
                        self.out.write(p_styled + buf.replace("\n", "\r\n") + "^C\r\n")
                        self.out.flush()
                    raise KeyboardInterrupt()

                if key == "\x04":  # Ctrl+D
                    if not buf:
                        with self._lock:
                            self._active_render = None
                            self._move_to_origin_and_clear()
                            self.out.write("\r\n")
                            self.out.flush()
                        raise EOFError()
                    continue

                if key == "\x0f":  # Ctrl+O
                    with self._lock:
                        self._active_render = None
                        self._move_to_origin_and_clear()
                        self.out.write("\r\n")
                        self.out.flush()
                    return "/expand"

                if key == "\x07":  # Ctrl+G
                    with self._lock:
                        self._active_render = None
                        self._move_to_origin_and_clear()
                        self.out.write("\r\n")
                        self.out.flush()
                    return "/suggestion"

                if key == "\x14":  # Ctrl+T
                    with self._lock:
                        self._active_render = None
                        self._move_to_origin_and_clear()
                        self.out.write("\r\n")
                        self.out.flush()
                    return "/status"

                if key == "\x0c":  # Ctrl+L
                    self.out.write("\033[2J\033[H")
                    self.out.flush()
                    continue

                if key == "\x1b":  # bare Esc
                    if suggestions:
                        dismissed_token = cur_tok
                    continue

                if key == "\t":  # Tab accepts highlighted suggestion
                    if suggestions:
                        chosen = suggestions[sel_idx]
                        suffix = "" if chosen.endswith("/") or (t_end < len(buf) and buf[t_end] == " ") else " "
                        buf = buf[:t_start] + chosen + suffix + buf[t_end:]
                        cursor = t_start + len(chosen) + len(suffix)
                        sel_idx = 0
                        dismissed_token = None
                    continue

                if key in ("\x1b[A", "\x1bOA"):  # Up
                    if suggestions:
                        sel_idx = (sel_idx - 1) % len(suggestions)
                    elif self.history and hist_idx > 0:
                        if hist_idx == len(self.history):
                            draft = buf
                        hist_idx -= 1
                        buf = self.history[hist_idx]
                        cursor = len(buf)
                    continue

                if key in ("\x1b[B", "\x1bOB"):  # Down
                    if suggestions:
                        sel_idx = (sel_idx + 1) % len(suggestions)
                    elif hist_idx < len(self.history):
                        hist_idx += 1
                        buf = draft if hist_idx == len(self.history) else self.history[hist_idx]
                        cursor = len(buf)
                    continue

                if key in ("\x1b[D", "\x1bOD"):  # Left
                    if cursor > 0:
                        cursor -= 1
                    continue

                if key in ("\x1b[C", "\x1bOC"):  # Right
                    if cursor < len(buf):
                        cursor += 1
                    continue

                if key in ("\x01", "\x1b[H", "\x1bOH", "\x1b[1~"):  # Home / Ctrl+A
                    cursor = 0
                    continue

                if key in ("\x05", "\x1b[F", "\x1bOF", "\x1b[4~"):  # End / Ctrl+E
                    cursor = len(buf)
                    continue

                if key in ("\x1b[1;5D", "\x1b[5D", "\x1bb"):  # Ctrl+Left / Alt+B
                    while cursor > 0 and buf[cursor - 1].isspace():
                        cursor -= 1
                    while cursor > 0 and not buf[cursor - 1].isspace():
                        cursor -= 1
                    continue

                if key in ("\x1b[1;5C", "\x1b[5C", "\x1bf"):  # Ctrl+Right / Alt+F
                    while cursor < len(buf) and not buf[cursor].isspace():
                        cursor += 1
                    while cursor < len(buf) and buf[cursor].isspace():
                        cursor += 1
                    continue

                if key in ("\x7f", "\x08"):  # Backspace
                    if cursor > 0:
                        buf = buf[: cursor - 1] + buf[cursor:]
                        cursor -= 1
                    continue

                if key == "\x1b[3~":  # Delete
                    if cursor < len(buf):
                        buf = buf[:cursor] + buf[cursor + 1 :]
                    continue

                if key == "\x17":  # Ctrl+W (kill prev word)
                    orig = cursor
                    while cursor > 0 and buf[cursor - 1].isspace():
                        cursor -= 1
                    while cursor > 0 and not buf[cursor - 1].isspace():
                        cursor -= 1
                    self._kill_buf = buf[cursor:orig]
                    buf = buf[:cursor] + buf[orig:]
                    continue

                if key == "\x15":  # Ctrl+U (clear to start)
                    self._kill_buf = buf[:cursor]
                    buf = buf[cursor:]
                    cursor = 0
                    continue

                if key == "\x0b":  # Ctrl+K (kill to end)
                    self._kill_buf = buf[cursor:]
                    buf = buf[:cursor]
                    continue

                if key == "\x19":  # Ctrl+Y (yank)
                    if self._kill_buf:
                        buf = buf[:cursor] + self._kill_buf + buf[cursor:]
                        cursor += len(self._kill_buf)
                    continue

                if len(key) >= 1 and key.isprintable():
                    buf = buf[:cursor] + key + buf[cursor:]
                    cursor += len(key)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)


def _setup_readline(
    inp: IO[str],
    *,
    workspace: Path | None = None,
    history_path: Path | None = None,
) -> Any:
    def _noop() -> None:
        return None

    if not (inp is sys.stdin and hasattr(inp, "isatty") and inp.isatty()):
        return _noop
    try:
        import readline

        ws = (workspace or Path.cwd()).resolve()

        def _completer(text: str, state: int) -> str | None:
            line = readline.get_line_buffer()
            begidx = readline.get_begidx()
            before = line[:begidx].lstrip()
            if text.startswith("@"):
                matches = _complete_workspace_paths(text, ws)
            elif not before:
                matches = [c for c in _CLI_COMMANDS if c.startswith(text)]
            else:
                parts = before.split()
                if len(parts) == 1 and parts[0].lower() in _CLI_SUBCOMMANDS:
                    matches = [s for s in _CLI_SUBCOMMANDS[parts[0].lower()] if s.startswith(text)]
                else:
                    matches = _complete_workspace_paths(text, ws)
            return matches[state] if state < len(matches) else None

        readline.set_completer_delims(" \t\n")
        readline.set_completer(_completer)
        if "libedit" in (readline.__doc__ or ""):
            readline.parse_and_bind("bind ^I rl_complete")
        else:
            for binding in _GNU_READLINE_BINDINGS:
                try:
                    readline.parse_and_bind(binding)
                except Exception:
                    pass

        if history_path is not None:
            readline.set_history_length(1000)
            if history_path.is_file():
                try:
                    readline.read_history_file(str(history_path))
                except Exception:
                    pass

            def _save_history() -> None:
                try:
                    history_path.parent.mkdir(parents=True, exist_ok=True)
                    readline.write_history_file(str(history_path))
                except Exception:
                    pass

            return _save_history
        return _noop
    except Exception:
        return _noop


class _Spinner:
    """Lightweight TTY-only status indicator while waiting for Brain/tools."""

    def __init__(self, out: IO[str], *, enabled: bool, label: str = "thinking...") -> None:
        self._out = out
        self._enabled = enabled
        self._label = label
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._active = False

    def start(self) -> None:
        if not self._enabled or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        frames = "|/-\\"
        idx = 0
        while not self._stop.is_set():
            with self._lock:
                if self._stop.is_set():
                    break
                self._out.write(f"\r\033[2m{frames[idx % len(frames)]} {self._label} (Ctrl+C to stop)\033[0m")
                self._out.flush()
                self._active = True
            idx += 1
            self._stop.wait(0.12)

    def clear(self) -> None:
        if not self._enabled:
            return
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.3)
        self._thread = None
        with self._lock:
            if self._active:
                self._out.write("\r\033[K")
                self._out.flush()
                self._active = False


def run_repl(
    agi: AGIAgent,
    *,
    ui: TerminalUI | None = None,
    stdin: IO[str] | None = None,
) -> int:
    renderer = ui or TerminalUI()
    inp = stdin or sys.stdin
    use_readline = (inp is sys.stdin) and hasattr(inp, "isatty") and inp.isatty()
    history_path = (
        agi.hub.db_path.parent / "cli_history"
        if getattr(agi.hub, "db_path", None) is not None
        else Path.home() / ".agi" / "cli_history"
    )
    editor: _InteractiveLineEditor | None = None
    if use_readline:
        try:
            import termios  # noqa: F401

            editor = _InteractiveLineEditor(
                out=renderer.out,
                workspace=Path(agi.workspace),
                history_path=history_path,
                color=renderer.color,
            )
            save_history = editor.save_history
        except Exception:
            editor = None
            save_history = _setup_readline(
                inp,
                workspace=Path(agi.workspace),
                history_path=history_path,
            )
    else:
        save_history = _setup_readline(
            inp,
            workspace=Path(agi.workspace),
            history_path=history_path,
        )
    agi.on_steps = renderer.render_steps
    renderer.banner(agi)

    if editor is not None:
        renderer._editor = editor
        task_queue: queue.Queue[str] = queue.Queue()
        steer_queue: queue.Queue[str] = queue.Queue()
        busy_flag = threading.Event()
        cancel_event = threading.Event()
        stop_worker = threading.Event()

        def _exec_item(clean: str) -> None:
            if clean.startswith("/"):
                try:
                    if _handle_cli_command(agi, clean, renderer, inp=inp):
                        return
                except KeyboardInterrupt:
                    with renderer._coordinated_write():
                        renderer.out.write("\n" + renderer._c(_Ansi.YELLOW, "(Task stopped)") + "\n")
                        renderer.out.flush()
                    return
                except Exception as exc:
                    renderer.render_error(str(exc))
                    return

            t0 = time.perf_counter()
            renderer._last_steps.clear()
            cancel_event.clear()
            with renderer._coordinated_write():
                renderer.out.write(f"  {renderer._c(_Ansi.DIM, '● working... (type to queue, !<msg> to steer, Ctrl+C to stop)')}\n")
                renderer.out.flush()
            try:
                resolved_prompt, attached_images = _resolve_at_mentions(
                    clean,
                    Path(agi.workspace),
                    restrict_to_workspace=agi.policy.restrict_to_workspace,
                )
                res = agi.chat(
                    resolved_prompt,
                    images=attached_images or None,
                    on_step=renderer.on_step,
                    cancel_event=cancel_event,
                    steer_queue=steer_queue,
                )
                dt = (time.perf_counter() - t0) * 1000.0
                if cancel_event.is_set():
                    with renderer._coordinated_write():
                        renderer.out.write(f"  {renderer._c(_Ansi.YELLOW, '(Task stopped)')}\n")
                        renderer.out.flush()
                else:
                    renderer.render_response(res.text, elapsed_ms=dt, tool_calls=res.tool_calls_made)
                    if renderer.auto_suggest:
                        renderer.render_suggestions(_generate_suggestions(agi))
            except KeyboardInterrupt:
                with renderer._coordinated_write():
                    renderer.out.write("\n" + renderer._c(_Ansi.YELLOW, "(Task stopped)") + "\n")
                    renderer.out.flush()
            except Exception as exc:
                renderer.render_error(str(exc))

        def _worker_loop() -> None:
            while not stop_worker.is_set():
                try:
                    item = task_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item == "__AGI_EXIT__":
                    task_queue.task_done()
                    break
                busy_flag.set()
                try:
                    _exec_item(item)
                finally:
                    busy_flag.clear()
                    task_queue.task_done()

        worker = threading.Thread(target=_worker_loop, daemon=True, name="agi-repl-worker")
        worker.start()

        try:
            while True:
                try:
                    renderer.render_rule()
                    p_styled = renderer._c(_Ansi.BOLD + _Ansi.CYAN, "> ")
                    line = editor.read_line("> ", p_styled)
                    while line.endswith("\\"):
                        c_styled = renderer._c(_Ansi.DIM, "  ")
                        line = line[:-1] + "\n" + editor.read_line("  ", c_styled)
                except EOFError:
                    with renderer._coordinated_write():
                        renderer.out.write("\n")
                        renderer.out.flush()
                    break
                except KeyboardInterrupt:
                    if busy_flag.is_set():
                        cancel_event.set()
                        with renderer._coordinated_write():
                            renderer.out.write(f"  {renderer._c(_Ansi.YELLOW, '● Stopping current task...')}\n")
                            renderer.out.flush()
                    else:
                        with renderer._coordinated_write():
                            renderer.out.write(
                                f"  {renderer._c(_Ansi.DIM, '(Ctrl+D or /exit to quit)')}\n"
                            )
                            renderer.out.flush()
                    continue

                clean = line.strip()
                if not clean:
                    continue
                if clean.lower() in ("exit", "quit", "/exit", "/quit"):
                    break
                if clean.lower() == "/queue":
                    qsize = task_queue.qsize()
                    renderer.render_response(f"Queued messages: {qsize}")
                    continue
                if clean.lower() == "/queue clear":
                    cleared = 0
                    while True:
                        try:
                            task_queue.get_nowait()
                            task_queue.task_done()
                            cleared += 1
                        except queue.Empty:
                            break
                    renderer.render_response(f"Cleared {cleared} queued message(s).")
                    continue
                if clean.lower().startswith("/steer ") or (clean.startswith("!") and len(clean) > 1):
                    steer_msg = clean[7:].strip() if clean.lower().startswith("/steer ") else clean[1:].strip()
                    if busy_flag.is_set():
                        steer_queue.put(steer_msg)
                        with renderer._coordinated_write():
                            renderer.out.write(
                                f"  {renderer._c(_Ansi.MAGENTA, '↳')} {renderer._c(_Ansi.DIM, f'Sent to running agent: {steer_msg[:80]}')}\n"
                            )
                            renderer.out.flush()
                    else:
                        task_queue.put(steer_msg)
                    continue

                if busy_flag.is_set():
                    qnum = task_queue.qsize() + 1
                    with renderer._coordinated_write():
                        renderer.out.write(
                            f"  {renderer._c(_Ansi.CYAN, '⏳')} {renderer._c(_Ansi.DIM, f'Queued (#{qnum}): {clean[:80]}')}\n"
                        )
                        renderer.out.flush()
                task_queue.put(clean)
        finally:
            renderer._editor = None
            stop_worker.set()
            cancel_event.set()
            task_queue.put("__AGI_EXIT__")
            worker.join(timeout=1.0)
            save_history()
        return 0

    try:
        while True:
            try:
                if editor is not None:
                    renderer.render_rule()
                    p_styled = renderer._c(_Ansi.BOLD + _Ansi.CYAN, "> ")
                    line = editor.read_line("> ", p_styled)
                    while line.endswith("\\"):
                        c_styled = renderer._c(_Ansi.DIM, "  ")
                        line = line[:-1] + "\n" + editor.read_line("  ", c_styled)
                    renderer.render_rule()
                elif use_readline:
                    renderer.render_rule()
                    prompt_str = renderer._c(_Ansi.BOLD + _Ansi.CYAN, "> ", for_readline=True)
                    line = input(prompt_str)
                    while line.endswith("\\"):
                        cont_prompt = renderer._c(_Ansi.DIM, "  ", for_readline=True)
                        line = line[:-1] + "\n" + input(cont_prompt)
                    renderer.render_rule()
                else:
                    if hasattr(inp, "isatty") and inp.isatty():
                        renderer.out.write(renderer._c(_Ansi.BOLD + _Ansi.CYAN, "> "))
                        renderer.out.flush()
                    raw_line = inp.readline()
                    if not raw_line:
                        break
                    line = raw_line
            except EOFError:
                if use_readline:
                    renderer.out.write("\n")
                    renderer.out.flush()
                break
            except KeyboardInterrupt:
                if use_readline:
                    renderer.out.write(
                        "\n" + renderer._c(_Ansi.DIM, "(Interrupted — press Ctrl+D or type /exit to quit)") + "\n"
                    )
                    renderer.out.flush()
                    continue
                renderer.out.write("\n")
                break

            clean = line.strip()
            if not clean:
                continue
            if clean.lower() in ("exit", "quit", "/exit", "/quit"):
                break
            if clean.startswith("/"):
                try:
                    if _handle_cli_command(agi, clean, renderer, inp=inp):
                        continue
                except KeyboardInterrupt:
                    renderer.out.write("\n" + renderer._c(_Ansi.YELLOW, "(Task stopped)") + "\n")
                    renderer.out.flush()
                    continue
                except Exception as exc:
                    renderer.render_error(str(exc))
                    continue

            t0 = time.perf_counter()
            renderer._last_steps.clear()
            spinner = _Spinner(renderer.out, enabled=use_readline)

            def _on_step(step: AgentStep) -> None:
                spinner.clear()
                renderer.on_step(step)

            spinner.start()
            try:
                resolved_prompt, attached_images = _resolve_at_mentions(
                    clean,
                    Path(agi.workspace),
                    restrict_to_workspace=agi.policy.restrict_to_workspace,
                )
                res = agi.chat(
                    resolved_prompt,
                    images=attached_images or None,
                    on_step=_on_step,
                )
                spinner.clear()
                dt = (time.perf_counter() - t0) * 1000.0
                renderer.render_response(res.text, elapsed_ms=dt, tool_calls=res.tool_calls_made)
                if renderer.auto_suggest:
                    renderer.render_suggestions(_generate_suggestions(agi))
            except KeyboardInterrupt:
                spinner.clear()
                renderer.out.write("\n" + renderer._c(_Ansi.YELLOW, "(Task stopped)") + "\n")
                renderer.out.flush()
            except Exception as exc:
                spinner.clear()
                renderer.render_error(str(exc))
    finally:
        save_history()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agi",
        description="AIEcosystem AGI Terminal UI & CI CLI (Claude Code / OpenCode style)",
    )
    p.add_argument("-p", "--prompt", help="Run a single prompt in headless/CI mode and exit")
    p.add_argument("-i", "--interactive", action="store_true", help="Force interactive Terminal UI REPL")
    p.add_argument("--workspace", default=".", help="Workspace directory (default: .)")
    p.add_argument(
        "--lab-dir",
        default=str(Path.home() / ".agi"),
        help="Central AGI storage dir (default: ~/.agi)",
    )
    p.add_argument("--model", default=None, help="Override Brain model ID")
    p.add_argument("--sockfile", default=None, help="Custom Brain Unix socket path")
    p.add_argument(
        "--auto-start",
        dest="auto_start",
        action="store_true",
        default=True,
        help="Auto-start aieco-brain if not running (default: enabled)",
    )
    p.add_argument(
        "--no-auto-start",
        dest="auto_start",
        action="store_false",
        help="Do not auto-start aieco-brain if not running",
    )
    p.add_argument("--no-system-tools", action="store_true", help="Disable desktop/OS automation tools")
    p.add_argument("--no-coding-tools", action="store_true", help="Disable workspace file/shell tools")
    p.add_argument("--no-web-tools", action="store_true", help="Disable web_fetch and http_request tools")
    p.add_argument("--restrict-workspace", action="store_true", help="Restrict file tools inside --workspace")
    p.add_argument("--ask-tools", action="store_true", help="Prompt before executing shell/write/system tools")
    p.add_argument("--session", default=None, help="Resume or name a persistent session ID")
    p.add_argument("--image", action="append", default=None, help="Attach image path (repeatable)")
    p.add_argument("--container-image", default=None, help="Attach an isolated container sandbox image")
    p.add_argument("--json", action="store_true", help="Emit JSON output in headless/CI mode")
    p.add_argument("--plain", action="store_true", help="Disable ANSI colors")
    p.add_argument("--version", action="version", version="aiecosystem 0.1.1")
    return p


def main(
    argv: list[str] | None = None,
    *,
    brain: Any = None,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    resolved_brain = brain if brain is not None else Brain(
        sockfile=args.sockfile,
        auto_start=args.auto_start,
    )
    container: ContainerRuntime | None = None
    if args.container_image:
        container = ContainerRuntime(ContainerConfig(image=args.container_image))

    out_stream = stdout or sys.stdout
    in_stream = stdin or sys.stdin
    ui = TerminalUI(out=out_stream, plain=args.plain or args.json)

    policy = PermissionPolicy(workspace=Path(args.workspace).resolve(), restrict_to_workspace=args.restrict_workspace)
    if args.ask_tools:
        for gated in ("run_shell", "write_file", "edit_file", "kill_process", "mouse_click", "key_press", "type_text"):
            policy.set_rule(gated, "ask")
        policy.approval_fn = lambda name, targs: ui.confirm_tool(name, targs, in_stream, policy)

    sys_tk = SystemToolkit(workspace=args.workspace, restrict_to_workspace=args.restrict_workspace)
    agi = AGIAgent(
        resolved_brain,
        model=args.model,
        workspace=args.workspace,
        lab_dir=args.lab_dir,
        enable_coding_tools=not args.no_coding_tools,
        enable_system_tools=not args.no_system_tools,
        enable_web_tools=not args.no_web_tools,
        container=container,
        system_toolkit=sys_tk,
        policy=policy,
        session_id=args.session,
    )
    if args.session and args.session in agi.list_sessions():
        agi.load_session(args.session)

    try:
        prompt_text = args.prompt
        if prompt_text is None and not args.interactive and not (hasattr(in_stream, "isatty") and in_stream.isatty()):
            piped = in_stream.read().strip()
            if piped:
                prompt_text = piped

        if prompt_text is not None:
            t0 = time.perf_counter()
            resolved_prompt, at_images = _resolve_at_mentions(
                prompt_text,
                Path(agi.workspace),
                restrict_to_workspace=agi.policy.restrict_to_workspace,
            )
            cli_images = [Path(p) for p in (args.image or [])] + at_images
            res = agi.chat(
                resolved_prompt,
                images=cli_images or None,
                on_step=None if args.json else ui.on_step,
            )
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            if args.json:
                out_stream.write(
                    json.dumps(
                        {
                            "text": res.text,
                            "tool_calls_made": res.tool_calls_made,
                            "elapsed_ms": dt,
                            "steps": [
                                {"step": s.step, "tool_calls": len(s.tool_calls)}
                                for s in res.steps
                            ],
                        },
                        indent=2,
                    )
                    + "\n"
                )
            else:
                ui.render_response(res.text, elapsed_ms=dt, tool_calls=res.tool_calls_made)
            out_stream.flush()
            return 0

        return run_repl(agi, ui=ui, stdin=in_stream)
    finally:
        if container is not None:
            container.stop()
