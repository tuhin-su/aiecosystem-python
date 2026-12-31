"""Example 07: Core AGI Agent (Claude Code + Hermes style) & SystemToolkit OS Capabilities."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from _demo_backend import get_brain
from aiecosystem import AGI, SystemToolkit


def main() -> None:
    brain = get_brain(live="--live" in sys.argv)

    def demo_sys_runner(cmd: list[str], stdin_text: str | None, timeout: float) -> tuple[int, str, str]:
        name = Path(cmd[0]).name
        if name in ("grim", "scrot", "gnome-screenshot", "spectacle", "xfce4-screenshooter", "import", "screencapture"):
            Path(cmd[-1]).write_bytes(b"PNGDATA")
            return 0, "", ""
        if name == "xinput":
            return 0, "Virtual core keyboard\tid=3", ""
        return 0, "ok", ""

    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        ws.mkdir()
        lab_dir = Path(tmp) / "lab"

        sys_tk = SystemToolkit(workspace=ws, runner_fn=demo_sys_runner)
        sys_tk.write_file("app.py", "print('hello agi')\n")

        agi = AGI(brain, workspace=ws, lab_dir=lab_dir, system_toolkit=sys_tk)
        print("/sys:", agi.chat("/sys").text)
        print("/plan:", agi.chat("/plan Build a monitoring tool").text)
        print("read_file tool:", agi.chat('TOOL:read_file {"path": "app.py"}').text)
        print("screenshot tool:", agi.chat('TOOL:take_screenshot {"output_path": "shot.png"}').text)
        print("subagent tool:", agi.chat('TOOL:spawn_subagent {"role": "auditor", "task": "Check app.py"}').text)


if __name__ == "__main__":
    main()
