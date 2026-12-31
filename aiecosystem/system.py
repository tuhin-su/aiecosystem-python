"""Built-in OS & System Capabilities: screenshot, camera, notifications, mouse/keyboard, keystroke detection, clipboard & workspace tools."""

from __future__ import annotations

import difflib
import os
import re
import shutil
import signal
import socket
import subprocess
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .agent import Tool
from .types import AIEcosystemError, ImageResult


@dataclass
class SystemCommandResult:
    returncode: int
    stdout: str
    stderr: str
    command: list[str]


class SystemToolkit:
    """Pure-stdlib system & desktop automation toolkit for Agents (with injectable runner_fn for tests)."""

    def __init__(
        self,
        *,
        workspace: str | Path = ".",
        runner_fn: Callable[[list[str], str | None, float], tuple[int, str, str]] | None = None,
        allow_shell: bool = True,
        allow_input_control: bool = True,
        restrict_to_workspace: bool = False,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self._runner_fn = runner_fn
        self.allow_shell = allow_shell
        self.allow_input_control = allow_input_control
        self.restrict_to_workspace = restrict_to_workspace

    def _run(
        self,
        cmd: list[str],
        *,
        stdin_text: str | None = None,
        timeout: float = 15.0,
        cwd: Path | None = None,
    ) -> SystemCommandResult:
        if self._runner_fn is not None:
            rc, out, err = self._runner_fn(cmd, stdin_text, timeout)
            return SystemCommandResult(returncode=rc, stdout=out, stderr=err, command=cmd)
        proc = subprocess.run(
            cmd,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(cwd or self.workspace),
            check=False,
        )
        return SystemCommandResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            command=cmd,
        )

    def _which_any(self, *candidates: str) -> str | None:
        if self._runner_fn is not None:
            return candidates[0] if candidates else None
        for c in candidates:
            found = shutil.which(c)
            if found:
                return found
        return None

    # --- Desktop / Hardware Capabilities ---

    def system_info(self) -> dict[str, Any]:
        """Return OS, CPU, memory, disk usage, and display environment telemetry."""
        disk = shutil.disk_usage(self.workspace)
        mem_total_kb = 0
        mem_avail_kb = 0
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
        load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
        return {
            "platform": os.uname().sysname if hasattr(os, "uname") else os.name,
            "release": os.uname().release if hasattr(os, "uname") else "",
            "cpu_count": os.cpu_count() or 1,
            "load_avg": [round(x, 2) for x in load],
            "mem_total_mib": round(mem_total_kb / 1024, 1),
            "mem_available_mib": round(mem_avail_kb / 1024, 1),
            "disk_free_gib": round(disk.free / (1024**3), 2),
            "display": os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or "",
            "workspace": str(self.workspace),
        }

    def notify(self, title: str, message: str, *, urgency: str = "normal") -> dict[str, Any]:
        """Send a desktop notification via notify-send / osascript."""
        bin_path = self._which_any("notify-send", "osascript")
        if not bin_path:
            raise AIEcosystemError("No notification utility found (notify-send or osascript)")
        if bin_path.endswith("osascript"):
            script = f'display notification "{message}" with title "{title}"'
            res = self._run([bin_path, "-e", script])
        else:
            res = self._run([bin_path, "-u", urgency, title, message])
        if res.returncode != 0:
            raise AIEcosystemError(f"Notification failed: {res.stderr.strip()}")
        return {"status": "sent", "title": title, "message": message}

    def screenshot(
        self,
        output_path: str | Path = "data/screenshot.png",
        *,
        region: tuple[int, int, int, int] | None = None,
    ) -> ImageResult:
        """Capture a screenshot (full screen or (x, y, w, h) region) into RAM & disk."""
        target = Path(output_path)
        if not target.is_absolute():
            target = self.workspace / target
        target.parent.mkdir(parents=True, exist_ok=True)

        tool_bin = self._which_any(
            "grim", "scrot", "gnome-screenshot", "spectacle", "xfce4-screenshooter", "import", "screencapture"
        )
        if not tool_bin:
            raise AIEcosystemError(
                "No screenshot tool found (install grim, scrot, gnome-screenshot, spectacle, xfce4-screenshooter, imagemagick, or screencapture)"
            )
        name = Path(tool_bin).name
        if name == "grim":
            cmd = [tool_bin]
            if region is not None:
                x, y, w, h = region
                cmd.extend(["-g", f"{x},{y} {w}x{h}"])
            cmd.append(str(target))
        elif name == "scrot":
            cmd = [tool_bin, str(target)]
        elif name == "gnome-screenshot":
            cmd = [tool_bin, "-f", str(target)]
        elif name == "spectacle":
            cmd = [tool_bin, "-b", "-n", "-o", str(target)]
        elif name == "xfce4-screenshooter":
            cmd = [tool_bin, "-f", "-s", str(target)]
        elif name == "import":
            cmd = [tool_bin, "-window", "root", str(target)]
        else:
            cmd = [tool_bin, "-x", str(target)]

        res = self._run(cmd, timeout=15.0)
        if res.returncode != 0:
            raise AIEcosystemError(f"Screenshot failed ({name}): {res.stderr.strip()}")
        raw = target.read_bytes() if target.is_file() else b""
        return ImageResult(model="system_screenshot", output_path=target, bytes_data=raw)

    def camera_capture(
        self,
        output_path: str | Path = "data/camera.jpg",
        *,
        device: str = "/dev/video0",
    ) -> ImageResult:
        """Capture a single frame from a local webcam/camera via ffmpeg or fswebcam."""
        target = Path(output_path)
        if not target.is_absolute():
            target = self.workspace / target
        target.parent.mkdir(parents=True, exist_ok=True)

        tool_bin = self._which_any("ffmpeg", "fswebcam")
        if not tool_bin:
            raise AIEcosystemError("No camera capture tool found (install ffmpeg or fswebcam)")
        if Path(tool_bin).name == "ffmpeg":
            cmd = [tool_bin, "-y", "-f", "v4l2", "-i", device, "-frames:v", "1", str(target)]
        else:
            cmd = [tool_bin, "-d", device, "--no-banner", str(target)]
        res = self._run(cmd, timeout=15.0)
        if res.returncode != 0:
            raise AIEcosystemError(f"Camera capture failed: {res.stderr.strip()}")
        raw = target.read_bytes() if target.is_file() else b""
        return ImageResult(model="system_camera", output_path=target, bytes_data=raw)

    def mouse_move(self, x: int, y: int, *, relative: bool = False) -> dict[str, Any]:
        """Move the mouse cursor to (x, y) or by relative offset."""
        if not self.allow_input_control:
            raise AIEcosystemError("Input control is disabled on this SystemToolkit")
        tool_bin = self._which_any("xdotool", "ydotool")
        if not tool_bin:
            raise AIEcosystemError("No mouse control tool found (install xdotool or ydotool)")
        if Path(tool_bin).name == "xdotool":
            sub = "mousemove_relative" if relative else "mousemove"
            cmd = [tool_bin, sub, "--", str(int(x)), str(int(y))]
        else:
            cmd = [tool_bin, "mousemove", "-x", str(int(x)), "-y", str(int(y))]
            if not relative:
                cmd.insert(2, "--absolute")
        res = self._run(cmd)
        if res.returncode != 0:
            raise AIEcosystemError(f"mouse_move failed: {res.stderr.strip()}")
        return {"status": "moved", "x": int(x), "y": int(y), "relative": relative}

    def mouse_click(self, button: str = "left", *, x: int | None = None, y: int | None = None) -> dict[str, Any]:
        """Click mouse button ('left', 'middle', 'right') optionally after moving to (x, y)."""
        if not self.allow_input_control:
            raise AIEcosystemError("Input control is disabled on this SystemToolkit")
        if x is not None and y is not None:
            self.mouse_move(x, y)
        btn_map = {"left": "1", "middle": "2", "right": "3"}
        ydo_map = {"left": "0xC0", "middle": "0xC2", "right": "0xC1"}
        tool_bin = self._which_any("xdotool", "ydotool")
        if not tool_bin:
            raise AIEcosystemError("No mouse click tool found (install xdotool or ydotool)")
        if Path(tool_bin).name == "ydotool":
            cmd = [tool_bin, "click", ydo_map.get(button.lower(), "0xC0")]
        else:
            cmd = [tool_bin, "click", btn_map.get(button.lower(), "1")]
        res = self._run(cmd)
        if res.returncode != 0:
            raise AIEcosystemError(f"mouse_click failed: {res.stderr.strip()}")
        return {"status": "clicked", "button": button, "x": x, "y": y}

    def key_press(self, key: str) -> dict[str, Any]:
        """Press a key or key combination (e.g. 'Return', 'ctrl+c', 'alt+Tab')."""
        if not self.allow_input_control:
            raise AIEcosystemError("Input control is disabled on this SystemToolkit")
        tool_bin = self._which_any("xdotool", "wtype", "ydotool")
        if not tool_bin:
            raise AIEcosystemError("No keyboard tool found (install xdotool, wtype, or ydotool)")
        cmd = [tool_bin, "-k", key] if Path(tool_bin).name == "wtype" else [tool_bin, "key", key]
        res = self._run(cmd)
        if res.returncode != 0:
            raise AIEcosystemError(f"key_press failed: {res.stderr.strip()}")
        return {"status": "pressed", "key": key}

    def type_text(self, text: str) -> dict[str, Any]:
        """Type a string via xdotool / wtype."""
        if not self.allow_input_control:
            raise AIEcosystemError("Input control is disabled on this SystemToolkit")
        tool_bin = self._which_any("xdotool", "wtype")
        if not tool_bin:
            raise AIEcosystemError("No typing tool found (install xdotool or wtype)")
        cmd = [tool_bin, "type", "--", text] if Path(tool_bin).name == "xdotool" else [tool_bin, text]
        res = self._run(cmd)
        if res.returncode != 0:
            raise AIEcosystemError(f"type_text failed: {res.stderr.strip()}")
        return {"status": "typed", "length": len(text)}

    def keystroke_detect(self, *, duration_sec: float = 2.0, max_events: int = 32) -> dict[str, Any]:
        """Detect input devices and capture recent keyboard activity (via xinput / libinput / /proc/bus/input/devices)."""
        devices: list[str] = []
        proc_dev = Path("/proc/bus/input/devices")
        if proc_dev.is_file():
            for line in proc_dev.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("N: Name="):
                    devices.append(line.split("=", 1)[1].strip().strip('"'))

        events: list[str] = []
        xinput_bin = self._which_any("xinput", "libinput")
        if xinput_bin and Path(xinput_bin).name == "xinput":
            res = self._run([xinput_bin, "list", "--short"], timeout=max(2.0, float(duration_sec)))
            if res.returncode == 0 and res.stdout.strip():
                events = res.stdout.strip().splitlines()[:max_events]
        return {
            "input_devices": devices[:max_events],
            "events": events,
            "duration_sec": float(duration_sec),
        }

    def clipboard_get(self) -> str:
        """Read current clipboard text."""
        tool_bin = self._which_any("wl-paste", "xclip", "xsel", "pbpaste")
        if not tool_bin:
            raise AIEcosystemError("No clipboard reader found (wl-paste, xclip, xsel, pbpaste)")
        name = Path(tool_bin).name
        cmd = [tool_bin, "-o", "-selection", "clipboard"] if name == "xclip" else (
            [tool_bin, "-ob"] if name == "xsel" else [tool_bin]
        )
        res = self._run(cmd)
        if res.returncode != 0:
            raise AIEcosystemError(f"clipboard_get failed: {res.stderr.strip()}")
        return res.stdout

    def clipboard_set(self, text: str) -> dict[str, Any]:
        """Copy text to the system clipboard."""
        tool_bin = self._which_any("wl-copy", "xclip", "xsel", "pbcopy")
        if not tool_bin:
            raise AIEcosystemError("No clipboard writer found (wl-copy, xclip, xsel, pbcopy)")
        name = Path(tool_bin).name
        cmd = [tool_bin, "-i", "-selection", "clipboard"] if name == "xclip" else (
            [tool_bin, "-ib"] if name == "xsel" else [tool_bin]
        )
        res = self._run(cmd, stdin_text=text)
        if res.returncode != 0:
            raise AIEcosystemError(f"clipboard_set failed: {res.stderr.strip()}")
        return {"status": "copied", "length": len(text)}

    # --- Audio, Process, Window, Display & Network OS Handles ---

    def audio_record(
        self,
        output_path: str | Path = "data/audio.wav",
        *,
        duration_sec: float = 5.0,
    ) -> Path:
        """Record microphone audio to a WAV file via arecord, parecord, or ffmpeg."""
        target = self._safe_path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tool_bin = self._which_any("arecord", "parecord", "ffmpeg")
        if not tool_bin:
            raise AIEcosystemError("No audio recorder found (install arecord, parecord, or ffmpeg)")
        name = Path(tool_bin).name
        dur = str(max(1, int(round(duration_sec))))
        if name == "arecord":
            cmd = [tool_bin, "-d", dur, "-f", "cd", str(target)]
        elif name == "parecord":
            cmd = ["timeout", dur, tool_bin, str(target)]
        else:
            cmd = [tool_bin, "-y", "-f", "alsa", "-i", "default", "-t", dur, str(target)]
        res = self._run(cmd, timeout=float(duration_sec) + 10.0)
        if res.returncode not in (0, 124):
            raise AIEcosystemError(f"audio_record failed: {res.stderr.strip()}")
        return target

    def play_audio(self, path: str | Path) -> dict[str, Any]:
        """Play an audio file via aplay, paplay, ffplay, or afplay."""
        src = self._safe_path(path)
        tool_bin = self._which_any("aplay", "paplay", "ffplay", "afplay")
        if not tool_bin:
            raise AIEcosystemError("No audio player found (install aplay, paplay, ffplay, or afplay)")
        name = Path(tool_bin).name
        cmd = [tool_bin, "-nodisp", "-autoexit", str(src)] if name == "ffplay" else [tool_bin, str(src)]
        res = self._run(cmd, timeout=60.0)
        if res.returncode != 0:
            raise AIEcosystemError(f"play_audio failed: {res.stderr.strip()}")
        return {"status": "played", "path": str(src)}

    def speak(self, text: str) -> dict[str, Any]:
        """Speak text aloud via local TTS (espeak-ng, espeak, spd-say, or macOS say)."""
        tool_bin = self._which_any("espeak-ng", "espeak", "spd-say", "say")
        if not tool_bin:
            raise AIEcosystemError("No local TTS engine found (install espeak-ng, espeak, spd-say, or say)")
        res = self._run([tool_bin, text], timeout=30.0)
        if res.returncode != 0:
            raise AIEcosystemError(f"speak failed: {res.stderr.strip()}")
        return {"status": "spoken", "length": len(text)}

    def list_processes(self, *, filter_name: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        """List running OS processes sorted by CPU usage."""
        res = self._run(["ps", "-eo", "pid,ppid,comm,%cpu,%mem", "--sort=-%cpu"])
        if res.returncode != 0:
            raise AIEcosystemError(f"list_processes failed: {res.stderr.strip()}")
        rows: list[dict[str, Any]] = []
        q = (filter_name or "").strip().lower()
        for line in res.stdout.splitlines()[1:]:
            parts = line.split(None, 4)
            if len(parts) < 5:
                continue
            comm = parts[2]
            if q and q not in comm.lower():
                continue
            rows.append(
                {
                    "pid": int(parts[0]),
                    "ppid": int(parts[1]),
                    "command": comm,
                    "cpu": parts[3],
                    "mem": parts[4],
                }
            )
            if len(rows) >= limit:
                break
        return rows

    def kill_process(self, pid: int, *, sig: str = "TERM") -> dict[str, Any]:
        """Send a signal (default SIGTERM) to a process by PID."""
        if not self.allow_shell:
            raise AIEcosystemError("Process control is disabled on this SystemToolkit")
        sig_name = sig.upper()
        if not sig_name.startswith("SIG"):
            sig_name = f"SIG{sig_name}"
        signum = getattr(signal, sig_name, None)
        if signum is None:
            raise AIEcosystemError(f"Unknown signal: {sig}")
        os.kill(int(pid), signum)
        return {"status": "signaled", "pid": int(pid), "signal": sig_name}

    def active_window(self) -> str:
        """Return the title of the currently focused desktop window."""
        tool_bin = self._which_any("xdotool", "swaymsg")
        if not tool_bin:
            raise AIEcosystemError("No active_window tool found (install xdotool or swaymsg)")
        if Path(tool_bin).name == "xdotool":
            res = self._run([tool_bin, "getactivewindow", "getwindowname"])
        else:
            res = self._run([tool_bin, "-t", "get_tree"])
        if res.returncode != 0:
            raise AIEcosystemError(f"active_window failed: {res.stderr.strip()}")
        return res.stdout.strip()

    def list_windows(self) -> list[str]:
        """List open desktop windows via wmctrl or xdotool."""
        tool_bin = self._which_any("wmctrl", "xdotool")
        if not tool_bin:
            raise AIEcosystemError("No window listing tool found (install wmctrl or xdotool)")
        cmd = [tool_bin, "-l"] if Path(tool_bin).name == "wmctrl" else [tool_bin, "search", "--onlyvisible", "--name", "."]
        res = self._run(cmd)
        if res.returncode != 0:
            raise AIEcosystemError(f"list_windows failed: {res.stderr.strip()}")
        return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]

    def screen_resolution(self) -> str:
        """Inspect connected display resolutions via xrandr or wlr-randr."""
        tool_bin = self._which_any("xrandr", "wlr-randr")
        if not tool_bin:
            raise AIEcosystemError("No display query tool found (install xrandr or wlr-randr)")
        cmd = [tool_bin, "--current"] if Path(tool_bin).name == "xrandr" else [tool_bin]
        res = self._run(cmd)
        if res.returncode != 0:
            raise AIEcosystemError(f"screen_resolution failed: {res.stderr.strip()}")
        return res.stdout.strip()

    def network_info(self) -> dict[str, Any]:
        """Return hostname, local IP, and listening TCP/UDP sockets if available."""
        hostname = socket.gethostname()
        try:
            local_ip = socket.gethostbyname(hostname)
        except OSError:
            local_ip = "127.0.0.1"
        ss_bin = self._which_any("ss", "netstat")
        sockets: list[str] = []
        if ss_bin:
            res = self._run([ss_bin, "-tuln"])
            if res.returncode == 0:
                sockets = res.stdout.strip().splitlines()[:30]
        return {"hostname": hostname, "local_ip": local_ip, "listening": sockets}

    def open_url(self, target: str) -> dict[str, Any]:
        """Open a URL or file with the default OS handler (xdg-open / open / webbrowser)."""
        tool_bin = self._which_any("xdg-open", "open")
        if tool_bin:
            res = self._run([tool_bin, target])
            if res.returncode != 0:
                raise AIEcosystemError(f"open_url failed: {res.stderr.strip()}")
        else:
            webbrowser.open(target)
        return {"status": "opened", "target": target}

    def which(self, binary: str) -> str | None:
        """Locate an OS executable on PATH."""
        return shutil.which(binary)

    def env_get(self, name: str, default: str | None = None) -> str | None:
        """Read an environment variable."""
        return os.environ.get(name, default)

    # --- Workspace Coding Tools (Claude Code / Hermes style) ---

    def _safe_path(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        target = p if p.is_absolute() else (self.workspace / p)
        resolved = target.resolve()
        if self.restrict_to_workspace:
            try:
                resolved.relative_to(self.workspace)
            except ValueError as exc:
                raise AIEcosystemError(
                    f"Path '{resolved}' is outside restricted workspace '{self.workspace}'"
                ) from exc
        return resolved

    def read_file(self, path: str, *, start_line: int = 1, end_line: int = 200) -> str:
        p = self._safe_path(path)
        if not p.is_file():
            raise AIEcosystemError(f"File not found: {p}")
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, int(start_line))
        e = min(len(lines), int(end_line))
        return "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        p = self._safe_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return {"status": "written", "path": str(p), "bytes": len(content.encode("utf-8"))}

    def edit_file(self, path: str, target: str, replacement: str) -> dict[str, Any]:
        p = self._safe_path(path)
        if not p.is_file():
            raise AIEcosystemError(f"File not found: {p}")
        text = p.read_text(encoding="utf-8")
        if target not in text:
            raise AIEcosystemError(f"Target text not found in {p}")
        updated = text.replace(target, replacement, 1)
        p.write_text(updated, encoding="utf-8")
        diff_lines = list(
            difflib.unified_diff(
                text.splitlines(),
                updated.splitlines(),
                fromfile=f"a/{p.name}",
                tofile=f"b/{p.name}",
                lineterm="",
            )
        )
        return {"status": "edited", "path": str(p), "diff": "\n".join(diff_lines)}

    def list_dir(self, path: str = ".") -> list[str]:
        p = self._safe_path(path)
        if not p.is_dir():
            raise AIEcosystemError(f"Directory not found: {p}")
        return sorted(child.name + ("/" if child.is_dir() else "") for child in p.iterdir())

    def search_code(self, pattern: str, *, path: str = ".", max_results: int = 40) -> list[dict[str, Any]]:
        root = self._safe_path(path)
        rx = re.compile(pattern)
        matches: list[dict[str, Any]] = []
        skip_dirs = {"__pycache__", "node_modules", "target", "venv", ".venv", "dist", "build"}

        if root.is_file():
            files_iter: list[Path] = [root]
        else:
            files_iter = []
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(
                    d for d in dirnames if not d.startswith(".") and d not in skip_dirs
                )
                for fname in sorted(filenames):
                    if not fname.startswith("."):
                        files_iter.append(Path(dirpath) / fname)

        for fpath in files_iter:
            try:
                if not fpath.is_file() or fpath.stat().st_size > 1_000_000:
                    continue
                for lineno, line in enumerate(fpath.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                    if rx.search(line):
                        matches.append({"file": str(fpath), "line": lineno, "text": line.strip()[:200]})
                        if len(matches) >= max_results:
                            return matches
            except Exception:
                continue
        return matches

    def run_shell(self, command: str, *, timeout: float = 30.0) -> dict[str, Any]:
        if not self.allow_shell:
            raise AIEcosystemError("Shell execution is disabled on this SystemToolkit")
        res = self._run(["bash", "-lc", command], timeout=float(timeout))
        return {
            "returncode": res.returncode,
            "stdout": res.stdout,
            "stderr": res.stderr,
        }

    # --- Tool Export ---

    def coding_tools(self) -> list[Tool]:
        """Return workspace coding tools (read_file, write_file, edit_file, list_dir, search_code, run_shell)."""
        return [
            Tool(
                name="read_file",
                description="Read lines from a file in the workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
                fn=lambda path, start_line=1, end_line=200: self.read_file(
                    path, start_line=start_line, end_line=end_line
                ),
            ),
            Tool(
                name="write_file",
                description="Create or overwrite a file in the workspace.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
                fn=self.write_file,
            ),
            Tool(
                name="edit_file",
                description="Replace an exact target snippet in an existing file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "target": {"type": "string"},
                        "replacement": {"type": "string"},
                    },
                    "required": ["path", "target", "replacement"],
                },
                fn=self.edit_file,
            ),
            Tool(
                name="list_dir",
                description="List files and subdirectories in a directory.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": [],
                },
                fn=self.list_dir,
            ),
            Tool(
                name="search_code",
                description="Search files in the workspace matching a regex pattern.",
                parameters={
                    "type": "object",
                    "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                    "required": ["pattern"],
                },
                fn=lambda pattern, path=".": self.search_code(pattern, path=path),
            ),
            Tool(
                name="run_shell",
                description="Run a bash command in the workspace.",
                parameters={
                    "type": "object",
                    "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}},
                    "required": ["command"],
                },
                fn=lambda command, timeout=30.0: self.run_shell(command, timeout=timeout),
            ),
        ]

    def system_tools(self) -> list[Tool]:
        """Return OS/desktop tools (system_info, notify, screenshot, camera_capture, mouse_move, mouse_click, key_press, type_text, keystroke_detect, clipboard)."""
        return [
            Tool(
                name="system_info",
                description="Inspect OS, CPU, memory, disk space, and display environment.",
                parameters={"type": "object", "properties": {}, "required": []},
                fn=self.system_info,
            ),
            Tool(
                name="notify",
                description="Send a desktop notification.",
                parameters={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "message": {"type": "string"},
                        "urgency": {"type": "string"},
                    },
                    "required": ["title", "message"],
                },
                fn=lambda title, message, urgency="normal": self.notify(title, message, urgency=urgency),
            ),
            Tool(
                name="take_screenshot",
                description="Capture a screenshot to output_path and return metadata.",
                parameters={
                    "type": "object",
                    "properties": {"output_path": {"type": "string"}},
                    "required": [],
                },
                fn=lambda output_path="data/screenshot.png": {
                    "path": str(self.screenshot(output_path).output_path)
                },
            ),
            Tool(
                name="camera_capture",
                description="Capture a camera frame to output_path.",
                parameters={
                    "type": "object",
                    "properties": {"output_path": {"type": "string"}, "device": {"type": "string"}},
                    "required": [],
                },
                fn=lambda output_path="data/camera.jpg", device="/dev/video0": {
                    "path": str(self.camera_capture(output_path, device=device).output_path)
                },
            ),
            Tool(
                name="mouse_move",
                description="Move the mouse cursor to (x, y).",
                parameters={
                    "type": "object",
                    "properties": {
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                        "relative": {"type": "boolean"},
                    },
                    "required": ["x", "y"],
                },
                fn=lambda x, y, relative=False: self.mouse_move(x, y, relative=relative),
            ),
            Tool(
                name="mouse_click",
                description="Click a mouse button ('left', 'middle', 'right') optionally at (x, y).",
                parameters={
                    "type": "object",
                    "properties": {
                        "button": {"type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": [],
                },
                fn=lambda button="left", x=None, y=None: self.mouse_click(button, x=x, y=y),
            ),
            Tool(
                name="key_press",
                description="Press a keyboard key or shortcut (e.g. 'Return', 'ctrl+c').",
                parameters={
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                },
                fn=self.key_press,
            ),
            Tool(
                name="type_text",
                description="Type text via system keyboard automation.",
                parameters={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                fn=self.type_text,
            ),
            Tool(
                name="keystroke_detect",
                description="Detect local keyboard/input devices and recent input events.",
                parameters={
                    "type": "object",
                    "properties": {"duration_sec": {"type": "number"}},
                    "required": [],
                },
                fn=lambda duration_sec=2.0: self.keystroke_detect(duration_sec=duration_sec),
            ),
            Tool(
                name="clipboard_get",
                description="Read current system clipboard text.",
                parameters={"type": "object", "properties": {}, "required": []},
                fn=self.clipboard_get,
            ),
            Tool(
                name="clipboard_set",
                description="Write text to the system clipboard.",
                parameters={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                fn=self.clipboard_set,
            ),
            Tool(
                name="audio_record",
                description="Record microphone audio to a WAV file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "output_path": {"type": "string"},
                        "duration_sec": {"type": "number"},
                    },
                    "required": [],
                },
                fn=lambda output_path="data/audio.wav", duration_sec=5.0: {
                    "path": str(self.audio_record(output_path, duration_sec=duration_sec))
                },
            ),
            Tool(
                name="play_audio",
                description="Play an audio file on the system speakers.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                fn=self.play_audio,
            ),
            Tool(
                name="speak",
                description="Speak text aloud using local TTS.",
                parameters={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                fn=self.speak,
            ),
            Tool(
                name="list_processes",
                description="List running OS processes sorted by CPU usage.",
                parameters={
                    "type": "object",
                    "properties": {
                        "filter_name": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": [],
                },
                fn=lambda filter_name=None, limit=30: self.list_processes(
                    filter_name=filter_name, limit=limit
                ),
            ),
            Tool(
                name="kill_process",
                description="Send a signal (default TERM) to a process PID.",
                parameters={
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "sig": {"type": "string"},
                    },
                    "required": ["pid"],
                },
                fn=lambda pid, sig="TERM": self.kill_process(pid, sig=sig),
            ),
            Tool(
                name="active_window",
                description="Get the title of the currently active desktop window.",
                parameters={"type": "object", "properties": {}, "required": []},
                fn=self.active_window,
            ),
            Tool(
                name="list_windows",
                description="List open desktop windows.",
                parameters={"type": "object", "properties": {}, "required": []},
                fn=self.list_windows,
            ),
            Tool(
                name="screen_resolution",
                description="Get current display/screen resolution information.",
                parameters={"type": "object", "properties": {}, "required": []},
                fn=self.screen_resolution,
            ),
            Tool(
                name="network_info",
                description="Inspect hostname, local IP, and listening network ports.",
                parameters={"type": "object", "properties": {}, "required": []},
                fn=self.network_info,
            ),
            Tool(
                name="open_url",
                description="Open a URL or file with the default OS application.",
                parameters={
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
                fn=self.open_url,
            ),
            Tool(
                name="which",
                description="Check if an OS binary exists on PATH.",
                parameters={
                    "type": "object",
                    "properties": {"binary": {"type": "string"}},
                    "required": ["binary"],
                },
                fn=self.which,
            ),
        ]

    def all_tools(self) -> list[Tool]:
        return [*self.coding_tools(), *self.system_tools()]
