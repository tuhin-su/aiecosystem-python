"""Example 08: CronManager, Public Zero-Login Plugin/Skill Hub, Policy, Hooks, Web Tools & AGI CLI."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from _demo_backend import get_brain
from aiecosystem import (
    AGIAgent,
    CronManager,
    HookRegistry,
    PermissionPolicy,
    PluginManager,
    RegistryHub,
    SkillManager,
    cli_main,
    web_fetch,
)


def main() -> None:
    brain = get_brain(live="--live" in sys.argv)

    # Build a local public HTTP hub (no login required)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr(
            "demo_plugin/plugin.json",
            json.dumps({"name": "demo_plugin", "version": "1.0.0", "description": "Example public plugin"}),
        )
        zf.writestr(
            "demo_plugin/skills/hello_skill/SKILL.md",
            "---\nname: hello_skill\ndescription: Greet users cleanly\ntags: [demo]\n---\nSay hello politely.",
        )
    plug_bytes = zbuf.getvalue()

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            port = self.server.server_address[1]  # type: ignore[attr-defined]
            if self.path == "/hub.json":
                body = json.dumps(
                    {
                        "plugins": [
                            {"name": "demo_plugin", "description": "Example plugin", "url": f"http://127.0.0.1:{port}/demo_plugin.zip"}
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/demo_plugin.zip":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(plug_bytes)
            elif self.path == "/page":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<html><head><title>AIEco Docs</title></head><body><p>Public docs page.</p></body></html>")
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            lab_dir = Path(tmp) / "lab"

            # 1. Public zero-login PluginManager & RegistryHub
            hub = RegistryHub(hub_urls=[f"http://127.0.0.1:{port}/hub.json"])
            pm = PluginManager(plugins_dir=lab_dir / "plugins", skills_dir=lab_dir / "skills", hub=hub)
            print("Hub search:", pm.hub.search("demo"))
            plug = pm.install_plugin("demo_plugin")
            print("Installed plugin:", plug.manifest.name, "skills:", [s.name for s in plug.loaded_skills])

            # 1b. SkillManager (create, update, remove)
            sm = SkillManager(skills_dir=lab_dir / "skills", registry=pm.skill_registry, hub=hub)
            sm.create("fast_check", "Quick check", "Run compileall.", tags=["ci"])
            sm.update("fast_check", instructions="Run compileall and unittest.")
            print("SkillManager updated:", sm.get("fast_check").instructions)  # type: ignore[union-attr]
            sm.remove("fast_check")

            # 2. CronManager + background task + kill
            cm = CronManager(db_path=lab_dir / "cron.sqlite", workspace=ws)
            job = cm.schedule("ping", command="echo cron_ok", interval_seconds=5.0, metadata={"owner": "ops"})
            launched = cm.tick(now=(job.next_run_at or 0.0) + 1.0)
            time.sleep(0.1)
            print("Cron task output:", launched[0].stdout.strip())

            # 3. PermissionPolicy + HookRegistry + web_fetch
            policy = PermissionPolicy(workspace=ws, restrict_to_workspace=True)
            policy.set_rule("run_shell", "deny")
            hooks = HookRegistry()
            hooks.on_post_tool(lambda name, args, out: out)
            print("web_fetch:", web_fetch(f"http://127.0.0.1:{port}/page")["text"])

            # 4. Headless CI CLI --json
            out_json = io.StringIO()
            cli_main(
                ["--workspace", str(ws), "--lab-dir", str(lab_dir), "--json", "-p", "Hello CI mode"],
                brain=brain,
                stdout=out_json,
            )
            print("CLI JSON:", out_json.getvalue().strip())
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
