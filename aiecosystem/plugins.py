"""Antigravity/Claude-compatible PluginManager & public zero-login Skill/Plugin RegistryHub."""

from __future__ import annotations

import io
import json
import shutil
import tarfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent import Tool
from .container_mcp import MCPClient, MCPServerConfig
from .skills import Skill, SkillRegistry
from .types import AIEcosystemError


@dataclass
class PluginManifest:
    """Antigravity/Claude-compatible plugin.json manifest."""

    name: str
    version: str = "0.1.0"
    description: str = ""
    author: str = ""
    skills: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    mcp_servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    source: str = ""


@dataclass
class Plugin:
    """Installed plugin bundle on disk."""

    manifest: PluginManifest
    root_dir: Path
    enabled: bool = True
    loaded_skills: list[Skill] = field(default_factory=list)


class RegistryHub:
    """Public zero-login client for searching and downloading skills/plugins from HTTP JSON hubs or GitHub."""

    def __init__(
        self,
        hub_urls: list[str] | None = None,
        *,
        timeout: float = 20.0,
        user_agent: str = "AIEcosystem-Hub/0.1",
    ) -> None:
        self.hub_urls = list(hub_urls or [])
        self.timeout = timeout
        self.user_agent = user_agent

    def _fetch_bytes(self, url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.URLError as exc:
            raise AIEcosystemError(f"Failed to download public resource '{url}': {exc}") from exc

    def fetch_index(self, hub_url: str) -> dict[str, Any]:
        if hub_url.startswith(("http://", "https://")):
            raw = self._fetch_bytes(hub_url).decode("utf-8", errors="replace")
        else:
            p = Path(hub_url).expanduser().resolve()
            if not p.is_file():
                raise AIEcosystemError(f"Hub index file not found: {p}")
            raw = p.read_text(encoding="utf-8")
        return dict(json.loads(raw))

    def search(self, query: str = "", *, kind: str = "all") -> list[dict[str, Any]]:
        """Search all configured public hub JSON indexes without authentication."""
        q = query.strip().lower()
        results: list[dict[str, Any]] = []
        for url in self.hub_urls:
            idx = self.fetch_index(url)
            buckets = (
                [("skill", idx.get("skills") or []), ("plugin", idx.get("plugins") or [])]
                if kind == "all"
                else [(kind, idx.get(f"{kind}s") or [])]
            )
            for bkind, items in buckets:
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    hay = f"{item.get('name', '')} {item.get('description', '')} {' '.join(item.get('tags') or [])}".lower()
                    if not q or q in hay:
                        results.append({"kind": bkind, **item})
        return results

    def resolve_source_url(self, source: str, *, kind: str = "plugin") -> str:
        """Resolve direct URL, hub entry name, or public GitHub shorthand (owner/repo[@ref]) without login."""
        s = source.strip()
        if s.startswith(("http://", "https://")):
            return s
        # Check configured public hubs by exact name
        for item in self.search(s, kind=kind):
            if str(item.get("name") or "").lower() == s.lower() and item.get("url"):
                return str(item["url"])
        # Public GitHub shorthand: owner/repo or owner/repo@branch
        if "/" in s and not Path(s).exists():
            repo_part, _, ref = s.partition("@")
            ref = ref or "main"
            if repo_part.count("/") == 1:
                return f"https://codeload.github.com/{repo_part}/zip/refs/heads/{ref}"
        return s


class PluginManager:
    """Manage Antigravity/Claude-compatible plugins & public skills (install, enable, disable, load)."""

    def __init__(
        self,
        *,
        plugins_dir: str | Path = "data/largelab/plugins",
        skills_dir: str | Path = "data/largelab/skills",
        skill_registry: SkillRegistry | None = None,
        hub: RegistryHub | None = None,
    ) -> None:
        self.plugins_dir = Path(plugins_dir).expanduser().resolve()
        self.skills_dir = Path(skills_dir).expanduser().resolve()
        self.skill_registry = skill_registry or SkillRegistry()
        self.hub = hub or RegistryHub()
        self.plugins: dict[str, Plugin] = {}
        self._state_file = self.plugins_dir / ".plugins_state.json"
        self.discover_installed()

    def _read_disabled(self) -> set[str]:
        if not self._state_file.is_file():
            return set()
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
            return set(data.get("disabled") or [])
        except Exception:
            return set()

    def _write_disabled(self, disabled: set[str]) -> None:
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        self._state_file.write_text(
            json.dumps({"disabled": sorted(disabled)}, indent=2) + "\n",
            encoding="utf-8",
        )

    def discover_installed(self, extra_dirs: list[str | Path] | None = None) -> list[Plugin]:
        disabled = self._read_disabled()
        scan_dirs = [self.plugins_dir, *(Path(d) for d in (extra_dirs or []))]
        found: list[Plugin] = []
        for root in scan_dirs:
            if not root.is_dir():
                continue
            for pjson in sorted(root.rglob("plugin.json")):
                plug = self._load_plugin_dir(pjson.parent, enabled=(pjson.parent.name not in disabled))
                self.plugins[plug.manifest.name] = plug
                found.append(plug)
        if self.skills_dir.is_dir():
            self.skill_registry.discover(self.skills_dir)
        return found

    def _load_plugin_dir(self, pdir: Path, *, enabled: bool = True) -> Plugin:
        pjson = pdir / "plugin.json"
        if pjson.is_file():
            raw = json.loads(pjson.read_text(encoding="utf-8"))
        else:
            raw = {"name": pdir.name}
        manifest = PluginManifest(
            name=str(raw.get("name") or pdir.name),
            version=str(raw.get("version") or "0.1.0"),
            description=str(raw.get("description") or ""),
            author=str(raw.get("author") or ""),
            skills=list(raw.get("skills") or []),
            rules=list(raw.get("rules") or []),
            mcp_servers=dict(raw.get("mcp_servers") or {}),
            tags=list(raw.get("tags") or []),
            source=str(raw.get("source") or ""),
        )
        loaded: list[Skill] = []
        if enabled:
            skill_paths = [pdir / sp for sp in manifest.skills] if manifest.skills else [pdir / "skills", pdir]
            for sp in skill_paths:
                if sp.is_file() and sp.suffix.lower() == ".md":
                    loaded.append(self.skill_registry.load_file(sp))
                elif sp.is_dir():
                    loaded.extend(self.skill_registry.discover(sp))
        return Plugin(manifest=manifest, root_dir=pdir, enabled=enabled, loaded_skills=loaded)

    def _extract_archive_bytes(self, data: bytes, dest_dir: Path) -> None:
        def _safe_target(name: str) -> Path | None:
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                return None
            target = dest_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            return target

        dest_dir.mkdir(parents=True, exist_ok=True)
        bio = io.BytesIO(data)
        if zipfile.is_zipfile(bio):
            bio.seek(0)
            with zipfile.ZipFile(bio) as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    target = _safe_target(member.filename)
                    if target is not None:
                        target.write_bytes(zf.read(member))
            return
        bio.seek(0)
        try:
            with tarfile.open(fileobj=bio, mode="r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    target = _safe_target(member.name)
                    if target is None:
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        target.write_bytes(fobj.read())
            return
        except tarfile.TarError as exc:
            raise AIEcosystemError(f"Unsupported plugin archive format: {exc}") from exc

    def _unwrap_single_subdir(self, dest_dir: Path) -> None:
        children = [c for c in dest_dir.iterdir() if not c.name.startswith(".")]
        if len(children) == 1 and children[0].is_dir() and not (dest_dir / "plugin.json").is_file():
            inner = children[0]
            for item in list(inner.iterdir()):
                shutil.move(str(item), str(dest_dir / item.name))
            inner.rmdir()

    def install_plugin(self, source: str | Path, *, name: str | None = None) -> Plugin:
        """Install a plugin from a public URL, GitHub repo (owner/repo), hub name, archive, or local directory."""
        resolved = self.hub.resolve_source_url(str(source), kind="plugin")
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        inferred_name = (name or Path(str(source).split("@")[0].rstrip("/")).stem or "plugin").replace(".git", "")
        dest_dir = self.plugins_dir / inferred_name
        if dest_dir.exists():
            shutil.rmtree(dest_dir)

        if resolved.startswith(("http://", "https://")):
            raw = self.hub._fetch_bytes(resolved)
            self._extract_archive_bytes(raw, dest_dir)
            self._unwrap_single_subdir(dest_dir)
        else:
            src_path = Path(resolved).expanduser().resolve()
            if src_path.is_dir():
                shutil.copytree(src_path, dest_dir)
            elif src_path.is_file():
                self._extract_archive_bytes(src_path.read_bytes(), dest_dir)
                self._unwrap_single_subdir(dest_dir)
            else:
                raise AIEcosystemError(f"Plugin source not found: {source}")

        if not (dest_dir / "plugin.json").is_file():
            (dest_dir / "plugin.json").write_text(
                json.dumps({"name": inferred_name, "source": str(source)}, indent=2) + "\n",
                encoding="utf-8",
            )
        plug = self._load_plugin_dir(dest_dir, enabled=True)
        self.plugins[plug.manifest.name] = plug
        return plug

    def install_skill(self, source: str | Path, *, name: str | None = None) -> list[Skill]:
        """Install a public SKILL.md (or skill archive/directory) with zero login."""
        resolved = self.hub.resolve_source_url(str(source), kind="skill")
        self.skills_dir.mkdir(parents=True, exist_ok=True)

        if resolved.startswith(("http://", "https://")):
            raw = self.hub._fetch_bytes(resolved)
            if resolved.lower().endswith(".md"):
                sname = name or Path(resolved).parent.name or Path(resolved).stem
                if sname.lower() in ("", "skills"):
                    sname = Path(resolved).stem
                sdir = self.skills_dir / sname
                sdir.mkdir(parents=True, exist_ok=True)
                target = sdir / "SKILL.md"
                target.write_bytes(raw)
                return [self.skill_registry.load_file(target)]
            tmp_dir = self.skills_dir / (name or Path(str(source).split("@")[0]).stem or "downloaded_skill")
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            self._extract_archive_bytes(raw, tmp_dir)
            self._unwrap_single_subdir(tmp_dir)
            return self.skill_registry.discover(tmp_dir)

        src_path = Path(resolved).expanduser().resolve()
        if src_path.is_file() and src_path.suffix.lower() == ".md":
            sname = name or (src_path.parent.name if src_path.name.upper() == "SKILL.MD" else src_path.stem)
            sdir = self.skills_dir / sname
            sdir.mkdir(parents=True, exist_ok=True)
            target = sdir / "SKILL.md"
            shutil.copy2(src_path, target)
            return [self.skill_registry.load_file(target)]
        if src_path.is_dir():
            sname = name or src_path.name
            sdir = self.skills_dir / sname
            if sdir.exists():
                shutil.rmtree(sdir)
            shutil.copytree(src_path, sdir)
            return self.skill_registry.discover(sdir)
        raise AIEcosystemError(f"Skill source not found: {source}")

    def enable_plugin(self, name: str) -> Plugin:
        plug = self.plugins.get(name)
        if plug is None:
            raise AIEcosystemError(f"Plugin '{name}' not installed")
        disabled = self._read_disabled()
        disabled.discard(name)
        self._write_disabled(disabled)
        reloaded = self._load_plugin_dir(plug.root_dir, enabled=True)
        self.plugins[name] = reloaded
        return reloaded

    def disable_plugin(self, name: str) -> Plugin:
        plug = self.plugins.get(name)
        if plug is None:
            raise AIEcosystemError(f"Plugin '{name}' not installed")
        disabled = self._read_disabled()
        disabled.add(name)
        self._write_disabled(disabled)
        plug.enabled = False
        return plug

    def uninstall_plugin(self, name: str) -> None:
        plug = self.plugins.pop(name, None)
        if plug is None:
            raise AIEcosystemError(f"Plugin '{name}' not installed")
        if plug.root_dir.is_dir():
            shutil.rmtree(plug.root_dir)
        disabled = self._read_disabled()
        disabled.discard(name)
        self._write_disabled(disabled)

    def list_plugins(self) -> list[Plugin]:
        return list(self.plugins.values())

    def mcp_clients_for_enabled(self) -> list[MCPClient]:
        clients: list[MCPClient] = []
        for plug in self.plugins.values():
            if not plug.enabled:
                continue
            for mname, mcfg in plug.manifest.mcp_servers.items():
                clients.append(
                    MCPClient(
                        MCPServerConfig(
                            name=f"{plug.manifest.name}:{mname}",
                            transport=str(mcfg.get("transport") or "stdio"),
                            command=list(mcfg.get("command") or []),
                            args=list(mcfg.get("args") or []),
                            env=dict(mcfg.get("env") or {}),
                            url=mcfg.get("url"),
                        )
                    )
                )
        return clients

    def to_tools(self) -> list[Tool]:
        """Expose Hub search & zero-login plugin/skill install tools to Agents."""
        return [
            Tool(
                name="hub_search",
                description="Search public zero-login skill & plugin registries.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "kind": {"type": "string"}},
                    "required": [],
                },
                fn=lambda query="", kind="all": self.hub.search(query, kind=kind),
            ),
            Tool(
                name="plugin_install",
                description="Download and install a public plugin from URL, GitHub (owner/repo), or hub name.",
                parameters={
                    "type": "object",
                    "properties": {"source": {"type": "string"}, "name": {"type": "string"}},
                    "required": ["source"],
                },
                fn=lambda source, name=None: {
                    "name": (p := self.install_plugin(source, name=name)).manifest.name,
                    "skills": [s.name for s in p.loaded_skills],
                },
            ),
            Tool(
                name="plugin_list",
                description="List installed plugins and their enabled status.",
                parameters={"type": "object", "properties": {}, "required": []},
                fn=lambda: [
                    {
                        "name": p.manifest.name,
                        "version": p.manifest.version,
                        "enabled": p.enabled,
                        "skills": [s.name for s in p.loaded_skills],
                    }
                    for p in self.list_plugins()
                ],
            ),
            Tool(
                name="skill_install",
                description="Download and install a public SKILL.md or skill archive with zero login.",
                parameters={
                    "type": "object",
                    "properties": {"source": {"type": "string"}, "name": {"type": "string"}},
                    "required": ["source"],
                },
                fn=lambda source, name=None: {
                    "installed_skills": [s.name for s in self.install_skill(source, name=name)]
                },
            ),
        ]
