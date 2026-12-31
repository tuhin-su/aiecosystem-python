"""Agent Skill system: SKILL.md discovery, @skill decorator, progressive disclosure, and execution."""

from __future__ import annotations

import inspect
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .rag import tokenize
from .types import AIEcosystemError


@dataclass
class Skill:
    """Reusable agent capability: instructions (SKILL.md) and/or callable handler."""

    name: str
    description: str
    instructions: str = ""
    tags: list[str] = field(default_factory=list)
    path: Path | None = None
    handler: Callable[..., Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        if self.handler is not None:
            return self.handler(*args, **kwargs)
        return self.instructions

    def to_prompt_block(self) -> str:
        header = f"## Skill: {self.name}\n{self.description}"
        if self.instructions:
            return f"{header}\n\n{self.instructions}"
        return header


def skill(
    name: str | None = None,
    *,
    description: str | None = None,
    instructions: str | None = None,
    tags: list[str] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator turning a Python function into an attachable Skill."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        doc = inspect.getdoc(fn) or ""
        s_name = (name or fn.__name__).strip()
        s_desc = (description or (doc.splitlines()[0] if doc else s_name)).strip()
        s_inst = (instructions if instructions is not None else doc).strip()
        fn._aieco_skill = Skill(  # type: ignore[attr-defined]
            name=s_name,
            description=s_desc,
            instructions=s_inst,
            tags=list(tags or []),
            handler=fn,
        )
        return fn

    return _decorator


def _parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Parse minimal YAML frontmatter (--- ... ---) without external dependencies."""
    stripped = raw.lstrip()
    if not stripped.startswith("---"):
        return {}, raw
    lines = stripped.splitlines()
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}, raw

    meta: dict[str, Any] = {}
    for line in lines[1:end_idx]:
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, _, v = s.partition(":")
        k = k.strip()
        v = v.strip()
        if v.startswith("[") and v.endswith("]"):
            meta[k] = [x.strip().strip('"').strip("'") for x in v[1:-1].split(",") if x.strip()]
        else:
            meta[k] = v.strip('"').strip("'")
    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


class SkillRegistry:
    """Discover, index, match, and activate SKILL.md and Python @skill capabilities."""

    def __init__(self) -> None:
        self._skills: dict[str, Skill] = {}

    def __len__(self) -> int:
        return len(self._skills)

    def __contains__(self, name: str) -> bool:
        return name in self._skills

    def register(self, item: Skill | Callable[..., Any]) -> Skill:
        if isinstance(item, Skill):
            sk = item
        elif hasattr(item, "_aieco_skill"):
            sk = item._aieco_skill  # type: ignore[attr-defined]
        elif callable(item):
            doc = inspect.getdoc(item) or ""
            sk = Skill(
                name=item.__name__,
                description=(doc.splitlines()[0] if doc else item.__name__),
                instructions=doc,
                handler=item,
            )
        else:
            raise AIEcosystemError(f"Cannot register skill from {type(item)!r}")
        self._skills[sk.name] = sk
        return sk

    def add(
        self,
        name: str,
        description: str,
        instructions: str = "",
        *,
        tags: list[str] | None = None,
        handler: Callable[..., Any] | None = None,
    ) -> Skill:
        return self.register(
            Skill(
                name=name,
                description=description,
                instructions=instructions,
                tags=list(tags or []),
                handler=handler,
            )
        )

    def load_file(self, path: str | Path) -> Skill:
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise AIEcosystemError(f"Skill file does not exist: {p}")
        raw = p.read_text(encoding="utf-8", errors="replace")
        meta, body = _parse_frontmatter(raw)
        default_name = p.parent.name if p.name.upper() == "SKILL.MD" else p.stem
        name = str(meta.get("name") or default_name).strip()
        desc = str(meta.get("description") or (body.splitlines()[0] if body else name)).strip()
        tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
        sk = Skill(
            name=name,
            description=desc,
            instructions=body,
            tags=[str(t) for t in tags],
            path=p,
            metadata=meta,
        )
        return self.register(sk)

    def discover(self, directories: str | Path | list[str | Path]) -> list[Skill]:
        dirs = [directories] if isinstance(directories, (str, Path)) else list(directories)
        loaded: list[Skill] = []
        for d in dirs:
            root = Path(d).expanduser()
            if not root.is_dir():
                continue
            for p in sorted(root.rglob("SKILL.md")):
                loaded.append(self.load_file(p))
            for p in sorted(root.glob("*.md")):
                if p.name.upper() != "SKILL.MD":
                    loaded.append(self.load_file(p))
        return loaded

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def list(self) -> list[Skill]:
        return list(self._skills.values())

    def match(self, query: str, *, top_k: int = 5) -> list[Skill]:
        q_low = query.strip().lower()
        q_toks = set(tokenize(query))
        scored: list[tuple[float, Skill]] = []
        for sk in self._skills.values():
            score = 0.0
            if q_low and q_low in sk.name.lower():
                score += 6.0
            sk_toks = set(tokenize(f"{sk.name} {sk.description} {' '.join(sk.tags)}"))
            overlap = len(q_toks & sk_toks)
            score += float(overlap)
            if score > 0.0:
                scored.append((score, sk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in scored[:top_k]]

    def system_summary(self) -> str:
        if not self._skills:
            return ""
        lines = ["Available skills (call `activate_skill(name)` to load full instructions):"]
        for sk in self._skills.values():
            lines.append(f"- {sk.name}: {sk.description}")
        return "\n".join(lines)

    def remove(self, name: str) -> bool:
        return self._skills.pop(name, None) is not None


def write_skill_md(skills_dir: Path, sk: Skill) -> Path:
    """Persist a Skill as <skills_dir>/<name>/SKILL.md with YAML frontmatter."""
    sdir = skills_dir / sk.name
    sdir.mkdir(parents=True, exist_ok=True)
    tags_str = ", ".join(sk.tags)
    md = (
        f"---\nname: {sk.name}\ndescription: {sk.description}\n"
        f"tags: [{tags_str}]\n---\n\n{sk.instructions}\n"
    )
    target = sdir / "SKILL.md"
    target.write_text(md, encoding="utf-8")
    sk.path = target
    return target


class SkillManager:
    """Persistent SkillManager: create, update, remove, fetch public skills, and let AI modify its own skills."""

    def __init__(
        self,
        *,
        skills_dir: str | Path = "data/largelab/skills",
        registry: SkillRegistry | None = None,
        hub: Any = None,
    ) -> None:
        self.skills_dir = Path(skills_dir).expanduser().resolve()
        self.registry = registry if registry is not None else SkillRegistry()
        self._hub = hub
        if self.skills_dir.is_dir():
            self.registry.discover(self.skills_dir)

    def _write_skill_md(self, sk: Skill) -> Path:
        return write_skill_md(self.skills_dir, sk)

    def list(self) -> list[Skill]:
        return self.registry.list()

    def get(self, name: str) -> Skill | None:
        return self.registry.get(name)

    def search(self, query: str, *, top_k: int = 5) -> list[Skill]:
        return self.registry.match(query, top_k=top_k)

    def create(
        self,
        name: str,
        description: str,
        instructions: str = "",
        *,
        tags: list[str] | None = None,
    ) -> Skill:
        clean_name = name.strip()
        if not clean_name:
            raise AIEcosystemError("Skill name cannot be empty")
        sk = self.registry.add(
            clean_name,
            description.strip() or clean_name,
            instructions.strip(),
            tags=list(tags or []),
        )
        self._write_skill_md(sk)
        return sk

    def update(
        self,
        name: str,
        *,
        description: str | None = None,
        instructions: str | None = None,
        tags: list[str] | None = None,
    ) -> Skill:
        existing = self.registry.get(name.strip())
        if existing is None:
            raise AIEcosystemError(f"Skill '{name}' not found")
        if description is not None:
            existing.description = description.strip()
        if instructions is not None:
            existing.instructions = instructions.strip()
        if tags is not None:
            existing.tags = [str(t) for t in tags]
        self._write_skill_md(existing)
        return existing

    def remove(self, name: str) -> bool:
        clean = name.strip()
        removed = self.registry.remove(clean)
        sdir = self.skills_dir / clean
        if sdir.is_dir():
            shutil.rmtree(sdir)
            removed = True
        return removed

    def fetch(self, source: str | Path, *, name: str | None = None) -> list[Skill]:
        """Download and install a public skill (URL, GitHub owner/repo, or hub name) with zero login."""
        from .plugins import PluginManager

        pm = PluginManager(
            plugins_dir=self.skills_dir.parent / "plugins",
            skills_dir=self.skills_dir,
            skill_registry=self.registry,
            hub=self._hub,
        )
        return pm.install_skill(source, name=name)

    def to_tools(self) -> list[Any]:
        """Expose full self-skill management tools so Agents/AGI can create, update, fetch, and remove skills."""
        from .agent import Tool

        return [
            Tool(
                name="skill_list",
                description="List all installed/available skills.",
                parameters={"type": "object", "properties": {}, "required": []},
                fn=lambda: [
                    {"name": s.name, "description": s.description, "tags": s.tags}
                    for s in self.list()
                ],
            ),
            Tool(
                name="skill_get",
                description="Read the full instructions and metadata of a skill by name.",
                parameters={
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
                fn=lambda name: (
                    {
                        "name": sk.name,
                        "description": sk.description,
                        "instructions": sk.instructions,
                        "tags": sk.tags,
                    }
                    if (sk := self.get(name)) is not None
                    else {"error": f"Skill '{name}' not found"}
                ),
            ),
            Tool(
                name="skill_create",
                description="Create and persist a new reusable skill (SKILL.md).",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                        "instructions": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["name", "description", "instructions"],
                },
                fn=lambda name, description, instructions, tags=None: {
                    "created": (sk := self.create(name, description, instructions, tags=tags)).name,
                    "path": str(sk.path),
                },
            ),
            Tool(
                name="skill_update",
                description="Update an existing skill's description, instructions, or tags (self-improvement).",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                        "instructions": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["name"],
                },
                fn=lambda name, description=None, instructions=None, tags=None: {
                    "updated": self.update(
                        name, description=description, instructions=instructions, tags=tags
                    ).name
                },
            ),
            Tool(
                name="skill_remove",
                description="Remove a skill from memory and disk by name.",
                parameters={
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
                fn=lambda name: {"name": name, "removed": self.remove(name)},
            ),
            Tool(
                name="skill_fetch",
                description="Download and install a public skill from URL, GitHub (owner/repo), or hub name.",
                parameters={
                    "type": "object",
                    "properties": {"source": {"type": "string"}, "name": {"type": "string"}},
                    "required": ["source"],
                },
                fn=lambda source, name=None: {
                    "fetched": [s.name for s in self.fetch(source, name=name)]
                },
            ),
        ]
