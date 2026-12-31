"""Pure-stdlib Cron Scheduler & Background Task Manager for AIEcosystem Agents & CLI."""

from __future__ import annotations

import json
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from .agent import Tool
from .types import AIEcosystemError, open_sqlite

_CRON_PRESETS: dict[str, str] = {
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
    "@monthly": "0 0 1 * *",
    "@weekly": "0 0 * * 0",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@hourly": "0 * * * *",
}


def _parse_cron_field(expr: str, min_val: int, max_val: int) -> set[int]:
    out: set[int] = set()
    for part in expr.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if "/" in part:
            base, _, step_s = part.partition("/")
            step = max(1, int(step_s))
        else:
            base = part

        if base == "*":
            start, end = min_val, max_val
        elif "-" in base:
            a, _, b = base.partition("-")
            start, end = int(a), int(b)
        else:
            val = int(base)
            if "/" in part:
                start, end = val, max_val
            else:
                start, end = val, val

        for v in range(max(min_val, start), min(max_val, end) + 1, step):
            out.add(v)
    if not out:
        raise AIEcosystemError(f"Invalid cron field '{expr}'")
    return out


class CronExpression:
    """Standard 5-field cron expression matcher and next-fire calculator."""

    def __init__(self, expression: str) -> None:
        raw = _CRON_PRESETS.get(expression.strip().lower(), expression.strip())
        fields = raw.split()
        if len(fields) != 5:
            raise AIEcosystemError(
                f"Invalid cron expression {expression!r}; expected 5 fields (min hour dom mon dow)"
            )
        self.raw = raw
        self.minutes = _parse_cron_field(fields[0], 0, 59)
        self.hours = _parse_cron_field(fields[1], 0, 23)
        self.days = _parse_cron_field(fields[2], 1, 31)
        self.months = _parse_cron_field(fields[3], 1, 12)
        # Support both 0 and 7 for Sunday
        dows = _parse_cron_field(fields[4], 0, 7)
        if 7 in dows:
            dows.add(0)
            dows.discard(7)
        self.weekdays = dows

    def matches(self, dt: datetime) -> bool:
        # Python weekday(): Monday=0..Sunday=6 -> convert to cron Sunday=0..Saturday=6
        cron_dow = (dt.weekday() + 1) % 7
        return (
            dt.minute in self.minutes
            and dt.hour in self.hours
            and dt.day in self.days
            and dt.month in self.months
            and cron_dow in self.weekdays
        )

    def next_run(self, after_ts: float | None = None) -> float:
        base = datetime.fromtimestamp(after_ts if after_ts is not None else time.time())
        cur = base.replace(second=0, microsecond=0) + timedelta(minutes=1)
        # Search up to 366 days ahead
        for _ in range(366 * 24 * 60):
            if self.matches(cur):
                return cur.timestamp()
            cur += timedelta(minutes=1)
        raise AIEcosystemError(f"Could not find next fire time for cron '{self.raw}'")


@dataclass
class CronJob:
    """Scheduled cron/interval job with metadata and execution history."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    name: str = ""
    kind: str = "command"  # command | tool | agent | callable
    command: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    prompt: str | None = None
    cron: str | None = None
    interval_seconds: float | None = None
    enabled: bool = True
    max_runs: int | None = None
    run_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_run_at: float | None = None
    next_run_at: float | None = None
    last_status: str = "pending"
    last_output: str = ""
    last_error: str | None = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunningTask:
    """Tracked background task (subprocess command or async callable/agent run)."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    name: str = ""
    kind: str = "command"
    command: str | None = None
    job_id: str | None = None
    pid: int | None = None
    status: str = "running"  # running | completed | failed | killed
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class CronManager:
    """Persistent Cron Scheduler & Background Task Manager with Agent tools."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        workspace: str | Path = ".",
        tool_executor: Callable[[str, dict[str, Any]], str] | None = None,
        agent_executor: Callable[[str], str] | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else None
        self.workspace = Path(workspace).expanduser().resolve()
        self._tool_executor = tool_executor
        self._agent_executor = agent_executor
        self._callables: dict[str, Callable[..., Any]] = {}
        self.jobs: dict[str, CronJob] = {}
        self.tasks: dict[str, RunningTask] = {}
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._sched_thread: threading.Thread | None = None

        if self.db_path is not None:
            self._init_db()
            self._load_db()

    def _init_db(self) -> None:
        assert self.db_path is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with open_sqlite(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cron_jobs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    command TEXT,
                    tool_name TEXT,
                    tool_args TEXT NOT NULL,
                    prompt TEXT,
                    cron TEXT,
                    interval_seconds REAL,
                    enabled INTEGER NOT NULL,
                    max_runs INTEGER,
                    run_count INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    last_run_at REAL,
                    next_run_at REAL,
                    last_status TEXT NOT NULL,
                    last_output TEXT NOT NULL,
                    last_error TEXT,
                    tags TEXT NOT NULL,
                    metadata TEXT NOT NULL
                )
                """
            )

    def _load_db(self) -> None:
        assert self.db_path is not None
        with open_sqlite(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, name, kind, command, tool_name, tool_args, prompt, cron, "
                "interval_seconds, enabled, max_runs, run_count, created_at, last_run_at, "
                "next_run_at, last_status, last_output, last_error, tags, metadata "
                "FROM cron_jobs ORDER BY created_at ASC"
            ).fetchall()
        for r in rows:
            job = CronJob(
                id=r[0],
                name=r[1],
                kind=r[2],
                command=r[3],
                tool_name=r[4],
                tool_args=json.loads(r[5] or "{}"),
                prompt=r[6],
                cron=r[7],
                interval_seconds=r[8],
                enabled=bool(r[9]),
                max_runs=r[10],
                run_count=int(r[11]),
                created_at=float(r[12]),
                last_run_at=r[13],
                next_run_at=r[14],
                last_status=r[15],
                last_output=r[16] or "",
                last_error=r[17],
                tags=json.loads(r[18] or "[]"),
                metadata=json.loads(r[19] or "{}"),
            )
            self.jobs[job.id] = job

    def _save_job(self, job: CronJob) -> None:
        if self.db_path is None:
            return
        with open_sqlite(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cron_jobs
                (id, name, kind, command, tool_name, tool_args, prompt, cron,
                 interval_seconds, enabled, max_runs, run_count, created_at, last_run_at,
                 next_run_at, last_status, last_output, last_error, tags, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.name,
                    job.kind,
                    job.command,
                    job.tool_name,
                    json.dumps(job.tool_args, default=str),
                    job.prompt,
                    job.cron,
                    job.interval_seconds,
                    1 if job.enabled else 0,
                    job.max_runs,
                    job.run_count,
                    job.created_at,
                    job.last_run_at,
                    job.next_run_at,
                    job.last_status,
                    job.last_output,
                    job.last_error,
                    json.dumps(job.tags),
                    json.dumps(job.metadata, default=str),
                ),
            )

    def _compute_next_run(self, job: CronJob, after_ts: float) -> float | None:
        if not job.enabled:
            return None
        if job.max_runs is not None and job.run_count >= job.max_runs:
            return None
        if job.cron:
            return CronExpression(job.cron).next_run(after_ts)
        if job.interval_seconds is not None and job.interval_seconds > 0:
            return after_ts + float(job.interval_seconds)
        return None

    # --- Job Scheduling API ---

    def schedule(
        self,
        name: str,
        *,
        command: str | None = None,
        tool_name: str | None = None,
        tool_args: dict[str, Any] | None = None,
        prompt: str | None = None,
        fn: Callable[..., Any] | None = None,
        cron: str | None = None,
        interval_seconds: float | None = None,
        max_runs: int | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        enabled: bool = True,
    ) -> CronJob:
        if not any([command, tool_name, prompt, fn]):
            raise AIEcosystemError("Must specify command, tool_name, prompt, or fn for CronJob")
        if cron is None and (interval_seconds is None or interval_seconds <= 0):
            raise AIEcosystemError("Must specify either a 5-field cron expression or positive interval_seconds")
        if cron is not None:
            CronExpression(cron)  # Validate upfront

        kind = "callable" if fn else ("tool" if tool_name else ("agent" if prompt else "command"))
        now = time.time()
        job = CronJob(
            name=name.strip() or f"job_{uuid.uuid4().hex[:6]}",
            kind=kind,
            command=command,
            tool_name=tool_name,
            tool_args=dict(tool_args or {}),
            prompt=prompt,
            cron=cron,
            interval_seconds=float(interval_seconds) if interval_seconds is not None else None,
            enabled=enabled,
            max_runs=max_runs,
            created_at=now,
            tags=list(tags or []),
            metadata=dict(metadata or {}),
        )
        job.next_run_at = self._compute_next_run(job, now)
        with self._lock:
            self.jobs[job.id] = job
            if fn is not None:
                self._callables[job.id] = fn
            self._save_job(job)
        return job

    def list_jobs(self, *, include_disabled: bool = True) -> list[CronJob]:
        with self._lock:
            if include_disabled:
                return list(self.jobs.values())
            return [j for j in self.jobs.values() if j.enabled]

    def get_job(self, job_id: str) -> CronJob | None:
        return self.jobs.get(job_id)

    def pause_job(self, job_id: str) -> CronJob:
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise AIEcosystemError(f"CronJob '{job_id}' not found")
            job.enabled = False
            job.next_run_at = None
            self._save_job(job)
            return job

    def resume_job(self, job_id: str) -> CronJob:
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise AIEcosystemError(f"CronJob '{job_id}' not found")
            job.enabled = True
            job.next_run_at = self._compute_next_run(job, time.time())
            self._save_job(job)
            return job

    def remove_job(self, job_id: str) -> None:
        with self._lock:
            if job_id not in self.jobs:
                raise AIEcosystemError(f"CronJob '{job_id}' not found")
            del self.jobs[job_id]
            self._callables.pop(job_id, None)
            if self.db_path is not None:
                with open_sqlite(self.db_path) as conn:
                    conn.execute("DELETE FROM cron_jobs WHERE id = ?", (job_id,))

    # --- Background Task Execution & Kill API ---

    def start_task(
        self,
        name: str,
        *,
        command: str | None = None,
        fn: Callable[..., Any] | None = None,
        job_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        on_complete: Callable[[RunningTask], None] | None = None,
    ) -> RunningTask:
        if command is None and fn is None:
            raise AIEcosystemError("start_task requires either command or fn")
        task = RunningTask(
            name=name,
            kind="command" if command is not None else "callable",
            command=command,
            job_id=job_id,
            metadata=dict(metadata or {}),
        )
        cancel_ev = threading.Event()
        with self._lock:
            self.tasks[task.id] = task
            self._cancel_flags[task.id] = cancel_ev

        if command is not None:
            proc = subprocess.Popen(
                ["bash", "-c", command],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(self.workspace),
            )
            task.pid = proc.pid
            with self._lock:
                self._procs[task.id] = proc

            def _wait_proc() -> None:
                out, err = proc.communicate()
                with self._lock:
                    task.stdout = out or ""
                    task.stderr = err or ""
                    task.returncode = proc.returncode
                    task.finished_at = time.time()
                    if task.status != "killed":
                        task.status = "completed" if proc.returncode == 0 else "failed"
                    self._procs.pop(task.id, None)
                if on_complete is not None:
                    on_complete(task)

            threading.Thread(target=_wait_proc, daemon=True).start()
        else:
            assert fn is not None

            def _run_fn() -> None:
                try:
                    res = fn()
                    with self._lock:
                        task.stdout = str(res) if res is not None else ""
                        task.returncode = 0
                        task.finished_at = time.time()
                        if task.status != "killed" and not cancel_ev.is_set():
                            task.status = "completed"
                except Exception as exc:
                    with self._lock:
                        task.stderr = str(exc)
                        task.returncode = 1
                        task.finished_at = time.time()
                        if task.status != "killed":
                            task.status = "failed"

            threading.Thread(target=_run_fn, daemon=True).start()

        return task

    def get_task(self, task_id: str) -> RunningTask | None:
        return self.tasks.get(task_id)

    def list_tasks(self, *, status: str | None = None) -> list[RunningTask]:
        with self._lock:
            vals = list(self.tasks.values())
        if status is not None:
            return [t for t in vals if t.status == status]
        return vals

    def kill_task(self, task_id: str, *, force: bool = False) -> RunningTask:
        with self._lock:
            task = self.tasks.get(task_id)
            if task is None:
                raise AIEcosystemError(f"RunningTask '{task_id}' not found")
            ev = self._cancel_flags.get(task_id)
            if ev is not None:
                ev.set()
            proc = self._procs.get(task_id)
            if proc is not None and proc.poll() is None:
                if force:
                    proc.kill()
                else:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            task.status = "killed"
            task.finished_at = time.time()
            return task

    def run_job_now(self, job_id: str) -> RunningTask:
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise AIEcosystemError(f"CronJob '{job_id}' not found")
            now = time.time()
            job.last_run_at = now
            job.run_count += 1
            job.last_status = "running"
            job.next_run_at = self._compute_next_run(job, now)
            if job.max_runs is not None and job.run_count >= job.max_runs:
                job.enabled = False
                job.next_run_at = None
            self._save_job(job)

        if job.kind == "command" and job.command:
            def _on_cmd_done(done_task: RunningTask) -> None:
                with self._lock:
                    job.last_status = done_task.status
                    job.last_output = (done_task.stdout or "")[:2000]
                    job.last_error = (done_task.stderr or None) if done_task.returncode != 0 else None
                    self._save_job(job)

            t = self.start_task(
                job.name,
                command=job.command,
                job_id=job.id,
                metadata=job.metadata,
                on_complete=_on_cmd_done,
            )
            return t

        def _exec_job() -> str:
            try:
                if job.kind == "callable" and job.id in self._callables:
                    out = str(self._callables[job.id]())
                elif job.kind == "tool" and job.tool_name and self._tool_executor is not None:
                    out = self._tool_executor(job.tool_name, job.tool_args)
                elif job.kind == "agent" and job.prompt and self._agent_executor is not None:
                    out = self._agent_executor(job.prompt)
                else:
                    raise AIEcosystemError(f"No executor bound for CronJob '{job.id}' ({job.kind})")
                with self._lock:
                    job.last_status = "completed"
                    job.last_output = out[:2000]
                    job.last_error = None
                    self._save_job(job)
                return out
            except Exception as exc:
                with self._lock:
                    job.last_status = "failed"
                    job.last_error = str(exc)
                    self._save_job(job)
                raise

        return self.start_task(job.name, fn=_exec_job, job_id=job.id, metadata=job.metadata)

    def tick(self, *, now: float | None = None) -> list[RunningTask]:
        """Evaluate all enabled jobs and launch any whose next_run_at <= now."""
        ts = now if now is not None else time.time()
        due_ids: list[str] = []
        with self._lock:
            for job in self.jobs.values():
                if job.enabled and job.next_run_at is not None and job.next_run_at <= ts:
                    due_ids.append(job.id)
        return [self.run_job_now(jid) for jid in due_ids]

    def start_scheduler(self, *, poll_interval: float = 1.0) -> None:
        with self._lock:
            if self._sched_thread is not None and self._sched_thread.is_alive():
                return
            self._stop_event.clear()

            def _loop() -> None:
                while not self._stop_event.is_set():
                    try:
                        self.tick()
                    except Exception:
                        pass
                    self._stop_event.wait(poll_interval)

            self._sched_thread = threading.Thread(target=_loop, daemon=True, name="aieco-cron")
            self._sched_thread.start()

    def stop_scheduler(self) -> None:
        self._stop_event.set()
        if self._sched_thread is not None and self._sched_thread.is_alive():
            self._sched_thread.join(timeout=3.0)
        self._sched_thread = None

    # --- Agent Tools ---

    def to_tools(self) -> list[Tool]:
        """Expose Cron & Background Task management tools to Agents and CLI."""

        def cron_schedule(
            name: str,
            command: str | None = None,
            prompt: str | None = None,
            cron: str | None = None,
            interval_seconds: float | None = None,
            metadata: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            j = self.schedule(
                name,
                command=command,
                prompt=prompt,
                cron=cron,
                interval_seconds=interval_seconds,
                metadata=metadata,
            )
            return {
                "id": j.id,
                "name": j.name,
                "kind": j.kind,
                "next_run_at": j.next_run_at,
                "metadata": j.metadata,
            }

        def cron_list(include_disabled: bool = True) -> list[dict[str, Any]]:
            return [
                {
                    "id": j.id,
                    "name": j.name,
                    "kind": j.kind,
                    "cron": j.cron,
                    "interval_seconds": j.interval_seconds,
                    "enabled": j.enabled,
                    "run_count": j.run_count,
                    "last_status": j.last_status,
                    "metadata": j.metadata,
                }
                for j in self.list_jobs(include_disabled=include_disabled)
            ]

        def task_run(
            name: str,
            command: str,
            metadata: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            t = self.start_task(name, command=command, metadata=metadata)
            return {"id": t.id, "name": t.name, "pid": t.pid, "status": t.status}

        def task_list(status: str | None = None) -> list[dict[str, Any]]:
            return [
                {
                    "id": t.id,
                    "name": t.name,
                    "pid": t.pid,
                    "status": t.status,
                    "returncode": t.returncode,
                    "metadata": t.metadata,
                }
                for t in self.list_tasks(status=status)
            ]

        def task_kill(task_id: str, force: bool = False) -> dict[str, Any]:
            t = self.kill_task(task_id, force=force)
            return {"id": t.id, "status": t.status}

        return [
            Tool(
                name="cron_schedule",
                description="Schedule a recurring cron or interval task with metadata.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "command": {"type": "string"},
                        "prompt": {"type": "string"},
                        "cron": {"type": "string"},
                        "interval_seconds": {"type": "number"},
                        "metadata": {"type": "object"},
                    },
                    "required": ["name"],
                },
                fn=cron_schedule,
            ),
            Tool(
                name="cron_list",
                description="List scheduled cron jobs and their status/metadata.",
                parameters={
                    "type": "object",
                    "properties": {"include_disabled": {"type": "boolean"}},
                    "required": [],
                },
                fn=cron_list,
            ),
            Tool(
                name="cron_pause",
                description="Pause a scheduled cron job by job_id.",
                parameters={
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}},
                    "required": ["job_id"],
                },
                fn=lambda job_id: {"id": self.pause_job(job_id).id, "enabled": False},
            ),
            Tool(
                name="cron_resume",
                description="Resume a paused cron job by job_id.",
                parameters={
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}},
                    "required": ["job_id"],
                },
                fn=lambda job_id: {"id": self.resume_job(job_id).id, "enabled": True},
            ),
            Tool(
                name="cron_remove",
                description="Delete a scheduled cron job by job_id.",
                parameters={
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}},
                    "required": ["job_id"],
                },
                fn=lambda job_id: (self.remove_job(job_id), {"removed": job_id})[1],
            ),
            Tool(
                name="task_run",
                description="Start a background command task with metadata.",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "command": {"type": "string"},
                        "metadata": {"type": "object"},
                    },
                    "required": ["name", "command"],
                },
                fn=task_run,
            ),
            Tool(
                name="task_list",
                description="List background running/completed/killed tasks.",
                parameters={
                    "type": "object",
                    "properties": {"status": {"type": "string"}},
                    "required": [],
                },
                fn=task_list,
            ),
            Tool(
                name="task_kill",
                description="Kill a running background task by task_id.",
                parameters={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string"},
                        "force": {"type": "boolean"},
                    },
                    "required": ["task_id"],
                },
                fn=task_kill,
            ),
        ]
