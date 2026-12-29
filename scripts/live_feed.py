"""Lightweight real-time activity feed writer for the SysHackAI live dashboard."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = ROOT / ".cache"


def emit_live_event(
    stage: str,
    message: str,
    *,
    task_id: str = "",
    status: str = "running",
    progress: int | None = None,
    total: int | None = None,
    code_preview: str = "",
    cache_dir: Path = DEFAULT_CACHE,
) -> None:
    """Write current live state + append an event line so the UI updates every second."""
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        now = time.time()
        payload: dict[str, Any] = {
            "ts": now,
            "stage": stage,
            "task_id": task_id,
            "status": status,
            "message": message,
            "progress": progress,
            "total": total,
        }
        if code_preview:
            payload["code_preview"] = code_preview[:800]

        act_path = cache_dir / "live_activity.json"
        tmp_path = cache_dir / f"live_activity.{os.getpid()}.tmp"
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        for _ in range(5):
            try:
                os.replace(tmp_path, act_path)
                break
            except PermissionError:
                time.sleep(0.02)

        ev_path = cache_dir / "live_events.jsonl"
        with ev_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            f.flush()
    except OSError:
        pass
