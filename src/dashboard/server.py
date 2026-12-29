"""Local web server for the SysHackAI Student Desk dashboard.

Pure Python stdlib (zero extra dependencies). Serves the cozy study-desk UI
and live JSON telemetry from `.cache/runs/`, `data/seed/`, and `.cache/bench_latest.json`.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

STATIC_DIR = Path(__file__).resolve().parent / "static"
mimetypes.add_type("model/gltf-binary", ".glb")


def _read_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _read_jsonl(path: Path, limit: int = 400) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return rows[-limit:]


def _infer_tier(name: str) -> int:
    lower = name.lower()
    for t in (0, 1, 2, 3):
        if f"tier{t}" in lower or f"tier_{t}" in lower:
            return t
    return 0


def _count_jsonl_rows(path: Path) -> tuple[int, dict[str, Any] | None]:
    if not path.is_file():
        return 0, None
    count = 0
    last_row: dict[str, Any] | None = None
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            count += 1
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    last_row = parsed
            except json.JSONDecodeError:
                continue
    except OSError:
        return 0, None
    return count, last_row


def _read_trainer_state(folder: Path) -> dict[str, Any] | None:
    if not folder.is_dir():
        return None
    candidates = [folder / "trainer_state.json"] + sorted(
        folder.glob("checkpoint-*/trainer_state.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for fp in candidates:
        data = _read_json(fp)
        if isinstance(data, dict):
            hist = data.get("log_history") or []
            last_loss = next((h.get("loss") for h in reversed(hist) if isinstance(h, dict) and "loss" in h), None)
            return {
                "step": int(data.get("global_step", 0)),
                "max_steps": int(data.get("max_steps", 0)),
                "epoch": data.get("epoch"),
                "loss": last_loss,
            }
    return None


def _collect_coder_tracker(root: Path) -> dict[str, Any]:
    """Summarize the real Coding & Non-Lethal Drone AI build loop in plain English."""
    cache = root / ".cache"
    baseline = None
    for name in ("baseline.json", "eval_before.json"):
        data = _read_json(cache / name)
        if isinstance(data, dict):
            baseline = data
            break

    tuned = None
    for name in ("tuned.json", "eval_after.json", "eval_latest.json"):
        data = _read_json(cache / name)
        if isinstance(data, dict):
            tuned = data
            break

    cand_count, last_cand = _count_jsonl_rows(cache / "candidates.jsonl")
    sft_count, last_sft = _count_jsonl_rows(cache / "sft_traces.jsonl")
    lora_state = _read_trainer_state(cache / "lora_out")
    grpo_state = _read_trainer_state(cache / "grpo_out")
    adapter_ready = (cache / "lora_out" / "adapter").is_dir()
    merged_ready = (cache / "merged").is_dir()
    drone_eval = _read_json(cache / "drone_eval_latest.json")
    live_activity = _read_json(cache / "live_activity.json")
    live_events = _read_jsonl(cache / "live_events.jsonl")[-25:]

    delta_pct = None
    if baseline and tuned and "pass_rate_pct" in baseline and "pass_rate_pct" in tuned:
        delta_pct = round(float(tuned["pass_rate_pct"]) - float(baseline["pass_rate_pct"]), 1)

    return {
        "baseline": baseline,
        "tuned": tuned,
        "delta_pct": delta_pct,
        "candidates_count": cand_count,
        "sft_verified_count": sft_count,
        "latest_verified_sample": last_sft or last_cand,
        "live_activity": live_activity if isinstance(live_activity, dict) else None,
        "live_events": live_events,
        "lora_state": lora_state,
        "grpo_state": grpo_state,
        "adapter_ready": adapter_ready,
        "merged_ready": merged_ready,
        "drone_eval": drone_eval if isinstance(drone_eval, dict) else None,
    }


def collect_desk_state(root: Path, requested_run: str | None = None) -> dict[str, Any]:
    """Assemble live study-desk state from disk (always honest, never fabricated)."""
    runs_dir = root / ".cache" / "runs"
    run_names: list[str] = []
    if runs_dir.is_dir():
        candidates = [p for p in runs_dir.iterdir() if p.is_dir()]
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        run_names = [p.name for p in candidates]

    active_run = requested_run if requested_run in run_names else (run_names[0] if run_names else None)
    status: dict[str, Any] | None = None
    metrics: list[dict[str, Any]] = []
    exams: list[dict[str, Any]] = []
    if active_run:
        rdir = runs_dir / active_run
        raw_status = _read_json(rdir / "status.json")
        if isinstance(raw_status, dict):
            status = raw_status
        metrics = _read_jsonl(rdir / "metrics.jsonl")
        exams = _read_jsonl(rdir / "exams.jsonl")
        if status is None and metrics:
            last = metrics[-1]
            status = {
                "run_name": active_run,
                "state": "studying",
                "step": last.get("step", 0),
                "total_steps": last.get("total_steps", last.get("step", 1)),
                "train_loss": last.get("train_loss"),
                "val_loss": last.get("val_loss"),
                "val_ppl": last.get("val_ppl"),
                "lr": last.get("lr"),
                "elapsed_s": last.get("elapsed_s", 0),
            }

    # Curriculum library books (actual files in data/seed/)
    seed_dir = root / "data" / "seed"
    tier_meta = {
        0: {"title": "Foundations", "subtitle": "C, bits, POSIX & safe I/O", "docs": [], "passed": 0, "total": 0},
        1: {"title": "Systems Prog.", "subtitle": "Arenas, rings & protocols", "docs": [], "passed": 0, "total": 0},
        2: {"title": "OS Internals", "subtitle": "Virtual mem, caches & traps", "docs": [], "passed": 0, "total": 0},
        3: {"title": "Defense & Audit", "subtitle": "Safety, fixes & mitigations", "docs": [], "passed": 0, "total": 0},
    }
    if seed_dir.is_dir():
        for fp in sorted(seed_dir.rglob("*.md")):
            t = _infer_tier(fp.name)
            tier_meta[t]["docs"].append({"name": fp.name, "bytes": fp.stat().st_size})

    # Attach latest benchmark scores if available
    bench = _read_json(root / ".cache" / "bench_latest.json")
    if isinstance(bench, dict):
        for t_str, counts in bench.get("by_tier", {}).items():
            t = int(t_str)
            if t in tier_meta and isinstance(counts, dict):
                tier_meta[t]["passed"] = int(counts.get("passed", 0))
                tier_meta[t]["total"] = int(counts.get("total", 0))

    # Tokenizer summary
    tok_info = None
    tok_path = root / ".cache" / "tokenizer" / "tokenizer.json"
    raw_tok = _read_json(tok_path)
    if isinstance(raw_tok, dict):
        merges = len(raw_tok.get("merges", []))
        special = len(raw_tok.get("special_tokens", []))
        tok_info = {"vocab_size": 256 + merges + special, "merges": merges}

    raw_manifest = _read_json(root / "data" / "raw" / "manifest.json")
    online_sources = raw_manifest.get("items", []) if isinstance(raw_manifest, dict) else []
    arena = _read_json(root / ".cache" / "arena" / "leaderboard.json")
    champion = _read_json(root / ".cache" / "champion" / "champion.json")
    capstone = _read_json(root / ".cache" / "capstone_latest.json")

    # Collect ALL 3 competing agents simultaneously (no manual switching!)
    all_agents: list[dict[str, Any]] = []
    for agent_key, agent_title, accent in (
        ("alpha_architect", "Alpha · The Architect", "#3b82b6"),
        ("beta_explorer", "Beta · The Explorer", "#d96b27"),
        ("gamma_scholar", "Gamma · The Scholar", "#279658"),
    ):
        adir = runs_dir / agent_key
        if not adir.is_dir():
            continue
        astatus = _read_json(adir / "status.json") or {}
        ametrics = _read_jsonl(adir / "metrics.jsonl", limit=120)
        aexams = _read_jsonl(adir / "exams.jsonl", limit=120)
        all_agents.append({
            "name": agent_key,
            "title": agent_title,
            "accent": accent,
            "status": astatus,
            "metrics": ametrics,
            "exams": aexams,
        })

    return {
        "runs": run_names,
        "active_run": active_run,
        "status": status,
        "metrics": metrics,
        "exams": exams,
        "all_agents": all_agents,
        "online_sources": online_sources,
        "arena": arena if isinstance(arena, dict) else None,
        "champion": champion if isinstance(champion, dict) else None,
        "capstone": capstone if isinstance(capstone, dict) else None,
        "tiers": [dict(id=k, **v) for k, v in sorted(tier_meta.items())],
        "tokenizer": tok_info,
        "benchmark": bench if isinstance(bench, dict) else None,
        "coder_tracker": _collect_coder_tracker(root),
    }


class _DeskHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: Any, project_root: Path, **kwargs: Any) -> None:
        self.project_root = project_root
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep terminal clean

    def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            qs = parse_qs(parsed.query)
            req_run = qs.get("run", [None])[0]
            self._send_json(collect_desk_state(self.project_root, requested_run=req_run))
            return

        if parsed.path in ("/", "/index.html"):
            fp = STATIC_DIR / "index.html"
        elif parsed.path in ("/house", "/house.html"):
            fp = STATIC_DIR / "house.html"
        else:
            rel = parsed.path.lstrip("/")
            fp = (STATIC_DIR / rel).resolve()
            if STATIC_DIR.resolve() not in fp.parents:
                self._send_json({"error": "forbidden"}, code=403)
                return

        if not fp.is_file():
            self._send_json({"error": "not found"}, code=404)
            return

        ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
        data = fp.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8" if ctype.startswith("text/") else ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the SysHackAI Student Desk web dashboard.")
    parser.add_argument("--root", default=".", help="Path to SysHackAI project root")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    handler = partial(_DeskHandler, project_root=root)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}"
    print(f"[Student Desk] Watching {root / '.cache' / 'runs'}")
    print(f"[Student Desk] Open in browser: {url}  (Press Ctrl+C to stop)")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Student Desk] Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
