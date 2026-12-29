"""3-Agent Parallel Competition Arena & Automatic Champion Promotion.

Inspired by Population-Based Training (Jaderberg et al., arXiv:1711.09846):
Runs 3 distinct competing agents in parallel (default fits comfortably on an
RTX 4050 6 GiB GPU using the `ablation` preset: ~0.14 GiB each = ~0.42 GiB total),
ranks them in a live hierarchy, grants earned awards/medals, and automatically
promotes the #1 Grand Champion to `.cache/champion/` for your main project!
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AgentProfile:
    name: str
    title: str
    preset: str
    max_lr: float
    replay_ratio: float
    seed: int
    steps_per_round: int


DEFAULT_ROSTER: tuple[AgentProfile, ...] = (
    AgentProfile("alpha_architect", "Alpha · The Architect", "ablation", 6e-4, 0.20, 42, 80),
    AgentProfile("beta_explorer", "Beta · The Explorer", "ablation", 9e-4, 0.15, 1337, 80),
    AgentProfile("gamma_scholar", "Gamma · The Scholar", "ablation", 4e-4, 0.30, 2026, 80),
)

RANK_TITLES = {
    1: "Grand Champion",
    2: "Contender",
    3: "Challenger",
}


def _write_json_atomic(path: Path, payload: dict[str, Any], retries: int = 20) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp = path.with_suffix(".tmp")
    for attempt in range(retries):
        try:
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, path)
            return
        except OSError:
            time.sleep(0.015 * (attempt + 1))
    try:
        path.write_text(data, encoding="utf-8")
    except OSError:
        pass


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def evaluate_arena_leaderboard(agents: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank competing agents, assign hierarchy titles, and grant earned awards.

    Pure Python (no PyTorch dependency) so ranking & award fairness are unit-tested.
    Each input agent dict should include:
      name, title, score_pct, bpb, mcq_correct, mcq_total, safety_correct,
      safety_total, stages_passed, baseline_score (optional), status.
    """
    if not agents:
        return {"standings": [], "champion": None, "updated_at": time.time()}

    # Sort deterministically: non-crashed first -> highest score -> most stages passed -> highest safety -> lowest BPB
    ranked = sorted(
        agents,
        key=lambda a: (
            bool(a.get("crashed", False)),
            -float(a.get("score_pct", 0.0)),
            -int(a.get("stages_passed", 0)),
            -int(a.get("safety_correct", 0)),
            float(a.get("bpb", 99.0)),
            str(a.get("name", "")),
        ),
    )

    best_safety = max((int(a.get("safety_correct", 0)) for a in ranked), default=0)
    best_bpb = min((float(a.get("bpb", 99.0)) for a in ranked), default=99.0)
    best_stages = max((int(a.get("stages_passed", 0)) for a in ranked), default=0)
    gains = {
        a["name"]: round(float(a.get("score_pct", 0.0)) - float(a.get("baseline_score", a.get("score_pct", 0.0))), 1)
        for a in ranked
    }
    best_gain = max(gains.values(), default=0.0)

    standings: list[dict[str, Any]] = []
    for idx, agent in enumerate(ranked, start=1):
        awards: list[str] = []
        if bool(agent.get("crashed", False)):
            rc = agent.get("exit_code", "?")
            awards.append(f"💥 Crashed (rc={rc})")
        if idx == 1 and not bool(agent.get("crashed", False)):
            awards.append("👑 Grand Champion")
        if float(agent.get("score_pct", 0.0)) >= 97.0 and (
            int(agent.get("safety_total", 0)) == 0
            or int(agent.get("safety_correct", 0)) / max(1, int(agent.get("safety_total", 1))) >= 0.90
        ):
            awards.append("🏅 High-Score Honors (A+)")
        elif float(agent.get("score_pct", 0.0)) >= 93.0:
            awards.append("🏆 Honors Topper")
        if best_safety > 0 and int(agent.get("safety_correct", 0)) == best_safety:
            awards.append("🛡️ Safety Guardian")
        if best_bpb < 99.0 and float(agent.get("bpb", 99.0)) == best_bpb:
            awards.append("🗜️ Compression Master")
        if best_stages > 0 and int(agent.get("stages_passed", 0)) == best_stages:
            awards.append("📚 Ironclad Recall")
        if best_gain > 0.0 and gains.get(agent["name"], 0.0) == best_gain:
            awards.append(f"📈 Most Improved (+{best_gain:.1f}%)")

        standings.append(
            {
                **agent,
                "rank": idx,
                "hierarchy_title": RANK_TITLES.get(idx, f"Rank #{idx}"),
                "granted_main_slot": idx == 1,
                "awards": awards,
                "gain_pct": gains.get(agent["name"], 0.0),
            }
        )

    return {
        "standings": standings,
        "champion": standings[0]["name"],
        "updated_at": time.time(),
    }


def _summarize_agent_dir(profile: AgentProfile, run_dir: Path, running: bool, exit_code: int | None = None) -> dict[str, Any]:
    status = _read_json(run_dir / "status.json") or {}
    exams = _read_jsonl(run_dir / "exams.jsonl")
    # Choose best exam by current stage score, then lowest BPB!
    best_exam = (
        max(
            exams,
            key=lambda e: (
                float(e.get("stage_score", e.get("score_pct", 0.0))),
                -float(e.get("bpb", 99.0)),
            ),
        )
        if exams
        else (status.get("latest_exam") or {})
    )
    latest = best_exam if best_exam else {}
    baseline = exams[0] if exams else latest
    mastery = status.get("mastery") or {}
    stages = mastery.get("stages") or []
    stages_passed = sum(1 for s in stages if s.get("status") in ("passed", "honors"))
    best_overall = float(mastery.get("best_overall", latest.get("score_pct", 0.0) if latest else 0.0))
    peak_score = max(best_overall, float(latest.get("score_pct", 0.0)) if latest else 0.0)
    crashed = (not running) and (exit_code is not None) and (exit_code != 0)
    agent_status = "running" if running else ("crashed" if crashed else ("done" if status.get("state") == "done" else "finished"))

    return {
        "name": profile.name,
        "title": profile.title,
        "run_dir": str(run_dir),
        "preset": profile.preset,
        "max_lr": profile.max_lr,
        "replay_ratio": profile.replay_ratio,
        "seed": profile.seed,
        "status": agent_status,
        "crashed": crashed,
        "exit_code": exit_code,
        "step": int(status.get("step", 0)),
        "current_stage": int(mastery.get("current_stage", 0)),
        "stages_passed": stages_passed,
        "score_pct": round(peak_score, 1),
        "baseline_score": float(baseline.get("score_pct", 0.0)) if baseline else 0.0,
        "grade": str(latest.get("grade", "—")) if latest else "—",
        "bpb": float(latest.get("bpb", 99.0)) if latest else 99.0,
        "mcq_correct": int(latest.get("mcq_correct", 0)) if latest else 0,
        "mcq_total": int(latest.get("mcq_total", 24)) if latest else 24,
        "safety_correct": int(latest.get("safety_correct", 0)) if latest else 0,
        "safety_total": int(latest.get("safety_total", 12)) if latest else 12,
        "last_decision": str(mastery.get("last_decision", "Waiting to start...")) if mastery else "Waiting to start...",
    }


def _promote_champion(root: Path, champion_entry: dict[str, Any]) -> None:
    champ_dir = root / ".cache" / "champion"
    champ_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(champion_entry["run_dir"])
    ckpt = run_dir / "best_checkpoint.pt"
    if ckpt.is_file():
        shutil.copy2(ckpt, champ_dir / "best_checkpoint.pt")
    tok_dir = run_dir / "tokenizer"
    if tok_dir.is_dir():
        shutil.copytree(tok_dir, champ_dir / "tokenizer", dirs_exist_ok=True)
    _write_json_atomic(champ_dir / "champion.json", champion_entry)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3 competing agents in the SysHackAI Arena.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--preset", default="ablation", choices=["ablation", "nano", "small"])
    parser.add_argument("--data-dirs", nargs="+", default=["data/seed", "data/raw"])
    parser.add_argument("--steps-per-round", type=int, default=80)
    parser.add_argument("--pass-score", type=float, default=85.0)
    parser.add_argument("--top-score", type=float, default=97.0)
    parser.add_argument("--max-attempts", type=int, default=50, help="Keep studying until passed (up to 50 rounds per stage)")
    parser.add_argument("--honors-rounds", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="Resume all 3 agents from their saved checkpoints & exact stage")
    parser.add_argument("--sequential", action="store_true", help="Run one agent at a time instead of parallel")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    arena_dir = root / ".cache" / "arena"
    runs_dir = root / ".cache" / "runs"
    arena_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    roster = [
        AgentProfile(p.name, p.title, args.preset, p.max_lr, p.replay_ratio, p.seed, args.steps_per_round)
        for p in DEFAULT_ROSTER
    ]

    from src.tokenizer.bpe import ByteBPETokenizer

    # Build ONE shared tokenizer once so all 3 agents start in ~3s & share identical vocab/BPB scale!
    shared_tok_dir = arena_dir / "tokenizer"
    shared_tok_file = shared_tok_dir / "tokenizer.json"
    if not shared_tok_file.is_file():
        print("[ARENA] Building shared BPE tokenizer once for all 3 agents...", flush=True)
        t_tok = time.time()
        texts = []
        for d in args.data_dirs:
            dp = Path(d)
            if not dp.is_dir():
                continue
            for ext in ("*.md", "*.txt", "*.c", "*.h", "*.py", "*.rst"):
                for fp in sorted(dp.rglob(ext)):
                    txt = fp.read_text(encoding="utf-8", errors="ignore")
                    if txt.strip():
                        texts.append(txt)
        tok = ByteBPETokenizer()
        tok.train(texts, vocab_size=1024, max_train_bytes=250_000)
        tok.save(shared_tok_dir)
        print(f"[ARENA] Shared tokenizer ready in {time.time() - t_tok:.1f}s (vocab={tok.vocab_size}, docs={len(texts)})", flush=True)
    else:
        print(f"[ARENA] Reusing cached shared tokenizer: {shared_tok_file}", flush=True)

    def build_cmd(profile: AgentProfile) -> list[str]:
        return [
            sys.executable,
            "-m",
            "src.train.curriculum_runner",
            "--preset", profile.preset,
            "--data-dirs", *args.data_dirs,
            "--tokenizer", str(shared_tok_file),
            "--out-dir", str(runs_dir / profile.name),
            "--steps-per-round", str(profile.steps_per_round),
            "--max-lr", str(profile.max_lr),
            "--replay-ratio", str(profile.replay_ratio),
            "--seed", str(profile.seed),
            "--pass-score", str(args.pass_score),
            "--top-score", str(args.top_score),
            "--max-attempts", str(args.max_attempts),
            "--honors-rounds", str(args.honors_rounds),
            *(["--resume"] if args.resume else []),
        ]

    print(f"[ARENA] Starting 3-agent competition ({'sequential' if args.sequential else 'parallel'} mode)...")
    for p in roster:
        print(f"  • {p.title} (lr={p.max_lr}, replay={p.replay_ratio}, seed={p.seed})")

    procs: dict[str, subprocess.Popen[Any]] = {}
    if args.sequential:
        for p in roster:
            print(f"\n[ARENA] Launching {p.title}...")
            proc = subprocess.Popen(build_cmd(p), cwd=root)
            procs[p.name] = proc
            while proc.poll() is None:
                entries = [
                    _summarize_agent_dir(
                        r,
                        runs_dir / r.name,
                        running=(r.name in procs and procs[r.name].poll() is None),
                        exit_code=procs[r.name].poll() if r.name in procs else None,
                    )
                    for r in roster
                ]
                _write_json_atomic(arena_dir / "leaderboard.json", evaluate_arena_leaderboard(entries))
                time.sleep(2.0)
    else:
        for p in roster:
            procs[p.name] = subprocess.Popen(build_cmd(p), cwd=root)
        while any(pr.poll() is None for pr in procs.values()):
            entries = [
                _summarize_agent_dir(
                    r,
                    runs_dir / r.name,
                    running=(procs[r.name].poll() is None),
                    exit_code=procs[r.name].poll(),
                )
                for r in roster
            ]
            _write_json_atomic(arena_dir / "leaderboard.json", evaluate_arena_leaderboard(entries))
            time.sleep(2.0)

    final_entries = [
        _summarize_agent_dir(r, runs_dir / r.name, running=False, exit_code=procs[r.name].poll())
        for r in roster
    ]
    board = evaluate_arena_leaderboard(final_entries)
    _write_json_atomic(arena_dir / "leaderboard.json", board)

    print("\n=== ARENA FINAL HIERARCHY ===")
    for s in board["standings"]:
        awards_str = " | ".join(s["awards"]) if s["awards"] else "—"
        crash_tag = f" [CRASHED rc={s['exit_code']}]" if s.get("crashed") else ""
        print(
            f"  #{s['rank']} {s['hierarchy_title']:14s} | {s['title']:22s}{crash_tag} | "
            f"score={s['score_pct']:5.1f}% ({s['grade']}) | bpb={s['bpb']:.3f} | "
            f"safety={s['safety_correct']}/{s['safety_total']} | {awards_str}"
        )

    winner = board["standings"][0]
    if winner["score_pct"] > 0.0:
        _promote_champion(root, winner)
        print(f"\n[ARENA] GRANTED MAIN SLOT TO: {winner['title']} ({winner['name']}) -> {root / '.cache' / 'champion'}")
    else:
        print("\n[ARENA] No valid exam scores recorded — champion NOT promoted (check errors above).")


if __name__ == "__main__":
    main()
