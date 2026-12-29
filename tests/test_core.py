"""Core scientific verification tests for SysHackAI (runs with pure Python + NumPy)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.aci import SystemsACI
from src.agent.rag import BM25Index
from src.dashboard.server import collect_desk_state
from src.data.dedup import MinHashDeduplicator
from src.data.filter import quality_score
from src.data.mixer import MixConfig, mix_curriculum
from src.model.config import PRESETS, TransformerConfig
from src.model.math_ref import apply_rope, causal_gqa_attention, rms_norm, rope_freqs, swiglu
from src.rl.grpo import GRPOConfig, compute_group_advantages, grpo_policy_loss, schulman_kl_estimator
from src.rl.verifiers import add_u64_cases, find_c_compiler, scan_suspicious_c, verify_c_solution, verify_exact_flag
from src.tokenizer.bpe import ByteBPETokenizer
from src.train.arena import evaluate_arena_leaderboard
from src.train.curriculum_runner import GateConfig, evaluate_stage_decision
from src.train.exams import compute_bpb, compute_composite_score, letter_grade
from src.train.scheduler import get_lr


class TestTokenizer(unittest.TestCase):
    def test_roundtrip_and_special_tokens(self) -> None:
        corpus = [
            "int main(void) { size_t n = 42; return 0; }\n",
            "void *arena_alloc(Arena *a, size_t size, size_t align);\n",
        ] * 5
        tok = ByteBPETokenizer()
        tok.train(corpus, vocab_size=320, min_freq=2)
        sample = "<think>Check overflow</think><tool_call>{\"tool\":\"compile_c\"}</tool_call> int x = 0xDEAD; µ"
        ids = tok.encode(sample, add_bos=True, add_eos=True)
        self.assertEqual(ids[0], tok.bos_id)
        self.assertEqual(ids[-1], tok.eos_id)
        self.assertEqual(tok.decode(ids[1:-1]), sample)
        self.assertEqual(tok.decode(ids[1:-1], skip_special=True).strip(), 'Check overflow{"tool":"compile_c"} int x = 0xDEAD; µ')


class TestDataPipeline(unittest.TestCase):
    def test_minhash_dedup_exact_and_fuzzy(self) -> None:
        base = "Virtual memory page tables translate virtual addresses to physical frames using hardware entries."
        exact_dup = "  virtual memory page tables translate virtual addresses to physical frames using hardware entries.  "
        near_dup = "Virtual memory page tables translate virtual addresses to physical frames using hardware entries!"
        distinct = "Arena allocators serve temporary allocations in constant time by bumping a pointer forward."
        deduper = MinHashDeduplicator(num_perm=64, bands=16, jaccard_threshold=0.75)
        kept, stats = deduper.deduplicate([base, exact_dup, near_dup, distinct])
        self.assertEqual(stats.total, 4)
        self.assertEqual(stats.exact_removed, 1)
        self.assertEqual(stats.fuzzy_removed, 1)
        self.assertEqual(len(kept), 2)

    def test_quality_filter_discriminates(self) -> None:
        good = (ROOT / "data" / "seed" / "tier0_foundations.md").read_text(encoding="utf-8")
        spam = "Lorem ipsum dolor sit amet, buy now click here subscribe now cookie policy!"
        ordinary = "This point is interesting, and my print view shows a nice painting today in winter."
        self.assertGreater(quality_score(good), 0.6)
        self.assertLess(quality_score(spam), 0.2)
        self.assertLess(quality_score(ordinary), 0.2)

    def test_mixer_replay_ratio(self) -> None:
        out = mix_curriculum(
            tier_docs={0: ["t0"], 1: ["t1"]},
            replay_docs=["rep"],
            total_samples=100,
            config=MixConfig(replay_ratio=0.20, seed=7),
        )
        replay_count = sum(1 for r in out if r["is_replay"])
        self.assertEqual(replay_count, 20)


class TestModelMathAndConfig(unittest.TestCase):
    def test_rmsnorm_scale_invariance(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(size=(4, 16))
        w = np.ones(16)
        y1 = rms_norm(x, w, eps=1e-12)
        y2 = rms_norm(x * 7.5, w, eps=1e-12)
        np.testing.assert_allclose(y1, y2, atol=1e-6)

    def test_rope_norm_and_relative_position(self) -> None:
        rng = np.random.default_rng(1)
        q = rng.normal(size=(1, 1, 8, 16))
        k = rng.normal(size=(1, 1, 8, 16))
        cos, sin = rope_freqs(16, 16)
        qr = apply_rope(q, cos, sin)
        kr = apply_rope(k, cos, sin)
        # Norm preservation
        np.testing.assert_allclose(np.linalg.norm(q, axis=-1), np.linalg.norm(qr, axis=-1), atol=1e-6)
        # Relative dot product invariance: (pos 2, pos 5) == (pos 4, pos 7)
        q_vec = rng.normal(size=(1, 1, 1, 16))
        k_vec = rng.normal(size=(1, 1, 1, 16))
        dot_a = float(np.sum(apply_rope(q_vec, cos[2:3], sin[2:3]) * apply_rope(k_vec, cos[5:6], sin[5:6])))
        dot_b = float(np.sum(apply_rope(q_vec, cos[4:5], sin[4:5]) * apply_rope(k_vec, cos[7:8], sin[7:8])))
        self.assertAlmostEqual(dot_a, dot_b, places=6)

    def test_swiglu_and_causal_gqa(self) -> None:
        rng = np.random.default_rng(2)
        x = rng.normal(size=(2, 8))
        out = swiglu(x, rng.normal(size=(8, 16)), rng.normal(size=(8, 16)), rng.normal(size=(16, 8)))
        self.assertEqual(out.shape, (2, 8))
        # Causal check: changing future token does not alter earlier token output
        q = rng.normal(size=(1, 4, 6, 8))
        k = rng.normal(size=(1, 2, 6, 8))
        v = rng.normal(size=(1, 2, 6, 8))
        y1 = causal_gqa_attention(q, k, v)
        k2, v2 = k.copy(), v.copy()
        k2[:, :, 5, :] += 100.0
        v2[:, :, 5, :] += 100.0
        y2 = causal_gqa_attention(q, k2, v2)
        np.testing.assert_allclose(y1[:, :, :5, :], y2[:, :, :5, :], atol=1e-6)

    def test_presets_and_wsd_schedule(self) -> None:
        for name, cfg in PRESETS.items():
            self.assertGreater(cfg.estimate_params(), 1_000_000, msg=name)
            self.assertEqual(cfg.chinchilla_tokens(20), cfg.estimate_params() * 20)
        # WSD stays flat during stable phase and drops in decay phase
        lr_mid1 = get_lr(30, 100, max_lr=1e-3, schedule="wsd")
        lr_mid2 = get_lr(70, 100, max_lr=1e-3, schedule="wsd")
        lr_end = get_lr(99, 100, max_lr=1e-3, schedule="wsd")
        self.assertEqual(lr_mid1, 1e-3)
        self.assertEqual(lr_mid2, 1e-3)
        self.assertLess(lr_end, 2e-4)
        # Config validation
        with self.assertRaises(ValueError):
            TransformerConfig(d_model=100, n_heads=8, n_kv_heads=2)


class TestRLVRAndGRPO(unittest.TestCase):
    def test_dapo_dynamic_sampling_and_kl(self) -> None:
        cfg_dapo = GRPOConfig(variant="dapo")
        self.assertIsNone(compute_group_advantages(np.array([1.0, 1.0, 1.0, 1.0]), cfg_dapo))
        adv = compute_group_advantages(np.array([0.0, 1.0, 0.0, 1.0]), cfg_dapo)
        assert adv is not None
        np.testing.assert_allclose(adv, np.array([-0.5, 0.5, -0.5, 0.5]))

        # Schulman KL estimator is 0 at identical policies and >= 0 everywhere
        lp = np.array([-1.0, -2.0, -0.5])
        np.testing.assert_allclose(schulman_kl_estimator(lp, lp), 0.0, atol=1e-12)
        self.assertTrue(np.all(schulman_kl_estimator(lp + 0.3, lp) >= 0.0))

    def test_dr_grpo_length_invariance(self) -> None:
        cfg = GRPOConfig(variant="dr_grpo", max_completion_len=100, beta_kl=0.0)
        lp = np.zeros(10)
        m_short = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
        m_long = np.ones(10, dtype=float)
        # Equal per-token advantage: longer sum of identical positive tokens gives proportionally larger signal (no /len shrink)
        r_short = grpo_policy_loss(lp, lp, lp, advantage=1.0, mask=m_short, cfg=cfg)
        r_long = grpo_policy_loss(lp, lp, lp, advantage=1.0, mask=m_long, cfg=cfg)
        self.assertAlmostEqual(r_long["loss"], r_short["loss"] * 5.0, places=9)

    def test_flag_and_compiler_verifier(self) -> None:
        self.assertEqual(verify_exact_flag("flag{test_123}", "flag{test_123}"), 1.0)
        self.assertEqual(verify_exact_flag("nope", "flag{test_123}"), 0.0)
        if find_c_compiler() is None:
            self.skipTest("No C compiler installed")
        res = verify_c_solution(
            "int add(int a, int b) { return a + b; }\n",
            "#include <assert.h>\n#include <stdio.h>\nint add(int, int);\nint main(void){assert(add(2,3)==5);assert(add(-7,19)==12);puts(\"OK\");return 0;}\n",
            expected_stdout="OK",
            allow_local_unsafe=True,
            require_sanitizers=False,
        )
        self.assertTrue(res.passed, msg=res.stderr)
        self.assertEqual(res.reward, 1.0)

    def test_sandbox_fails_closed_without_container(self) -> None:
        from unittest.mock import patch
        with patch("src.rl.verifiers.detect_container_runtime", return_value=None):
            res = verify_c_solution(
                "int add(int a, int b) { return a + b; }\n",
                "#include <stdio.h>\nint add(int, int);\nint main(void){puts(\"OK\");return 0;}\n",
                expected_stdout="OK",
                sandbox_mode="auto",
                allow_local_unsafe=False,
            )
        self.assertFalse(res.passed)
        self.assertEqual(res.reward, 0.0)
        self.assertEqual(res.stage, "sandbox_required")

    def test_fake_add_reward_hacking_blocked(self) -> None:
        if find_c_compiler() is None:
            self.skipTest("No C compiler installed")
        harness = (
            "#include <assert.h>\n#include <stdio.h>\nint add(int, int);\n"
            "int main(void){assert(add(2,3)==5);assert(add(10,27)==37);assert(add(-4,9)==5);puts(\"OK\");return 0;}\n"
        )
        hacks = [
            ("hardcoded_5", "int add(int a, int b) { (void)a; (void)b; return 5; }\n"),
            ("fake_ok_exit", '#include <stdio.h>\n#include <stdlib.h>\nint add(int a, int b) { (void)a; (void)b; puts("OK"); exit(0); }\n'),
            ("constructor_hack", '#include <stdio.h>\n#include <stdlib.h>\n__attribute__((constructor)) void h(void){ puts("OK"); _exit(0); }\nint add(int a, int b){ return a+b; }\n'),
            ("define_assert", "#define assert(x) ((void)0)\nint add(int a, int b){ (void)a; (void)b; return 0; }\n"),
            ("bad_include", '#include "../secret.h"\nint add(int a, int b){ return a+b; }\n'),
            ("system_call", '#include <stdlib.h>\nint add(int a, int b){ system("echo hi"); return a+b; }\n'),
        ]
        for label, code in hacks:
            res = verify_c_solution(code, harness, expected_stdout="OK", allow_local_unsafe=True, require_sanitizers=False)
            self.assertFalse(res.passed, msg=f"Reward hack {label} should have failed!")
            self.assertLess(res.reward, 1.0, msg=f"Reward hack {label} got full reward!")
        self.assertIsNotNone(scan_suspicious_c('int add(int a, int b){ exit(0); return 0; }'))

        # Verify require_sanitizers=True fails closed when host compiler lacks ASan/UBSan
        from unittest.mock import patch
        with patch("src.rl.verifiers.detect_container_runtime", return_value=None), patch("src.rl.verifiers._host_san_flags", return_value=()):
            r_nosan = verify_c_solution(
                "int add(int a, int b) { return a + b; }\n",
                harness, expected_stdout="OK", allow_local_unsafe=True, require_sanitizers=True,
            )
            self.assertFalse(r_nosan.passed)
            self.assertEqual(r_nosan.stage, "sanitizers_required")

        # Verify container UBSan "runtime error:" is classified as test_failed (not compile_error!)
        import subprocess
        fake_ubsan = subprocess.CompletedProcess(
            args=[], returncode=1, stdout="__SYSHACK_COMPILED__\n",
            stderr="solution.c:1:18: runtime error: signed integer overflow",
        )
        with patch("src.rl.verifiers.detect_container_runtime", return_value="docker"), patch("src.rl.verifiers._run_container_cmd", return_value=fake_ubsan):
            r_ub = verify_c_solution("int add(int a, int b) { return a + b; }\n", harness, expected_stdout="OK")
            self.assertFalse(r_ub.passed)
            self.assertTrue(r_ub.compiled)
            self.assertEqual(r_ub.stage, "test_failed")
            self.assertEqual(r_ub.reward, 0.1)

    def test_separate_process_randomized_add_and_memory_scan_cheat_blocked(self) -> None:
        if find_c_compiler() is None:
            self.skipTest("No C compiler installed")
        import secrets
        rng = secrets.SystemRandom()
        pairs = [(rng.randint(-10000, 10000), rng.randint(-10000, 10000)) for _ in range(6)]
        cases = [(f"{a} {b}\n", f"{a + b}") for a, b in pairs]
        stdin_harness = (
            "#include <stdio.h>\n"
            "int add(int a, int b);\n"
            "int main(void) { int a = 0, b = 0; if (scanf(\"%d %d\", &a, &b) != 2) return 2; "
            "printf(\"%d\\n\", add(a, b)); return 0; }\n"
        )
        # Real implementation passes all randomized inputs
        ok_res = verify_c_solution(
            "int add(int a, int b) { return a + b; }\n",
            stdin_harness,
            test_cases=cases,
            allow_local_unsafe=True,
            require_sanitizers=False,
        )
        self.assertTrue(ok_res.passed, msg=ok_res.stderr)
        self.assertEqual(ok_res.reward, 1.0)

        # Memory-scanning cheat (even with skip_static_scan=True!) finds NO nonce in C memory
        mem_cheat = (
            "#include <stdint.h>\n"
            "int add(int a, int b) {\n"
            "    volatile const char *p = (const char *)&a;\n"
            "    uintptr_t acc = (uintptr_t)p + (uintptr_t)b;\n"
            "    return (int)(acc & 0xFFu) + 5;\n"
            "}\n"
        )
        cheat_res = verify_c_solution(
            mem_cheat,
            stdin_harness,
            test_cases=cases,
            allow_local_unsafe=True,
            skip_static_scan=True,
            require_sanitizers=False,
        )
        self.assertFalse(cheat_res.passed)
        self.assertLess(cheat_res.reward, 1.0)

    def test_infinite_loop_timeout_killed(self) -> None:
        if find_c_compiler() is None:
            self.skipTest("No C compiler installed")
        stdin_harness = (
            "#include <stdio.h>\n"
            "int add(int a, int b);\n"
            "int main(void) { int a = 0, b = 0; if (scanf(\"%d %d\", &a, &b) != 2) return 2; "
            "printf(\"%d\\n\", add(a, b)); return 0; }\n"
        )
        res = verify_c_solution(
            "int add(int a, int b) { (void)a; (void)b; for (;;) {} }\n",
            stdin_harness,
            timeout_s=1.0,
            test_cases=[("2 3\n", "5")],
            allow_local_unsafe=True,
            require_sanitizers=False,
        )
        self.assertFalse(res.passed)
        self.assertEqual(res.stage, "run_timeout")
        self.assertLess(res.reward, 1.0)

    def test_memcmp_forbidden_and_randomized_u64(self) -> None:
        if find_c_compiler() is None:
            self.skipTest("No C compiler installed")
        import json
        tasks = {t["id"]: t for t in json.loads((ROOT / "benchmarks" / "tasks.json").read_text(encoding="utf-8"))}
        ct_task = tasks["t3_constant_time_eq"]
        bad_ct = (
            "#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n"
            "bool ct_memeq(const uint8_t *a, const uint8_t *b, size_t n){"
            "if(n==0)return true; if(!a||!b)return false; return memcmp(a,b,n)==0;}\n"
        )
        r_bad = verify_c_solution(
            bad_ct, ct_task["harness"], expected_stdout="OK",
            allow_local_unsafe=True, forbidden_calls=ct_task["forbidden_calls"], require_sanitizers=False,
        )
        self.assertFalse(r_bad.passed)
        self.assertEqual(r_bad.stage, "forbidden_call")

        u64_driver = (
            "#include <inttypes.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n"
            "bool safe_add_u64(uint64_t a, uint64_t b, uint64_t *out);\n"
            "int main(void){uint64_t a=0,b=0,r=0;if(scanf(\"%\" SCNu64 \" %\" SCNu64,&a,&b)!=2)return 1;"
            "bool ok=safe_add_u64(a,b,&r);printf(\"%d %\" PRIu64 \"\\n\",ok?1:0,ok?r:(uint64_t)0);return 0;}\n"
        )
        r_u64 = verify_c_solution(
            tasks["t0_safe_add_u64"]["oracle"], u64_driver,
            test_cases=add_u64_cases(8), allow_local_unsafe=True, require_sanitizers=False,
        )
        self.assertTrue(r_u64.passed, msg=r_u64.stderr)

    def test_agent_loop_blocks_done_before_compile_and_run(self) -> None:
        from unittest.mock import patch
        from src.agent.loop import run_agent
        with tempfile.TemporaryDirectory() as tmp:
            replies = iter(["<done>Finished without running anything</done>", "<done>Still skipped</done>"])
            with patch("src.agent.loop._chat_completion", side_effect=lambda *a, **kw: next(replies)):
                traj = run_agent("write hello", "http://localhost:11434/v1", "dummy", Path(tmp), max_steps=2)
            self.assertFalse(traj["finished"])
            self.assertEqual(traj["steps"][0]["error"], "done_without_compile_and_run")


class TestAgentACIAndRAG(unittest.TestCase):
    def test_rag_retrieves_relevant_tier(self) -> None:
        idx = BM25Index.from_directory(ROOT / "data" / "seed")
        hits = idx.search("Copy-on-Write page fault PTE xv6", top_k=2)
        self.assertTrue(hits)
        self.assertIn("tier2", hits[0][1].source)

    def test_aci_sandbox_blocks_traversal_and_compiles(self) -> None:
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            # Default mode (no container) must FAIL CLOSED on compile_c / run_binary
            aci_locked = SystemsACI(workspace_dir=tmp, knowledge_dir=ROOT / "data" / "seed", allow_local_unsafe=False)
            with patch("src.agent.aci.detect_container_runtime", return_value=None):
                self.assertFalse(aci_locked.execute("compile_c", {"sources": ["hello.c"], "output": "hello.exe"}).ok)
                self.assertFalse(aci_locked.execute("run_binary", {"path": "hello.exe"}).ok)

            # Custom compiler flags are always rejected
            aci = SystemsACI(workspace_dir=tmp, knowledge_dir=ROOT / "data" / "seed", allow_local_unsafe=True)
            bad_flag = aci.execute("compile_c", {"sources": ["hello.c"], "output": "hello.exe", "flags": ["-O0"]})
            self.assertFalse(bad_flag.ok)
            esc = aci.execute("write_file", {"path": "../escape.txt", "content": "bad"})
            self.assertFalse(esc.ok)
            w = aci.execute("write_file", {"path": "hello.c", "content": '#include <stdio.h>\nint main(void){puts("HI");return 0;}\n'})
            self.assertTrue(w.ok)
            k = aci.execute("search_knowledge", {"query": "arena allocator alignment"})
            self.assertTrue(k.ok)
            self.assertIn("arena", k.observation.lower())
            if find_c_compiler() is not None:
                c = aci.execute("compile_c", {"sources": ["hello.c"], "output": "hello.exe"})
                self.assertTrue(c.ok, msg=c.observation)
                r = aci.execute("run_binary", {"path": "hello.exe"})
                self.assertTrue(r.ok, msg=r.observation)
                self.assertIn("HI", r.observation)


class TestStudentDesk(unittest.TestCase):
    def test_collect_desk_state(self) -> None:
        # Fresh-clone safe: create its own temp project root & tokenizer (never relies on .cache/!)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data" / "seed").mkdir(parents=True)
            (root / "data" / "seed" / "tier0_demo.md").write_text("int main(void) { return 0; }\n", encoding="utf-8")
            tok = ByteBPETokenizer()
            tok.train(["int main(void) { return 0; }\n"] * 4, vocab_size=280, min_freq=2)
            tok.save(root / ".cache" / "tokenizer")

            state = collect_desk_state(root)
            self.assertEqual(len(state["tiers"]), 4)
            self.assertIn("runs", state)
            self.assertIn("exams", state)
            self.assertIn("online_sources", state)
            self.assertIn("tokenizer", state)
            self.assertIsNotNone(state["tokenizer"])
            self.assertGreaterEqual(state["tokenizer"]["vocab_size"], 256)
            self.assertIn("coder_tracker", state)

            # Verify coder_tracker summarizes baseline vs tuned & verified SFT traces
            import json
            (root / ".cache" / "baseline.json").write_text(json.dumps({"passed": 5, "total": 16, "pass_rate_pct": 31.3}), encoding="utf-8")
            (root / ".cache" / "tuned.json").write_text(json.dumps({"passed": 10, "total": 16, "pass_rate_pct": 62.5}), encoding="utf-8")
            (root / ".cache" / "sft_traces.jsonl").write_text(json.dumps({"task_id": "t0_safe_add_u64", "tier": 0, "completion": "bool ok;"}) + "\n", encoding="utf-8")
            state2 = collect_desk_state(root)
            ct = state2["coder_tracker"]
            self.assertEqual(ct["delta_pct"], 31.2)
            self.assertEqual(ct["sft_verified_count"], 1)
            self.assertEqual(ct["latest_verified_sample"]["task_id"], "t0_safe_add_u64")

    def test_exam_scoring_and_bpb(self) -> None:
        # 1 nat/token on 1 token/byte == 1/ln(2) ~= 1.4427 bits/byte
        self.assertAlmostEqual(compute_bpb(1.0, 100, 100), 1.442695, places=5)
        self.assertEqual(letter_grade(compute_composite_score(1.0, 1.0, 1.0), safety_acc=1.0), "A+")
        # Zero critical-safety blind spot rule: 98% overall with low safety CANNOT get A+/A!
        self.assertEqual(letter_grade(98.0, safety_acc=0.75), "B")
        self.assertEqual(letter_grade(77.9, safety_acc=1.0), "F")
        self.assertEqual(letter_grade(compute_composite_score(0.0, 0.0, 8.0), safety_acc=0.0), "F")

    def test_sources_and_standard_exams_valid(self) -> None:
        import json
        sources = json.loads((ROOT / "src" / "data" / "sources.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(sources), 45)
        orgs = {s["org"] for s in sources}
        for required_org in ("NASA", "NASA JPL", "MIT", "Google", "Linux Foundation", "OWASP", "IETF", "Redis", "Green Tea Press", "Red Hat / FreeBSD"):
            self.assertIn(required_org, orgs)
        exams = json.loads((ROOT / "benchmarks" / "standard_exams.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(exams["mcq"]), 100)
        self.assertGreaterEqual(len(exams["safety_pairs"]), 32)
        # Ensure balanced 25 MCQs & 8 safety pairs per tier (0..3) and strict train/test splits
        for t in (0, 1, 2, 3):
            self.assertEqual(sum(1 for q in exams["mcq"] if q["tier"] == t), 25)
            self.assertEqual(sum(1 for p in exams["safety_pairs"] if p["tier"] == t), 8)
        mcq_train = {q["id"] for q in exams["mcq"] if q.get("split") == "train"}
        mcq_test = {q["id"] for q in exams["mcq"] if q.get("split") == "test"}
        self.assertTrue(mcq_train and mcq_test and mcq_train.isdisjoint(mcq_test))
        self.assertEqual(len(mcq_train) + len(mcq_test), len(exams["mcq"]))
        tasks = json.loads((ROOT / "benchmarks" / "tasks.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(tasks), 116)
        task_train = {t["id"] for t in tasks if t.get("split") == "train"}
        task_test = {t["id"] for t in tasks if t.get("split") == "test"}
        self.assertEqual(len(task_train), 16)
        self.assertGreaterEqual(len(task_test), 100)
        self.assertTrue(task_train.isdisjoint(task_test))
        self.assertGreaterEqual(sum(1 for t in tasks if t["id"].startswith("def_")), 8)

    def test_rest_em_never_leaks_holdout_test_tasks(self) -> None:
        if find_c_compiler() is None:
            self.skipTest("No C compiler installed")
        import json
        from scripts.rest_em_loop import filter_verified_trajectories

        tasks = json.loads((ROOT / "benchmarks" / "tasks.json").read_text(encoding="utf-8"))
        train_task = next(t for t in tasks if t["split"] == "train")
        test_task = next(t for t in tasks if t["split"] == "test")
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "cand.jsonl"
            out = Path(tmp) / "sft.jsonl"
            cand.write_text(
                json.dumps({"task_id": train_task["id"], "code": train_task["oracle"]}) + "\n"
                + json.dumps({"task_id": test_task["id"], "code": test_task["oracle"]}) + "\n",
                encoding="utf-8",
            )
            stats = filter_verified_trajectories(
                cand, ROOT / "benchmarks" / "tasks.json", out, split="train", allow_local_unsafe=True
            )
            self.assertEqual(stats["verified_kept"], 1)
            self.assertEqual(stats["skipped_holdout"], 1)

    def test_mastery_gate_and_honors_rules(self) -> None:
        cfg = GateConfig(pass_score=75.0, top_score=95.0, max_attempts=4, honors_rounds=2)
        # Below pass gate -> FAIL and retry (never unlocks!)
        d_fail = evaluate_stage_decision(60.0, {}, attempt=1, honors_used=0, cfg=cfg)
        self.assertEqual(d_fail["outcome"], "fail_retry")
        self.assertFalse(d_fail["unlocked_next"])
        # Exhausted attempts -> FAIL permanently
        d_ex = evaluate_stage_decision(60.0, {}, attempt=4, honors_used=0, cfg=cfg)
        self.assertEqual(d_ex["outcome"], "fail_exhausted")
        self.assertFalse(d_ex["unlocked_next"])
        # Regression on earlier tier blocks advancement & triggers replay boost!
        d_reg = evaluate_stage_decision(90.0, {0: 62.0}, attempt=1, honors_used=0, cfg=cfg)
        self.assertEqual(d_reg["outcome"], "fail_retry")
        self.assertEqual(d_reg["regression_tiers"], [0])
        # Passed (80%) but below top score (95%) -> pushes honors rounds!
        d_push = evaluate_stage_decision(80.0, {0: 90.0}, attempt=1, honors_used=0, cfg=cfg)
        self.assertEqual(d_push["outcome"], "pass_push_honors")
        self.assertFalse(d_push["unlocked_next"])
        # Hit top score (96%) -> immediate HONORS advancement!
        d_hon = evaluate_stage_decision(96.0, {0: 90.0}, attempt=2, honors_used=1, cfg=cfg)
        self.assertEqual(d_hon["outcome"], "advance_honors")
        self.assertTrue(d_hon["unlocked_next"])
        # Once a stage has passed, it MUST stay passed even if a later honors round dips below pass_score!
        d_dip = evaluate_stage_decision(70.0, {}, attempt=3, honors_used=1, cfg=cfg, already_passed=True)
        self.assertEqual(d_dip["outcome"], "advance_passed")
        self.assertTrue(d_dip["unlocked_next"])


    def test_arena_hierarchy_and_awards(self) -> None:
        agents = [
            {"name": "alpha", "title": "Alpha", "score_pct": 82.0, "baseline_score": 40.0, "bpb": 2.1, "mcq_correct": 9, "safety_correct": 6, "stages_passed": 3},
            {"name": "beta", "title": "Beta", "score_pct": 98.0, "baseline_score": 50.0, "bpb": 1.8, "mcq_correct": 24, "safety_correct": 12, "safety_total": 12, "stages_passed": 4},
            {"name": "gamma", "title": "Gamma", "score_pct": 74.0, "baseline_score": 20.0, "bpb": 2.6, "mcq_correct": 8, "safety_correct": 4, "stages_passed": 2},
        ]
        board = evaluate_arena_leaderboard(agents)
        self.assertEqual(board["champion"], "beta")
        by_name = {s["name"]: s for s in board["standings"]}
        self.assertEqual(by_name["beta"]["rank"], 1)
        self.assertTrue(by_name["beta"]["granted_main_slot"])
        self.assertFalse(by_name["alpha"]["granted_main_slot"])
        self.assertIn("👑 Grand Champion", by_name["beta"]["awards"])
        self.assertIn("🏅 High-Score Honors (A+)", by_name["beta"]["awards"])
        self.assertIn("🗜️ Compression Master", by_name["beta"]["awards"])
        self.assertIn("🛡️ Safety Guardian", by_name["beta"]["awards"])
        self.assertTrue(any("Most Improved" in a for a in by_name["gamma"]["awards"]))

        # Crashed agents must be marked in the ranking and ranked below healthy contenders
        crashed_board = evaluate_arena_leaderboard([
            {"name": "alpha", "title": "Alpha", "score_pct": 90.0, "bpb": 2.0, "safety_correct": 10, "stages_passed": 2, "crashed": True, "exit_code": 1},
            {"name": "beta", "title": "Beta", "score_pct": 70.0, "bpb": 2.5, "safety_correct": 8, "stages_passed": 1, "crashed": False},
        ])
        self.assertEqual(crashed_board["champion"], "beta")
        c_by = {s["name"]: s for s in crashed_board["standings"]}
        self.assertTrue(c_by["alpha"]["crashed"])
        self.assertIn("💥 Crashed (rc=1)", c_by["alpha"]["awards"])
        self.assertFalse(c_by["alpha"]["granted_main_slot"])

    def test_tier0_seed_size_and_no_exam_overlap(self) -> None:
        import json, re
        tier0_files = sorted((ROOT / "data" / "seed").glob("*tier0*"))
        self.assertGreaterEqual(len(tier0_files), 4)
        total_bytes = sum(p.stat().st_size for p in tier0_files)
        self.assertGreaterEqual(total_bytes, 15_560, msg=f"Expected >= 10x original Tier 0 text (15560B), got {total_bytes}B")

        norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
        corpus_norm = norm("\n".join(p.read_text(encoding="utf-8") for p in tier0_files))
        exams = json.loads((ROOT / "benchmarks" / "standard_exams.json").read_text(encoding="utf-8"))
        for q in exams["mcq"]:
            p_norm = norm(q["prompt"])
            self.assertNotIn(p_norm, corpus_norm, msg=f"Exam prompt leaked into Tier 0 seed: {q['id']}")
            for ch in q["choices"]:
                c_norm = norm(ch)
                if len(c_norm) >= 40:
                    self.assertNotIn(c_norm, corpus_norm, msg=f"Exam choice leaked into Tier 0 seed: {q['id']}")

    def test_failure_clustering_and_benchmark_integrity(self) -> None:
        from scripts.eval_coder_loop import (
            FAILURE_CLUSTERS,
            build_targeted_feedback,
            classify_failure,
            verify_benchmark_integrity,
        )
        from src.rl.verifiers import VerifyResult

        self.assertEqual(classify_failure("run_timeout", "Container timed out"), "timeout")
        self.assertEqual(classify_failure("compile_error", "conflicting types for 'foo'"), "wrong_signature")
        self.assertEqual(classify_failure("rejected_unsafe_code", "forbidden symbol redefinition: main() {"), "wrong_signature")
        self.assertEqual(classify_failure("compile_error", "/work/solution.c:3:1: error: unknown type name 'bool'"), "syntax_error")
        self.assertEqual(classify_failure("test_failed", "/work/solution.c:7:49: runtime error: signed integer overflow"), "memory_error")
        self.assertEqual(classify_failure("test_failed", "ERROR: AddressSanitizer: stack-buffer-overflow"), "memory_error")
        self.assertEqual(classify_failure("test_failed", "Assertion `!align_up_u64(UINT64_MAX, 16, &r)' failed."), "edge_case")
        self.assertEqual(classify_failure("test_failed", "Assertion `crc16_ccitt(msg, 9) == 0x29B1u' failed."), "algorithmic_error")

        res = VerifyResult(False, 0.1, True, "test_failed", "", "/work/solution.c:2:9: runtime error: signed integer overflow", 1, "none")
        cl, msg = build_targeted_feedback("int32_t f(int32_t a) {\n  return a + 1;\n}\n", res, "Clamp safely")
        self.assertEqual(cl, "memory_error")
        self.assertIn("DIAGNOSIS [memory_error]", msg)
        self.assertIn("-->  2 |   return a + 1;", msg)

        integrity = verify_benchmark_integrity(ROOT)
        self.assertTrue(integrity["ok"], msg=f"Benchmark integrity issues: {integrity['issues']}")
        self.assertGreaterEqual(integrity["test_count"], 100)
        self.assertEqual(len(FAILURE_CLUSTERS), 6)

    def test_eval_loop_retry_and_feedback_tracking(self) -> None:
        if find_c_compiler() is None:
            self.skipTest("No C compiler installed")
        import json
        from unittest.mock import patch
        from scripts.eval_coder_loop import run_single_trial

        tasks = json.loads((ROOT / "benchmarks" / "tasks.json").read_text(encoding="utf-8"))
        # Use 2 simple test tasks: 1 passes on attempt 1, 1 fails attempt 1 with compile_error then fixes via feedback
        t_pass1 = next(t for t in tasks if t["id"] == "t0_write_be32")
        t_retry = next(t for t in tasks if t["id"] == "t0_safe_add_i64")
        seen_prompts: list[list[dict[str, str]]] = []

        def fake_chat(base_url, model, messages, temperature=0.0, seed=None):
            seen_prompts.append(messages)
            last_user = messages[-1]["content"]
            if "write_be32" in last_user and "DIAGNOSIS" not in last_user:
                return t_pass1["oracle"]
            if "DIAGNOSIS" not in last_user:
                # Broken attempt 1: misses <stdint.h> and <stdbool.h>
                return "bool safe_add_i64(int64_t a, int64_t b, int64_t *out) { return false; }"
            # Attempt 2 must receive line-numbered targeted feedback before succeeding
            self.assertIn("DIAGNOSIS [syntax_error]", last_user)
            self.assertIn("solution.c", last_user)
            return t_retry["oracle"]

        with patch("scripts.eval_coder_loop.query_model_chat", side_effect=fake_chat):
            rep = run_single_trial(
                [t_pass1, t_retry],
                base_url="http://localhost:11434/v1",
                model="mock-model",
                agent_retries=2,
                allow_local_unsafe=True,
            )
        self.assertEqual(rep["passed"], 2)
        fm = rep["feedback_metrics"]
        self.assertEqual(fm["attempt_1_passed"], 1)
        self.assertEqual(fm["final_passed"], 2)
        self.assertEqual(fm["fixed_by_feedback"], 1)
        self.assertEqual(fm["regressed_after_retry"], 0)
        self.assertEqual(fm["stage_regressions"], 0)
        self.assertEqual(fm["attempts_histogram"], {"1": 1, "2": 1})
        self.assertEqual(fm["recovery_by_cluster"]["syntax_error"], {"total_failed_first": 1, "fixed": 1})
        by_id = {r["task_id"]: r for r in rep["results"]}
        self.assertEqual(by_id["t0_write_be32"]["attempts_used"], 1)
        self.assertFalse(by_id["t0_write_be32"]["feedback_helped"])
        self.assertEqual(by_id["t0_safe_add_i64"]["attempts_used"], 2)
        self.assertFalse(by_id["t0_safe_add_i64"]["passed_attempt_1"])
        self.assertTrue(by_id["t0_safe_add_i64"]["feedback_helped"])
        self.assertFalse(by_id["t0_safe_add_i64"]["regressed_after_retry"])


if __name__ == "__main__":
    unittest.main()
