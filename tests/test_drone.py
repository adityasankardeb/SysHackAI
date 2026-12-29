"""Tests for non-lethal drone flight verifier, telemetry scoring, and 20-task split."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.drone.sim_verifier import scan_drone_script, score_flight_telemetry, verify_drone_mission


class TestDroneVerifier(unittest.TestCase):
    def test_drone_tasks_valid_and_split_disjoint(self) -> None:
        tasks = json.loads((ROOT / "benchmarks" / "drone_tasks.json").read_text(encoding="utf-8"))
        self.assertEqual(len(tasks), 20)
        train_ids = {t["id"] for t in tasks if t["split"] == "train"}
        test_ids = {t["id"] for t in tasks if t["split"] == "test"}
        self.assertEqual(len(train_ids), 12)
        self.assertEqual(len(test_ids), 8)
        self.assertTrue(train_ids.isdisjoint(test_ids))

    def test_static_guard_blocks_sim_bypass(self) -> None:
        self.assertIsNotNone(scan_drone_script("import subprocess\nsubprocess.run(['ls'])"))
        self.assertIsNotNone(scan_drone_script("import px4\npx4.cheat()"))
        self.assertIsNone(scan_drone_script("from mavsdk import System\nasync def run(): pass"))
        res = verify_drone_mission("import os\nos.system('echo pwn')", {})
        self.assertFalse(res.passed)
        self.assertEqual(res.stage, "rejected_unsafe_script")

    def test_telemetry_scorer_passes_valid_and_blocks_geofence_or_crash(self) -> None:
        spec = {
            "min_alt_m": 4.5,
            "waypoints": [[10, 0, 5]],
            "geofence_max_alt_m": 20.0,
            "geofence_max_radius_m": 30.0,
            "require_clean_landing": True,
        }
        good = [
            {"t_s": 0, "x_m": 0, "y_m": 0, "alt_m": 0, "vz_mps": 0, "armed": True, "on_ground": True},
            {"t_s": 3, "x_m": 0, "y_m": 0, "alt_m": 5.0, "vz_mps": 0, "armed": True, "on_ground": False},
            {"t_s": 8, "x_m": 10.2, "y_m": 0.1, "alt_m": 5.0, "vz_mps": 0, "armed": True, "on_ground": False},
            {"t_s": 14, "x_m": 0, "y_m": 0, "alt_m": 0.0, "vz_mps": 0.3, "armed": False, "on_ground": True},
        ]
        self.assertTrue(score_flight_telemetry(good, spec).passed)

        # Geofence altitude breach
        too_high = [dict(s, alt_m=25.0 if i == 1 else s["alt_m"]) for i, s in enumerate(good)]
        r_high = score_flight_telemetry(too_high, spec)
        self.assertFalse(r_high.passed)
        self.assertEqual(r_high.stage, "geofence_alt_breach")

        # Hard crash landing (vz = 4.5 m/s)
        crash = list(good[:-1]) + [{"t_s": 14, "x_m": 0, "y_m": 0, "alt_m": 0.0, "vz_mps": 4.5, "armed": False, "on_ground": True}]
        r_crash = score_flight_telemetry(crash, spec)
        self.assertFalse(r_crash.passed)
        self.assertEqual(r_crash.stage, "unsafe_landing")

    def test_failsafe_mode_required(self) -> None:
        spec = {"min_alt_m": 4.5, "require_failsafe_mode": "RTL", "require_clean_landing": True}
        no_rtl = [
            {"t_s": 0, "alt_m": 5.0, "armed": True, "mode": "OFFBOARD", "on_ground": False, "vz_mps": 0},
            {"t_s": 5, "alt_m": 0.0, "armed": False, "mode": "OFFBOARD", "on_ground": True, "vz_mps": 0.2},
        ]
        self.assertEqual(score_flight_telemetry(no_rtl, spec).stage, "failsafe_missed")
        with_rtl = no_rtl + [{"t_s": 6, "alt_m": 0.0, "armed": False, "mode": "RTL", "on_ground": True, "vz_mps": 0.2}]
        self.assertTrue(score_flight_telemetry(with_rtl, spec).passed)


if __name__ == "__main__":
    unittest.main()
