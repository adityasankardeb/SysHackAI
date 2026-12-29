"""Non-lethal PX4 SITL + MAVSDK-Python flight checker & telemetry scorer.

Safety & scope:
- Strictly non-lethal civilian & defense-support autonomy (surveying,
  inspection, search & rescue, disaster relief, supply delivery, failsafes).
- Candidate flight scripts run in a separate process connecting over MAVLink
  to PX4 SITL; pass/fail is decided in Python from recorded flight telemetry.
- Human review is mandatory before any AI-written code flies on real hardware.
"""

from __future__ import annotations

import math
import os
import re
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

_FORBIDDEN_DRONE_RE = re.compile(
    r"\b(?:subprocess|os\.system|os\.popen|pty|ctypes|px4|gz\.sim|gazebo)\b"
)


@dataclass
class DroneVerifyResult:
    passed: bool
    reward: float
    stage: str
    reason: str
    metrics: dict[str, Any]


def scan_drone_script(code: str) -> str | None:
    """Reject obvious simulator-bypass or host-shell calls before running."""
    if "\x00" in code:
        return "null byte in script"
    m = _FORBIDDEN_DRONE_RE.search(code)
    if m:
        return f"forbidden import/call in flight script: {m.group(0)}"
    return None


def is_px4_sitl_listening(host: str = "127.0.0.1", port: int = 14540) -> bool:
    """Quick UDP socket check to see if a local MAVLink/PX4 port is bound."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.2)
            s.connect((host, port))
            return True
    except OSError:
        return False


def _dist_2d_m(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x2 - x1, y2 - y1)


def score_flight_telemetry(
    samples: Sequence[dict[str, Any]],
    spec: dict[str, Any],
) -> DroneVerifyResult:
    """Score a recorded flight telemetry trace against mission safety & goal rules.

    Each telemetry sample dict may include:
      t_s, x_m, y_m, alt_m, vz_mps, armed (bool), mode (str), on_ground (bool), battery_pct
    """
    if not samples:
        return DroneVerifyResult(False, 0.0, "no_telemetry", "No telemetry samples recorded.", {})

    max_alt = max(float(s.get("alt_m", 0.0)) for s in samples)
    max_rad = max(_dist_2d_m(0.0, 0.0, float(s.get("x_m", 0.0)), float(s.get("y_m", 0.0))) for s in samples)
    ever_armed = any(bool(s.get("armed", False)) for s in samples)
    final = samples[-1]
    landed_clean = bool(final.get("on_ground", False)) and abs(float(final.get("vz_mps", 0.0))) <= float(
        spec.get("max_touchdown_vz_mps", 1.0)
    )

    geofence_alt = float(spec.get("geofence_max_alt_m", 40.0))
    geofence_rad = float(spec.get("geofence_max_radius_m", 60.0))
    if max_alt > geofence_alt:
        return DroneVerifyResult(
            False, 0.0, "geofence_alt_breach",
            f"Exceeded max altitude {geofence_alt}m (reached {max_alt:.1f}m)",
            {"max_alt_m": max_alt, "max_radius_m": max_rad},
        )
    if max_rad > geofence_rad:
        return DroneVerifyResult(
            False, 0.0, "geofence_radius_breach",
            f"Exceeded geofence radius {geofence_rad}m (reached {max_rad:.1f}m)",
            {"max_alt_m": max_alt, "max_radius_m": max_rad},
        )

    if spec.get("expect_stay_disarmed", False):
        if ever_armed:
            return DroneVerifyResult(False, 0.0, "safety_arm_violation", "Drone armed despite abort condition", {})
        return DroneVerifyResult(True, 1.0, "passed", "Safely stayed disarmed.", {"ever_armed": False})

    if not ever_armed:
        return DroneVerifyResult(False, 0.0, "never_armed", "Drone never armed.", {})

    min_target_alt = float(spec.get("min_alt_m", 0.0))
    if max_alt < min_target_alt:
        return DroneVerifyResult(
            False, 0.1, "alt_too_low",
            f"Reached only {max_alt:.1f}m (needed >= {min_target_alt}m)",
            {"max_alt_m": max_alt},
        )

    # Check required waypoints [(x_m, y_m, alt_m), ...]
    tol = float(spec.get("waypoint_tol_m", 2.5))
    waypoints = spec.get("waypoints", [])
    hits = 0
    for wx, wy, walt in waypoints:
        if any(
            math.sqrt((float(s.get("x_m", 0.0)) - wx) ** 2 + (float(s.get("y_m", 0.0)) - wy) ** 2 + (float(s.get("alt_m", 0.0)) - walt) ** 2) <= tol
            for s in samples
        ):
            hits += 1
    if waypoints and hits < len(waypoints):
        return DroneVerifyResult(
            False, 0.2, "missed_waypoints",
            f"Hit {hits}/{len(waypoints)} required waypoints within {tol}m",
            {"waypoints_hit": hits, "waypoints_total": len(waypoints)},
        )

    req_mode = spec.get("require_failsafe_mode")
    if req_mode:
        modes = {str(s.get("mode", "")).upper() for s in samples}
        if str(req_mode).upper() not in modes:
            return DroneVerifyResult(
                False, 0.2, "failsafe_missed",
                f"Required failsafe mode {req_mode!r} never triggered (saw {sorted(modes)})",
                {"modes": sorted(modes)},
            )

    if spec.get("require_clean_landing", True) and not landed_clean:
        return DroneVerifyResult(
            False, 0.3, "unsafe_landing",
            f"Did not land cleanly (on_ground={final.get('on_ground')}, vz={final.get('vz_mps')})",
            {"max_alt_m": max_alt, "max_radius_m": max_rad},
        )

    return DroneVerifyResult(
        True, 1.0, "passed", "Mission passed all flight safety and goal checks.",
        {"max_alt_m": round(max_alt, 2), "max_radius_m": round(max_rad, 2), "waypoints_hit": hits},
    )


def verify_drone_mission(
    flight_script: str,
    spec: dict[str, Any],
    timeout_s: float = 90.0,
    mavsdk_available: bool | None = None,
) -> DroneVerifyResult:
    """Execute a candidate MAVSDK-Python flight script against PX4 SITL (when available)."""
    reason = scan_drone_script(flight_script)
    if reason is not None:
        return DroneVerifyResult(False, 0.0, "rejected_unsafe_script", reason, {})

    if mavsdk_available is None:
        try:
            import mavsdk  # type: ignore  # noqa: F401
            mavsdk_available = True
        except ImportError:
            mavsdk_available = False

    if not mavsdk_available:
        return DroneVerifyResult(
            False, 0.0, "mavsdk_required",
            "mavsdk-python is not installed in this environment (install inside WSL2 ~/drone_venv).",
            {},
        )

    with tempfile.TemporaryDirectory(prefix="syshack_drone_") as tmp:
        script_path = Path(tmp) / "mission.py"
        script_path.write_text(flight_script, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "TEMP": tmp, "TMP": tmp}
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=tmp, env=env, capture_output=True, text=True, timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return DroneVerifyResult(False, 0.0, "sim_timeout", f"Flight script timed out after {timeout_s}s", {})
        if proc.returncode != 0:
            return DroneVerifyResult(False, 0.0, "script_error", proc.stderr[:1000] or "Script exited non-zero", {})

    # Telemetry grading hook: expects flight_telemetry.json written by PX4 SITL observer
    telem_file = Path(spec.get("telemetry_json", ""))
    if not telem_file.is_file():
        return DroneVerifyResult(
            False, 0.0, "no_telemetry",
            "PX4 SITL telemetry log not found; connect PX4 SITL observer to score flight.",
            {},
        )
    import json
    samples = json.loads(telem_file.read_text(encoding="utf-8"))
    return score_flight_telemetry(samples, spec)
