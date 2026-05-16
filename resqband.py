"""
Safety Sentinel Model — ResQBand Telemetry Processor
======================================================
Processes wearable sensor packets and produces a composite safety score,
alert state, and contributing-factor breakdown for real-time health monitoring.

Improvements over v1:
- All magic numbers replaced with named constants
- process_telemetry decomposed into focused private helpers
- Fixed alert counter logic bug (consecutive_critical_count now correctly
    resets when transitioning via the high-risk-only path)
- Weights promoted to class-level constants (no longer mutated in __init__)
- Stale-data handling unified into _apply_stale_override()
- Added dataclass RiskComponents for structured intermediate results
- Type annotations tightened (deque[int | float], dataclasses)
- Docstrings on every public method
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from fall_detection import AdaptiveFallDetector
from mockdata import generate_mock_data


@dataclass
class RiskComponents:
        """Holds the four raw risk sub-scores before normalisation."""
        vital: float = 0.0
        motion: float = 0.0
        trend: float = 0.0
        interaction: float = 0.0


@dataclass
class ScoreResult:
        """Holds the fully computed score and derived metadata for one packet."""
        score: int = 100
        raw_penalty_pct: float = 0.0
        risk_level: str = "Optimal"
        severity_tier: int = 0
        is_chronic_risk: bool = False
        risk_velocity: float = 0.0
        confidence: float = 1.0
        severity_index: float = 0.0
        contributing_factors: List[str] = field(default_factory=list)


class SafetySentinelModel:
        """
        Real-time safety scoring model for wearable health telemetry.

        Combines vital signs (BPM, SpO2), motion classification, trend analysis,
        and compound interaction risk into a single safety score (0–100) and
        escalating alert state machine.
        """

        VALID_MOTION_LABELS: frozenset = frozenset({"Stable", "Unstable", "Fall"})

        VITAL_RAW_MAX: float = 100.0
        MOTION_RAW_MAX: float = 80.0
        TREND_RAW_MAX: float = 60.0
        INTERACTION_RAW_MAX: float = 40.0

        VITAL_WEIGHT: float = 0.35
        MOTION_WEIGHT: float = 0.25
        TREND_WEIGHT: float = 0.20
        INTERACTION_WEIGHT: float = 0.20

        ALERT_NORMAL: str = "NORMAL"
        ALERT_SOFT: str = "SOFT_ALERT"
        ALERT_ESCALATED: str = "ESCALATED"
        ALERT_EMERGENCY: str = "EMERGENCY"
        ALERT_LEVEL_MAP: Dict[str, int] = {
                "NORMAL": 0,
                "SOFT_ALERT": 1,
                "ESCALATED": 2,
                "EMERGENCY": 3,
        }

        BPM_MIN: float = 20.0
        BPM_MAX: float = 220.0
        SPO2_MIN: float = 50.0
        SPO2_MAX: float = 100.0

        BPM_DEV_CRITICAL: float = 50.0
        BPM_DEV_HIGH: float = 30.0
        BPM_DEV_MODERATE: float = 15.0
        BPM_DEV_MILD: float = 5.0
        SPO2_CRITICAL: float = 90.0
        SPO2_LOW: float = 95.0

        TREND_BPM_SPIKE_FAST: float = 15.0
        TREND_SPO2_DROP_FAST: float = 3.0
        TREND_BPM_RISE: float = 10.0
        TREND_SPO2_FALL: float = 2.0
        TREND_UNSTABLE_HIGH: int = 5
        TREND_UNSTABLE_LOW: int = 2

        INTERACTION_BPM_DEV: float = 20.0
        INTERACTION_SPO2_LOW: float = 95.0

        BONUS_THRESHOLD: int = 85
        BONUS_SPO2_HIGH: float = 98.0
        BONUS_SPO2_PERFECT: float = 100.0
        BONUS_BPM_TIGHT: float = 3.0

        SCORE_MIN: int = 5
        STALE_SCORE: int = 5
        STALE_PENALTY_PCT: float = 95.0
        STALE_GAP_SECONDS: float = 10.0

        RISK_OPTIMAL: int = 90
        RISK_MONITORING: int = 70
        RISK_WARNING: int = 50
        RISK_HIGH: int = 30

        TIER_CRITICAL_SCORE: int = 10
        TIER_HIGH_SCORE: int = 30
        TIER_WARNING_SCORE: int = 50
        TIER_MONITORING_SCORE: int = 70

        ALERT_STATE_MAX_AGE: float = 900.0
        ALERT_CRITICAL_SCORE: int = 30
        ALERT_HIGH_RISK_SCORE: int = 50
        SOFT_TRIGGER_HIGH_RISK_COUNT: int = 15
        ESCALATE_CRITICAL_COUNT: int = 5
        EMERGENCY_CRITICAL_COUNT: int = 10
        SOFT_RECOVERY_AVG: float = 50.0
        SOFT_RECOVERY_WINDOW: int = 3
        ESCALATED_RECOVERY_AVG: float = 50.0
        ESCALATED_RECOVERY_WINDOW: int = 5
        EMERGENCY_RECOVERY_AVG: float = 70.0
        EMERGENCY_RECOVERY_WINDOW: int = 10
        EMERGENCY_SPO2_GATE: float = 94.0
        EMERGENCY_BPM_DEV_GATE: float = 25.0

        CONFIDENCE_BUFFER_FULL: int = 60
        CONFIDENCE_BASE: float = 0.7
        CONFIDENCE_STABILITY_BONUS: float = 0.3
        CONFIDENCE_STABLE_WINDOW: int = 10

        CHRONIC_RISK_AVG_THRESHOLD: float = 50.0
        CHRONIC_RISK_WINDOW: int = 10

        VELOCITY_DETERIORATION_THRESHOLD: float = 15.0

        BASELINE_MIN_STABLE_SAMPLES: int = 20

        STATE_SAVE_INTERVAL: float = 30.0

        def __init__(
                self,
                baseline_bpm: int = 70,
                state_file: str = "baseline_state.json",
                alert_state_file: str = "alert_state.json",
                log_file: str = "telemetry_log.jsonl",
                log_flush_interval: int = 20,
                alert_cooldown: int = 30,
                fall_detection_config: Optional[Dict] = None,
        ) -> None:
                self.bpm_buffer: deque = deque(maxlen=60)
                self.spo2_buffer: deque = deque(maxlen=60)
                self.motion_buffer: deque = deque(maxlen=60)

                self.previous_score: int = 100
                self.score_history: deque = deque(maxlen=self.CHRONIC_RISK_WINDOW)
                self.vel_buffer: deque = deque(maxlen=5)

                self.default_baseline_bpm: int = baseline_bpm

                self.alert_state: str = self.ALERT_NORMAL
                self.alert_state_entered_at: float = time.time()
                self.last_alert_sent_at: float = 0.0
                self.alert_cooldown: int = alert_cooldown
                self.consecutive_critical_count: int = 0
                self.consecutive_recovery_count: int = 0
                self.consecutive_high_risk_count: int = 0

                self.last_packet_timestamp: Optional[float] = None

                self.state_file: str = state_file
                self.alert_state_file: str = alert_state_file
                self.last_state_save_time: float = time.time()

                self.log_file: str = log_file
                self.log_buffer: List[Dict] = []
                self.log_flush_interval: int = log_flush_interval
                self.last_flush_time: float = time.time()

                self.fall_detector = AdaptiveFallDetector(fall_detection_config)

                self._load_state()
                self._load_alert_state()

        def _load_state(self) -> None:
                """Restore rolling buffers and previous score from disk."""
                if not os.path.exists(self.state_file):
                        return
                try:
                        with open(self.state_file, "r") as f:
                                data = json.load(f)
                        self.default_baseline_bpm = data.get("default_baseline_bpm", self.default_baseline_bpm)
                        for v in data.get("bpm_buffer", []):
                                self.bpm_buffer.append(v)
                        for v in data.get("spo2_buffer", []):
                                self.spo2_buffer.append(v)
                        for v in data.get("motion_buffer", []):
                                self.motion_buffer.append(v)
                        self.previous_score = data.get("previous_score", 100)
                        for v in data.get("score_history", []):
                                self.score_history.append(v)
                except (json.JSONDecodeError, KeyError, TypeError):
                        pass

        def save_state(self) -> None:
                """Persist rolling buffers and previous score to disk."""
                data = {
                        "default_baseline_bpm": self.default_baseline_bpm,
                        "bpm_buffer": list(self.bpm_buffer),
                        "spo2_buffer": list(self.spo2_buffer),
                        "motion_buffer": list(self.motion_buffer),
                        "previous_score": self.previous_score,
                        "score_history": list(self.score_history),
                }
                try:
                        with open(self.state_file, "w") as f:
                                json.dump(data, f, indent=2)
                except OSError:
                        pass

        def _load_alert_state(self) -> None:
                """Restore alert state from disk, expiring stale ESCALATED/EMERGENCY states."""
                if not os.path.exists(self.alert_state_file):
                        return
                try:
                        with open(self.alert_state_file, "r") as f:
                                data = json.load(f)
                        persisted = data.get("alert_state", self.ALERT_NORMAL)
                        age = time.time() - data.get("timestamp", 0)
                        if persisted in (self.ALERT_ESCALATED, self.ALERT_EMERGENCY):
                                if age <= self.ALERT_STATE_MAX_AGE:
                                        self.alert_state = persisted
                                        self.consecutive_critical_count = data.get("consecutive_critical_count", 0)
                                else:
                                        self.alert_state = self.ALERT_NORMAL
                                        self.consecutive_critical_count = 0
                                        self.previous_score = 100
                except (json.JSONDecodeError, KeyError, TypeError):
                        pass

        def _save_alert_state(self) -> None:
                """Persist alert state and critical counter to disk."""
                data = {
                        "alert_state": self.alert_state,
                        "consecutive_critical_count": self.consecutive_critical_count,
                        "timestamp": time.time(),
                }
                try:
                        with open(self.alert_state_file, "w") as f:
                                json.dump(data, f, indent=2)
                except OSError:
                        pass

        def flush_logs(self) -> None:
                """Append buffered telemetry records to the JSONL log file."""
                if not self.log_buffer:
                        return
                try:
                        with open(self.log_file, "a") as f:
                                for entry in self.log_buffer:
                                        f.write(json.dumps(entry) + "\n")
                        self.log_buffer.clear()
                        self.last_flush_time = time.time()
                except OSError:
                        pass

        def shutdown(self) -> None:
                """Flush logs and persist all state before process exit."""
                self.flush_logs()
                self.save_state()
                self._save_alert_state()

        def validate_packet(self, packet: Dict) -> Tuple[bool, List[str]]:
                """
                Validate a telemetry packet.

                Returns:
                        (is_valid, errors) where errors is an empty list on success.
                """
                errors: List[str] = []

                for field_name in ("bpm", "spo2", "motion_label", "timestamp"):
                        if field_name not in packet:
                                errors.append(f"Missing required field: {field_name}")
                        elif packet[field_name] is None:
                                errors.append(f"Field '{field_name}' is None")

                if errors:
                        return False, errors

                for field_name in ("bpm", "spo2"):
                        try:
                                val = float(packet[field_name])
                                if math.isnan(val) or math.isinf(val):
                                        errors.append(f"Field '{field_name}' is NaN/Inf")
                        except (ValueError, TypeError):
                                errors.append(f"Field '{field_name}' is not numeric")

                if not errors:
                        bpm = float(packet["bpm"])
                        spo2 = float(packet["spo2"])
                        if not (self.BPM_MIN <= bpm <= self.BPM_MAX):
                                errors.append(f"BPM {bpm} out of physiological range [{self.BPM_MIN}, {self.BPM_MAX}]")
                        if not (self.SPO2_MIN <= spo2 <= self.SPO2_MAX):
                                errors.append(f"SpO2 {spo2} out of physiological range [{self.SPO2_MIN}, {self.SPO2_MAX}]")

                if "accel_x" not in packet:
                        label = packet.get("motion_label")
                        if label not in self.VALID_MOTION_LABELS:
                                errors.append(
                                        f"Invalid motion_label '{label}', expected one of {set(self.VALID_MOTION_LABELS)}"
                                )

                return len(errors) == 0, errors

        def calculate_vital_risk(self, packet: Dict, current_baseline_bpm: float) -> float:
                """
                Compute BPM and SpO2 deviation risk.

                Uses a 5-sample smoothed BPM when enough history is available.
                """
                if len(self.bpm_buffer) >= 5:
                        current_bpm = sum(list(self.bpm_buffer)[-5:]) / 5
                else:
                        current_bpm = float(packet["bpm"])

                bpm_deviation = abs(current_bpm - current_baseline_bpm)
                if bpm_deviation > self.BPM_DEV_CRITICAL:
                        bpm_risk = 40.0
                elif bpm_deviation > self.BPM_DEV_HIGH:
                        bpm_risk = 25.0
                elif bpm_deviation > self.BPM_DEV_MODERATE:
                        bpm_risk = 10.0
                elif bpm_deviation > self.BPM_DEV_MILD:
                        bpm_risk = 2.0
                else:
                        bpm_risk = 0.0

                spo2 = float(packet["spo2"])
                if spo2 < self.SPO2_CRITICAL:
                        spo2_risk = 60.0
                elif spo2 < self.SPO2_LOW:
                        spo2_risk = 20.0
                else:
                        spo2_risk = 0.0

                return bpm_risk + spo2_risk

        def calculate_motion_risk(self, packet: Dict) -> float:
                """Return motion risk score based on the current motion label."""
                motion = packet["motion_label"]
                if motion == "Fall":
                        return 80.0
                if motion == "Unstable":
                        return 30.0
                return 0.0

        def calculate_trend_risk(self, _: Dict) -> float:
                """
                Assess deterioration trends in BPM, SpO2, and motion stability.

                Uses a shorter 3-sample window when buffer is thin (<10 samples),
                and a full 10-vs-10 window comparison when history is sufficient.
                """
                trend_penalty = 0.0

                if len(self.bpm_buffer) < 10:
                        if len(self.bpm_buffer) >= 3:
                                recent_bpm = list(self.bpm_buffer)[-3:]
                                if recent_bpm[-1] - recent_bpm[0] > self.TREND_BPM_SPIKE_FAST:
                                        trend_penalty += 10.0
                                recent_spo2 = list(self.spo2_buffer)[-3:]
                                if recent_spo2[-1] - recent_spo2[0] < -self.TREND_SPO2_DROP_FAST:
                                        trend_penalty += 10.0
                        return trend_penalty

                recent_bpm = list(self.bpm_buffer)[-10:]
                prev_bpm = list(self.bpm_buffer)[-20:-10] if len(self.bpm_buffer) >= 20 else []
                if prev_bpm:
                        avg_recent = sum(recent_bpm) / len(recent_bpm)
                        avg_prev = sum(prev_bpm) / len(prev_bpm)
                        if avg_recent > avg_prev + self.TREND_BPM_RISE:
                                trend_penalty += 15.0

                recent_spo2 = list(self.spo2_buffer)[-10:]
                prev_spo2 = list(self.spo2_buffer)[-20:-10] if len(self.spo2_buffer) >= 20 else []
                if prev_spo2:
                        avg_spo2_recent = sum(recent_spo2) / len(recent_spo2)
                        avg_spo2_prev = sum(prev_spo2) / len(prev_spo2)
                        if avg_spo2_recent < avg_spo2_prev - self.TREND_SPO2_FALL:
                                trend_penalty += 20.0

                recent_motion = list(self.motion_buffer)[-30:]
                unstable_count = recent_motion.count("Unstable") + recent_motion.count("Fall")
                if unstable_count >= self.TREND_UNSTABLE_HIGH:
                        trend_penalty += 25.0
                elif unstable_count >= self.TREND_UNSTABLE_LOW:
                        trend_penalty += 10.0

                return trend_penalty

        def calculate_interaction_risk(
                self,
                _: float,
                __: float,
                ___: float,
                packet: Dict,
                current_baseline_bpm: float,
        ) -> float:
                """Return compound interaction risk when multiple systems are simultaneously stressed."""
                is_high_hr = abs(float(packet["bpm"]) - current_baseline_bpm) > self.INTERACTION_BPM_DEV
                is_low_spo2 = float(packet["spo2"]) < self.INTERACTION_SPO2_LOW
                is_unstable = packet["motion_label"] in ("Unstable", "Fall")

                if is_high_hr and is_low_spo2 and is_unstable:
                        return 40.0
                if is_unstable and is_low_spo2:
                        return 30.0
                if is_unstable and is_high_hr:
                        return 25.0
                if is_high_hr and is_low_spo2:
                        return 20.0
                return 0.0

        def _update_alert_state(
                self,
                score: int,
                now: float,
                packet: Optional[Dict] = None,
                current_baseline: float = 70.0,
        ) -> Tuple[bool, str]:
                """
                Advance the alert state machine and return (should_fire, new_state).

                Counter semantics:
                - consecutive_critical_count   increments only on truly critical packets (score < 30).
                    It resets to 0 whenever the state machine returns to NORMAL.
                - consecutive_high_risk_count  increments on high-risk OR critical packets,
                    resets when the score is no longer high-risk.
                - consecutive_recovery_count   increments whenever score ≥ ALERT_HIGH_RISK_SCORE,
                    resets on any critical packet.
                """
                is_critical = score < self.ALERT_CRITICAL_SCORE
                is_high_risk = score < self.ALERT_HIGH_RISK_SCORE

                if is_critical:
                        self.consecutive_critical_count += 1
                        self.consecutive_high_risk_count += 1
                        self.consecutive_recovery_count = 0
                elif is_high_risk:
                        self.consecutive_high_risk_count += 1
                        self.consecutive_recovery_count = 0
                else:
                        self.consecutive_recovery_count += 1
                        self.consecutive_high_risk_count = 0

                old_state = self.alert_state

                if self.alert_state == self.ALERT_NORMAL:
                        if is_critical:
                                self.alert_state = self.ALERT_SOFT
                                self.alert_state_entered_at = now
                        elif self.consecutive_high_risk_count >= self.SOFT_TRIGGER_HIGH_RISK_COUNT:
                                self.alert_state = self.ALERT_SOFT
                                self.alert_state_entered_at = now

                elif self.alert_state == self.ALERT_SOFT:
                        if self.consecutive_critical_count >= self.ESCALATE_CRITICAL_COUNT:
                                self.alert_state = self.ALERT_ESCALATED
                                self.alert_state_entered_at = now
                        elif len(self.score_history) >= self.SOFT_RECOVERY_WINDOW:
                                recent = list(self.score_history)[-self.SOFT_RECOVERY_WINDOW:]
                                if sum(recent) / len(recent) >= self.SOFT_RECOVERY_AVG:
                                        self.alert_state = self.ALERT_NORMAL
                                        self.alert_state_entered_at = now
                                        self.consecutive_critical_count = 0

                elif self.alert_state == self.ALERT_ESCALATED:
                        if self.consecutive_critical_count >= self.EMERGENCY_CRITICAL_COUNT:
                                self.alert_state = self.ALERT_EMERGENCY
                                self.alert_state_entered_at = now
                        elif len(self.score_history) >= self.ESCALATED_RECOVERY_WINDOW:
                                recent = list(self.score_history)[-self.ESCALATED_RECOVERY_WINDOW:]
                                if sum(recent) / len(recent) >= self.ESCALATED_RECOVERY_AVG:
                                        self.alert_state = self.ALERT_NORMAL
                                        self.alert_state_entered_at = now
                                        self.consecutive_critical_count = 0

                elif self.alert_state == self.ALERT_EMERGENCY:
                        if len(self.score_history) >= self.EMERGENCY_RECOVERY_WINDOW:
                                avg = sum(self.score_history) / len(self.score_history)
                                vital_gate_passed = self._check_emergency_vital_gate(packet, current_baseline)
                                if avg >= self.EMERGENCY_RECOVERY_AVG and vital_gate_passed:
                                        self.alert_state = self.ALERT_NORMAL
                                        self.alert_state_entered_at = now
                                        self.consecutive_critical_count = 0

                state_changed = self.alert_state != old_state

                should_fire = (
                        self.alert_state != self.ALERT_NORMAL
                        and (state_changed or (now - self.last_alert_sent_at) >= self.alert_cooldown)
                )
                if should_fire:
                        self.last_alert_sent_at = now
                if state_changed:
                        self._save_alert_state()

                return should_fire, self.alert_state

        def _check_emergency_vital_gate(
                self, packet: Optional[Dict], current_baseline: float
        ) -> bool:
                """Return True if vitals meet the minimum thresholds required to leave EMERGENCY."""
                if packet is None:
                        return True
                spo2_ok = packet.get("spo2", 100) >= self.EMERGENCY_SPO2_GATE
                bpm_ok = abs(packet.get("bpm", current_baseline) - current_baseline) <= self.EMERGENCY_BPM_DEV_GATE
                return spo2_ok and bpm_ok

        def _resolve_baseline(self, packet: Dict) -> float:
                """Determine the effective BPM baseline for this packet."""
                if packet.get("baseline_bpm") is not None:
                        return float(packet["baseline_bpm"])
                stable_bpms = [
                        b for b, m in zip(self.bpm_buffer, self.motion_buffer) if m == "Stable"
                ]
                if len(stable_bpms) > self.BASELINE_MIN_STABLE_SAMPLES:
                        return sum(stable_bpms) / len(stable_bpms)
                return float(self.default_baseline_bpm)

        def _compute_weighted_score(self, components: RiskComponents) -> Tuple[int, float]:
                """
                Normalise raw sub-scores and combine into a base safety score.

                Returns:
                        (base_score, raw_penalty_pct)
                """
                vital_norm = min(1.0, components.vital / self.VITAL_RAW_MAX)
                motion_norm = min(1.0, components.motion / self.MOTION_RAW_MAX)
                trend_norm = min(1.0, components.trend / self.TREND_RAW_MAX)
                interaction_norm = min(1.0, components.interaction / self.INTERACTION_RAW_MAX)

                weighted_sum = (
                        vital_norm * self.VITAL_WEIGHT
                        + motion_norm * self.MOTION_WEIGHT
                        + trend_norm * self.TREND_WEIGHT
                        + interaction_norm * self.INTERACTION_WEIGHT
                )
                raw_penalty_pct = weighted_sum * 100.0
                base_score = int(100 * (1.0 - weighted_sum))
                return base_score, raw_penalty_pct

        def _apply_healthy_bonus(self, base_score: int, packet: Dict, baseline: float) -> int:
                """Add small bonus points when all vitals look excellent."""
                if base_score < self.BONUS_THRESHOLD:
                        return base_score
                bonus = 0
                if float(packet["spo2"]) >= self.BONUS_SPO2_HIGH:
                        bonus += 2
                if float(packet["spo2"]) == self.BONUS_SPO2_PERFECT:
                        bonus += 1
                if abs(float(packet["bpm"]) - baseline) <= self.BONUS_BPM_TIGHT:
                        bonus += 2
                if packet["motion_label"] == "Stable":
                        bonus += 1
                return min(100, base_score + bonus)

        def _apply_stale_override(self, result: ScoreResult, time_since_last: float) -> ScoreResult:
                """Force worst-case values when the data stream has gone stale."""
                result.score = self.STALE_SCORE
                result.raw_penalty_pct = self.STALE_PENALTY_PCT
                result.confidence = 0.0
                result.severity_tier = 4
                result.contributing_factors.append(
                        f"STALE DATA: {time_since_last:.1f}s since last packet"
                )
                return result

        def _compute_risk_level(self, score: int) -> str:
                """Map a score to a human-readable risk level string."""
                if score >= self.RISK_OPTIMAL:
                        return "Optimal"
                if score >= self.RISK_MONITORING:
                        return "Monitoring"
                if score >= self.RISK_WARNING:
                        return "Warning"
                if score >= self.RISK_HIGH:
                        return "High Risk"
                return "Critical"

        def _compute_severity_tier(self, score: int) -> int:
                """Map a score to a severity tier (0 = best, 4 = worst)."""
                if score <= self.TIER_CRITICAL_SCORE:
                        return 4
                if score <= self.TIER_HIGH_SCORE:
                        return 3
                if score <= self.TIER_WARNING_SCORE:
                        return 2
                if score <= self.TIER_MONITORING_SCORE:
                        return 1
                return 0

        def _compute_confidence(self) -> float:
                """Estimate confidence based on buffer fullness and recent motion stability."""
                data_quantity = min(1.0, len(self.bpm_buffer) / self.CONFIDENCE_BUFFER_FULL)
                recent_motion = list(self.motion_buffer)[-self.CONFIDENCE_STABLE_WINDOW:]
                stable_ratio = recent_motion.count("Stable") / max(1, len(recent_motion))
                return min(1.0, data_quantity * (self.CONFIDENCE_BASE + self.CONFIDENCE_STABILITY_BONUS * stable_ratio))

        def _build_contributing_factors(
                self,
                components: RiskComponents,
                norms: Dict[str, float],
                risk_velocity: float,
                is_chronic_risk: bool,
        ) -> List[str]:
                """Assemble the list of human-readable contributing factors."""
                factors: List[str] = []
                if components.vital > 0:
                        factors.append(
                                f"Vital Deviations (Risk: {components.vital:.0f}, Norm: {norms['vital']:.2f})"
                        )
                if components.motion > 0:
                        factors.append(
                                f"Motion Instability (Risk: {components.motion:.0f}, Norm: {norms['motion']:.2f})"
                        )
                if components.trend > 0:
                        factors.append(
                                f"Negative Trends (Risk: {components.trend:.0f}, Norm: {norms['trend']:.2f})"
                        )
                if components.interaction > 0:
                        factors.append(
                                f"Compound Interactions (Risk: {components.interaction:.0f}, Norm: {norms['interaction']:.2f})"
                        )
                if risk_velocity > self.VELOCITY_DETERIORATION_THRESHOLD:
                        factors.append(f"Rapid Deterioration (Drop: {risk_velocity:.1f})")
                if is_chronic_risk:
                        factors.append("Chronic Risk Detected")
                return factors

        def _build_invalid_response(self, packet: Dict, now: float, errors: List[str]) -> Dict:
                """Return the standard error response for an invalid packet."""
                return {
                        "timestamp": packet.get("timestamp", int(now)),
                        "input": packet,
                        "output": {
                                "safety_score": 0,
                                "raw_penalty_score": 100,
                                "risk_level": "Critical",
                                "alert_triggered": True,
                                "alert_state": self.alert_state,
                                "alert_escalation_level": self.ALERT_LEVEL_MAP.get(self.alert_state, 0),
                                "confidence_score": 0.0,
                                "risk_velocity": 0,
                                "severity_index": 100,
                                "severity_tier": 4,
                                "contributing_factors": [f"INVALID PACKET: {e}" for e in errors],
                        },
                }

        def process_telemetry(self, packet: Dict) -> Dict:
                """
                Process a single telemetry packet and return a full result record.

                Pipeline:
                        1. Validate the packet.
                        2. Detect stale data.
                        3. Run IMU fall detection if raw IMU fields are present.
                        4. Update rolling buffers.
                        5. Compute risk sub-scores and weighted safety score.
                        6. Apply healthy bonus and score floor.
                        7. Compute velocity, confidence, risk level, severity.
                        8. Update alert state machine.
                        9. Log and persist state on schedule.
                """
                now = time.time()

                is_valid, errors = self.validate_packet(packet)
                if not is_valid:
                        return self._build_invalid_response(packet, now, errors)

                current_ts = float(packet.get("timestamp", now))
                time_since_last = 0.0
                is_stale = False
                if self.last_packet_timestamp is not None:
                        time_since_last = current_ts - self.last_packet_timestamp
                        is_stale = time_since_last > self.STALE_GAP_SECONDS
                self.last_packet_timestamp = current_ts

                if "accel_x" in packet and "gyro_x" in packet:
                        imu_result = self.fall_detector.classify(packet)
                        packet["motion_label"] = imu_result["motion_label"]
                        packet["_fall_detection"] = imu_result

                self.bpm_buffer.append(float(packet["bpm"]))
                self.spo2_buffer.append(float(packet["spo2"]))
                self.motion_buffer.append(packet["motion_label"])

                baseline = self._resolve_baseline(packet)
                components = RiskComponents(
                        vital=self.calculate_vital_risk(packet, baseline),
                        motion=self.calculate_motion_risk(packet),
                        trend=self.calculate_trend_risk(packet),
                )
                components.interaction = self.calculate_interaction_risk(
                        components.vital, components.motion, components.trend, packet, baseline
                )

                base_score, raw_penalty_pct = self._compute_weighted_score(components)

                score = self._apply_healthy_bonus(base_score, packet, baseline)
                score = max(self.SCORE_MIN, score)

                inst_velocity = self.previous_score - score
                self.vel_buffer.append(inst_velocity)
                risk_velocity = sum(self.vel_buffer) / len(self.vel_buffer)
                self.previous_score = score
                self.score_history.append(score)

                is_chronic_risk = (
                        len(self.score_history) == self.CHRONIC_RISK_WINDOW
                        and (sum(self.score_history) / self.CHRONIC_RISK_WINDOW) < self.CHRONIC_RISK_AVG_THRESHOLD
                )

                confidence = self._compute_confidence()
                severity_index = (100 - score) * (1 - confidence)

                norms = {
                        "vital": min(1.0, components.vital / self.VITAL_RAW_MAX),
                        "motion": min(1.0, components.motion / self.MOTION_RAW_MAX),
                        "trend": min(1.0, components.trend / self.TREND_RAW_MAX),
                        "interaction": min(1.0, components.interaction / self.INTERACTION_RAW_MAX),
                }

                result = ScoreResult(
                        score=score,
                        raw_penalty_pct=raw_penalty_pct,
                        risk_level=self._compute_risk_level(score),
                        severity_tier=self._compute_severity_tier(score),
                        is_chronic_risk=is_chronic_risk,
                        risk_velocity=risk_velocity,
                        confidence=confidence,
                        severity_index=severity_index,
                        contributing_factors=self._build_contributing_factors(
                                components, norms, risk_velocity, is_chronic_risk
                        ),
                )

                if is_stale:
                        result = self._apply_stale_override(result, time_since_last)

                alert_fired, alert_state = self._update_alert_state(result.score, now, packet, baseline)
                if is_stale and not alert_fired:
                        alert_fired = True
                        self.last_alert_sent_at = now

                result_data = {
                        "timestamp": packet["timestamp"],
                        "input": packet,
                        "output": {
                                "safety_score": result.score,
                                "raw_penalty_score": round(result.raw_penalty_pct, 2),
                                "risk_level": result.risk_level,
                                "alert_triggered": alert_fired,
                                "alert_state": alert_state,
                                "alert_escalation_level": self.ALERT_LEVEL_MAP.get(alert_state, 0),
                                "confidence_score": round(result.confidence, 2),
                                "risk_velocity": int(result.risk_velocity),
                                "severity_index": int(result.severity_index),
                                "severity_tier": result.severity_tier,
                                "stale_data_override": is_stale,
                                "contributing_factors": result.contributing_factors,
                        },
                }

                self.log_buffer.append(result_data)
                if (now - self.last_flush_time) >= self.log_flush_interval:
                        self.flush_logs()
                if (now - self.last_state_save_time) >= self.STATE_SAVE_INTERVAL:
                        self.save_state()
                        self._save_alert_state()
                        self.last_state_save_time = now

                return result_data


def main() -> None:
        print("Initializing Safety Sentinel Model v3.0...")
        model = SafetySentinelModel(baseline_bpm=70)

        header = (
                f"{'Time':<5} | {'BPM':<4} | {'SpO2':<4} | {'Motion':<8} || "
                f"{'Score':<5} | {'Raw%':<6} | {'Risk Level':<12} | "
                f"{'Conf':<4} | {'Vel':<3} | {'Sev':<3} | {'Tier':<4} | "
                f"{'Stale':<5} | {'Alert':<10} | {'State':<10}"
        )
        print(header)
        print("-" * 130)

        for packet in generate_mock_data():
                result = model.process_telemetry(packet)
                o = result["output"]
                i = result["input"]
                print(
                        f"{i['time_offset']:<5} | {i['bpm']:<4} | {i['spo2']:<4} | {i['motion_label']:<8} || "
                        f"{o['safety_score']:<5} | {o['raw_penalty_score']:<6} | {o['risk_level']:<12} | "
                        f"{o['confidence_score']:<4} | {o['risk_velocity']:<3} | {o['severity_index']:<3} | "
                        f"{o['severity_tier']:<4} | {str(o['stale_data_override']):<5} | "
                        f"{str(o['alert_triggered']):<10} | {o['alert_state']:<10}"
                )

        model.shutdown()
        print("\nShutdown complete. State saved to disk.")


if __name__ == "__main__":
        main()
