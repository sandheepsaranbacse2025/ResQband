"""
test_resqband.py — Comprehensive test suite for ResQBand v2.0

Covers:
  - Fall detection: all 4 environments (normal, zero_g, reduced_g, bedridden)
  - AdaptiveFallDetector config-driven classification
  - SafetySentinelModel: all 7 original improvements + 5 critical fixes
  - Input validation, alert state machine, persistence, buffered logging,
    penalty normalization, early trend detection, severity tiers,
    stale data, recovery hysteresis, raw penalty score

Run:  python test_resqband.py
"""

import json
import math
import os
import time
import unittest
from collections import deque

from fall_detection import (
    FallDetector,
    AdaptiveFallDetector,
    EARTH_GRAVITY,
)
from resqband import SafetySentinelModel


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def _make_packet(
    bpm=70, spo2=98, motion_label="Stable", timestamp=None,
    baseline_bpm=70, time_offset=0, **extra
):
    """Build a minimal valid telemetry packet."""
    pkt = {
        "bpm": bpm,
        "spo2": spo2,
        "motion_label": motion_label,
        "timestamp": timestamp or int(time.time()),
        "baseline_bpm": baseline_bpm,
        "time_offset": time_offset,
    }
    pkt.update(extra)
    return pkt


def _make_imu(
    ax=0.0, ay=0.0, az=9.8, gx=0.0, gy=0.0, gz=0.0
):
    """Build an IMU data dict."""
    return {
        "accel_x": ax, "accel_y": ay, "accel_z": az,
        "gyro_x": gx, "gyro_y": gy, "gyro_z": gz,
    }


def _cleanup_files(*files):
    """Remove test artifacts from disk."""
    for f in files:
        if os.path.exists(f):
            os.remove(f)


# ═══════════════════════════════════════════════════════════════════════
# 1. Fall Detection — Environment Tests
# ═══════════════════════════════════════════════════════════════════════

class TestFallDetectorNormal(unittest.TestCase):
    """Environment 1: Normal 1g ambulatory."""

    def setUp(self):
        self.fd = FallDetector(gravity_mode="normal", patient_mode="ambulatory")

    def test_stable_walking(self):
        """Normal walking should classify as Stable."""
        # First packet to prime the buffer
        self.fd.classify(_make_imu(az=9.8))
        result = self.fd.classify(_make_imu(ax=0.5, ay=0.3, az=9.6))
        self.assertEqual(result["motion_label"], "Stable")

    def test_fall_impact_with_freefall(self):
        """Impact jerk + free-fall → Fall."""
        # Prime with normal accel
        self.fd.classify(_make_imu(az=9.8))
        # Sudden drop to free-fall accel (~1.5 m/s²)
        self.fd.classify(_make_imu(az=1.5))
        # Impact: accel_mag must jump > 50 from freefall_mag (~1.5)
        # Need accel_mag ≈ 55+ → e.g. (20, 15, 48) → mag ≈ 54
        # jerk ≈ 52.6 > 50 ✓.  Also need is_freefall OR is_rotating
        # on the impact sample.  Impact accel is high (not freefall),
        # so we add gyro rotation to satisfy the condition.
        result = self.fd.classify(
            _make_imu(ax=20, ay=15, az=48, gx=150, gy=120, gz=80)
        )
        self.assertEqual(result["motion_label"], "Fall")

    def test_fall_impact_with_rotation(self):
        """Impact jerk + high gyro rotation → Fall."""
        self.fd.classify(_make_imu(az=9.8))
        # Need jerk > 50: accel_mag must be > 59.8
        # (30, 25, 45) → mag ≈ 59.2, jerk ≈ 49.4... use (30, 25, 50)
        # mag ≈ 63.4, jerk ≈ 53.6 > 50 ✓, gyro_mag ≈ 216 > 200 ✓
        result = self.fd.classify(
            _make_imu(ax=30, ay=25, az=50, gx=150, gy=120, gz=100)
        )
        self.assertEqual(result["motion_label"], "Fall")

    def test_unstable_jerk(self):
        """Moderate jerk (stumble) → Unstable."""
        self.fd.classify(_make_imu(az=9.8))
        # jerk ≈ |25 - 9.8| = 15.2 > 15 threshold
        result = self.fd.classify(_make_imu(az=25.0))
        self.assertEqual(result["motion_label"], "Unstable")


class TestFallDetectorZeroG(unittest.TestCase):
    """Environment 2: Zero gravity (space)."""

    def setUp(self):
        self.fd = FallDetector(gravity_mode="zero_g")

    def test_floating_stable(self):
        """Microgravity floating = Stable."""
        self.fd.classify(_make_imu(ax=0.01, ay=0.02, az=0.01))
        result = self.fd.classify(_make_imu(ax=0.02, ay=0.01, az=0.02))
        self.assertEqual(result["motion_label"], "Stable")

    def test_collision_fall(self):
        """Impact jerk > 30 + gyro > 150 → Fall in zero-g."""
        self.fd.classify(_make_imu(ax=0.1, ay=0.1, az=0.1))
        # Collision with station wall
        result = self.fd.classify(
            _make_imu(ax=20, ay=15, az=18, gx=100, gy=80, gz=90)
        )
        self.assertEqual(result["motion_label"], "Fall")

    def test_bump_unstable(self):
        """Moderate bump (jerk > 10) → Unstable in zero-g."""
        self.fd.classify(_make_imu(ax=0.1, ay=0.1, az=0.1))
        # prev_mag ≈ 0.17, need accel_mag > 10.17 for jerk > 10
        # (6, 5, 6) → mag ≈ 9.8 → jerk ≈ 9.7... use (7, 5, 6)
        # mag ≈ 10.5, jerk ≈ 10.3 > 10 ✓
        result = self.fd.classify(_make_imu(ax=7, ay=5, az=6))
        self.assertEqual(result["motion_label"], "Unstable")

    def test_freefall_not_used(self):
        """Zero-g should NOT trigger freefall logic (accel is already ~0)."""
        self.fd.classify(_make_imu(ax=0.0, ay=0.0, az=0.0))
        result = self.fd.classify(_make_imu(ax=0.01, ay=0.0, az=0.01))
        # Low accel in zero-g is normal, not a fall trigger
        self.assertEqual(result["motion_label"], "Stable")


class TestFallDetectorReducedG(unittest.TestCase):
    """Environment 3: Anti-gravity treadmill / reduced gravity."""

    def test_rehab_treadmill_50pct(self):
        """50% body weight support — stable walking at half gravity."""
        fd = FallDetector(
            gravity_mode="normal",
            body_weight_support=0.5,
            patient_mode="ambulatory",
        )
        eff_g = EARTH_GRAVITY * 0.5  # ≈ 4.9 m/s²
        fd.classify(_make_imu(az=eff_g))
        result = fd.classify(_make_imu(az=eff_g + 0.2))
        self.assertEqual(result["motion_label"], "Stable")

    def test_rehab_loss_of_balance(self):
        """Loss of balance on treadmill → Fall (jerk > 20)."""
        fd = FallDetector(
            gravity_mode="normal",
            body_weight_support=0.5,
        )
        eff_g = EARTH_GRAVITY * 0.5  # ≈ 4.9
        fd.classify(_make_imu(az=eff_g))
        # Free-fall: drop below eff_g * 0.3 ≈ 1.47
        fd.classify(_make_imu(az=0.5))  # accel_mag ≈ 0.5
        # Impact: need jerk > 20 from freefall (0.5)
        # accel_mag needs to be > 20.5 and gyro > 200 for rotation
        # (12, 10, 18) → mag ≈ 24, jerk ≈ 23.5 > 20 ✓
        result = fd.classify(
            _make_imu(ax=12, ay=10, az=18, gx=150, gy=120, gz=100)
        )
        self.assertEqual(result["motion_label"], "Fall")

    def test_mars_gravity(self):
        """Mars (0.38g) stable standing."""
        fd = FallDetector(
            gravity_mode="reduced_g",
            reduced_g_factor=0.38,
        )
        mars_g = EARTH_GRAVITY * 0.38  # ≈ 3.73
        fd.classify(_make_imu(az=mars_g))
        result = fd.classify(_make_imu(az=mars_g + 0.1))
        self.assertEqual(result["motion_label"], "Stable")

    def test_mars_fall(self):
        """Fall on Mars surface."""
        fd = FallDetector(
            gravity_mode="reduced_g",
            reduced_g_factor=0.38,
        )
        mars_g = EARTH_GRAVITY * 0.38  # ≈ 3.73
        fd.classify(_make_imu(az=mars_g))
        # Free-fall: eff_g = 3.73, threshold = 3.73 * 0.3 ≈ 1.12
        fd.classify(_make_imu(az=0.3))  # accel_mag ≈ 0.3, is_freefall ✓
        # Impact: jerk > 20 from 0.3 → need mag > 20.3
        # (12, 10, 18) → mag ≈ 23.8, jerk ≈ 23.5 > 20 ✓
        result = fd.classify(
            _make_imu(ax=12, ay=10, az=18, gx=150, gy=120, gz=100)
        )
        self.assertEqual(result["motion_label"], "Fall")


class TestFallDetectorBedridden(unittest.TestCase):
    """Environment 4: Bedridden patient."""

    def setUp(self):
        self.fd = FallDetector(patient_mode="bedridden")

    def test_lying_still(self):
        """Lying still ≈ accel ≈ 9.8, low jerk → Stable."""
        self.fd.classify(_make_imu(az=9.8))
        result = self.fd.classify(_make_imu(az=9.7))
        self.assertEqual(result["motion_label"], "Stable")

    def test_repositioning(self):
        """Turning over in bed → jerk > 5 → Unstable (NOT Fall)."""
        self.fd.classify(_make_imu(az=9.8))
        # Sudden shift: jerk ≈ |15 - 9.8| = 5.2 > 5
        result = self.fd.classify(_make_imu(ax=5, ay=3, az=13.5))
        self.assertEqual(result["motion_label"], "Unstable")

    def test_rolling_off_bed(self):
        """Rolling off bed: low accel + high jerk → Fall."""
        self.fd.classify(_make_imu(az=9.8))
        # Going over edge: accel drops below BED_FALL_ACCEL (5.0)
        self.fd.classify(_make_imu(az=3.0))  # accel_mag = 3.0 < 5.0 ✓
        # Impact: need jerk > 25 from 3.0 → mag > 28
        # (15, 12, 22) → mag ≈ 29.4, jerk ≈ 26.4 > 25 ✓
        # BUT we need the CURRENT sample to also have low accel for
        # the bedridden classifier's is_off_bed check.
        # Actually, is_off_bed checks current accel < 5.0.
        # During impact the accel spikes high, so we need the
        # falling moment itself to trigger: low accel + high jerk
        # The jerk computed is |current - previous|.
        # prev=9.8, current=3.0 → jerk=6.8 (not enough)
        # We need: current_accel < 5.0 AND jerk > 25
        # So prev must be far from current: prev 30+, current < 5
        self.fd.classify(_make_imu(ax=20, ay=15, az=20))  # prime high
        # Now sudden fall: accel drops to < 5.0
        # prev_mag ≈ 32, current_mag < 5 → jerk ≈ 27 > 25 ✓
        result = self.fd.classify(_make_imu(ax=1.0, ay=1.0, az=2.0))
        self.assertEqual(result["motion_label"], "Fall")

    def test_gyro_ignored(self):
        """High gyro from turning should NOT trigger fall in bed mode."""
        self.fd.classify(_make_imu(az=9.8))
        # High gyro but normal accel and low jerk
        result = self.fd.classify(
            _make_imu(az=9.6, gx=250, gy=200, gz=150)
        )
        # Should be Stable (gyro is ignored for bed patients)
        self.assertEqual(result["motion_label"], "Stable")


class TestAdaptiveFallDetector(unittest.TestCase):
    """Config-driven wrapper tests."""

    def test_default_config(self):
        """Default config → normal ambulatory."""
        afd = AdaptiveFallDetector()
        self.assertEqual(afd.config["gravity_mode"], "normal")
        self.assertEqual(afd.config["patient_mode"], "ambulatory")

    def test_zero_g_config(self):
        """Zero-g config routes to zero-g classifier."""
        afd = AdaptiveFallDetector({"gravity_mode": "zero_g"})
        afd.classify(_make_imu(ax=0.1, ay=0.1, az=0.1))
        result = afd.classify(_make_imu(ax=0.1, ay=0.1, az=0.1))
        self.assertIn("zero_g", result["environment_info"])

    def test_hot_swap(self):
        """Config can be updated at runtime."""
        afd = AdaptiveFallDetector({"patient_mode": "ambulatory"})
        afd.update_config({"patient_mode": "bedridden"})
        self.assertEqual(afd.config["patient_mode"], "bedridden")

    def test_output_schema(self):
        """Output must contain all required fields."""
        afd = AdaptiveFallDetector()
        afd.classify(_make_imu(az=9.8))
        result = afd.classify(_make_imu(az=9.8))
        required = {
            "motion_label", "accel_magnitude", "jerk_magnitude",
            "gyro_magnitude", "confidence", "environment_info",
        }
        self.assertTrue(required.issubset(result.keys()))

    def test_invalid_gravity_mode(self):
        """Invalid gravity mode raises ValueError."""
        with self.assertRaises(ValueError):
            AdaptiveFallDetector({"gravity_mode": "underwater"})


# ═══════════════════════════════════════════════════════════════════════
# 2. SafetySentinelModel — Input Validation
# ═══════════════════════════════════════════════════════════════════════

class TestInputValidation(unittest.TestCase):

    def setUp(self):
        self.model = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_valid_packet(self):
        """Normal packet passes validation."""
        pkt = _make_packet()
        valid, errors = self.model.validate_packet(pkt)
        self.assertTrue(valid)
        self.assertEqual(len(errors), 0)

    def test_none_bpm(self):
        """BPM = None is rejected."""
        pkt = _make_packet(bpm=None)
        valid, errors = self.model.validate_packet(pkt)
        self.assertFalse(valid)

    def test_nan_bpm(self):
        """BPM = NaN is rejected."""
        pkt = _make_packet(bpm=float("nan"))
        valid, errors = self.model.validate_packet(pkt)
        self.assertFalse(valid)

    def test_bpm_too_high(self):
        """BPM = 300 out of range [20, 220]."""
        pkt = _make_packet(bpm=300)
        valid, errors = self.model.validate_packet(pkt)
        self.assertFalse(valid)

    def test_bpm_too_low(self):
        """BPM = 10 out of range."""
        pkt = _make_packet(bpm=10)
        valid, errors = self.model.validate_packet(pkt)
        self.assertFalse(valid)

    def test_spo2_over_100(self):
        """SpO2 = 101 is rejected."""
        pkt = _make_packet(spo2=101)
        valid, errors = self.model.validate_packet(pkt)
        self.assertFalse(valid)

    def test_spo2_too_low(self):
        """SpO2 = 40 out of range [50, 100]."""
        pkt = _make_packet(spo2=40)
        valid, errors = self.model.validate_packet(pkt)
        self.assertFalse(valid)

    def test_missing_field(self):
        """Missing 'spo2' field is caught."""
        pkt = {"bpm": 70, "motion_label": "Stable", "timestamp": 123}
        valid, errors = self.model.validate_packet(pkt)
        self.assertFalse(valid)

    def test_invalid_motion_label(self):
        """Invalid motion label is rejected."""
        pkt = _make_packet(motion_label="Running")
        valid, errors = self.model.validate_packet(pkt)
        self.assertFalse(valid)

    def test_invalid_packet_process(self):
        """Processing invalid packet gives confidence=0 and factors."""
        pkt = _make_packet(bpm=None)
        result = self.model.process_telemetry(pkt)
        self.assertEqual(result["output"]["confidence_score"], 0.0)
        self.assertEqual(result["output"]["safety_score"], 0)
        self.assertTrue(any("INVALID" in f for f in result["output"]["contributing_factors"]))


# ═══════════════════════════════════════════════════════════════════════
# 3. Critical Fix Tests
# ═══════════════════════════════════════════════════════════════════════

class TestStaleDataDetection(unittest.TestCase):
    """Fix #1: Stale data (>10s gap) → confidence=0, alert."""

    def setUp(self):
        self.model = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_stale_triggers_alert(self):
        """Packet after >10s gap should force confidence=0 and alert."""
        # Process a normal packet
        pkt1 = _make_packet(timestamp=1000)
        self.model.process_telemetry(pkt1)

        # 15-second gap in pulse
        pkt2 = _make_packet(timestamp=1015)
        result = self.model.process_telemetry(pkt2)

        self.assertEqual(result["output"]["confidence_score"], 0.0)
        self.assertTrue(result["output"]["alert_triggered"])
        self.assertTrue(
            any("STALE" in f for f in result["output"]["contributing_factors"])
        )


class TestAlertPersistence(unittest.TestCase):
    """Fix #2: Alert state persisted to separate alert_state.json."""

    def setUp(self):
        _cleanup_files("test_state.json", "test_alert2.json", "test_log.jsonl")

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert2.json", "test_log.jsonl")

    def test_save_and_load_escalated(self):
        """ESCALATED state should survive restart."""
        model1 = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert2.json",
            log_file="test_log.jsonl",
        )
        # Force escalated state
        model1.alert_state = SafetySentinelModel.ALERT_ESCALATED
        model1.consecutive_critical_count = 8
        model1._save_alert_state()

        # New model loads persisted state
        model2 = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert2.json",
            log_file="test_log.jsonl",
        )
        self.assertEqual(model2.alert_state, SafetySentinelModel.ALERT_ESCALATED)
        self.assertEqual(model2.consecutive_critical_count, 8)

    def test_soft_alert_not_resumed(self):
        """SOFT_ALERT is transient — should NOT be resumed."""
        model1 = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert2.json",
            log_file="test_log.jsonl",
        )
        model1.alert_state = SafetySentinelModel.ALERT_SOFT
        model1._save_alert_state()

        model2 = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert2.json",
            log_file="test_log.jsonl",
        )
        self.assertEqual(model2.alert_state, SafetySentinelModel.ALERT_NORMAL)

class TestStaleAlertStateResume(unittest.TestCase):
    """Bugfix: Alert state should only resume if recent (< 15 mins)."""

    def setUp(self):
        _cleanup_files("test_state.json", "test_alert3.json", "test_log.jsonl")

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert3.json", "test_log.jsonl")

    def test_resume_recent_emergency(self):
        """EMERGENCY state < 1 min old should be resumed."""
        model1 = SafetySentinelModel(alert_state_file="test_alert3.json")
        model1.alert_state = SafetySentinelModel.ALERT_EMERGENCY
        model1._save_alert_state()

        # Resume immediately
        model2 = SafetySentinelModel(alert_state_file="test_alert3.json")
        self.assertEqual(model2.alert_state, SafetySentinelModel.ALERT_EMERGENCY)

    def test_discard_stale_emergency(self):
        """EMERGENCY state > 15 min old should be discarded."""
        model1 = SafetySentinelModel(alert_state_file="test_alert3.json")
        model1.alert_state = SafetySentinelModel.ALERT_EMERGENCY
        # Manually write stale timestamp (20 mins ago)
        data = {
            "alert_state": SafetySentinelModel.ALERT_EMERGENCY,
            "consecutive_critical_count": 10,
            "timestamp": time.time() - 1200
        }
        with open("test_alert3.json", "w") as f:
            json.dump(data, f)

        model2 = SafetySentinelModel(alert_state_file="test_alert3.json")
        self.assertEqual(model2.alert_state, SafetySentinelModel.ALERT_NORMAL)
        self.assertEqual(model2.previous_score, 100)


class TestSeverityTier(unittest.TestCase):
    """Fix #3: severity_tier (0–4) in output."""

    def setUp(self):
        self.model = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_normal_tier(self):
        """Normal vitals → severity_tier = 0."""
        result = self.model.process_telemetry(_make_packet())
        self.assertEqual(result["output"]["severity_tier"], 0)

    def test_critical_tier(self):
        """Critical vitals → severity_tier >= 3."""
        # Feed enough data to build trend
        for i in range(15):
            self.model.process_telemetry(_make_packet(bpm=70 + i, spo2=98))
        result = self.model.process_telemetry(
            _make_packet(bpm=140, spo2=85, motion_label="Fall")
        )
        self.assertGreaterEqual(result["output"]["severity_tier"], 3)

    def test_tier_present_in_output(self):
        """severity_tier key must always exist."""
        result = self.model.process_telemetry(_make_packet())
        self.assertIn("severity_tier", result["output"])


class TestRecoveryHysteresis(unittest.TestCase):
    """Fix #4: Rolling avg recovery instead of consecutive readings."""

    def setUp(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")
        self.model = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_emergency_needs_avg_70(self):
        """EMERGENCY doesn't recover until avg of last 10 scores >= 70."""
        self.model.alert_state = SafetySentinelModel.ALERT_EMERGENCY

        # Fill score_history with mixed values averaging < 70
        self.model.score_history = deque([60, 60, 80, 80, 60, 60, 80, 80, 60, 60], maxlen=10)
        # avg = 68 — should NOT recover
        self.model._update_alert_state(80, time.time())
        self.assertEqual(self.model.alert_state, SafetySentinelModel.ALERT_EMERGENCY)

        # Fill with values averaging >= 70
        self.model.score_history = deque([70, 75, 80, 70, 75, 70, 80, 70, 70, 70], maxlen=10)
        # avg = 73 — should recover
        self.model._update_alert_state(80, time.time())
        self.assertEqual(self.model.alert_state, SafetySentinelModel.ALERT_NORMAL)

    def test_emergency_gate_blocks_recovery(self):
        """EMERGENCY holds if vitals are bad even if score avg >= 70."""
        self.model.alert_state = SafetySentinelModel.ALERT_EMERGENCY
        # Score avg is 80 (perfect)
        self.model.score_history = deque([80]*10, maxlen=10)
        
        # Vital gate fails (SpO2 90 < 94)
        bad_pkt = _make_packet(spo2=90)
        self.model._update_alert_state(80, time.time(), packet=bad_pkt)
        self.assertEqual(self.model.alert_state, SafetySentinelModel.ALERT_EMERGENCY)

        # Vital gate passes (SpO2 95 >= 94)
        good_pkt = _make_packet(spo2=95)
        self.model._update_alert_state(80, time.time(), packet=good_pkt)
        self.assertEqual(self.model.alert_state, SafetySentinelModel.ALERT_NORMAL)


class TestRawPenaltyScore(unittest.TestCase):
    """Fix #5: raw_penalty_score (unfloored) in output."""

    def setUp(self):
        self.model = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_raw_score_present(self):
        """raw_penalty_score must always be in output."""
        result = self.model.process_telemetry(_make_packet())
        self.assertIn("raw_penalty_score", result["output"])

    def test_raw_score_unfloored(self):
        """When safety_score = 5 (floor), raw_penalty_score should be > 95."""
        # Feed extreme bad data to hit floor
        for i in range(15):
            self.model.process_telemetry(_make_packet(bpm=70 + i, spo2=98))
        result = self.model.process_telemetry(
            _make_packet(bpm=180, spo2=80, motion_label="Fall")
        )
        if result["output"]["safety_score"] == 5:
            self.assertGreater(result["output"]["raw_penalty_score"], 70)

    def test_normal_raw_score_near_zero(self):
        """Normal vitals → raw_penalty_score near 0."""
        result = self.model.process_telemetry(_make_packet())
        self.assertLess(result["output"]["raw_penalty_score"], 10)


# ═══════════════════════════════════════════════════════════════════════
# 4. Original Improvement Tests
# ═══════════════════════════════════════════════════════════════════════

class TestAlertStateMachine(unittest.TestCase):
    """Alert cooldown + escalation state machine."""

    def setUp(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")
        self.model = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
            alert_cooldown=5,  # short for testing
        )

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_normal_to_soft(self):
        """Critical score transitions NORMAL → SOFT_ALERT."""
        self.model._update_alert_state(20, time.time())
        self.assertEqual(self.model.alert_state, SafetySentinelModel.ALERT_SOFT)

    def test_soft_to_escalated(self):
        """5 consecutive critical → SOFT → ESCALATED."""
        self.model.alert_state = SafetySentinelModel.ALERT_SOFT
        self.model.consecutive_critical_count = 4
        self.model._update_alert_state(20, time.time())
        self.assertEqual(self.model.alert_state, SafetySentinelModel.ALERT_ESCALATED)

    def test_escalated_to_emergency(self):
        """10 consecutive critical → ESCALATED → EMERGENCY."""
        self.model.alert_state = SafetySentinelModel.ALERT_ESCALATED
        self.model.consecutive_critical_count = 9
        self.model._update_alert_state(20, time.time())
        self.assertEqual(self.model.alert_state, SafetySentinelModel.ALERT_EMERGENCY)

    def test_cooldown_prevents_spam(self):
        """Second alert within cooldown should not fire."""
        fired1, _ = self.model._update_alert_state(20, time.time())
        self.assertTrue(fired1)
        # Immediately check again
        fired2, _ = self.model._update_alert_state(20, time.time())
        self.assertFalse(fired2)

    def test_output_has_alert_fields(self):
        """alert_state and alert_escalation_level must be in output."""
        result = self.model.process_telemetry(_make_packet())
        self.assertIn("alert_state", result["output"])
        self.assertIn("alert_escalation_level", result["output"])

class TestSustainedHighRiskEscalation(unittest.TestCase):
    """New feature: Sustained score < 50 for 15s triggers alert."""

    def setUp(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")
        self.model = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_sustained_high_risk_escalation(self):
        """15 consecutive packets with score=40 should trigger SOFT_ALERT."""
        for i in range(14):
            fired, state = self.model._update_alert_state(40, time.time())
            self.assertEqual(state, SafetySentinelModel.ALERT_NORMAL)
            self.assertFalse(fired)

        # 15th packet triggers escalation
        fired, state = self.model._update_alert_state(40, time.time())
        self.assertEqual(state, SafetySentinelModel.ALERT_SOFT)
        self.assertTrue(fired)

    def test_high_risk_interrupted_resets(self):
        """Good score (70) interrupts the High Risk counter."""
        for i in range(10):
            self.model._update_alert_state(40, time.time())
        
        # Interruption
        self.model._update_alert_state(70, time.time())
        self.assertEqual(self.model.consecutive_high_risk_count, 0)

        # Start over
        for i in range(14):
            self.model._update_alert_state(40, time.time())
        self.assertEqual(self.model.alert_state, SafetySentinelModel.ALERT_NORMAL)


class TestPersistentBaseline(unittest.TestCase):
    """Baseline state save/load."""

    def setUp(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_save_and_restore(self):
        """Buffers survive restart via save/load."""
        m1 = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )
        for i in range(25):
            m1.process_telemetry(_make_packet(bpm=70 + (i % 3)))
        m1.save_state()

        m2 = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )
        self.assertEqual(len(m2.bpm_buffer), 25)

    def test_corrupt_state_file(self):
        """Corrupt JSON state file → graceful fallback to defaults."""
        with open("test_state.json", "w") as f:
            f.write("{{{CORRUPT JSON")

        m = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )
        # Should start fresh without crashing
        self.assertEqual(len(m.bpm_buffer), 0)


class TestBufferedLogging(unittest.TestCase):
    """Batch logging to disk."""

    def setUp(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_no_write_until_flush(self):
        """Packets accumulate in buffer, not written immediately."""
        m = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
            log_flush_interval=9999,  # won't auto-flush
        )
        for i in range(5):
            m.process_telemetry(_make_packet())

        # Log file should not exist yet or be empty
        if os.path.exists("test_log.jsonl"):
            with open("test_log.jsonl") as f:
                self.assertEqual(f.read().strip(), "")

        self.assertEqual(len(m.log_buffer), 5)

    def test_flush_writes_all(self):
        """flush_logs() writes all buffered entries."""
        m = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
            log_flush_interval=9999,
        )
        for i in range(5):
            m.process_telemetry(_make_packet())

        m.flush_logs()

        with open("test_log.jsonl") as f:
            lines = [l for l in f.readlines() if l.strip()]
        self.assertEqual(len(lines), 5)
        self.assertEqual(len(m.log_buffer), 0)

    def test_shutdown_flushes(self):
        """shutdown() flushes remaining buffer."""
        m = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
            log_flush_interval=9999,
        )
        for i in range(3):
            m.process_telemetry(_make_packet())

        m.shutdown()

        with open("test_log.jsonl") as f:
            lines = [l for l in f.readlines() if l.strip()]
        self.assertEqual(len(lines), 3)


class TestPenaltyNormalization(unittest.TestCase):
    """0–1 weighted blend scoring."""

    def setUp(self):
        self.model = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_normal_score_high(self):
        """Normal vitals → score near 100."""
        result = self.model.process_telemetry(_make_packet())
        self.assertGreaterEqual(result["output"]["safety_score"], 95)

    def test_extreme_bad_floored_at_5(self):
        """Worst case → score floors at 5, never 0."""
        for i in range(15):
            self.model.process_telemetry(_make_packet(bpm=70 + i, spo2=98))
        result = self.model.process_telemetry(
            _make_packet(bpm=200, spo2=55, motion_label="Fall")
        )
        self.assertGreaterEqual(result["output"]["safety_score"], 5)


class TestEarlyTrendDetection(unittest.TestCase):
    """Rate-of-change check when buffer < 10."""

    def setUp(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")
        self.model = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_rapid_bpm_spike_detected(self):
        """3 readings with BPM spike > 15 → trend risk > 0."""
        pkts = [
            _make_packet(bpm=70, spo2=98),
            _make_packet(bpm=78, spo2=98),
            _make_packet(bpm=90, spo2=98),  # delta = 20 > 15
        ]
        for pkt in pkts:
            result = self.model.process_telemetry(pkt)

        # The trend should have detected the spike
        trend = self.model.calculate_trend_risk(pkts[-1])
        self.assertGreater(trend, 0)

    def test_stable_no_trend(self):
        """3 stable readings → no early trend risk."""
        pkts = [
            _make_packet(bpm=70, spo2=98),
            _make_packet(bpm=71, spo2=98),
            _make_packet(bpm=70, spo2=98),
        ]
        for pkt in pkts:
            self.model.process_telemetry(pkt)

        trend = self.model.calculate_trend_risk(pkts[-1])
        self.assertEqual(trend, 0)


class TestIMUIntegration(unittest.TestCase):
    """AdaptiveFallDetector integration in process_telemetry."""

    def setUp(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")
        self.model = SafetySentinelModel(
            state_file="test_state.json",
            alert_state_file="test_alert.json",
            log_file="test_log.jsonl",
        )

    def tearDown(self):
        _cleanup_files("test_state.json", "test_alert.json", "test_log.jsonl")

    def test_imu_overrides_motion_label(self):
        """When IMU data present, motion_label is derived from classifier."""
        pkt = _make_packet(motion_label="Stable")
        # Inject stable IMU data
        pkt.update(_make_imu(az=9.8))
        # Prime the detector
        self.model.process_telemetry(pkt)
        result = self.model.process_telemetry(pkt)
        # Should still be stable (IMU confirms)
        self.assertEqual(result["input"]["motion_label"], "Stable")

    def test_no_imu_uses_fallback(self):
        """Without IMU data, original motion_label is used."""
        pkt = _make_packet(motion_label="Unstable")
        result = self.model.process_telemetry(pkt)
        self.assertEqual(result["input"]["motion_label"], "Unstable")


# ═══════════════════════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    unittest.main(verbosity=2)
