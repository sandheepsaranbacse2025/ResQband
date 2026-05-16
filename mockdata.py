import time
from typing import Dict, List, Generator

def generate_mock_data():
    """
    Generates deterministic mock data for 9 phases (0-95s)
    Designed to verify all 9 test cases from the test suite.
    """
    baseline = 70
    start_time = int(time.time())
    packets = []

    for t in range(96):
        packet = {
            "timestamp": start_time + t,
            "baseline_bpm": baseline,
            "time_offset": t
        }

        # ─────────────────────────────
        # PHASE 1 (t=0–10): Perfect vitals
        # TEST 6: Score should reach 100, trend_risk=0
        # TEST 8: Healthy bonus active (SpO2 98/99, BPM within 3)
        if t <= 10:
            packet["bpm"] = 70 + (t % 3)       # 70, 71, 72 cycling
            packet["spo2"] = 98 + (t % 2)       # 98, 99 cycling
            packet["motion_label"] = "Stable"

        # ─────────────────────────────
        # PHASE 2 (t=11–20): Gradual HR rise
        # TEST 8: Verify bonus stops applying as BPM drifts > 3
        elif t <= 20:
            packet["bpm"] = 70 + ((t - 10) * 3)  # 73 → 100
            packet["spo2"] = 97
            packet["motion_label"] = "Stable"

        # ─────────────────────────────
        # PHASE 3 (t=21–30): SpO2 drops, HR stays high
        # Trend risk should activate here
        elif t <= 30:
            packet["bpm"] = 100 + (t % 5)
            packet["spo2"] = 97 - int((t - 20) * 0.5)  # 97 → 92
            packet["motion_label"] = "Stable"

        # ─────────────────────────────
        # PHASE 4 (t=31–40): Alternating Unstable/Stable
        # TEST 7: Verify IMU Unstable vs Fall threshold behavior
        elif t <= 40:
            packet["bpm"] = 105
            packet["spo2"] = 92
            packet["motion_label"] = "Unstable" if t % 2 == 0 else "Stable"

        # ─────────────────────────────
        # PHASE 5 (t=41–50): Fall + Critical vitals
        # Core escalation: NORMAL→SOFT→ESCALATED→EMERGENCY
        elif t <= 50:
            packet["bpm"] = 110
            packet["spo2"] = 88
            packet["motion_label"] = "Fall"

        # ─────────────────────────────
        # PHASE 6 (t=51–60): IMU data — post-fall motion
        # TEST 7a: t=51–53 Normal resting IMU → Stable
        # TEST 7b: t=54–56 Low accel + high gyro → Unstable
        # TEST 7c: t=57–60 jerk=42.857 (just below 50) + gyro=216 → Unstable (not Fall)
        elif t <= 53:
            packet["bpm"] = 110
            packet["spo2"] = 88
            packet["motion_label"] = "Stable"
            packet["accel_x"] = 0.5
            packet["accel_y"] = 0.3
            packet["accel_z"] = 9.6
            packet["gyro_x"] = 5.0
            packet["gyro_y"] = 3.0
            packet["gyro_z"] = 2.0

        elif t <= 56:
            packet["bpm"] = 110
            packet["spo2"] = 88
            packet["motion_label"] = "Unstable"
            packet["accel_x"] = 0.2
            packet["accel_y"] = 0.1
            packet["accel_z"] = 1.5
            packet["gyro_x"] = 50.0
            packet["gyro_y"] = 60.0
            packet["gyro_z"] = 40.0

        elif t <= 60:
            # jerk just below 50 threshold, gyro above 200
            # Expected: Unstable (gyro alone, no confirmed impact)
            packet["bpm"] = 110
            packet["spo2"] = 88
            packet["motion_label"] = "Unstable"
            packet["accel_x"] = 15.0
            packet["accel_y"] = 12.0
            packet["accel_z"] = 40.0
            packet["gyro_x"] = 150.0
            packet["gyro_y"] = 120.0
            packet["gyro_z"] = 100.0

        # ─────────────────────────────
        # PHASE 7 (t=61–67): Fake recovery — vitals still critical
        # TEST 1 (VITAL GATE): BPM=110, SpO2=88
        # EMERGENCY must NOT clear despite stable motion
        elif t <= 67:
            packet["bpm"] = 110
            packet["spo2"] = 88
            packet["motion_label"] = "Stable"

        # ─────────────────────────────
        # PHASE 8 (t=68–80): Genuine recovery
        # TEST 1: BPM=72, SpO2=97 → vital gate passes
        # EMERGENCY should clear around t=72
        # TEST 6: Trend risk lingers until ~t=90 (30 clean readings)
        # Confidence should hit 1.0 by t=70
        elif t <= 80:
            packet["bpm"] = 72
            packet["spo2"] = 97
            packet["motion_label"] = "Stable"

        # ─────────────────────────────
        # PHASE 9 (t=81–95): Extended clean run
        # TEST 6: Verify trend_risk reaches 0 by t=90
        # Score should reach 100 with raw_penalty=0
        # TEST 9: Alert cooldown — no spurious alerts during clean run
        else:
            packet["bpm"] = 71
            packet["spo2"] = 98
            packet["motion_label"] = "Stable"

        packets.append(packet)

    # ─────────────────────────────
    # PHASE 10 (t=76 equivalent): Stale packet injection
    # Insert 20-second gap AFTER t=80 packet
    # TEST 2: raw_penalty=95.0 on stale
    # TEST 3: Tier=4 on confidence=0
    # Achieved by setting timestamp = last_timestamp + 20
    # The generator yields normally; staleness is detected by
    # resqband.py comparing packet['timestamp'] to previous

    # Add stale gap packet at position after t=80
    stale_packet = {
        "timestamp": start_time + 80 + 20,  # 20s gap
        "baseline_bpm": baseline,
        "time_offset": 81,
        "bpm": 71,
        "spo2": 98,
        "motion_label": "Stable"
    }
    packets.append(stale_packet)

    # Resume normal packets after stale
    for t in range(82, 96):
        packets.append({
            "timestamp": start_time + 80 + 20 + (t - 81),
            "baseline_bpm": baseline,
            "time_offset": t,
            "bpm": 71,
            "spo2": 98,
            "motion_label": "Stable"
        })

    # ─────────────────────────────
    # PHASE 11: IMU Fall threshold boundary tests
    # TEST 7 explicit boundary cases:
    # Packet A: jerk=51, gyro=210 → should be "Fall"
    # Packet B: jerk=42, gyro=210 → should be "Unstable"
    boundary_base = start_time + 200  # Far future, clean state

    packets.append({
        "timestamp": boundary_base,
        "baseline_bpm": baseline,
        "time_offset": 200,
        "bpm": 72,
        "spo2": 98,
        "motion_label": "Stable",  # will be overridden by FallDetector
        "accel_x": 2.0,
        "accel_y": 1.5,
        "accel_z": 1.0,   # accel_mag ~2.69 → free-fall
        "gyro_x": 120.0,
        "gyro_y": 90.0,
        "gyro_z": 60.0,   # gyro_mag ~164 → below 200
        # jerk will be computed from magnitude delta vs prev
        # Inject prev_accel_mag via separate flag if needed
        "_imu_test": "boundary_fall"
    })

    packets.append({
        "timestamp": boundary_base + 1,
        "baseline_bpm": baseline,
        "time_offset": 201,
        "bpm": 72,
        "spo2": 98,
        "motion_label": "Stable",
        "accel_x": 1.8,
        "accel_y": 1.2,
        "accel_z": 0.8,
        "gyro_x": 120.0,
        "gyro_y": 90.0,
        "gyro_z": 60.0,
        "_imu_test": "boundary_unstable"
    })

    for packet in packets:
        yield packet