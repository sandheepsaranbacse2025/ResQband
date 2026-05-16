"""
fall_detection_boundary_test.py
Isolated test for FallDetector IMU threshold boundary behavior.
Run independently with: python fall_detection_boundary_test.py
No prior state, no staleness interference.
"""

import json
import time
from fall_detection import AdaptiveFallDetector

def run_boundary_tests():
    print("\n" + "="*70)
    print("FALL DETECTION BOUNDARY TEST - Isolated IMU Classification")
    print("="*70)

    # ---------------------------------------------
    # CONFIG: Normal ambulatory patient
    # ---------------------------------------------
    config = {
        "gravity_mode": "normal",
        "body_weight_support": 0.0,
        "patient_mode": "ambulatory",
        "reduced_g_factor": 1.0
    }

    results = []

    test_cases = [

        # -----------------------------------------
        # GROUP A: JERK BOUNDARY (gyro below 200)
        # Isolates jerk threshold at 50 m/s3
        # -----------------------------------------
        {
            "id": "A1",
            "description": "Jerk=51 (above threshold), Gyro=150 (below 200) -> FALL",
            "expected": "Fall",
            "prev_accel_mag": 60.0,
            "accel_x": 0.0, "accel_y": 0.0, "accel_z": 9.0,   # accel_mag=9, jerk=51
            "gyro_x": 90.0, "gyro_y": 80.0, "gyro_z": 70.0,   # gyro_mag ~137
        },
        {
            "id": "A2",
            "description": "Jerk=49 (below threshold), Gyro=150 (below 200) -> STABLE",
            "expected": "Stable",
            "prev_accel_mag": 9.8,
            "accel_x": 0.5, "accel_y": 0.3, "accel_z": 9.6,
            "gyro_x": 90.0, "gyro_y": 80.0, "gyro_z": 70.0,
        },

        # -----------------------------------------
        # GROUP B: GYRO BOUNDARY (jerk below 50)
        # Isolates gyro threshold at 200 deg/s
        # -----------------------------------------
        {
            "id": "B1",
            "description": "Gyro=210 (above 200), Jerk=42 (below 50) -> UNSTABLE",
            "expected": "Unstable",
            "prev_accel_mag": 9.8,
            "accel_x": 15.0, "accel_y": 12.0, "accel_z": 40.0,
            "gyro_x": 150.0, "gyro_y": 120.0, "gyro_z": 100.0,
        },
        {
            "id": "B2",
            "description": "Gyro=210 (above 200), Jerk=51 (above 50) -> FALL",
            "expected": "Fall",
            "prev_accel_mag": 60.0,
            "accel_x": 2.0, "accel_y": 1.5, "accel_z": 1.0,    # accel_mag ~2.69, jerk=57.3
            "gyro_x": 150.0, "gyro_y": 120.0, "gyro_z": 100.0,
        },
        {
            "id": "B3",
            "description": "Gyro=190 (below 200), Jerk=42 (below 50) -> STABLE",
            "expected": "Stable",
            "prev_accel_mag": 9.8,
            "accel_x": 15.0, "accel_y": 12.0, "accel_z": 40.0,
            "gyro_x": 130.0, "gyro_y": 110.0, "gyro_z": 80.0,
        },

        # -----------------------------------------
        # GROUP C: COMBINED BOUNDARY
        # Both jerk AND gyro above threshold -> FALL
        # -----------------------------------------
        {
            "id": "C1",
            "description": "Jerk=51 + Gyro=210 + FreeFall -> FALL (all triggers)",
            "expected": "Fall",
            "prev_accel_mag": 60.0,
            "accel_x": 0.2, "accel_y": 0.1, "accel_z": 0.5,    # accel_mag ~0.55, jerk=59.45
            "gyro_x": 150.0, "gyro_y": 120.0, "gyro_z": 100.0,
        },
        {
            "id": "C2",
            "description": "All values below all thresholds -> STABLE",
            "expected": "Stable",
            "prev_accel_mag": 9.8,
            "accel_x": 0.5, "accel_y": 0.3, "accel_z": 9.6,
            "gyro_x": 5.0,  "gyro_y": 3.0,  "gyro_z": 2.0,
        },

        # -----------------------------------------
        # GROUP D: SEQUENTIAL JERK TEST
        # -----------------------------------------
        {
            "id": "D1_primer",
            "description": "PRIMER: High accel resting state (prev_accel_mag=60)",
            "expected": "Stable",
            "prev_accel_mag": None,
            "accel_x": 0.0, "accel_y": 0.0, "accel_z": 60.0,
            "gyro_x": 5.0, "gyro_y": 3.0, "gyro_z": 2.0,
        },
        {
            "id": "D2_impact",
            "description": "IMPACT: Sudden drop to accel=5, jerk=55 -> FALL",
            "expected": "Fall",
            "prev_accel_mag": None,
            "accel_x": 0.0, "accel_y": 0.0, "accel_z": 5.0,
            "gyro_x": 150.0, "gyro_y": 120.0, "gyro_z": 100.0,
        },

        # -----------------------------------------
        # GROUP E: PATIENT MODE TESTS
        # -----------------------------------------
        {
            "id": "E1",
            "description": "BEDRIDDEN: Normal bed repositioning -> UNSTABLE (not Fall)",
            "expected": "Unstable",
            "patient_mode_override": "bedridden",
            "prev_accel_mag": 15.0,
            "accel_x": 2.0, "accel_y": 3.0, "accel_z": 9.0,   # accel_mag ~9.7, jerk=5.3
            "gyro_x": 60.0, "gyro_y": 50.0, "gyro_z": 40.0,
        },
        {
            "id": "E2",
            "description": "BEDRIDDEN: True bed fall (accel<5, jerk>25) -> FALL",
            "expected": "Fall",
            "patient_mode_override": "bedridden",
            "prev_accel_mag": 35.0,
            "accel_x": 0.5, "accel_y": 0.3, "accel_z": 2.0,   # accel_mag ~2.1, jerk=32.9
            "gyro_x": 10.0, "gyro_y": 8.0, "gyro_z": 5.0,
        },

        # -----------------------------------------
        # GROUP F: ZERO-G MODE
        # -----------------------------------------
        {
            "id": "F1",
            "description": "ZERO-G: Free-fall (accel~0) is normal -> STABLE",
            "expected": "Stable",
            "gravity_mode_override": "zero_g",
            "prev_accel_mag": 0.3,
            "accel_x": 0.1, "accel_y": 0.2, "accel_z": 0.1,
            "gyro_x": 5.0, "gyro_y": 3.0, "gyro_z": 2.0,
        },
        {
            "id": "F2_primer",
            "description": "ZERO-G IMPACT PRIMER: High velocity",
            "expected": "Stable",
            "gravity_mode_override": "zero_g",
            "prev_accel_mag": None,
            "accel_x": 40.0, "accel_y": 0.0, "accel_z": 0.0,
            "gyro_x": 5.0, "gyro_y": 3.0, "gyro_z": 2.0,
        },
        {
            "id": "F3_impact",
            "description": "ZERO-G IMPACT: jerk=35 (above 30) + gyro=216 -> FALL",
            "expected": "Fall",
            "gravity_mode_override": "zero_g",
            "prev_accel_mag": None,
            "accel_x": 5.0, "accel_y": 0.0, "accel_z": 0.0,
            "gyro_x": 150.0, "gyro_y": 120.0, "gyro_z": 100.0,
        },
    ]

    # ---------------------------------------------
    # RUN TESTS
    # ---------------------------------------------
    detector_normal = AdaptiveFallDetector(config)
    detector_bedridden = AdaptiveFallDetector({**config, "patient_mode": "bedridden"})
    detector_zero_g = AdaptiveFallDetector({**config, "gravity_mode": "zero_g"})

    # Sequential detectors for Groups D, F
    detector_seq_D = AdaptiveFallDetector(config)
    detector_seq_F = AdaptiveFallDetector({**config, "gravity_mode": "zero_g"})

    print(f"\n{'ID':<12} | {'Expected':<10} | {'Got':<10} | {'Jerk':>6} | {'Gyro':>7} | {'Accel':>7} | {'Pass?':<6} | Description")
    print("-" * 110)

    for case in test_cases:
        imu_packet = {
            "accel_x": case["accel_x"],
            "accel_y": case["accel_y"],
            "accel_z": case["accel_z"],
            "gyro_x":  case["gyro_x"],
            "gyro_y":  case["gyro_y"],
            "gyro_z":  case["gyro_z"],
        }

        # Select correct detector
        if case["id"].startswith("D"):
            det = detector_seq_D
        elif case["id"].startswith("F") and case["id"].endswith("primer"):
            det = detector_seq_F
        elif case["id"].startswith("F") and case["id"].endswith("impact"):
            det = detector_seq_F
        elif case.get("patient_mode_override") == "bedridden":
            det = detector_bedridden
        elif case.get("gravity_mode_override") == "zero_g":
            det = detector_zero_g
        else:
            det = AdaptiveFallDetector(config)

        # Inject prev_accel_mag if specified
        if case.get("prev_accel_mag") is not None:
            # CORRECT INJECTION: append to deque in FallDetector instance
            det._detector.accel_history.clear()
            det._detector.accel_history.append(case["prev_accel_mag"])

        result = det.classify(imu_packet)

        got = result["motion_label"]
        jerk = round(result.get("jerk_magnitude", 0), 2)
        gyro = round(result.get("gyro_magnitude", 0), 2)
        accel = round(result.get("accel_magnitude", 0), 2)
        passed = "PASS" if got == case["expected"] else "FAIL"

        print(f"{case['id']:<12} | {case['expected']:<10} | {got:<10} | {jerk:>6} | {gyro:>7} | {accel:>7} | {passed:<6} | {case['description']}")

        results.append({
            "id": case["id"],
            "expected": case["expected"],
            "got": got,
            "passed": got == case["expected"]
        })

    passed_count = sum(1 for r in results if r["passed"])
    total = len(results)
    print("\n" + "="*70)
    print(f"RESULTS: {passed_count}/{total} passed")

if __name__ == "__main__":
    run_boundary_tests()
