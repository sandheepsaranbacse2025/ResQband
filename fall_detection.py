"""
fall_detection.py — Multi-Environment Fall Detection Pipeline for ResQBand

Classifies motion from raw IMU (accelerometer + gyroscope) data across four
operating environments:
  1. Normal gravity (ambulatory, wheelchair)
  2. Zero gravity (space / ISS)
  3. Reduced gravity (Moon 0.16g, Mars 0.38g, anti-gravity treadmill)
  4. Bedridden / no normal motion

No external dependencies — uses only math from the standard library.
"""

import math
from collections import deque
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants — physiological & physics thresholds
# ---------------------------------------------------------------------------

EARTH_GRAVITY: float = 9.80665  # m/s², standard gravity

# --- Normal (1g ambulatory) thresholds ---
NORMAL_FREEFALL_ACCEL: float = 3.0       # m/s² — below this ≈ free-fall
NORMAL_IMPACT_JERK: float = 50.0         # m/s³ — sudden deceleration on impact
NORMAL_ROTATION_GYRO: float = 200.0      # °/s  — body rotation during fall
NORMAL_UNSTABLE_JERK: float = 15.0       # m/s³ — stumble / gait instability

# --- Zero-G thresholds ---
# In microgravity the resting accel ≈ 0, so free-fall detection is meaningless.
# We rely purely on jerk (collision with station walls, equipment) and gyro.
ZEROG_IMPACT_JERK: float = 30.0          # m/s³ — lower: no gravitational assist
ZEROG_ROTATION_GYRO: float = 150.0       # °/s  — uncontrolled tumble
ZEROG_UNSTABLE_JERK: float = 10.0        # m/s³ — moderate bump

# --- Anti-gravity treadmill / rehab thresholds ---
# Patients bear only (1 - body_weight_support) × body weight.
# Free-fall threshold scales with effective gravity.
REHAB_IMPACT_JERK: float = 20.0          # m/s³ — loss of balance, not full fall
REHAB_UNSTABLE_JERK: float = 8.0         # m/s³ — gait wobble under unloading
REHAB_FREEFALL_RATIO: float = 0.3        # fraction of effective_g for free-fall

# --- Bedridden thresholds ---
# Patient is supine — accel ≈ 9.8 with minimal jerk. Normal bed repositioning
# (turning over, reaching for objects) must NOT be flagged as a fall.
BED_STABLE_JERK: float = 5.0             # m/s³ — normal in-bed movement
BED_UNSTABLE_JERK: float = 25.0          # m/s³ — vigorous repositioning
BED_FALL_ACCEL: float = 5.0              # m/s² — low accel = rolling off bed
BED_STABLE_ACCEL_TOLERANCE: float = 1.5  # m/s² — ±1.5 of 9.8 is normal supine


class FallDetector:
    """
    Base fall / motion classifier that operates on raw 6-axis IMU data.

    Supports four gravity modes and three patient mobility profiles via
    constructor parameters.  Call ``classify(imu_packet)`` once per sample.

    Parameters
    ----------
    gravity_mode : str
        ``"normal"`` (default), ``"zero_g"``, or ``"reduced_g"``.
    body_weight_support : float
        0.0 (default, full weight bearing) to 1.0 (fully unloaded).
        Relevant for anti-gravity treadmill / rehab scenarios.
    patient_mode : str
        ``"ambulatory"`` (default), ``"bedridden"``, or ``"wheelchair"``.
    reduced_g_factor : float
        Fraction of Earth gravity for reduced-g environments.
        E.g. 0.38 for Mars, 0.16 for Moon.  Ignored unless
        ``gravity_mode="reduced_g"``.
    buffer_size : int
        Number of past acceleration magnitudes to keep for jerk
        computation (default 5).
    """

    VALID_GRAVITY_MODES = {"normal", "zero_g", "reduced_g"}
    VALID_PATIENT_MODES = {"ambulatory", "bedridden", "wheelchair"}

    def __init__(
        self,
        gravity_mode: str = "normal",
        body_weight_support: float = 0.0,
        patient_mode: str = "ambulatory",
        reduced_g_factor: float = 1.0,
        buffer_size: int = 5,
    ) -> None:
        # --- Validate parameters ---
        if gravity_mode not in self.VALID_GRAVITY_MODES:
            raise ValueError(
                f"gravity_mode must be one of {self.VALID_GRAVITY_MODES}, "
                f"got '{gravity_mode}'"
            )
        if patient_mode not in self.VALID_PATIENT_MODES:
            raise ValueError(
                f"patient_mode must be one of {self.VALID_PATIENT_MODES}, "
                f"got '{patient_mode}'"
            )
        if not (0.0 <= body_weight_support <= 1.0):
            raise ValueError(
                f"body_weight_support must be in [0.0, 1.0], "
                f"got {body_weight_support}"
            )
        if not (0.0 < reduced_g_factor <= 1.0):
            raise ValueError(
                f"reduced_g_factor must be in (0.0, 1.0], "
                f"got {reduced_g_factor}"
            )

        self.gravity_mode: str = gravity_mode
        self.body_weight_support: float = body_weight_support
        self.patient_mode: str = patient_mode
        self.reduced_g_factor: float = reduced_g_factor

        # Jerk computation buffer — stores recent accel magnitudes
        self.accel_history: deque = deque(maxlen=buffer_size)

        # Precompute effective gravity for the configured environment
        self.effective_gravity: float = self._compute_effective_gravity()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_effective_gravity(self) -> float:
        """Compute the expected resting acceleration magnitude."""
        if self.gravity_mode == "zero_g":
            return 0.0
        elif self.gravity_mode == "reduced_g":
            base_g = EARTH_GRAVITY * self.reduced_g_factor
        else:  # normal
            base_g = EARTH_GRAVITY

        # Anti-gravity treadmill reduces apparent weight
        return base_g * (1.0 - self.body_weight_support)

    @staticmethod
    def _vector_magnitude(x: float, y: float, z: float) -> float:
        """Euclidean magnitude of a 3-component vector."""
        return math.sqrt(x * x + y * y + z * z)

    def _compute_jerk(self, current_accel_mag: float) -> float:
        """
        Approximate jerk as the first-order difference of acceleration
        magnitude between the current and previous samples.

        Returns 0.0 on the very first sample (no history yet).
        """
        if len(self.accel_history) == 0:
            return 0.0
        return abs(current_accel_mag - self.accel_history[-1])

    # ------------------------------------------------------------------
    # Classification entry point
    # ------------------------------------------------------------------

    def classify(self, imu_packet: Dict) -> Dict:
        """
        Classify a single IMU sample into a motion label.

        Parameters
        ----------
        imu_packet : dict
            Must contain:
              ``accel_x``, ``accel_y``, ``accel_z`` — accelerometer (m/s²)
              ``gyro_x``, ``gyro_y``, ``gyro_z``   — gyroscope (°/s)

        Returns
        -------
        dict
            ``motion_label``     : "Stable", "Unstable", or "Fall"
            ``accel_magnitude``  : float
            ``jerk_magnitude``   : float
            ``gyro_magnitude``   : float
            ``confidence``       : float (0.0–1.0)
            ``environment_info`` : str — description of active mode
        """
        # --- Extract raw sensor values ---
        ax = float(imu_packet.get("accel_x", 0.0))
        ay = float(imu_packet.get("accel_y", 0.0))
        az = float(imu_packet.get("accel_z", 0.0))
        gx = float(imu_packet.get("gyro_x", 0.0))
        gy = float(imu_packet.get("gyro_y", 0.0))
        gz = float(imu_packet.get("gyro_z", 0.0))

        accel_mag = self._vector_magnitude(ax, ay, az)
        gyro_mag = self._vector_magnitude(gx, gy, gz)
        jerk_mag = self._compute_jerk(accel_mag)

        # Update history AFTER computing jerk (jerk uses previous tail)
        self.accel_history.append(accel_mag)

        # --- Route to environment-specific classifier ---
        if self.patient_mode == "bedridden":
            label, confidence = self._classify_bedridden(
                accel_mag, jerk_mag, gyro_mag
            )
            env_info = "bedridden"

        elif self.gravity_mode == "zero_g":
            label, confidence = self._classify_zero_g(
                accel_mag, jerk_mag, gyro_mag
            )
            env_info = "zero_g"

        elif (
            self.gravity_mode == "reduced_g"
            or self.body_weight_support > 0.0
        ):
            label, confidence = self._classify_reduced_g(
                accel_mag, jerk_mag, gyro_mag
            )
            env_info = (
                f"reduced_g (eff_g={self.effective_gravity:.2f}, "
                f"bws={self.body_weight_support:.0%})"
            )

        else:
            # Normal 1g ambulatory / wheelchair
            label, confidence = self._classify_normal(
                accel_mag, jerk_mag, gyro_mag
            )
            env_info = f"{self.patient_mode}"

        return {
            "motion_label": label,
            "accel_magnitude": round(accel_mag, 3),
            "jerk_magnitude": round(jerk_mag, 3),
            "gyro_magnitude": round(gyro_mag, 3),
            "confidence": round(confidence, 2),
            "environment_info": env_info,
        }

    # ------------------------------------------------------------------
    # Environment-specific classifiers
    # ------------------------------------------------------------------

    def _classify_normal(
        self, accel_mag: float, jerk_mag: float, gyro_mag: float
    ) -> Tuple[str, float]:
        """
        Standard 1g ambulatory classification.

        Fall = impact (high jerk) + (free-fall OR high rotation)
        Unstable = any single abnormal trigger
        Stable = everything within normal range
        """
        is_freefall = accel_mag < NORMAL_FREEFALL_ACCEL
        is_impact = jerk_mag > NORMAL_IMPACT_JERK
        is_rotating = gyro_mag > NORMAL_ROTATION_GYRO
        is_unstable_jerk = jerk_mag > NORMAL_UNSTABLE_JERK

        if is_impact and (is_freefall or is_rotating):
            # High-confidence fall: impact detected alongside weightlessness
            # or uncontrolled body rotation
            confidence = min(1.0, 0.7 + (jerk_mag / NORMAL_IMPACT_JERK - 1) * 0.15)
            return "Fall", confidence

        if is_freefall or is_impact or is_rotating or is_unstable_jerk:
            # Single abnormal signal — gait instability / stumble
            confidence = 0.6
            return "Unstable", confidence

        # Normal walking / standing
        confidence = min(1.0, 0.5 + len(self.accel_history) / 10)
        return "Stable", confidence

    def _classify_zero_g(
        self, accel_mag: float, jerk_mag: float, gyro_mag: float
    ) -> Tuple[str, float]:
        """
        Zero-gravity (space / ISS) classification.

        Free-fall detection is DISABLED — baseline accel is already ≈ 0.
        Rely exclusively on jerk (collision / impact) and gyro (tumble).
        """
        is_impact = jerk_mag > ZEROG_IMPACT_JERK
        is_tumbling = gyro_mag > ZEROG_ROTATION_GYRO
        is_unstable = jerk_mag > ZEROG_UNSTABLE_JERK

        if is_impact and is_tumbling:
            # Collision + uncontrolled rotation — equivalent to a "fall"
            confidence = min(1.0, 0.75 + (jerk_mag / ZEROG_IMPACT_JERK - 1) * 0.1)
            return "Fall", confidence

        if is_impact or is_tumbling or is_unstable:
            confidence = 0.55
            return "Unstable", confidence

        confidence = min(1.0, 0.5 + len(self.accel_history) / 10)
        return "Stable", confidence

    def _classify_reduced_g(
        self, accel_mag: float, jerk_mag: float, gyro_mag: float
    ) -> Tuple[str, float]:
        """
        Reduced gravity / anti-gravity treadmill classification.

        Free-fall threshold scales with effective gravity.
        Impact jerk threshold is lower because the patient is already
        partially supported — a loss of balance produces less jerk than
        a full-gravity fall.
        """
        eff_g = self.effective_gravity

        # Free-fall = accel drops below 30% of the environment's effective g
        freefall_threshold = max(0.5, eff_g * REHAB_FREEFALL_RATIO)
        is_freefall = accel_mag < freefall_threshold

        is_impact = jerk_mag > REHAB_IMPACT_JERK
        is_rotating = gyro_mag > NORMAL_ROTATION_GYRO  # rotation threshold unchanged
        is_unstable = jerk_mag > REHAB_UNSTABLE_JERK

        if is_impact and (is_freefall or is_rotating):
            confidence = min(1.0, 0.7 + (jerk_mag / REHAB_IMPACT_JERK - 1) * 0.1)
            return "Fall", confidence

        if is_freefall or is_impact or is_rotating or is_unstable:
            confidence = 0.55
            return "Unstable", confidence

        confidence = min(1.0, 0.5 + len(self.accel_history) / 10)
        return "Stable", confidence

    def _classify_bedridden(
        self, accel_mag: float, jerk_mag: float, gyro_mag: float
    ) -> Tuple[str, float]:
        """
        Bedridden patient classification.

        Gyro rotation is IGNORED for fall triggers because bed
        repositioning (turning over) naturally produces high gyro.

        Fall = rolling out of bed: sudden low accel (away from mattress
        support) combined with moderate jerk.
        Unstable = vigorous repositioning.
        Stable = lying still or gentle movement.
        """
        # Normal supine: accel ≈ 9.8 ± 1.5 m/s², jerk < 5 m/s³
        accel_deviation = abs(accel_mag - EARTH_GRAVITY)
        is_normal_accel = accel_deviation <= BED_STABLE_ACCEL_TOLERANCE
        is_low_jerk = jerk_mag < BED_STABLE_JERK

        # Fall: unexpected free-fall from bed height
        # Low accel (< 5.0) means gravity support lost + moderate jerk
        is_off_bed = accel_mag < BED_FALL_ACCEL
        is_bed_fall_jerk = jerk_mag > BED_UNSTABLE_JERK

        if is_off_bed and is_bed_fall_jerk:
            confidence = min(1.0, 0.8 + (jerk_mag / BED_UNSTABLE_JERK - 1) * 0.1)
            return "Fall", confidence

        if not is_low_jerk:
            # Repositioning — not dangerous but notable
            confidence = 0.5
            return "Unstable", confidence

        if is_normal_accel and is_low_jerk:
            confidence = min(1.0, 0.6 + len(self.accel_history) / 10)
            return "Stable", confidence

        # Edge case: unusual accel but low jerk (sliding?)
        confidence = 0.4
        return "Unstable", confidence


# -----------------------------------------------------------------------
# Adaptive wrapper — environment auto-selection from config dict
# -----------------------------------------------------------------------

class AdaptiveFallDetector:
    """
    Wraps :class:`FallDetector` and selects classification logic based
    on a configuration dictionary.  The ``classify()`` output matches
    the original ``FallDetector`` schema exactly, so ``resqband.py``
    needs zero changes to its integration code.

    Parameters
    ----------
    config : dict
        Keys (all optional, sensible defaults applied):
          ``gravity_mode``        : "normal" | "zero_g" | "reduced_g"
          ``body_weight_support`` : 0.0–1.0
          ``patient_mode``        : "ambulatory" | "bedridden" | "wheelchair"
          ``reduced_g_factor``    : 0.0–1.0  (e.g. 0.38 for Mars)

    Example
    -------
    >>> detector = AdaptiveFallDetector({
    ...     "gravity_mode": "reduced_g",
    ...     "body_weight_support": 0.5,
    ...     "patient_mode": "ambulatory",
    ...     "reduced_g_factor": 0.38,
    ... })
    >>> result = detector.classify(imu_packet)
    """

    DEFAULT_CONFIG: Dict[str, object] = {
        "gravity_mode": "normal",
        "body_weight_support": 0.0,
        "patient_mode": "ambulatory",
        "reduced_g_factor": 1.0,
    }

    def __init__(self, config: Optional[Dict] = None) -> None:
        cfg = dict(self.DEFAULT_CONFIG)
        if config:
            cfg.update(config)

        self._detector = FallDetector(
            gravity_mode=cfg["gravity_mode"],
            body_weight_support=cfg["body_weight_support"],
            patient_mode=cfg["patient_mode"],
            reduced_g_factor=cfg["reduced_g_factor"],
        )

        # Expose config for introspection
        self.config: Dict = cfg

    def classify(self, imu_packet: Dict) -> Dict:
        """
        Pass-through to the underlying FallDetector. Output schema is
        identical — drop-in compatible with resqband.py integration.
        """
        return self._detector.classify(imu_packet)

    def update_config(self, new_config: Dict) -> None:
        """
        Hot-swap the detector configuration at runtime (e.g. patient
        transferred from bed to wheelchair mid-session).
        """
        self.config.update(new_config)
        self._detector = FallDetector(
            gravity_mode=self.config["gravity_mode"],
            body_weight_support=self.config["body_weight_support"],
            patient_mode=self.config["patient_mode"],
            reduced_g_factor=self.config["reduced_g_factor"],
        )
