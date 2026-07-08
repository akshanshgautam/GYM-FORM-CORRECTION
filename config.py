"""
Gym Exercise Form Correction — Central Configuration
=====================================================

Defines exercise types, joint-angle thresholds (biomechanics-based),
MediaPipe confidence settings, colour schemes, phase state-machines,
form error messages, and MediaPipe landmark index mappings.
"""

from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import mediapipe as mp

# ─── Exercise Types ────────────────────────────────────────────────────────────

class Exercise(Enum):
    """Supported exercises."""
    SQUAT = "squat"
    DEADLIFT = "deadlift"
    BENCH_PRESS = "bench_press"
    BICEP_CURL = "bicep_curl"
    SHOULDER_PRESS = "shoulder_press"


# ─── Exercise Phases ───────────────────────────────────────────────────────────

class SquatPhase(Enum):
    STANDING = auto()
    DESCENDING = auto()
    BOTTOM = auto()
    ASCENDING = auto()

class DeadliftPhase(Enum):
    STANDING = auto()
    DESCENDING = auto()
    BOTTOM = auto()
    ASCENDING = auto()

class BenchPressPhase(Enum):
    LOCKED_OUT = auto()
    DESCENDING = auto()
    BOTTOM = auto()
    PRESSING = auto()

class BicepCurlPhase(Enum):
    EXTENDED = auto()
    CURLING = auto()
    CONTRACTED = auto()
    LOWERING = auto()

class ShoulderPressPhase(Enum):
    RACKED = auto()
    PRESSING = auto()
    LOCKED_OUT = auto()
    LOWERING = auto()


# Mapping from Exercise → Phase enum class
EXERCISE_PHASE_MAP: Dict[Exercise, type] = {
    Exercise.SQUAT: SquatPhase,
    Exercise.DEADLIFT: DeadliftPhase,
    Exercise.BENCH_PRESS: BenchPressPhase,
    Exercise.BICEP_CURL: BicepCurlPhase,
    Exercise.SHOULDER_PRESS: ShoulderPressPhase,
}


# ─── MediaPipe Landmark Indices ───────────────────────────────────────────────
# Uses mp.solutions.pose.PoseLandmark enum values (0-32).

class PoseLandmark(Enum):
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32

LANDMARK_INDICES = {
    # Face / head
    "NOSE": PoseLandmark.NOSE,                                   # 0
    "LEFT_EYE_INNER": PoseLandmark.LEFT_EYE_INNER,              # 1
    "LEFT_EYE": PoseLandmark.LEFT_EYE,                          # 2
    "LEFT_EYE_OUTER": PoseLandmark.LEFT_EYE_OUTER,              # 3
    "RIGHT_EYE_INNER": PoseLandmark.RIGHT_EYE_INNER,            # 4
    "RIGHT_EYE": PoseLandmark.RIGHT_EYE,                        # 5
    "RIGHT_EYE_OUTER": PoseLandmark.RIGHT_EYE_OUTER,            # 6
    "LEFT_EAR": PoseLandmark.LEFT_EAR,                          # 7
    "RIGHT_EAR": PoseLandmark.RIGHT_EAR,                        # 8
    "MOUTH_LEFT": PoseLandmark.MOUTH_LEFT,                      # 9
    "MOUTH_RIGHT": PoseLandmark.MOUTH_RIGHT,                    # 10
    # Upper body
    "LEFT_SHOULDER": PoseLandmark.LEFT_SHOULDER,                 # 11
    "RIGHT_SHOULDER": PoseLandmark.RIGHT_SHOULDER,               # 12
    "LEFT_ELBOW": PoseLandmark.LEFT_ELBOW,                       # 13
    "RIGHT_ELBOW": PoseLandmark.RIGHT_ELBOW,                     # 14
    "LEFT_WRIST": PoseLandmark.LEFT_WRIST,                       # 15
    "RIGHT_WRIST": PoseLandmark.RIGHT_WRIST,                     # 16
    "LEFT_PINKY": PoseLandmark.LEFT_PINKY,                       # 17
    "RIGHT_PINKY": PoseLandmark.RIGHT_PINKY,                     # 18
    "LEFT_INDEX": PoseLandmark.LEFT_INDEX,                       # 19
    "RIGHT_INDEX": PoseLandmark.RIGHT_INDEX,                     # 20
    "LEFT_THUMB": PoseLandmark.LEFT_THUMB,                       # 21
    "RIGHT_THUMB": PoseLandmark.RIGHT_THUMB,                     # 22
    # Lower body
    "LEFT_HIP": PoseLandmark.LEFT_HIP,                           # 23
    "RIGHT_HIP": PoseLandmark.RIGHT_HIP,                         # 24
    "LEFT_KNEE": PoseLandmark.LEFT_KNEE,                         # 25
    "RIGHT_KNEE": PoseLandmark.RIGHT_KNEE,                       # 26
    "LEFT_ANKLE": PoseLandmark.LEFT_ANKLE,                       # 27
    "RIGHT_ANKLE": PoseLandmark.RIGHT_ANKLE,                     # 28
    "LEFT_HEEL": PoseLandmark.LEFT_HEEL,                         # 29
    "RIGHT_HEEL": PoseLandmark.RIGHT_HEEL,                       # 30
    "LEFT_FOOT_INDEX": PoseLandmark.LEFT_FOOT_INDEX,             # 31
    "RIGHT_FOOT_INDEX": PoseLandmark.RIGHT_FOOT_INDEX,           # 32
}

# Convenience shortcuts (integer values) for fast array indexing
LM = {name: lm.value for name, lm in LANDMARK_INDICES.items()}


# ─── MediaPipe Settings ───────────────────────────────────────────────────────

@dataclass
class MediaPipeConfig:
    """MediaPipe Pose configuration."""
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.7
    model_complexity: int = 1          # 0 = lite, 1 = full, 2 = heavy
    static_image_mode: bool = False
    smooth_landmarks: bool = True

MEDIAPIPE_CONFIG = MediaPipeConfig()


# ─── EMA Smoothing ────────────────────────────────────────────────────────────

EMA_ALPHA: float = 0.5   # Exponential moving average smoothing factor


# ─── Colour Schemes ───────────────────────────────────────────────────────────
# All colours in BGR (OpenCV convention).

@dataclass
class ColorScheme:
    """BGR colour constants for the feedback overlay."""
    GOOD: Tuple[int, int, int] = (0, 200, 0)        # Green
    WARNING: Tuple[int, int, int] = (0, 220, 255)    # Yellow
    BAD: Tuple[int, int, int] = (0, 0, 230)          # Red
    INFO: Tuple[int, int, int] = (255, 200, 0)       # Cyan-ish
    TEXT: Tuple[int, int, int] = (255, 255, 255)      # White
    BACKGROUND: Tuple[int, int, int] = (40, 40, 40)   # Dark grey
    OVERLAY: Tuple[int, int, int] = (0, 0, 0)         # Black (for alpha blend)
    SKELETON_DEFAULT: Tuple[int, int, int] = (245, 117, 66)  # Coral
    LANDMARK_DEFAULT: Tuple[int, int, int] = (245, 66, 230)  # Magenta

COLORS = ColorScheme()


# ─── Joint Angle Thresholds (degrees) ─────────────────────────────────────────
# Each exercise has a dict of angle names → (min_good, max_good) ranges.
# Values are based on accepted biomechanics literature.

@dataclass
class AngleRange:
    """Inclusive [min_good, max_good] range in degrees."""
    min_good: float
    max_good: float
    warning_margin: float = 10.0   # degrees outside good range before "bad"

    def classify(self, angle: float) -> str:
        """Return 'good', 'warning', or 'bad'."""
        if self.min_good <= angle <= self.max_good:
            return "good"
        if (self.min_good - self.warning_margin <= angle
                <= self.max_good + self.warning_margin):
            return "warning"
        return "bad"


# ── Squat thresholds ──
SQUAT_THRESHOLDS: Dict[str, AngleRange] = {
    # Knee angle at bottom should be 70-100° (parallel or below)
    "knee_angle": AngleRange(min_good=70.0, max_good=100.0, warning_margin=12.0),
    # Hip angle at bottom: 60-100°
    "hip_angle": AngleRange(min_good=60.0, max_good=100.0, warning_margin=12.0),
    # Torso lean from vertical: 0-45° (slight forward lean is okay)
    "torso_lean": AngleRange(min_good=0.0, max_good=45.0, warning_margin=10.0),
    # Knee valgus symmetry: ideally 0.85-1.15 (left/right ratio close to 1)
    "knee_symmetry": AngleRange(min_good=0.85, max_good=1.15, warning_margin=0.10),
    # Knee-over-toe: knee shouldn't travel far past toes
    "knee_over_toe": AngleRange(min_good=70.0, max_good=110.0, warning_margin=10.0),
    # Standing knee angle (nearly straight)
    "standing_knee_angle": AngleRange(min_good=160.0, max_good=180.0, warning_margin=10.0),
}

# ── Deadlift thresholds ──
DEADLIFT_THRESHOLDS: Dict[str, AngleRange] = {
    # Back angle from vertical at bottom: 0-55° (good hip hinge, not excessive)
    "back_angle": AngleRange(min_good=0.0, max_good=55.0, warning_margin=10.0),
    # Hip angle at bottom: 50-90°
    "hip_angle": AngleRange(min_good=50.0, max_good=90.0, warning_margin=10.0),
    # Knee angle at bottom: 100-140° (soft bend, not deep squat)
    "knee_angle": AngleRange(min_good=100.0, max_good=140.0, warning_margin=10.0),
    # Spine alignment: 160-180° (flat back)
    "spine_alignment": AngleRange(min_good=160.0, max_good=180.0, warning_margin=10.0),
    # Lockout: hips fully extended at top, hip angle near 170-180°
    "lockout_hip_angle": AngleRange(min_good=165.0, max_good=180.0, warning_margin=8.0),
    # Standing knee angle
    "standing_knee_angle": AngleRange(min_good=165.0, max_good=180.0, warning_margin=8.0),
}

# ── Bench Press thresholds ──
BENCH_PRESS_THRESHOLDS: Dict[str, AngleRange] = {
    # Elbow angle at bottom: 70-100° (avoid going too deep)
    "elbow_angle": AngleRange(min_good=70.0, max_good=100.0, warning_margin=10.0),
    # Elbow flare: shoulder angle relative to torso, ~45-75°
    "elbow_flare": AngleRange(min_good=45.0, max_good=75.0, warning_margin=10.0),
    # Wrist over elbow alignment (wrist-elbow angle deviation from vertical)
    "wrist_alignment": AngleRange(min_good=160.0, max_good=180.0, warning_margin=10.0),
    # Locked out elbow at top: 160-180°
    "lockout_elbow_angle": AngleRange(min_good=160.0, max_good=180.0, warning_margin=8.0),
    # Shoulder symmetry
    "shoulder_symmetry": AngleRange(min_good=0.85, max_good=1.15, warning_margin=0.10),
}

# ── Bicep Curl thresholds ──
BICEP_CURL_THRESHOLDS: Dict[str, AngleRange] = {
    # Elbow angle at full contraction: 30-60°
    "contracted_elbow_angle": AngleRange(min_good=30.0, max_good=60.0, warning_margin=10.0),
    # Elbow angle at full extension: 150-175°
    "extended_elbow_angle": AngleRange(min_good=150.0, max_good=175.0, warning_margin=10.0),
    # Elbow drift: shoulder angle should stay near 0-15° (elbow pinned)
    "elbow_drift": AngleRange(min_good=0.0, max_good=15.0, warning_margin=8.0),
    # Body swing / torso lean: 0-8°
    "torso_lean": AngleRange(min_good=0.0, max_good=8.0, warning_margin=6.0),
    # Elbow symmetry (left/right)
    "elbow_symmetry": AngleRange(min_good=0.85, max_good=1.15, warning_margin=0.10),
}

# ── Shoulder Press thresholds ──
SHOULDER_PRESS_THRESHOLDS: Dict[str, AngleRange] = {
    # Elbow angle at lockout: 160-180°
    "lockout_elbow_angle": AngleRange(min_good=160.0, max_good=180.0, warning_margin=8.0),
    # Elbow angle at racked/bottom: 75-100°
    "racked_elbow_angle": AngleRange(min_good=75.0, max_good=100.0, warning_margin=10.0),
    # Torso lean from vertical during press: 0-12°
    "torso_lean": AngleRange(min_good=0.0, max_good=12.0, warning_margin=8.0),
    # Elbow position relative to shoulder (frontal plane): 70-110°
    "elbow_position": AngleRange(min_good=70.0, max_good=110.0, warning_margin=10.0),
    # Shoulder symmetry
    "shoulder_symmetry": AngleRange(min_good=0.85, max_good=1.15, warning_margin=0.10),
}

# Master threshold mapping
EXERCISE_THRESHOLDS: Dict[Exercise, Dict[str, AngleRange]] = {
    Exercise.SQUAT: SQUAT_THRESHOLDS,
    Exercise.DEADLIFT: DEADLIFT_THRESHOLDS,
    Exercise.BENCH_PRESS: BENCH_PRESS_THRESHOLDS,
    Exercise.BICEP_CURL: BICEP_CURL_THRESHOLDS,
    Exercise.SHOULDER_PRESS: SHOULDER_PRESS_THRESHOLDS,
}


# ─── Phase Transition Angle Thresholds ─────────────────────────────────────────
# Defines the primary joint angle that drives the phase state machine, plus the
# thresholds for transitioning between phases.  Uses hysteresis (enter/exit
# differ) to prevent double-counting reps.

@dataclass
class PhaseThresholds:
    """Angle thresholds for rep-counting state machine transitions."""
    # Primary angle used to drive the state machine
    primary_angle_name: str          # e.g. "knee" or "elbow"
    # Phase transitions — angles in degrees
    descending_enter: float          # angle drops below this → enter descending
    bottom_enter: float              # angle drops below this → enter bottom
    ascending_exit: float            # angle rises above this → count rep
    hysteresis: float = 5.0          # buffer to avoid flicker

SQUAT_PHASE_THRESHOLDS = PhaseThresholds(
    primary_angle_name="knee",
    descending_enter=155.0,
    bottom_enter=100.0,
    ascending_exit=155.0,
    hysteresis=5.0,
)

DEADLIFT_PHASE_THRESHOLDS = PhaseThresholds(
    primary_angle_name="hip",
    descending_enter=160.0,
    bottom_enter=90.0,
    ascending_exit=160.0,
    hysteresis=5.0,
)

BENCH_PRESS_PHASE_THRESHOLDS = PhaseThresholds(
    primary_angle_name="elbow",
    descending_enter=155.0,
    bottom_enter=100.0,
    ascending_exit=155.0,
    hysteresis=5.0,
)

BICEP_CURL_PHASE_THRESHOLDS = PhaseThresholds(
    primary_angle_name="elbow",
    descending_enter=150.0,   # from extended, starts curling when below 150
    bottom_enter=60.0,        # contracted
    ascending_exit=150.0,     # back to extended
    hysteresis=5.0,
)

SHOULDER_PRESS_PHASE_THRESHOLDS = PhaseThresholds(
    primary_angle_name="elbow",
    descending_enter=155.0,
    bottom_enter=100.0,
    ascending_exit=155.0,
    hysteresis=5.0,
)

EXERCISE_PHASE_THRESHOLDS: Dict[Exercise, PhaseThresholds] = {
    Exercise.SQUAT: SQUAT_PHASE_THRESHOLDS,
    Exercise.DEADLIFT: DEADLIFT_PHASE_THRESHOLDS,
    Exercise.BENCH_PRESS: BENCH_PRESS_PHASE_THRESHOLDS,
    Exercise.BICEP_CURL: BICEP_CURL_PHASE_THRESHOLDS,
    Exercise.SHOULDER_PRESS: SHOULDER_PRESS_PHASE_THRESHOLDS,
}


# ─── Form Error Messages ──────────────────────────────────────────────────────

FORM_ERRORS: Dict[Exercise, Dict[str, str]] = {
    Exercise.SQUAT: {
        "knee_valgus": "Knees caving inward — push knees out over toes",
        "insufficient_depth": "Not hitting parallel — go deeper",
        "excessive_forward_lean": "Excessive forward lean — keep chest up",
        "back_rounding": "Back is rounding — brace your core",
        "knee_over_toe": "Knees travelling too far past toes",
        "asymmetric_stance": "Uneven weight distribution — centre the bar",
        "heels_rising": "Heels lifting off the ground — sit back",
    },
    Exercise.DEADLIFT: {
        "back_rounding": "Back is rounding — maintain neutral spine",
        "insufficient_hip_hinge": "Not hinging at hips — push hips back",
        "lockout_incomplete": "Incomplete lockout — squeeze glutes at top",
        "bar_drift": "Bar drifting away from body — keep bar close",
        "knee_lockout_early": "Knees locking out before hips — synchronise",
        "hyperextension": "Over-extending at the top — stop at neutral",
    },
    Exercise.BENCH_PRESS: {
        "elbow_flare": "Elbows flaring too wide — tuck elbows ~45°",
        "uneven_press": "Bar path is uneven — press symmetrically",
        "insufficient_rom": "Not touching chest — full range of motion",
        "wrist_misalignment": "Wrists bent back — stack wrist over elbow",
        "loss_of_arch": "Losing upper-back arch — retract scapulae",
        "lockout_incomplete": "Not fully locking out at the top",
    },
    Exercise.BICEP_CURL: {
        "elbow_drift": "Elbows drifting forward — pin elbows to sides",
        "body_swing": "Using body momentum — keep torso still",
        "incomplete_contraction": "Not fully contracting — squeeze at top",
        "incomplete_extension": "Not fully extending — control the negative",
        "asymmetric_curl": "Uneven curl — match left and right",
    },
    Exercise.SHOULDER_PRESS: {
        "excessive_lean": "Leaning back too much — brace core and stay upright",
        "elbow_flare": "Elbows flaring — keep elbows under wrists",
        "incomplete_lockout": "Not locking out overhead — fully extend arms",
        "asymmetric_press": "Uneven press — press both arms equally",
        "neck_strain": "Pushing head too far forward — keep neutral neck",
    },
}


# ─── Feature Names (for ML pipeline) ──────────────────────────────────────────
# The canonical ordering of features extracted by feature_engineer.py.

ALL_FEATURE_NAMES: List[str] = [
    "left_hip_angle",
    "right_hip_angle",
    "left_knee_angle",
    "right_knee_angle",
    "left_elbow_angle",
    "right_elbow_angle",
    "left_shoulder_angle",
    "right_shoulder_angle",
    "torso_lean_angle",
    "spine_alignment_angle",
    "hip_symmetry_ratio",
    "knee_symmetry_ratio",
    "elbow_symmetry_ratio",
    "shoulder_symmetry_ratio",
]

# Per-exercise feature subsets
EXERCISE_FEATURE_NAMES: Dict[Exercise, List[str]] = {
    Exercise.SQUAT: [
        "left_hip_angle", "right_hip_angle",
        "left_knee_angle", "right_knee_angle",
        "torso_lean_angle", "spine_alignment_angle",
        "hip_symmetry_ratio", "knee_symmetry_ratio",
    ],
    Exercise.DEADLIFT: [
        "left_hip_angle", "right_hip_angle",
        "left_knee_angle", "right_knee_angle",
        "torso_lean_angle", "spine_alignment_angle",
        "hip_symmetry_ratio", "knee_symmetry_ratio",
    ],
    Exercise.BENCH_PRESS: [
        "left_elbow_angle", "right_elbow_angle",
        "left_shoulder_angle", "right_shoulder_angle",
        "elbow_symmetry_ratio", "shoulder_symmetry_ratio",
    ],
    Exercise.BICEP_CURL: [
        "left_elbow_angle", "right_elbow_angle",
        "left_shoulder_angle", "right_shoulder_angle",
        "torso_lean_angle",
        "elbow_symmetry_ratio",
    ],
    Exercise.SHOULDER_PRESS: [
        "left_elbow_angle", "right_elbow_angle",
        "left_shoulder_angle", "right_shoulder_angle",
        "torso_lean_angle",
        "elbow_symmetry_ratio", "shoulder_symmetry_ratio",
    ],
}


# ─── Skeleton Drawing Connections ──────────────────────────────────────────────
# Pairs of landmark indices for drawing the skeleton overlay.

SKELETON_CONNECTIONS: List[Tuple[int, int]] = [
    # Torso
    (LM["LEFT_SHOULDER"], LM["RIGHT_SHOULDER"]),
    (LM["LEFT_SHOULDER"], LM["LEFT_HIP"]),
    (LM["RIGHT_SHOULDER"], LM["RIGHT_HIP"]),
    (LM["LEFT_HIP"], LM["RIGHT_HIP"]),
    # Left arm
    (LM["LEFT_SHOULDER"], LM["LEFT_ELBOW"]),
    (LM["LEFT_ELBOW"], LM["LEFT_WRIST"]),
    # Right arm
    (LM["RIGHT_SHOULDER"], LM["RIGHT_ELBOW"]),
    (LM["RIGHT_ELBOW"], LM["RIGHT_WRIST"]),
    # Left leg
    (LM["LEFT_HIP"], LM["LEFT_KNEE"]),
    (LM["LEFT_KNEE"], LM["LEFT_ANKLE"]),
    # Right leg
    (LM["RIGHT_HIP"], LM["RIGHT_KNEE"]),
    (LM["RIGHT_KNEE"], LM["RIGHT_ANKLE"]),
    # Feet
    (LM["LEFT_ANKLE"], LM["LEFT_HEEL"]),
    (LM["LEFT_ANKLE"], LM["LEFT_FOOT_INDEX"]),
    (LM["LEFT_HEEL"], LM["LEFT_FOOT_INDEX"]),
    (LM["RIGHT_ANKLE"], LM["RIGHT_HEEL"]),
    (LM["RIGHT_ANKLE"], LM["RIGHT_FOOT_INDEX"]),
    (LM["RIGHT_HEEL"], LM["RIGHT_FOOT_INDEX"]),
]


# ─── Feedback / UI Constants ──────────────────────────────────────────────────

FORM_SCORE_GOOD_THRESHOLD: float = 75.0   # ≥ this → good form
FORM_SCORE_WARN_THRESHOLD: float = 50.0   # ≥ this but < good → warning

FONT_SCALE_LARGE: float = 1.2
FONT_SCALE_MEDIUM: float = 0.8
FONT_SCALE_SMALL: float = 0.55

OVERLAY_ALPHA: float = 0.55               # Transparency for dashboard overlay

# Minimum landmark visibility to trust the landmark
MIN_LANDMARK_VISIBILITY: float = 0.5
