#!/usr/bin/env python3
"""
Gym Exercise Form Correction - Standalone Webcam Application
==============================================================
Full pipeline: pose estimation -> feature extraction -> exercise classification
-> form analysis -> rep counting -> real-time visual & audio feedback.

Controls:
  q       - Quit
  r       - Reset rep counter
  1-5     - Manually select exercise
  a       - Toggle auto-detection mode

Usage:
  python run_webcam.py
"""

import sys
import os
import time

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np

from config import (
    Exercise,
    MEDIAPIPE_CONFIG,
    COLORS,
)
from src.pose_estimator import PoseEstimator
from src.feature_engineer import extract_exercise_features
from src.form_analyzer import FormAnalyzer
from src.rep_counter import RepCounter
from src.feedback_engine import FeedbackEngine

# Conditional ML model imports
try:
    from src.exercise_classifier import ExerciseClassifier, FormQualityClassifier

    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
EXERCISE_LIST = [e.value for e in Exercise]
EXERCISE_DISPLAY = {
    name: name.replace("_", " ").title()
    for name in EXERCISE_LIST
}

FEATURE_COLS = [
    "left_hip_angle", "right_hip_angle",
    "left_knee_angle", "right_knee_angle",
    "left_elbow_angle", "right_elbow_angle",
    "left_shoulder_angle", "right_shoulder_angle",
    "torso_lean_angle", "spine_alignment_angle",
    "hip_symmetry", "knee_symmetry",
    "elbow_symmetry", "shoulder_symmetry",
]


class WebcamApp:
    """Main webcam application orchestrating the full pipeline."""

    def __init__(self):
        # --- Pipeline components ---
        self.pose = PoseEstimator(
            min_detection_confidence=MEDIAPIPE_CONFIG.min_detection_confidence,
            min_tracking_confidence=MEDIAPIPE_CONFIG.min_tracking_confidence,
        )
        self.form_analyzer = FormAnalyzer()
        self.rep_counter = None
        self.feedback_engine = FeedbackEngine()

        # --- ML models (optional) ---
        self.exercise_clf = None
        self.form_classifiers = {}
        self.ml_loaded = False
        self._load_models()

        # --- State ---
        self.auto_detect = True
        self.current_exercise = EXERCISE_LIST[0] if EXERCISE_LIST else "squat"
        self.current_exercise_idx = 0
        self.form_score = 100
        self.form_errors = []
        self.is_good_form = True
        self.rep_count = 0
        self.current_phase = "IDLE"
        self.fps = 0.0
        self.prev_time = time.time()
        self.frame_count = 0

    def _load_models(self):
        """Attempt to load trained ML models."""
        if not ML_AVAILABLE:
            print("  [!]  ML classifiers not available. Using rule-based analysis.")
            return

        exercise_model_path = os.path.join(MODELS_DIR, "exercise_classifier.pkl")

        if os.path.exists(exercise_model_path):
            try:
                self.exercise_clf = ExerciseClassifier()
                self.exercise_clf.load_model(exercise_model_path)
                print(f"  [OK] Exercise classifier loaded from {exercise_model_path}")
            except Exception as e:
                print(f"  [!]  Failed to load exercise classifier: {e}")
                self.exercise_clf = None
        else:
            print("  [!]  No exercise classifier found. Using manual selection.")

        # Load per-exercise form classifiers
        for ex_name in EXERCISE_LIST:
            form_path = os.path.join(MODELS_DIR, f"form_classifier_{ex_name}.pkl")
            if os.path.exists(form_path):
                try:
                    clf = FormQualityClassifier()
                    clf.load_model(form_path)
                    self.form_classifiers[ex_name] = clf
                except Exception:
                    pass

        self.ml_loaded = (self.exercise_clf is not None) or len(self.form_classifiers) > 0
        if self.ml_loaded:
            print(f"  [OK] Loaded {len(self.form_classifiers)} form classifiers")
        else:
            print("  [!]  No trained models found. Run 'python scripts/train_model.py' first.")
            print("      Falling back to rule-based analysis.")

    def _classify_exercise(self, features_dict):
        """Classify which exercise is being performed."""
        if self.exercise_clf is None or not self.auto_detect:
            return self.current_exercise

        try:
            feature_vec = np.array(
                [features_dict.get(f, 0.0) for f in FEATURE_COLS]
            ).reshape(1, -1)
            feature_vec = np.nan_to_num(feature_vec, nan=0.0)
            predicted = self.exercise_clf.predict(feature_vec)
            if predicted is not None and len(predicted) > 0:
                return predicted[0]
        except Exception:
            pass

        return self.current_exercise

    def _analyze_form(self, landmarks, features_dict, exercise_name):
        """Analyze form quality using ML + rule-based hybrid."""
        # Rule-based analysis (always available)
        try:
            result = self.form_analyzer.analyze_form(landmarks, exercise_name)
            score = result.get("score", 100)
            errors = result.get("errors", [])
            is_good = result.get("is_good_form", True)
        except Exception:
            score, errors, is_good = 100, [], True

        # ML-based refinement (if model available)
        if exercise_name in self.form_classifiers:
            try:
                feature_vec = np.array(
                    [features_dict.get(f, 0.0) for f in FEATURE_COLS]
                ).reshape(1, -1)
                feature_vec = np.nan_to_num(feature_vec, nan=0.0)
                ml_pred = self.form_classifiers[exercise_name].predict(feature_vec)
                if ml_pred is not None and len(ml_pred) > 0:
                    if ml_pred[0] == "bad" and is_good:
                        # ML says bad but rules say good - lower score
                        score = min(score, 60)
                        is_good = False
                        if "ML model detected form issues" not in errors:
                            errors.append("ML model detected form issues")
            except Exception:
                pass

        return score, errors, is_good

    def _update_rep_counter(self, landmarks, exercise_name):
        """Update the repetition counter."""
        try:
            if not self.rep_counter or self.rep_counter.exercise_type.value != exercise_name:
                self.rep_counter = RepCounter(Exercise(exercise_name))
                self.rep_count = 0
                self.current_phase = "IDLE"

            result = self.rep_counter.update(landmarks)
            if result is not None:
                count, phase = result
                self.rep_count = count
                self.current_phase = phase.name if phase else "IDLE"
        except Exception as e:
            pass

    def _update_fps(self):
        """Calculate FPS using exponential smoothing."""
        current_time = time.time()
        dt = current_time - self.prev_time
        if dt > 0:
            instant_fps = 1.0 / dt
            self.fps = 0.8 * self.fps + 0.2 * instant_fps
        self.prev_time = current_time

    def _draw_hud(self, frame):
        """Draw heads-up display with all metrics."""
        h, w = frame.shape[:2]

        # --- Top bar: dark semi-transparent background ---
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 100), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        # --- Exercise name ---
        display_name = EXERCISE_DISPLAY.get(
            self.current_exercise,
            self.current_exercise.replace("_", " ").title(),
        )
        mode_tag = "[AUTO]" if self.auto_detect else "[MANUAL]"
        cv2.putText(
            frame,
            f"{display_name}  {mode_tag}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )

        # --- FPS ---
        cv2.putText(
            frame,
            f"FPS: {self.fps:.0f}",
            (w - 140, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 180, 180),
            1,
        )

        # --- Form score bar ---
        bar_x = 15
        bar_y = 55
        bar_w = 250
        bar_h = 18
        score_ratio = np.clip(self.form_score / 100.0, 0, 1)

        # Background
        cv2.rectangle(
            frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1
        )

        # Color based on score
        if self.form_score >= 80:
            bar_color = COLORS.get("GREEN", (0, 200, 0))
        elif self.form_score >= 50:
            bar_color = COLORS.get("YELLOW", (0, 200, 255))
        else:
            bar_color = COLORS.get("RED", (0, 0, 220))

        # Filled portion
        fill_w = int(bar_w * score_ratio)
        cv2.rectangle(
            frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1
        )

        # Score text
        cv2.putText(
            frame,
            f"Form: {self.form_score}%",
            (bar_x + bar_w + 10, bar_y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            bar_color,
            2,
        )

        # --- Phase indicator ---
        cv2.putText(
            frame,
            f"Phase: {self.current_phase}",
            (15, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
        )

        # --- REP COUNTER (large, right side) ---
        rep_text = str(self.rep_count)
        (tw, th), _ = cv2.getTextSize(rep_text, cv2.FONT_HERSHEY_SIMPLEX, 3.0, 5)
        rep_x = w - tw - 30
        rep_y = 90

        # Shadow
        cv2.putText(
            frame, rep_text, (rep_x + 3, rep_y + 3),
            cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 0), 6,
        )
        # Main text
        cv2.putText(
            frame, rep_text, (rep_x, rep_y),
            cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 255, 200), 5,
        )

        # "REPS" label
        cv2.putText(
            frame, "REPS", (rep_x + tw // 2 - 25, rep_y + 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1,
        )

        # --- Error messages (bottom area) ---
        if self.form_errors:
            error_y = h - 30
            overlay2 = frame.copy()
            err_box_h = min(len(self.form_errors), 4) * 28 + 20
            cv2.rectangle(
                overlay2,
                (10, h - err_box_h - 10),
                (w - 10, h - 5),
                (30, 0, 0),
                -1,
            )
            cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)

            for i, err in enumerate(self.form_errors[:4]):
                y_pos = h - err_box_h + 15 + i * 28
                cv2.putText(
                    frame,
                    f"  {err}",
                    (20, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (100, 100, 255),
                    1,
                )

        # --- Controls hint ---
        controls = "q:Quit  r:Reset  1-5:Exercise  a:AutoDetect"
        cv2.putText(
            frame,
            controls,
            (w // 2 - 200, h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (100, 100, 100),
            1,
        )

        return frame

    def run(self):
        """Main application loop."""
        print("\n" + "+" + "-" * 56 + "+")
        print("|" + "  GYM FORM CORRECTION - WEBCAM APPLICATION  ".center(56) + "|")
        print("+" + "-" * 56 + "+")
        print()
        print("  Controls:")
        print("    q       - Quit")
        print("    r       - Reset rep counter")
        print("    1-5     - Select exercise manually")
        print("    a       - Toggle auto-detection")
        print()

        # Print exercise key mapping
        for i, name in enumerate(EXERCISE_LIST[:5], 1):
            display = EXERCISE_DISPLAY.get(name, name)
            print(f"    [{i}] {display}")
        print()

        # Open webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("  [X] ERROR: Cannot open webcam. Exiting.")
            sys.exit(1)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("  Webcam opened. Starting real-time analysis...\n")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue

                frame = cv2.flip(frame, 1)
                self._update_fps()

                # --- 1. Pose estimation ---
                landmarks = self.pose.process_frame(frame)

                if landmarks is not None:
                    # --- 2. Feature extraction ---
                    try:
                        features = extract_exercise_features(landmarks)
                    except Exception:
                        features = {}

                    # --- 3. Exercise classification ---
                    if features:
                        detected_exercise = self._classify_exercise(features)
                        if self.auto_detect:
                            self.current_exercise = detected_exercise

                    # --- 4. Form analysis ---
                    score, errors, is_good = self._analyze_form(
                        landmarks, features, self.current_exercise
                    )
                    self.form_score = score
                    self.form_errors = errors
                    self.is_good_form = is_good

                    # --- 5. Rep counting ---
                    self._update_rep_counter(landmarks, self.current_exercise)

                    # --- 6. Draw skeleton (color-coded) ---
                    skeleton_color = None
                    if self.form_score >= 80:
                        skeleton_color = COLORS.get("GREEN", (0, 200, 0))
                    elif self.form_score >= 50:
                        skeleton_color = COLORS.get("YELLOW", (0, 200, 255))
                    else:
                        skeleton_color = COLORS.get("RED", (0, 0, 220))

                    frame = self.pose.draw_landmarks(frame, landmarks, color=skeleton_color)

                    # --- 7. Visual feedback ---
                    try:
                        frame = self.feedback_engine.generate_visual_feedback(
                            frame, self.form_score, self.form_errors
                        )
                    except Exception:
                        pass

                else:
                    # No pose detected - dim feedback
                    self.form_errors = []

                # --- HUD overlay ---
                frame = self._draw_hud(frame)

                # --- Display ---
                cv2.imshow("Gym Form Correction", frame)

                # --- Keyboard input ---
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("r"):
                    self.rep_count = 0
                    if self.rep_counter:
                        self.rep_counter.reset()
                    print("  [RESET] Rep counter reset.")

                elif key == ord("a"):
                    self.auto_detect = not self.auto_detect
                    mode = "AUTO" if self.auto_detect else "MANUAL"
                    print(f"  [TOGGLE] Detection mode: {mode}")

                elif ord("1") <= key <= ord("5"):
                    idx = key - ord("1")
                    if idx < len(EXERCISE_LIST):
                        self.current_exercise = EXERCISE_LIST[idx]
                        self.current_exercise_idx = idx
                        self.auto_detect = False
                        self.rep_count = 0
                        self.rep_counter = None
                        display = EXERCISE_DISPLAY[self.current_exercise]
                        print(f"  -> Exercise set to: {display} (auto-detect OFF)")


        except KeyboardInterrupt:
            print("\n  Interrupted.")

        finally:
            cap.release()
            cv2.destroyAllWindows()
            if hasattr(self.pose, "close"):
                self.pose.close()
            print("\n  Application closed.\n")


def main():
    app = WebcamApp()
    app.run()


if __name__ == "__main__":
    main()
