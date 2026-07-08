#!/usr/bin/env python3
"""
Gym Exercise Form Correction — Streamlit Web Dashboard
========================================================
Premium, dark-themed web UI with glassmorphism design.

Modes:
  • Snapshot  — capture frames via st.camera_input
  • Video     — upload & analyze a video file

Usage:
  streamlit run app.py
"""

import sys
import os
import time
import io
import tempfile

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import cv2
import numpy as np
from PIL import Image

from config import Exercise, COLORS
from src.pose_estimator import PoseEstimator
from src.feature_engineer import extract_exercise_features
from src.form_analyzer import FormAnalyzer
from src.rep_counter import RepCounter

# Optional ML imports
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
EXERCISE_DISPLAY_MAP = {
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


# ==================== CUSTOM CSS ============================================

CUSTOM_CSS = """
<style>
/* ----- Import Google Fonts ----- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ----- Global Theme ----- */
:root {
    --bg-primary: #0a0e17;
    --bg-secondary: #111827;
    --bg-card: rgba(17, 24, 39, 0.7);
    --glass-bg: rgba(255, 255, 255, 0.05);
    --glass-border: rgba(255, 255, 255, 0.08);
    --text-primary: #f0f4f8;
    --text-secondary: #94a3b8;
    --accent-cyan: #06d6a0;
    --accent-pink: #ef476f;
    --accent-blue: #118ab2;
    --accent-yellow: #ffd166;
    --gradient-primary: linear-gradient(135deg, #06d6a0 0%, #118ab2 100%);
    --gradient-danger: linear-gradient(135deg, #ef476f 0%, #ff6b6b 100%);
    --gradient-bg: linear-gradient(180deg, #0a0e17 0%, #1a1a2e 50%, #16213e 100%);
    --shadow-lg: 0 20px 60px rgba(0, 0, 0, 0.4);
    --shadow-glow: 0 0 30px rgba(6, 214, 160, 0.15);
}

/* ----- Reset & Base ----- */
.stApp {
    background: var(--gradient-bg) !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
    color: var(--text-primary) !important;
}

[data-testid="stSidebar"] {
    background: rgba(10, 14, 23, 0.95) !important;
    backdrop-filter: blur(20px) !important;
    border-right: 1px solid var(--glass-border) !important;
}

[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--accent-cyan) !important;
    font-weight: 700 !important;
}

/* ----- Glass Card ----- */
.glass-card {
    background: var(--glass-bg);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 24px;
    margin: 12px 0;
    box-shadow: var(--shadow-lg);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.glass-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-glow);
}

/* ----- Score Gauge ----- */
.score-gauge {
    text-align: center;
    padding: 28px 20px;
}
.score-value {
    font-size: 72px;
    font-weight: 800;
    line-height: 1;
    background: var(--gradient-primary);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-fill-color: transparent;
    text-shadow: 0 0 40px rgba(6, 214, 160, 0.3);
    animation: pulse-glow 2s ease-in-out infinite;
}
.score-value.warning {
    background: linear-gradient(135deg, #ffd166 0%, #ef476f 100%);
    -webkit-background-clip: text;
    background-clip: text;
}
.score-value.danger {
    background: var(--gradient-danger);
    -webkit-background-clip: text;
    background-clip: text;
}
.score-label {
    font-size: 14px;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 3px;
    margin-top: 8px;
    font-weight: 600;
}

@keyframes pulse-glow {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.85; }
}

/* ----- Rep Counter ----- */
.rep-counter {
    text-align: center;
    padding: 20px;
}
.rep-value {
    font-size: 64px;
    font-weight: 800;
    color: var(--accent-cyan);
    text-shadow: 0 0 30px rgba(6, 214, 160, 0.4);
}
.rep-label {
    font-size: 13px;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 3px;
    font-weight: 600;
}

/* ----- Error Messages ----- */
.error-item {
    display: flex;
    align-items: center;
    padding: 10px 16px;
    margin: 6px 0;
    background: rgba(239, 71, 111, 0.08);
    border-left: 3px solid var(--accent-pink);
    border-radius: 8px;
    font-size: 14px;
    color: #ff8fa3;
    animation: slide-in 0.3s ease-out;
}

@keyframes slide-in {
    from { opacity: 0; transform: translateX(-10px); }
    to { opacity: 1; transform: translateX(0); }
}

/* ----- Phase Badge ----- */
.phase-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    background: rgba(17, 138, 178, 0.2);
    border: 1px solid rgba(17, 138, 178, 0.4);
    color: #64d2ff;
}

/* ----- Metric Cards ----- */
[data-testid="stMetric"] {
    background: var(--glass-bg) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 12px !important;
    padding: 16px !important;
}
[data-testid="stMetricValue"] {
    color: var(--accent-cyan) !important;
    font-weight: 700 !important;
}

/* ----- Sidebar Styling ----- */
.sidebar-logo {
    text-align: center;
    padding: 20px 0 10px 0;
}
.sidebar-logo h1 {
    font-size: 22px;
    font-weight: 800;
    background: var(--gradient-primary);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.sidebar-divider {
    height: 1px;
    background: var(--glass-border);
    margin: 16px 0;
}

/* ----- Progress Bars ----- */
.stProgress > div > div {
    background: var(--gradient-primary) !important;
    border-radius: 10px !important;
}

/* ----- Buttons ----- */
.stButton > button {
    background: var(--gradient-primary) !important;
    color: #0a0e17 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 8px 24px !important;
    transition: all 0.3s ease !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(6, 214, 160, 0.3) !important;
}

/* ----- Hide Streamlit Branding ----- */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
</style>
"""


# ==================== SESSION STATE =========================================

def _init_session_state():
    """Initialize Streamlit session state variables."""
    defaults = {
        "pose_estimator": None,
        "form_analyzer": None,
        "rep_counter": None,
        "exercise_clf": None,
        "form_classifiers": {},
        "current_exercise": EXERCISE_LIST[0] if EXERCISE_LIST else "squat",
        "auto_detect": False,
        "sensitivity": 0.7,
        "rep_count": 0,
        "form_score": 100,
        "form_errors": [],
        "current_phase": "IDLE",
        "score_history": [],
        "session_log": [],
        "total_frames": 0,
        "good_frames": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _init_components():
    """Initialize pipeline components (once per session)."""
    if st.session_state.pose_estimator is None:
        st.session_state.pose_estimator = PoseEstimator()
        st.session_state.form_analyzer = FormAnalyzer()
        st.session_state.rep_counter = None

        # Load ML models
        if ML_AVAILABLE:
            ex_path = os.path.join(MODELS_DIR, "exercise_classifier.pkl")
            if os.path.exists(ex_path):
                try:
                    clf = ExerciseClassifier()
                    clf.load_model(ex_path)
                    st.session_state.exercise_clf = clf
                except Exception:
                    pass

            for ex_name in EXERCISE_LIST:
                form_path = os.path.join(MODELS_DIR, f"form_classifier_{ex_name}.pkl")
                if os.path.exists(form_path):
                    try:
                        clf = FormQualityClassifier()
                        clf.load_model(form_path)
                        st.session_state.form_classifiers[ex_name] = clf
                    except Exception:
                        pass


# ==================== PROCESSING ============================================

def process_frame(frame):
    """Run the full analysis pipeline on a single frame."""
    pose = st.session_state.pose_estimator
    analyzer = st.session_state.form_analyzer
    exercise = st.session_state.current_exercise

    # 1. Pose estimation
    landmarks = pose.process_frame(frame)

    if landmarks is None:
        return frame, None

    # 2. Feature extraction
    try:
        features = extract_exercise_features(landmarks)
    except Exception:
        features = {}

    # 3. Exercise classification (auto-detect)
    if st.session_state.auto_detect and st.session_state.exercise_clf and features:
        try:
            vec = np.array([features.get(f, 0.0) for f in FEATURE_COLS]).reshape(1, -1)
            vec = np.nan_to_num(vec, nan=0.0)
            pred = st.session_state.exercise_clf.predict(vec)
            if pred is not None and len(pred) > 0:
                st.session_state.current_exercise = pred[0]
                exercise = pred[0]
        except Exception:
            pass

    # 4. Form analysis
    try:
        result = analyzer.analyze_form(landmarks, exercise)
        score = result.get("score", 100)
        errors = result.get("errors", [])
        is_good = result.get("is_good_form", True)
    except Exception:
        score, errors, is_good = 100, [], True

    # ML refinement
    if exercise in st.session_state.form_classifiers and features:
        try:
            vec = np.array([features.get(f, 0.0) for f in FEATURE_COLS]).reshape(1, -1)
            vec = np.nan_to_num(vec, nan=0.0)
            pred = st.session_state.form_classifiers[exercise].predict(vec)
            if pred is not None and len(pred) > 0 and pred[0] == "bad" and is_good:
                score = min(score, 60)
                is_good = False
                errors.append("ML model detected potential form issues")
        except Exception:
            pass

    # 5. Rep counting
    try:
        if not st.session_state.rep_counter or st.session_state.rep_counter.exercise_type.value != exercise:
            st.session_state.rep_counter = RepCounter(Exercise(exercise))
            st.session_state.rep_count = 0
            st.session_state.current_phase = "IDLE"

        result = st.session_state.rep_counter.update(landmarks)
        if result:
            st.session_state.rep_count, phase = result
            st.session_state.current_phase = phase.name if phase else "IDLE"
    except Exception:
        pass

    # Update session state
    st.session_state.form_score = score
    st.session_state.form_errors = errors
    st.session_state.total_frames += 1
    if is_good:
        st.session_state.good_frames += 1
    st.session_state.score_history.append(score)
    # Keep history manageable
    if len(st.session_state.score_history) > 300:
        st.session_state.score_history = st.session_state.score_history[-300:]

    # 6. Draw skeleton
    skeleton_color = (0, 200, 0) if score >= 80 else ((0, 200, 255) if score >= 50 else (0, 0, 220))
    frame = pose.draw_landmarks(frame, landmarks, color=skeleton_color)

    return frame, features


# ==================== UI COMPONENTS =========================================

def render_sidebar():
    """Render the sidebar with controls and stats."""
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-logo"><h1>🏋️ GYM FORM AI</h1></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        # Exercise selector
        st.markdown("### 🎯 Exercise")
        display_names = [EXERCISE_DISPLAY_MAP[e] for e in EXERCISE_LIST]
        selected_idx = st.selectbox(
            "Select exercise",
            range(len(EXERCISE_LIST)),
            format_func=lambda i: display_names[i],
            index=EXERCISE_LIST.index(st.session_state.current_exercise)
            if st.session_state.current_exercise in EXERCISE_LIST
            else 0,
            label_visibility="collapsed",
        )
        if not st.session_state.auto_detect:
            st.session_state.current_exercise = EXERCISE_LIST[selected_idx]

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        # Detection mode
        st.markdown("### 🤖 Detection Mode")
        auto = st.toggle(
            "Auto-detect exercise",
            value=st.session_state.auto_detect,
            help="Automatically detect which exercise is being performed",
        )
        st.session_state.auto_detect = auto

        # Sensitivity
        st.markdown("### ⚡ Sensitivity")
        sens = st.slider(
            "Form checking sensitivity",
            min_value=0.3,
            max_value=1.0,
            value=st.session_state.sensitivity,
            step=0.05,
            label_visibility="collapsed",
        )
        st.session_state.sensitivity = sens

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        # Reset button
        if st.button("🔄 Reset Session", use_container_width=True):
            st.session_state.rep_count = 0
            st.session_state.form_score = 100
            st.session_state.form_errors = []
            st.session_state.score_history = []
            st.session_state.session_log = []
            st.session_state.total_frames = 0
            st.session_state.good_frames = 0
            st.session_state.rep_counter = RepCounter()
            st.rerun()

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        # Session stats
        st.markdown("### 📊 Session Stats")
        total = st.session_state.total_frames
        good = st.session_state.good_frames
        pct = (good / total * 100) if total > 0 else 0

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Frames", total)
        with col2:
            st.metric("Good Form", f"{pct:.0f}%")

        avg_score = (
            np.mean(st.session_state.score_history)
            if st.session_state.score_history
            else 100
        )
        st.metric("Avg Score", f"{avg_score:.0f}")

        # Model status
        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown("### 🧠 Model Status")
        if st.session_state.exercise_clf:
            st.success("Exercise classifier ✓")
        else:
            st.warning("No exercise model")

        n_form = len(st.session_state.form_classifiers)
        if n_form > 0:
            st.success(f"Form classifiers: {n_form} ✓")
        else:
            st.info("Using rule-based analysis")


def render_score_gauge(score):
    """Render the large form score gauge."""
    css_class = ""
    if score < 50:
        css_class = "danger"
    elif score < 80:
        css_class = "warning"

    st.markdown(
        f"""
        <div class="glass-card score-gauge">
            <div class="score-value {css_class}">{score}</div>
            <div class="score-label">Form Score</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_rep_counter():
    """Render the rep counter display."""
    st.markdown(
        f"""
        <div class="glass-card rep-counter">
            <div class="rep-value">{st.session_state.rep_count}</div>
            <div class="rep-label">Repetitions</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_phase_indicator():
    """Render the current exercise phase."""
    phase = st.session_state.current_phase
    st.markdown(
        f"""
        <div class="glass-card" style="text-align:center; padding:14px;">
            <div class="phase-badge">{phase}</div>
            <div style="font-size:12px; color:var(--text-secondary); margin-top:6px;">
                Current Phase
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_error_messages():
    """Render form correction messages."""
    errors = st.session_state.form_errors
    if not errors:
        st.markdown(
            """
            <div class="glass-card" style="text-align:center; padding:16px;">
                <span style="font-size:28px;">✅</span>
                <div style="color: var(--accent-cyan); font-weight:600; margin-top:4px;">
                    Great Form!
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        items_html = ""
        icons = ["⚠️", "🔴", "❌", "⛔"]
        for i, err in enumerate(errors[:5]):
            icon = icons[i % len(icons)]
            items_html += f'<div class="error-item">{icon}&nbsp;&nbsp;{err}</div>'

        st.markdown(
            f"""
            <div class="glass-card">
                <div style="font-weight:600; margin-bottom:8px; color:var(--accent-pink);">
                    Corrections Needed
                </div>
                {items_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_score_chart():
    """Render the form score history chart."""
    history = st.session_state.score_history
    if len(history) > 1:
        import pandas as pd
        chart_df = pd.DataFrame({"Form Score": history})
        st.line_chart(chart_df, use_container_width=True, height=200)
    else:
        st.info("Score history will appear here as you exercise.")


# ==================== MAIN APP ==============================================

def main():
    st.set_page_config(
        page_title="Gym Form AI — Exercise Correction",
        page_icon="🏋️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Inject custom CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Initialize
    _init_session_state()
    _init_components()

    # Sidebar
    render_sidebar()

    # ---- Main Area ----
    st.markdown(
        """
        <h1 style="text-align:center; font-weight:800;
                    background: linear-gradient(135deg, #06d6a0, #118ab2);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    font-size:2.2rem; margin-bottom:4px;">
            Gym Exercise Form Correction
        </h1>
        <p style="text-align:center; color:#94a3b8; margin-bottom:24px;">
            AI-powered real-time posture analysis &amp; feedback
        </p>
        """,
        unsafe_allow_html=True,
    )

    # ---- Input Mode Tabs ----
    tab_snapshot, tab_video = st.tabs(["📸 Camera Snapshot", "🎬 Video Upload"])

    # ========================= SNAPSHOT MODE =================================
    with tab_snapshot:
        col_cam, col_metrics = st.columns([3, 1])

        with col_cam:
            camera_image = st.camera_input(
                "Capture a frame for analysis",
                label_visibility="collapsed",
            )

            if camera_image is not None:
                # Decode image
                img = Image.open(camera_image)
                frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

                # Process
                processed, features = process_frame(frame)

                # Display result
                result_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
                st.image(result_rgb, use_container_width=True)

        with col_metrics:
            render_score_gauge(st.session_state.form_score)
            render_rep_counter()
            render_phase_indicator()

        # Correction messages below the video
        st.markdown("---")
        msg_col1, msg_col2 = st.columns([1, 1])
        with msg_col1:
            render_error_messages()
        with msg_col2:
            exercise = st.session_state.current_exercise
            display = EXERCISE_DISPLAY_MAP.get(exercise, exercise)
            st.markdown(
                f"""
                <div class="glass-card" style="text-align:center; padding:16px;">
                    <div style="font-size:32px;">🏋️</div>
                    <div style="font-weight:700; font-size:18px; margin:6px 0;
                                color:var(--accent-cyan);">
                        {display}
                    </div>
                    <div style="font-size:12px; color:var(--text-secondary);">
                        {'Auto-detected' if st.session_state.auto_detect else 'Manual selection'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ========================= VIDEO MODE ====================================
    with tab_video:
        uploaded = st.file_uploader(
            "Upload a video for analysis",
            type=["mp4", "avi", "mov", "mkv"],
            label_visibility="collapsed",
        )

        if uploaded is not None:
            # Save to temp file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded.read())
            tfile.close()

            cap = cv2.VideoCapture(tfile.name)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_vid = cap.get(cv2.CAP_PROP_FPS) or 30

            st.info(f"Video: {total_frames} frames at {fps_vid:.0f} FPS")

            progress_bar = st.progress(0, text="Analyzing video...")
            frame_placeholder = st.empty()

            # Metrics columns
            v_col1, v_col2, v_col3 = st.columns(3)
            score_placeholder = v_col1.empty()
            rep_placeholder = v_col2.empty()
            phase_placeholder = v_col3.empty()

            # Process every Nth frame for speed
            skip = max(1, int(fps_vid / 10))
            frame_idx = 0
            processed_count = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1

                if frame_idx % skip != 0:
                    continue

                processed, features = process_frame(frame)
                processed_count += 1

                # Display every few processed frames
                if processed_count % 3 == 0:
                    result_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(result_rgb, use_container_width=True)

                    with score_placeholder.container():
                        render_score_gauge(st.session_state.form_score)
                    with rep_placeholder.container():
                        render_rep_counter()
                    with phase_placeholder.container():
                        render_phase_indicator()

                # Update progress
                progress = min(frame_idx / max(total_frames, 1), 1.0)
                progress_bar.progress(progress, text=f"Frame {frame_idx}/{total_frames}")

            cap.release()
            progress_bar.progress(1.0, text="Analysis complete! ✓")

            # Show final results
            st.markdown("---")
            render_error_messages()

            # Cleanup temp file
            try:
                os.unlink(tfile.name)
            except Exception:
                pass

    # ========================= BOTTOM SECTION ================================
    st.markdown("---")

    bottom_col1, bottom_col2 = st.columns([1, 1])

    with bottom_col1:
        st.markdown(
            """
            <div class="glass-card">
                <h3 style="color:var(--accent-cyan); margin-bottom:12px;">
                    📈 Form Score History
                </h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_score_chart()

    with bottom_col2:
        st.markdown(
            """
            <div class="glass-card">
                <h3 style="color:var(--accent-cyan); margin-bottom:12px;">
                    📋 Session Summary
                </h3>
            </div>
            """,
            unsafe_allow_html=True,
        )

        total = st.session_state.total_frames
        good = st.session_state.good_frames
        reps = st.session_state.rep_count
        avg = np.mean(st.session_state.score_history) if st.session_state.score_history else 100
        min_score = min(st.session_state.score_history) if st.session_state.score_history else 100
        max_score = max(st.session_state.score_history) if st.session_state.score_history else 100

        import pandas as pd

        summary_data = {
            "Metric": [
                "Total Frames Analyzed",
                "Good Form Frames",
                "Good Form %",
                "Total Reps",
                "Average Score",
                "Min Score",
                "Max Score",
                "Current Exercise",
            ],
            "Value": [
                str(total),
                str(good),
                f"{(good/total*100):.1f}%" if total > 0 else "—",
                str(reps),
                f"{avg:.0f}",
                str(int(min_score)),
                str(int(max_score)),
                EXERCISE_DISPLAY_MAP.get(
                    st.session_state.current_exercise,
                    st.session_state.current_exercise,
                ),
            ],
        }
        st.table(pd.DataFrame(summary_data))


if __name__ == "__main__":
    main()
