# Gym Exercise Form Correction ML

A real-time machine learning system to analyze and correct gym exercise form using webcam feeds. This project utilizes MediaPipe for 3D pose estimation and scikit-learn for evaluating posture quality.

## Features
- **Real-time Pose Tracking**: Uses MediaPipe to extract 33 full-body landmarks.
- **5 Supported Exercises**: Squat, Deadlift, Bench Press, Bicep Curl, Shoulder Press.
- **Form Correction**: Rule-based limits combined with a Random Forest classifier to identify incorrect form.
- **Rep Counting**: Automated repetition counting based on phase-state machines.
- **Visual & Audio Feedback**: Screen overlays showing joint angles, skeleton status, rep counts, and text-to-speech form correction cues.
- **Two Applications**:
  - Standalone OpenCV camera app (`run_webcam.py`)
  - Premium Streamlit Web Dashboard (`app.py`)

## Installation

1. Clone this repository.
2. Ensure you have Python 3.9+ installed.
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Data Collection
To train the machine learning models, you must collect your own reference data (or use synthetic data logic built into training).
```bash
python scripts/collect_data.py
```
Follow the CLI instructions to select an exercise, label the form as "good" or "bad", and record yourself.

### 2. Model Training
Once data is collected, train the Random Forest classifiers:
```bash
python scripts/train_model.py
```
This will train the models and save them in the `models/` directory.

### 3. Running the OpenCV App
For a lightweight, fast overlay, run the webcam app:
```bash
python run_webcam.py
```
- Press `1-5` to manually select the exercise.
- Press `r` to reset rep counter.
- Press `q` to quit.

### 4. Running the Streamlit Web Dashboard
For a modern, premium UI experience:
```bash
streamlit run app.py
```

## How It Works
- **Pose Estimation (`src/pose_estimator.py`)**: Captures webcam frames and uses MediaPipe to identify key body joints.
- **Feature Engineering (`src/feature_engineer.py`)**: Transforms coordinate data into invariant biomechanical angles using trigonometry.
- **Classification (`src/exercise_classifier.py`)**: Scikit-Learn models trained on angle data predict whether the posture falls within standard safety limits.
- **Form Analysis & Rep Counting (`src/form_analyzer.py` & `src/rep_counter.py`)**: Tracks the phase of the motion (descending, bottom, ascending) and compares live angles to threshold boundaries set in `config.py`.
- **Feedback Engine (`src/feedback_engine.py`)**: Handles the OpenCV drawing and audio Text-To-Speech queues.

## Architecture
```
├── config.py                 # Core configurations and angle thresholds
├── app.py                    # Streamlit Web App
├── run_webcam.py             # OpenCV App
├── src/
│   ├── pose_estimator.py     # MediaPipe wrapper
│   ├── feature_engineer.py   # Geometry and angle features
│   ├── exercise_classifier.py# ML Model wrappers
│   ├── form_analyzer.py      # Rule + ML form checks
│   ├── rep_counter.py        # Rep state machine
│   └── feedback_engine.py    # UI & TTS feedback
├── scripts/
│   ├── collect_data.py       # Data recording script
│   ├── train_model.py        # Training pipeline
│   └── evaluate_model.py     # Evaluation and metrics
```

## License
MIT License
