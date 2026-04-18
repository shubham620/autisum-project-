# AI-Based Early Autism Screening System

## 📋 Table of Contents

1. [Overview](#overview)
2. [System Requirements](#system-requirements)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Detailed Usage](#detailed-usage)
6. [Architecture](#architecture)
7. [Module Documentation](#module-documentation)
8. [Output Explanation](#output-explanation)
9. [Deployment](#deployment)
10. [Troubleshooting](#troubleshooting)
11. [Ethics & Limitations](#ethics--limitations)
12. [Future Improvements](#future-improvements)

---

## Overview

**Project Title**: AI-Based Early Autism Screening via Multi-Modal Behavioral Response Analysis

This is a research-grade AI system that analyzes behavioral responses from short videos where a child's name is called. It provides assistive screening insights through multi-modal analysis of:

- **Gaze Direction**: Visual attention and eye contact
- **Head Movement**: Response through head turning
- **Facial Emotion**: Expression changes indicating responsiveness
- **Response Time**: Latency between stimulus and reaction

### Important Disclaimer

⚠️ **This system is NOT a diagnostic tool.** It is an assistive screening system for behavioral analysis. Professional diagnosis must be made by qualified healthcare professionals through comprehensive clinical assessment.

### Key Features

✅ Real-time video analysis (30+ FPS)  
✅ Multi-modal behavioral metrics  
✅ Comprehensive scoring system  
✅ Web-based interface (Streamlit)  
✅ Annotated video output  
✅ Detailed reports & visualizations  
✅ Production-ready architecture  

---

## System Requirements

### Hardware

- **GPU** (Recommended): NVIDIA GPU with CUDA support
  - Minimum: 2GB VRAM
  - Recommended: 6GB+ for batch processing
- **CPU** (Fallback): Multi-core processor (Intel i5+ or equivalent)
- **RAM**: 8GB+
- **Storage**: 5GB+ (for models and outputs)

### Software

- **Python**: 3.8 - 3.11
- **OS**: Windows, macOS, Linux
- **CUDA** (Optional): 11.8+ for GPU acceleration
- **FFmpeg**: Required for audio extraction from video

### Python Dependencies

See `requirements.txt` for full list. Main packages:
- OpenCV (2.8.0+)
- MediaPipe (0.8+)
- PyTorch/TensorFlow
- Librosa (audio processing)
- Streamlit (web interface)

---

## Installation

### Step 1: Clone/Setup Project

```bash
# Navigate to project directory
cd "path/to/cv project"

# Create Python virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### Step 2: Install FFmpeg

FFmpeg is required for audio extraction from video files.

**Windows:**
```bash
# Using Winget
winget install FFmpeg.FFmpeg

# Or using Chocolatey
choco install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

Verify installation:
```bash
ffmpeg -version
```

### Step 3: Install Python Dependencies

```bash
pip install --upgrade pip

# Install all required packages
pip install -r requirements.txt

# For GPU support (Optional, if you have CUDA):
# Replace torch with GPU version:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Step 4: Verify Installation

```bash
python -c "
import cv2
import torch
import mediapipe
import streamlit
print('✅ All dependencies installed successfully!')
print(f'PyTorch device: {torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")}')
"
```

---

## Quick Start

### Using the Web Interface (Recommended)

```bash
# Start Streamlit app
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

**Steps:**
1. Enter child's name
2. Upload video file (MP4/AVI)
3. Click "Start Analysis"
4. View results and download reports

### Using Python Script

```python
from main import analyze

# Run analysis
results = analyze(
    video_path="path/to/video.mp4",
    child_name="John",
    output_dir="outputs"
)

# Print summary
print(f"Attention Score: {results['attention_score']:.1f}/100")
print(f"Response: {results['response_interpretation']}")
print(f"Gaze Response: {results['gaze_response']}")
```

---

## Detailed Usage

### Web Interface (Streamlit)

#### Tab 1: Analysis

1. **Input Video**
   - Upload MP4, AVI, MOV, or MKV files
   - Recommended: 480p+ resolution, balanced lighting
   - Duration: 10-60 seconds recommended

2. **Configuration**
   - Enter child's name
   - Optionally adjust component weights
   - Click "Start Analysis"

3. **Processing**
   - Real-time progress display
   - Animated progress bar
   - Estimated time: 2-5 minutes per minute of video

#### Tab 2: Results

- **Behavioral Metrics**: Gaze, head turn, emotion, response time
- **Component Scores**: Individual scores (0-1) for each metric
- **Head Movement**: Yaw statistics
- **Emotion Distribution**: Breakdown of detected emotions
- **Download**: Export text report or JSON results

#### Tab 3: Visualizations

- **Score Breakdown**: Bar chart of components
- **Attention Gauge**: Visual representation of overall score
- **Video Preview**: Annotated output video with overlays
- **Emotion Distribution**: Pie chart of emotions

#### Tab 4: Information

- System documentation
- Dataset recommendations
- Limitations and biases
- Links to research resources

### Command Line Usage

#### Basic Analysis

```bash
python -c "
from main import analyze

results = analyze(
    'sample_video.mp4',
    'Child Name',
    'outputs'
)
"
```

#### Advanced: Using Individual Modules

```python
from modules.face_detection import FaceDetectorMediaPipe
from modules.gaze_estimation import GazeEstimator
from modules.audio_processing import AudioProcessor

# Initialize components
face_detector = FaceDetectorMediaPipe()
gaze_estimator = GazeEstimator()
audio_processor = AudioProcessor()

# Process frame by frame
import cv2
cap = cv2.VideoCapture('video.mp4')

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Face detection
    detections = face_detector.detect(frame)
    
    # Gaze estimation
    if detections:
        gaze = gaze_estimator.estimate_gaze(frame)
        print(f"Looking at camera: {gaze['looking_at_camera']}")

cap.release()
```

---

## Architecture

### Pipeline Overview

```
Input Video
    ↓
[Video Loading & Metadata Extraction]
    ↓
[Audio Extraction → Name Call Detection]
    ↓
┌─────────────────────────────────────┐
│ Frame-by-Frame Processing:          │
│ • Face Detection & Tracking         │
│ • Gaze Estimation                   │
│ • Head Pose Estimation              │
│ • Emotion Recognition               │
└─────────────────────────────────────┘
    ↓
[Response Time Detection]
    ↓
[Behavioral Scoring System]
    ↓
[Report & Visualization Generation]
    ↓
Output: Reports, Annotated Video, Metrics
```

### Module Hierarchy

```
cv project/
├── configs/
│   └── config.yaml              # System configuration
├── data/                        # Sample videos & audio
├── models/                      # Pre-trained models
├── modules/
│   ├── face_detection.py        # Face detection & tracking
│   ├── gaze_estimation.py       # Gaze direction analysis
│   ├── head_pose.py             # Head rotation (yaw, pitch, roll)
│   ├── emotion_recognition.py   # Facial emotion classification
│   ├── audio_processing.py      # Audio & name call detection
│   └── scoring.py               # Response time & scoring
├── utils/
│   ├── helpers.py               # Utility functions
│   └── visualization.py         # Result visualization
├── main.py                      # Main pipeline orchestrator
├── app.py                       # Streamlit web interface
└── requirements.txt             # Python dependencies
```

---

## Module Documentation

### 1. Face Detection (`modules/face_detection.py`)

**Purpose**: Detect and track faces across video frames

**Key Classes:**

#### `FaceDetectorMediaPipe`
Uses MediaPipe for robust face detection.

```python
from modules.face_detection import FaceDetectorMediaPipe

detector = FaceDetectorMediaPipe(confidence_threshold=0.5)
detections = detector.detect(frame)
# Returns: List of dicts with x, y, w, h, confidence
```

**Advantages:**
- Real-time performance (60+ fps)
- Handles various lighting conditions
- Provides facial landmarks
- Lightweight and reliable

**Returns Format:**
```python
[{
    'x': int,                    # X coordinate
    'y': int,                    # Y coordinate
    'w': int,                    # Width
    'h': int,                    # Height
    'confidence': float,         # 0-1 confidence score
    'landmarks': [...] or None   # Facial landmarks
}]
```

#### `FaceTracker`
Tracks faces across frames using centroid matching.

```python
tracker = FaceTracker(max_age=30)  # Keep track for 30 frames
tracked_faces = tracker.update(detections)
```

#### `FaceAlignmentUtility`
Extract and align face regions for processing.

```python
face_image = FaceAlignmentUtility.align_face(frame, detection)
normalized = FaceAlignmentUtility.normalize_face(face_image)
```

---

### 2. Gaze Estimation (`modules/gaze_estimation.py`)

**Purpose**: Determine where child is looking

**Key Classes:**

#### `GazeEstimator`
Uses eye landmarks to estimate gaze direction.

```python
from modules.gaze_estimation import GazeEstimator

estimator = GazeEstimator()
gaze_result = estimator.estimate_gaze(frame)
```

**Returns Format:**
```python
{
    'looking_at_camera': bool,        # Main metric
    'left_gaze_ratio': float,         # 0-1, 0=left, 1=right
    'right_gaze_ratio': float,        # 0-1
    'gaze_direction': str,            # 'left', 'center', 'right'
    'confidence': float,              # Confidence score
    'left_eye_center': Tuple[int],    # Pixel coordinates
    'right_eye_center': Tuple[int],   # Pixel coordinates
    'avg_gaze_ratio': float           # Average of both eyes
}
```

**How It Works:**
1. Detect eye regions using facial landmarks
2. Locate iris center within eye opening
3. Calculate normalized position (0-1)
4. Determine gaze direction based on iris position

**Gaze Ratio Interpretation:**
- 0.0-0.35: Looking left
- 0.35-0.65: Looking center (at camera)
- 0.65-1.0: Looking right

---

### 3. Head Pose Estimation (`modules/head_pose.py`)

**Purpose**: Measure head rotation angles (yaw, pitch, roll)

**Key Classes:**

#### `HeadPoseEstimator`
Estimates 3D head rotation using SolvePnP algorithm.

```python
from modules.head_pose import HeadPoseEstimator

estimator = HeadPoseEstimator()
pose_result = estimator.estimate_head_pose(frame)
```

**Returns Format:**
```python
{
    'yaw': float,              # Rotation around vertical axis (-180 to 180°)
    'pitch': float,            # Rotation around horizontal axis (-90 to 90°)
    'roll': float,             # Rotation around depth axis (-180 to 180°)
    'head_turned': bool,       # True if |yaw| > 25°
    'confidence': float,       # Confidence score
    'rotation_vector': array,  # Internal 3D rotation rep
    'translation_vector': array # Internal 3D position
}
```

**Angle Interpretation:**
- **Yaw** (left-right): Positive = looking right, Negative = looking left
- **Pitch** (up-down): Positive = looking down, Negative = looking up
- **Roll** (tilt): Positive = right ear down, Negative = left ear down

**Head Turn Detection:**
- Significant turn: |yaw| > 25°
- Indicates response to audio stimulus

#### `HeadMovementDetector`
Tracks head movement velocity and changes.

```python
detector = HeadMovementDetector(window_size=5)
movement = detector.update(pose_result)
```

---

### 4. Emotion Recognition (`modules/emotion_recognition.py`)

**Purpose**: Classify facial expressions and detect emotion changes

**Key Classes:**

#### `EmotionRecognizer`
CNN-based emotion classification.

```python
from modules.emotion_recognition import EmotionRecognizer

recognizer = EmotionRecognizer()
emotion_result = recognizer.detect_emotion(face_image)
```

**Returns Format:**
```python
{
    'emotion': str,            # 'happy', 'sad', 'angry', etc.
    'confidence': float,       # 0-1 confidence
    'all_emotions': {          # Probabilities for all emotions
        'angry': float,
        'disgust': float,
        'fear': float,
        'happy': float,
        'neutral': float,
        'sad': float,
        'surprise': float
    }
}
```

**Emotion Categories:**
- **Happy**: Positive indicator of engagement
- **Sad**: May indicate distress
- **Angry**: Frustration or strong reaction
- **Fear**: Anxiety or concern
- **Surprise**: Reactive response
- **Disgust**: Negative response
- **Neutral**: No strong emotion

#### `EmotionTracker`
Tracks emotion changes over time.

```python
tracker = EmotionTracker(window_size=10)
tracking = tracker.update(emotion_result)
insights = tracker.get_emotion_insights()
```

---

### 5. Audio Processing (`modules/audio_processing.py`)

**Purpose**: Extract audio and detect name calls

**Key Classes:**

#### `AudioProcessor`
Handles audio loading and analysis.

```python
from modules.audio_processing import AudioProcessor

processor = AudioProcessor(sample_rate=16000)
audio, sr = processor.load_audio('video.mp4')
name_call_times = processor.detect_name_call_onsets(audio)
```

**Methods:**
- `load_audio()`: Load from file
- `extract_audio_from_video()`: Extract from video (requires FFmpeg)
- `detect_speech_activity()`: VAD using energy thresholding
- `detect_name_call_onsets()`: Find sudden energy spikes (name calls)
- `detect_spectral_peaks()`: Extract MFCC features

**Returns:**
```python
# detect_name_call_onsets returns:
[0.5, 2.3, 4.1]  # Times in seconds when name was called
```

#### `NameCallDetector`
Advanced name call detection (future: speech recognition).

```python
detector = NameCallDetector(reference_audio_path='name_sample.wav')
calls = detector.detect_name_calls(audio, threshold=0.6)
```

#### `AudioFrameSynchronizer`
Maps audio events to video frames.

```python
syncer = AudioFrameSynchronizer(video_fps=30)
frame_numbers = syncer.sync_audio_events_to_frames(
    audio_event_times, 
    video_duration
)
```

---

### 6. Scoring System (`modules/scoring.py`)

**Purpose**: Comprehensive behavioral scoring and response analysis

**Key Classes:**

#### `ResponseTimeDetector`
Measures latency between stimulus and response.

```python
from modules.scoring import ResponseTimeDetector

detector = ResponseTimeDetector(video_fps=30)
response = detector.detect_response(
    motion_series,
    stimulus_frame=100,
    response_window=3.0
)
```

**Returns:**
```python
{
    'response_detected': bool,         # Was response found?
    'response_time': float,            # Seconds to respond
    'response_time_frames': int,       # Frames to respond
    'motion_peak': float,              # Peak motion value
    'baseline_motion': float           # Baseline before stimulus
}
```

#### `BehavioralScoringSystem`
Combines metrics into attention score.

```python
from modules.scoring import BehavioralScoringSystem

scorer = BehavioralScoringSystem(
    gaze_weight=0.25,
    head_movement_weight=0.25,
    emotion_weight=0.20,
    response_time_weight=0.30
)

attention_score, components = scorer.compute_attention_score({
    'gaze_responses': [True, False, True, ...],
    'yaw_series': [0, 5, -10, ...],
    'emotion_change': True,
    'response_time': 1.5
})
```

**Scoring Formula:**
```
Attention Score (0-100) = 
  25% × Gaze Score +
  25% × Head Movement Score +
  20% × Emotion Score +
  30% × Response Time Score
```

**Component Scoring:**

**Gaze Score:**
- Percentage of frames looking at camera
- Reward for sustained looking (consecutive frames)
- Range: 0-1

**Head Movement Score:**
- Reward for turning toward stimulus (yaw > 25°)
- Penalty for excessive turning
- Range: 0-1

**Emotion Score:**
- Change detected: 0.8
- No change: 0.5
- Range: 0-1

**Response Time Score:**
- < 1s: 1.0 (excellent)
- < 2s: 0.8 (good)
- < 3s: 0.5 (moderate)
- > 3s: 0.0 (no response)
- Range: 0-1

**Interpretation:**
```
70+: HIGH response - Good behavioral indicators
40-70: MODERATE response - Some behavioral response
<40: LOW response - Minimal behavioral response
```

---

## Output Explanation

### Files Generated

1. **annotated_video.mp4**
   - Output video with overlays
   - Shows: face bbox, gaze direction, head angles, emotion
   - Stimulus frames marked in red

2. **analysis_report.txt**
   - Human-readable text report
   - Summary statistics
   - Medical disclaimer
   - Interpretation

3. **analysis_results.json**
   - Complete machine-readable data
   - All frame-by-frame results
   - Component scores
   - Configuration parameters

### Report Contents

**Example Report Section:**
```
ATTENTION SCORE:              75.5/100
RESPONSE INTERPRETATION:      MODERATE

BEHAVIORAL METRICS:
  Gaze Response:              Yes
  Head Turn Detected:         Yes
  Emotion Change:             Yes
  Emotion Type:               Happy
  Response Time (sec):        1.2
```

### JSON Data Structure

```json
{
  "metadata": {
    "fps": 30,
    "total_frames": 900,
    "duration": 30.0,
    "width": 1280,
    "height": 720
  },
  "attention_score": 75.5,
  "response_interpretation": "MODERATE",
  "gaze_response": "Yes",
  "gaze_percentage": 68.5,
  "head_turn_detected": true,
  "emotion_change": true,
  "response_time": 1.2,
  "gaze_score": 0.75,
  "head_movement_score": 0.72,
  "emotion_score": 0.80,
  "response_time_score": 0.85,
  "frame_results": [
    {
      "frame": 0,
      "timestamp": 0.0,
      "has_face": true,
      "gaze": {...},
      "head_pose": {...},
      "emotion": {...}
    },
    ...
  ]
}
```

---

## Deployment

### 1. Local Deployment (Recommended for Development)

```bash
# Start Streamlit app
streamlit run app.py

# Access at: http://localhost:8501
```

**Pros:** Easy setup, instant feedback, full control

**Cons:** Requires local installation

### 2. Docker Deployment

#### Create Dockerfile

```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Copy files
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Expose Streamlit port
EXPOSE 8501

# Run app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

#### Build and Run

```bash
# Build image
docker build -t autism-screening:latest .

# Run container
docker run -p 8501:8501 \
  -v $(pwd)/uploads:/app/uploads \
  -v $(pwd)/outputs:/app/outputs \
  autism-screening:latest

# Access at: http://localhost:8501
```

### 3. Cloud Deployment (AWS, Google Cloud, Azure)

#### Streamlit Cloud (Easiest)

1. Push code to GitHub
2. Go to https://share.streamlit.io
3. Connect GitHub repository
4. Select branch and file (`app.py`)
5. Deployed automatically!

**Limitations:** Limited compute, free tier restrictions

#### AWS EC2

```bash
# Launch EC2 instance (Ubuntu 20.04)
# Connect via SSH

# Install dependencies
sudo apt-get update
sudo apt-get install -y python3-pip ffmpeg

# Clone repository
git clone <your-repo>
cd autism-screening

# Install Python packages
pip3 install -r requirements.txt

# Run Streamlit
streamlit run app.py --server.port 80 --server.address 0.0.0.0
```

#### Google Cloud Platform

```bash
# Deploy to Cloud Run
gcloud run deploy autism-screening \
  --source . \
  --platform managed \
  --port 8501 \
  --memory 4Gi
```

---

## Troubleshooting

### Common Issues

#### 1. ModuleNotFoundError: No module named 'mediapipe'

**Solution:**
```bash
pip install --upgrade mediapipe
```

#### 2. CUDA Out of Memory

**Solution:**
```python
# Use CPU instead in configs/config.yaml:
DEVICE: "cpu"  # Instead of "cuda"
```

#### 3. Audio Extraction Fails

**Requirement:** FFmpeg must be installed and in PATH

**Windows:**
```bash
# Check if FFmpeg is installed
ffmpeg -version

# If not installed:
winget install FFmpeg.FFmpeg
```

**Linux:**
```bash
sudo apt-get install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

#### 4. Slow Performance

**Optimization:**
- Reduce video resolution
- Increase `FRAME_SKIP` in config (process every Nth frame)
- Use GPU if available
- Reduce `window_size` in tracking modules

```yaml
# config.yaml
FRAME_SKIP: 2  # Process every 2nd frame
DEVICE: "cuda"  # Use GPU
VIDEO_RESOLUTION: [480, 360]  # Lower resolution
```

#### 5. Face Detection Not Working

**Causes:**
- Poor lighting
- Very small or large face
- Extreme head angles
- Face partially obscured

**Solutions:**
- Ensure good lighting
- Face should occupy 20-80% of frame
- Keep face mostly frontal
- Remove obstructions (hands, objects)

#### 6. Importation Errors with PyTorch

**Solution:**
```bash
# Uninstall and reinstall
pip uninstall torch torchvision -y

# Install CPU version (if no GPU):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Or GPU version (CUDA 11.8):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Debug Mode

Enable detailed logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

from main import AutismScreeningPipeline
pipeline = AutismScreeningPipeline()
results = pipeline.analyze_video('video.mp4')
```

---

## Ethics & Limitations

### Important Ethical Considerations

1. **Consent & Privacy**
   - Obtain informed consent from parents/guardians
   - Comply with HIPAA, GDPR, and local regulations
   - Secure storage of sensitive media

2. **Non-Diagnostic Use**
   - This is explicitly NOT a diagnostic tool
   - Cannot replace professional assessment
   - Cannot be used as standalone evidence

3. **Bias & Fairness**
   - Models may perform differently across demographic groups
   - Data biases present in training datasets
   - Results may be affected by cultural differences

### Limitations

- **Video Quality**: Works best with 480p+ resolution
- **Lighting**: Poor lighting reduces accuracy
- **Face Occlusion**: Must be able to see facial features
- **Age Range**: Optimized for ages 1-12 (customize for others)
- **Multiple Faces**: Tracks primary/largest face only
- **Expression Recognition**: Less accurate for certain expressions
- **Individual Differences**: Baseline behavior varies greatly
- **Context**: Cannot assess contextual appropriateness

### Known Biases

- **Demographics**: May have accuracy disparities by ethnicity, age, gender
- **Environmental**: Dependent on lighting, background, camera quality
- **Behavioral**: Model reflects training data annotations
- **Cultural**: Expression meanings vary across cultures

---

## Future Improvements

### Short-term (1-3 months)

- [ ] Fine-tune emotion model on autism-specific dataset
- [ ] Add multi-face tracking
- [ ] Improve audio-visual synchronization
- [ ] Facial action unit analysis (FACS)
- [ ] Eye tracking precision improvement

### Medium-term (3-6 months)

- [ ] LSTM-based temporal modeling
- [ ] Attention mechanism for feature fusion
- [ ] Demographic bias mitigation
- [ ] Comparative analysis across sessions
- [ ] Mobile app (iOS/Android)

### Long-term (6-12 months)

- [ ] Longitudinal tracking system
- [ ] Integration with clinical assessment tools
- [ ] Predictive modeling (risk assessment)
- [ ] Multi-modal integration (speech, gesture)
- [ ] Research dataset publication
- [ ] Peer-reviewed validation studies

### Research Directions

1. **Dataset Creation**
   - Collect large, annotated dataset
   - Consent and IRB approval
   - Diverse demographics

2. **Model Improvements**
   - Transformer-based architecture
   - Self-supervised learning
   - Transfer learning from related tasks

3. **Clinical Validation**
   - Compare with ADOS-2 scores
   - Sensitivity/Specificity analysis
   - Prospective studies

4. **Deployment Studies**
   - Real-world effectiveness
   - User experience testing
   - Cost-benefit analysis

---

## Contributing

For questions, bug reports, or contributions:

1. Document issue clearly
2. Provide reproducible example
3. Include system information
4. Submit via email or issue tracker

---

## References

### Key Papers

- Kipf, T., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks
- Vaswani, A., et al. (2017). Attention is All You Need
- Face Detection: https://google.github.io/mediapipe/
- Emotion Recognition: https://github.com/JostineHo/fer2013

### Datasets

- FER2013: https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge
- AffectNet: http://mohammadmahoor.com/affectnet/
- ADOS-2: https://www.wpspublish.com/ados-2

### Clinical Resources

- DSM-5 Autism Spectrum Disorder Criteria
- ADOS-2 Manual
- CARS: Childhood Autism Rating Scale
- CDC Autism Screening Resources

---

## License

This project is created for educational and research purposes. Consult with legal counsel before clinical deployment.

---

## Support & Contact

For technical support or questions:
- Review this documentation
- Check troubleshooting section
- Review module-specific docstrings in code
- Check Streamlit logs: `.streamlit/logs`

---

**Last Updated**: 2024
**Version**: 1.0
**Status**: Research Grade / Not for Clinical Diagnosis
