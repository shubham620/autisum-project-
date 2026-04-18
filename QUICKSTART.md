# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Prerequisites

- Python 3.8+
- FFmpeg
- 8GB RAM (4GB minimum)

### Option 1: Local Installation (Windows/Mac/Linux)

#### Step 1: Setup Python Environment

```bash
# Navigate to project folder
cd "path/to/cv project"

# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

#### Step 2: Install FFmpeg

**Windows (using Winget):**
```bash
winget install FFmpeg.FFmpeg
```

**macOS (using Homebrew):**
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install ffmpeg
```

#### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

#### Step 4: Run the App

```bash
streamlit run app.py
```

**Open browser to:** `http://localhost:8501`

---

### Option 2: Docker (Platform Independent)

```bash
# Build and run with one command
docker-compose up --build

# OR manually:
# 1. Build image
docker build -t autism-screening .

# 2. Run container
docker run -p 8501:8501 autism-screening
```

**Open browser to:** `http://localhost:8501`

---

## 📹 Using the Application

### Step 1: Prepare Video

Your video should:
- Show child's face clearly
- Have good lighting (not too dark/bright)
- Be 10-60 seconds long
- Include parent calling child's name
- Supported formats: MP4, AVI, MOV, MKV

### Step 2: Upload & Analyze

1. Click **"📹 Analysis"** tab
2. Enter child's name
3. Click **"Choose a video file"**
4. Select your video
5. Click **"🚀 Start Analysis"**

Wait for processing (typically 2-5 min depending on video length)

### Step 3: Review Results

- **📊 Results Tab**: View detailed metrics
- **📈 Visualizations Tab**: See charts and annotated video
- **Download**: Get report in text or JSON format

---

## 🎯 Understanding the Output

### Main Score

**Attention Score (0-100)**
- **70+**: HIGH - Good behavioral response
- **40-70**: MODERATE - Some behavioral response  
- **<40**: LOW - Minimal behavioral response

### Key Metrics

| Metric | Meaning |
|--------|---------|
| Gaze Response | Did child look at camera/speaker? |
| Head Turn | Did child turn head toward speaker? |
| Emotion Change | Did facial expression change? |
| Response Time | How quickly did child react? |

---

## 🔧 Troubleshooting

### "ModuleNotFoundError"
```bash
pip install --upgrade mediapipe
```

### "ffmpeg not found"
- **Windows**: Install via Winget or manually from ffmpeg.org
- **Max/Linux**: Use package manager (brew, apt)

### Slow Performance
- Use CPU instead of GPU (change in config.yaml)
- Reduce video resolution
- Process every 2nd frame (FRAME_SKIP: 2)

### Face Not Detected
- Improve lighting
- Face should occupy 20-80% of frame
- Ensure face is somewhat frontal

---

## 📊 Input & Output

### Input

- Single video file (MP4/AVI/MOV/MKV)
- Child's name
- Optional: component weights

### Output

1. **annotated_video.mp4** - Video with overlays
2. **analysis_report.txt** - Human-readable report
3. **analysis_results.json** - Complete data

---

## 🎓 Next Steps

1. Read full [README.md](README.md) for detailed documentation
2. Check module docs in `modules/` folder
3. Try with sample videos
4. Customize weights in Advanced Settings
5. Deploy to cloud (see README.md for details)

---

## ⚠️ Important Reminder

**This is NOT a diagnostic tool.** Results are for assistive screening only. Professional diagnosis requires clinical evaluation by qualified healthcare professionals.

---

## 📞 Need Help?

1. Check README.md Troubleshooting section
2. Review module-specific docstrings in code
3. Check Streamlit logs (`.streamlit/logs`)
4. Refer to docstrings: `python -c "from modules.gaze_estimation import GazeEstimator; help(GazeEstimator)"`

---

**Happy analyzing! 🧠**
