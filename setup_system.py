#!/usr/bin/env python
"""
SETUP SCRIPT - Autism Screening System

Run this script to validate your environment and set up the system.
Usage: python setup_system.py
"""

import sys
import os
import subprocess
from pathlib import Path


def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def check_python():
    """Check Python version"""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or version.minor < 8:
        print("❌ ERROR: Python 3.8+ required")
        return False
    
    print("✓ Python version OK")
    return True


def check_ffmpeg():
    """Check FFmpeg installation"""
    print_header("Checking FFmpeg")
    
    try:
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            print("✓ FFmpeg found")
            return True
    except:
        pass
    
    print("""❌ FFmpeg not found!

Install:
  Windows: winget install FFmpeg.FFmpeg
  macOS:   brew install ffmpeg
  Linux:   sudo apt-get install ffmpeg
""")
    return False


def check_virtual_env():
    """Check if in virtual environment"""
    print_header("Checking Virtual Environment")
    
    in_venv = hasattr(sys, 'real_prefix') or (
        hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix
    )
    
    if in_venv:
        print(f"✓ Virtual environment active: {sys.prefix}")
        return True
    else:
        print("""⚠️  Not in virtual environment!

Recommended:
  python -m venv venv
  source venv/bin/activate  # Mac/Linux
  venv\\Scripts\\activate     # Windows
""")
        return False


def check_dependencies():
    """Check Python dependencies"""
    print_header("Checking Python Dependencies")
    
    required = [
        'cv2',
        'numpy',
        'torch',
        'librosa',
        'streamlit',
        'mediapipe'
    ]
    
    missing = []
    
    for package in required:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package}")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing: {', '.join(missing)}")
        print("""
Run: pip install -r requirements.txt
""")
        return False
    
    print("\n✓ All dependencies installed")
    return True


def check_gpu():
    """Check GPU availability"""
    print_header("Checking GPU Support")
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ GPU found: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Version: {torch.version.cuda}")
            return True
        else:
            print("⚠️  No GPU found (CPU mode will be used)")
            return False
    except:
        print("⚠️  Could not check GPU")
        return False


def check_project_structure():
    """Check project directory structure"""
    print_header("Checking Project Structure")
    
    required_dirs = [
        'configs',
        'modules',
        'utils',
        'data',
        'outputs'
    ]
    
    required_files = [
        'configs/config.yaml',
        'requirements.txt',
        'main.py',
        'app.py',
        'README.md'
    ]
    
    all_ok = True
    
    for dir_name in required_dirs:
        if Path(dir_name).is_dir():
            print(f"✓ {dir_name}/")
        else:
            print(f"✗ {dir_name}/ (missing)")
            all_ok = False
    
    for file_name in required_files:
        if Path(file_name).is_file():
            print(f"✓ {file_name}")
        else:
            print(f"✗ {file_name} (missing)")
            all_ok = False
    
    return all_ok


def run_test():
    """Run a simple test"""
    print_header("Running Test Import")
    
    try:
        from modules.face_detection import FaceDetectorMediaPipe
        from modules.gaze_estimation import GazeEstimator
        from utils.helpers import ConfigLoader
        
        print("✓ Successfully imported core modules")
        
        # Try loading config
        config = ConfigLoader()
        print("✓ Configuration loaded successfully")
        
        return True
    except Exception as e:
        print(f"✗ Import test failed: {e}")
        return False


def main():
    """Run all checks"""
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║  🧠  AUTISM SCREENING SYSTEM - SETUP VALIDATION  🧠   ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    checks = [
        ("Python Version", check_python),
        ("FFmpeg", check_ffmpeg),
        ("Virtual Environment", check_virtual_env),
        ("Dependencies", check_dependencies),
        ("GPU Support", check_gpu),
        ("Project Structure", check_project_structure),
        ("Module Import", run_test),
    ]
    
    results = {}
    
    for name, check_func in checks:
        try:
            results[name] = check_func()
        except Exception as e:
            print(f"\n❌ Error during {name}: {e}")
            results[name] = False
    
    # Summary
    print_header("SETUP SUMMARY")
    
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:8} {name}")
    
    all_pass = all(results.values())
    
    if all_pass:
        print("\n" + "=" * 60)
        print("✅ Setup validation PASSED!")
        print("=" * 60)
        print("""
You're ready to start! Run:

  streamlit run app.py

Then open your browser to: http://localhost:8501
        """)
    else:
        print("\n" + "=" * 60)
        print("❌ Setup validation FAILED!")
        print("=" * 60)
        print("""
Please fix the issues above and run this script again.

For help:
1. Check QUICKSTART.md
2. Review README.md Troubleshooting section
3. Ensure FFmpeg is installed
4. Run: pip install -r requirements.txt
        """)
    
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
