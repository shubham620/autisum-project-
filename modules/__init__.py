"""
Autism Screening System - Modules Package

AI-Based Early Autism Screening via Multi-Modal Behavioral Response Analysis
"""

from .face_detection import FaceDetectorMediaPipe, FaceTracker, FaceAlignmentUtility
from .gaze_estimation import GazeEstimator, GazeVisualization
from .head_pose import HeadPoseEstimator, HeadMovementDetector, HeadPoseVisualization
from .emotion_recognition import EmotionRecognizer, EmotionTracker
from .audio_processing import AudioProcessor, NameCallDetector, AudioFrameSynchronizer
from .scoring import ResponseTimeDetector, BehavioralScoringSystem, BehavioralAnalytics

__all__ = [
    'FaceDetectorMediaPipe',
    'FaceTracker',
    'FaceAlignmentUtility',
    'GazeEstimator',
    'GazeVisualization',
    'HeadPoseEstimator',
    'HeadMovementDetector',
    'HeadPoseVisualization',
    'EmotionRecognizer',
    'EmotionTracker',
    'AudioProcessor',
    'NameCallDetector',
    'AudioFrameSynchronizer',
    'ResponseTimeDetector',
    'BehavioralScoringSystem',
    'BehavioralAnalytics'
]

__version__ = '1.0.0'
__author__ = 'AI Research Team'
__description__ = 'AI-Based Early Autism Screening System'
