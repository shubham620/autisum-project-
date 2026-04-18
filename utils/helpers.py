"""
Utility functions for video processing and data handling
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, List, Optional, Dict
import yaml
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class ConfigLoader:
    """Load and manage configuration"""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config = self._load_yaml(config_path)
    
    @staticmethod
    def _load_yaml(path: str) -> dict:
        """Load YAML configuration file"""
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    
    def get(self, key: str, default=None):
        """Get config value"""
        return self.config.get(key, default)


class VideoProcessor:
    """Utilities for video processing"""
    
    @staticmethod
    def load_video(video_path: str) -> Tuple[cv2.VideoCapture, Dict]:
        """
        Load video and extract metadata
        
        Args:
            video_path: Path to video file
            
        Returns:
            tuple: (VideoCapture, metadata dict)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        metadata = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        }
        
        logger.info(f"Loaded video: {metadata}")
        return cap, metadata
    
    @staticmethod
    def extract_frames(video_path: str, frame_skip: int = 1) -> List[np.ndarray]:
        """Extract frames from video"""
        cap, _ = VideoProcessor.load_video(video_path)
        frames = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_skip == 0:
                frames.append(frame)
            
            frame_count += 1
        
        cap.release()
        return frames
    
    @staticmethod
    def write_video(
        frames: List[np.ndarray],
        output_path: str,
        fps: float = 30,
        codec: str = "mp4v"
    ) -> None:
        """
        Write frames to video file
        
        Args:
            frames: List of numpy arrays (BGR)
            output_path: Output file path
            fps: Frames per second
            codec: Video codec
        """
        if len(frames) == 0:
            logger.warning("No frames to write")
            return
        
        # Get target dimensions from first frame
        height, width = frames[0].shape[:2]
        
        # Validate and log frame information
        logger.debug(f"Video output: {output_path}, fps: {fps}, dimensions: {width}x{height}")
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*codec)
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            logger.error(f"Failed to open video writer for {output_path}")
            return
        
        # Write frames with dimension validation
        frames_written = 0
        for i, frame in enumerate(frames):
            # Check frame dimensions and resize if necessary
            frame_height, frame_width = frame.shape[:2]
            if frame_height != height or frame_width != width:
                logger.warning(
                    f"Frame {i} has mismatched dimensions ({frame_width}x{frame_height}), "
                    f"expected ({width}x{height}). Resizing..."
                )
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
            
            # Validate frame is BGR (3 channels)
            if len(frame.shape) != 3 or frame.shape[2] != 3:
                logger.warning(f"Frame {i} has invalid shape {frame.shape}, skipping")
                continue
            
            success = out.write(frame)
            if success:
                frames_written += 1
            else:
                logger.warning(f"Failed to write frame {i}")
        
        out.release()
        
        logger.info(f"Written video: {output_path} ({frames_written}/{len(frames)} frames)")
    
    @staticmethod
    def resize_frame(frame: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resize frame to target size"""
        return cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)
    
    @staticmethod
    def draw_bbox(
        frame: np.ndarray,
        x: int, y: int, w: int, h: int,
        label: str = "",
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """Draw bounding box on frame"""
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        if label:
            cv2.putText(frame, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame
    
    @staticmethod
    def draw_arrow(
        frame: np.ndarray,
        start: Tuple[int, int],
        end: Tuple[int, int],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
        arrow_len: int = 10
    ) -> np.ndarray:
        """Draw arrow indicating gaze direction"""
        cv2.arrowedLine(frame, start, end, color, thickness, tipLength=0.3)
        return frame


class DataProcessor:
    """Utilities for data processing"""
    
    @staticmethod
    def normalize_array(arr: np.ndarray, axis: Optional[int] = None) -> np.ndarray:
        """Normalize array to [0, 1]"""
        min_val = np.min(arr, axis=axis, keepdims=True)
        max_val = np.max(arr, axis=axis, keepdims=True)
        return (arr - min_val) / (max_val - min_val + 1e-8)
    
    @staticmethod
    def smooth_array(arr: np.ndarray, window_size: int = 5) -> np.ndarray:
        """Apply smoothing to array"""
        from scipy.ndimage import gaussian_filter1d
        return gaussian_filter1d(arr, sigma=window_size / 6)
    
    @staticmethod
    def detect_peaks(
        arr: np.ndarray,
        threshold: float = 0.5,
        min_distance: int = 1
    ) -> List[int]:
        """Detect peaks in array"""
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(arr, height=threshold, distance=min_distance)
        return peaks.tolist()


class Logger:
    """Configure logging"""
    
    @staticmethod
    def setup(log_file: str = "logs/autism_screening.log"):
        """Setup logging"""
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )


class ReportGenerator:
    """Generate analysis reports"""
    
    @staticmethod
    def create_json_report(
        analysis_results: Dict,
        output_path: str
    ) -> None:
        """Save analysis as JSON"""
        with open(output_path, 'w') as f:
            json.dump(analysis_results, f, indent=4, cls=NumpyEncoder)
        logger.info(f"Report saved: {output_path}")
    
    @staticmethod
    def create_text_report(
        analysis_results: Dict,
        output_path: str,
        child_name: str = "Child",
        medical_disclaimer: str = ""
    ) -> None:
        """Create comprehensive text report"""
        # Helper function to safely format numeric values
        def safe_format(value, default='N/A', precision=2):
            if value is None:
                return default
            if isinstance(value, (int, float)):
                return f"{float(value):.{precision}f}"
            return value
        
        report = f"""
================================================================================
                    AUTISM SCREENING BEHAVIORAL ANALYSIS
                            {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
================================================================================

SUBJECT: {child_name}

DISCLAIMER:
{medical_disclaimer}

================================================================================
                            BEHAVIORAL METRICS
================================================================================

Gaze Response:           {analysis_results.get('gaze_response', 'N/A')}
Head Turn Detected:      {analysis_results.get('head_turn_detected', 'N/A')}
Emotion Change:          {analysis_results.get('emotion_change', 'N/A')}
Emotion Type:            {analysis_results.get('emotion_type', 'N/A')}
Response Time (sec):     {safe_format(analysis_results.get('response_time'))}

Attention Score:         {safe_format(analysis_results.get('attention_score', 0))}/100
Response Interpretation: {analysis_results.get('response_interpretation', 'N/A')}

================================================================================
                            COMPONENT SCORES
================================================================================

Gaze Score:              {safe_format(analysis_results.get('gaze_score', 0))}
Head Movement Score:     {safe_format(analysis_results.get('head_movement_score', 0))}
Emotion Score:           {safe_format(analysis_results.get('emotion_score', 0))}
Response Time Score:     {safe_format(analysis_results.get('response_time_score', 0))}

================================================================================
                            ADDITIONAL DETAILS
================================================================================

Total Frames Analyzed:   {analysis_results.get('total_frames', 0)}
Average Confidence:      {safe_format(analysis_results.get('avg_confidence', 0))}
Processing Time (sec):   {safe_format(analysis_results.get('processing_time', 0))}

================================================================================
                            NOTES
================================================================================

- This is NOT a medical diagnosis tool
- Results should be reviewed by qualified professionals
- Video quality and lighting affect accuracy
- Multiple sessions recommended for validation

================================================================================
"""
        
        with open(output_path, 'w') as f:
            f.write(report)
        logger.info(f"Text report saved: {output_path}")


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for NumPy types"""
    
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        return super().default(obj)


def get_device():
    """Get processing device"""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except:
        return "cpu"
