"""
Response Time Detection & Behavioral Scoring Module

Calculates response time to audio stimulus and combines metrics into comprehensive score
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from scipy import signal

logger = logging.getLogger(__name__)


class ResponseTimeDetector:
    """
    Detect response time: delay between audio stimulus and behavioral reaction
    """
    
    def __init__(self, video_fps: float = 30.0):
        """
        Initialize detector
        
        Args:
            video_fps: Video frame rate
        """
        self.video_fps = video_fps
        self.baseline_motion = None
    
    def detect_response(
        self,
        motion_series: np.ndarray,
        stimulus_frame: int,
        response_window: float = 3.0,
        motion_threshold: float = 0.15
    ) -> Dict:
        """
        Detect response time from motion series
        
        Args:
            motion_series: Series of motion values (0-1)
            stimulus_frame: Frame number of stimulus (name call)
            response_window: Maximum response time to detect (seconds)
            motion_threshold: Motion threshold for response
            
        Returns:
            Dictionary with response metrics:
            - 'response_detected': Boolean
            - 'response_time': Time in seconds
            - 'response_time_frames': Frames until response
            - 'motion_peak': Peak motion value
        """
        if len(motion_series) == 0:
            return {
                'response_detected': False,
                'response_time': None,
                'response_time_frames': None,
                'motion_peak': 0
            }
        
        # Convert response window to frames
        response_frames = int(response_window * self.video_fps)
        
        # Get baseline motion (before stimulus)
        baseline_start = max(0, stimulus_frame - int(0.5 * self.video_fps))
        baseline_end = stimulus_frame
        
        if baseline_end > baseline_start and baseline_end < len(motion_series):
            baseline_motion = np.mean(motion_series[baseline_start:baseline_end])
        else:
            baseline_motion = 0.1
        
        # Look for response after stimulus
        response_start = stimulus_frame
        response_end = min(len(motion_series), stimulus_frame + response_frames)
        
        if response_start >= len(motion_series):
            return {
                'response_detected': False,
                'response_time': None,
                'response_time_frames': None,
                'motion_peak': 0
            }
        
        response_motion = motion_series[response_start:response_end]
        
        # Find first significant motion increase
        threshold_value = baseline_motion + motion_threshold
        responsive_frames = np.where(response_motion > threshold_value)[0]
        
        if len(responsive_frames) > 0:
            response_time_frames = responsive_frames[0]
            response_time = response_time_frames / self.video_fps
            motion_peak = np.max(response_motion)
            
            return {
                'response_detected': True,
                'response_time': response_time,
                'response_time_frames': response_time_frames,
                'motion_peak': float(motion_peak),
                'baseline_motion': float(baseline_motion)
            }
        else:
            return {
                'response_detected': False,
                'response_time': response_window,  # Detected at end of window
                'response_time_frames': response_frames,
                'motion_peak': float(np.max(response_motion)),
                'baseline_motion': float(baseline_motion)
            }
    
    def compute_motion_series(
        self,
        yaw_series: List[float],
        pitch_series: List[float],
        gaze_series: List[bool]
    ) -> np.ndarray:
        """
        Compute normalized motion series from behavioral signals
        
        Combines head movement and gaze changes
        
        Args:
            yaw_series: Yaw angles over time
            pitch_series: Pitch angles over time
            gaze_series: Looking at camera over time
            
        Returns:
            Normalized motion series (0-1)
        """
        # Compute velocity
        yaw_vel = np.abs(np.diff(yaw_series, prepend=yaw_series[0]))
        pitch_vel = np.abs(np.diff(pitch_series, prepend=pitch_series[0]))
        
        # Normalize
        yaw_vel_norm = (yaw_vel - np.min(yaw_vel)) / (np.max(yaw_vel) - np.min(yaw_vel) + 1e-8)
        pitch_vel_norm = (pitch_vel - np.min(pitch_vel)) / (np.max(pitch_vel) - np.min(pitch_vel) + 1e-8)
        
        # Gaze changes
        gaze_changes = np.abs(np.diff(gaze_series, prepend=gaze_series[0])).astype(float)
        
        # Combine
        motion = (yaw_vel_norm + pitch_vel_norm) / 2 + gaze_changes * 0.5
        motion = np.clip(motion, 0, 1)
        
        return motion


class BehavioralScoringSystem:
    """
    Combines multiple behavioral metrics into comprehensive attention score
    
    Scoring formula:
    attention_score = w1*gaze + w2*head_movement + w3*emotion + w4*response_time
    
    where weights sum to 1.0
    """
    
    def __init__(
        self,
        gaze_weight: float = 0.25,
        head_movement_weight: float = 0.25,
        emotion_weight: float = 0.20,
        response_time_weight: float = 0.30
    ):
        """
        Initialize scoring system with weights
        
        Args:
            gaze_weight: Weight for gaze component (0-1)
            head_movement_weight: Weight for head movement
            emotion_weight: Weight for emotion change
            response_time_weight: Weight for response time
        """
        # Normalize weights
        total_weight = (gaze_weight + head_movement_weight + 
                       emotion_weight + response_time_weight)
        
        self.gaze_weight = gaze_weight / total_weight
        self.head_movement_weight = head_movement_weight / total_weight
        self.emotion_weight = emotion_weight / total_weight
        self.response_time_weight = response_time_weight / total_weight
        
        logger.info(f"Initialized Scoring System with weights: "
                   f"gaze={self.gaze_weight:.2f}, "
                   f"head_movement={self.head_movement_weight:.2f}, "
                   f"emotion={self.emotion_weight:.2f}, "
                   f"response_time={self.response_time_weight:.2f}")
    
    def calculate_gaze_score(self, gaze_responses: List[bool]) -> float:
        """
        Calculate gaze responsiveness score
        
        Args:
            gaze_responses: List of boolean values (True = looking at camera)
            
        Returns:
            Score (0-1)
        """
        if len(gaze_responses) == 0:
            return 0.5
        
        # Percentage of frames looking at camera
        look_percentage = np.mean(gaze_responses)
        
        # Reward sustained looking
        if len(gaze_responses) >= 3:
            # Consecutive frames looking
            consecutive = 0
            max_consecutive = 0
            
            for looking in gaze_responses:
                if looking:
                    consecutive += 1
                    max_consecutive = max(max_consecutive, consecutive)
                else:
                    consecutive = 0
            
            consecutive_reward = min(max_consecutive / len(gaze_responses), 1.0)
            look_percentage = 0.7 * look_percentage + 0.3 * consecutive_reward
        
        return min(look_percentage, 1.0)
    
    def calculate_head_movement_score(
        self,
        yaw_series: List[float],
        pivot_threshold: float = 25.0
    ) -> float:
        """
        Calculate head movement score
        
        Reward: Turning towards stimulus (positive yaw)
        Penalize: Complete lack of movement or looking away
        
        Args:
            yaw_series: Yaw angles over time
            pivot_threshold: Threshold for head turn (degrees)
            
        Returns:
            Score (0-1)
        """
        if len(yaw_series) == 0:
            return 0.5
        
        yaw_array = np.array(yaw_series)
        
        # Check for head turning
        head_turns = np.sum(np.abs(yaw_array) > pivot_threshold) / len(yaw_array)
        
        # Check direction (towards camera = positive in our convention)
        positive_turns = np.sum(yaw_array > pivot_threshold) / len(yaw_array)
        
        # Reward for some movement but penalize excessive turning
        score = head_turns * 0.7 + positive_turns * 0.3
        
        return min(score, 1.0)
    
    def calculate_emotion_score(self, emotion_change_detected: bool) -> float:
        """
        Calculate emotion response score
        
        Reward: Emotion changes (indicates responsiveness)
        Neutral alone: 0.5
        
        Args:
            emotion_change_detected: Whether emotion changed
            
        Returns:
            Score (0-1)
        """
        if emotion_change_detected:
            return 0.8  # Good responsiveness
        else:
            return 0.5  # Neutral
    
    def calculate_response_time_score(
        self,
        response_time: Optional[float],
        max_response_time: float = 3.0
    ) -> float:
        """
        Calculate response time score
        
        Reward: Fast response (< 1 second)
        Penalize: Slow or no response
        
        Args:
            response_time: Time to respond in seconds
            max_response_time: Maximum acceptable response time
            
        Returns:
            Score (0-1)
        """
        if response_time is None:
            return 0.0  # No response
        
        if response_time < 1.0:
            return 1.0  # Excellent response
        elif response_time < 2.0:
            return 0.8  # Good response
        elif response_time < max_response_time:
            return 0.5 - (response_time - 2.0) / max_response_time * 0.5
        else:
            return 0.0  # No timely response
    
    def compute_attention_score(self, metrics: Dict) -> Tuple[float, Dict]:
        """
        Compute overall attention score from metrics
        
        Args:
            metrics: Dictionary with keys:
                - 'gaze_responses': List[bool]
                - 'yaw_series': List[float]
                - 'emotion_change': bool
                - 'response_time': Optional[float]
                
        Returns:
            (overall_score, component_scores)
        """
        component_scores = {}
        
        # Gaze component
        gaze_responses = metrics.get('gaze_responses', [])
        gaze_score = self.calculate_gaze_score(gaze_responses)
        component_scores['gaze_score'] = gaze_score
        
        # Head movement component
        yaw_series = metrics.get('yaw_series', [])
        head_movement_score = self.calculate_head_movement_score(yaw_series)
        component_scores['head_movement_score'] = head_movement_score
        
        # Emotion component
        emotion_change = metrics.get('emotion_change', False)
        emotion_score = self.calculate_emotion_score(emotion_change)
        component_scores['emotion_score'] = emotion_score
        
        # Response time component
        response_time = metrics.get('response_time', None)
        response_time_score = self.calculate_response_time_score(response_time)
        component_scores['response_time_score'] = response_time_score
        
        # Compute weighted average
        overall_score = (
            self.gaze_weight * gaze_score +
            self.head_movement_weight * head_movement_score +
            self.emotion_weight * emotion_score +
            self.response_time_weight * response_time_score
        )
        
        overall_score = overall_score * 100  # Scale to 0-100
        
        return overall_score, component_scores
    
    def interpret_score(self, score: float) -> str:
        """
        Interpret attention score
        
        Args:
            score: Attention score (0-100)
            
        Returns:
            Interpretation string
        """
        if score >= 70:
            return "HIGH"
        elif score >= 40:
            return "MODERATE"
        else:
            return "LOW"


class BehavioralAnalytics:
    """Analyze behavioral patterns"""
    
    @staticmethod
    def compute_temporal_statistics(
        gaze_series: List[bool],
        yaw_series: List[float],
        emotion_series: List[str]
    ) -> Dict:
        """
        Compute statistics over time
        
        Args:
            gaze_series: Gaze data
            yaw_series: Head yaw data
            emotion_series: Emotion data
            
        Returns:
            Dictionary of statistics
        """
        stats = {}
        
        # Gaze statistics
        stats['gaze_percentage'] = np.mean(gaze_series) * 100
        stats['gaze_onset_latency'] = (
            next((i for i, g in enumerate(gaze_series) if g), None)
        )
        
        # Head movement statistics
        yaw_array = np.array(yaw_series)
        stats['yaw_mean'] = float(np.mean(yaw_array))
        stats['yaw_std'] = float(np.std(yaw_array))
        stats['yaw_max'] = float(np.max(np.abs(yaw_array)))
        
        # Emotion statistics
        from collections import Counter
        emotion_counts = Counter(emotion_series)
        stats['emotion_distribution'] = dict(emotion_counts)
        stats['dominant_emotion'] = emotion_counts.most_common(1)[0][0]
        
        return stats
    
    @staticmethod
    def get_emotion_distribution(emotion_series: List[str]) -> Dict[str, int]:
        """Get count of each emotion"""
        from collections import Counter
        return Counter(emotion_series)
    
    @staticmethod
    def detect_attention_windows(
        attention_series: np.ndarray,
        threshold: float = 0.5,
        min_duration_frames: int = 5
    ) -> List[Tuple[int, int]]:
        """
        Identify periods of sustained attention
        
        Args:
            attention_series: Attention score per frame
            threshold: Threshold for attention
            min_duration_frames: Minimum frames for valid window
            
        Returns:
            List of (start_frame, end_frame) tuples
        """
        attention_bool = attention_series > threshold
        
        windows = []
        start = None
        
        for i, attending in enumerate(attention_bool):
            if attending and start is None:
                start = i
            elif not attending and start is not None:
                duration = i - start
                if duration >= min_duration_frames:
                    windows.append((start, i))
                start = None
        
        # Handle final window
        if start is not None and (len(attention_bool) - start) >= min_duration_frames:
            windows.append((start, len(attention_bool)))
        
        return windows
