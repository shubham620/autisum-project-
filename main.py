"""
Main Analysis Pipeline

Orchestrates all modules to analyze video and produce comprehensive behavioral report
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
import time
from datetime import datetime

from modules.face_detection import FaceDetectorMediaPipe, FaceTracker, FaceAlignmentUtility, get_primary_face_from_det
from modules.gaze_estimation import GazeEstimator, GazeVisualization
from modules.head_pose import HeadPoseEstimator, HeadMovementDetector, HeadPoseVisualization, is_significant_turn
from modules.emotion_recognition import EmotionRecognizer, EmotionTracker, EmotionVisualization
from modules.audio_processing import AudioProcessor, NameCallDetector, AudioFrameSynchronizer
from modules.scoring import ResponseTimeDetector, BehavioralScoringSystem, BehavioralAnalytics
from utils.helpers import (
    VideoProcessor, ConfigLoader, DataProcessor, Logger, ReportGenerator, get_device
)


class AutismScreeningPipeline:
    """
    Complete autism behavioral screening analysis pipeline
    
    Process:
    1. Load video and audio
    2. Detect faces across frames
    3. Estimate gaze, head pose, emotion for each frame
    4. Detect when name is called in audio
    5. Analyze response to stimulus
    6. Compute behavioral scores
    7. Generate report and visualizations
    """
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """
        Initialize pipeline
        
        Args:
            config_path: Path to configuration file
        """
        self.config = ConfigLoader(config_path)
        Logger.setup()
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.face_detector = FaceDetectorMediaPipe(
            confidence_threshold=self.config.get('FACE_CONFIDENCE_THRESHOLD', 0.5)
        )
        self.face_tracker = FaceTracker(max_age=30)
        self.gaze_estimator = GazeEstimator()
        self.head_pose_estimator = HeadPoseEstimator()
        self.head_movement_detector = HeadMovementDetector()
        self.emotion_recognizer = EmotionRecognizer()
        self.emotion_tracker = EmotionTracker()
        self.audio_processor = AudioProcessor()
        self.name_call_detector = NameCallDetector()
        self.response_time_detector = ResponseTimeDetector()
        self.scoring_system = BehavioralScoringSystem(
            gaze_weight=self.config.get('GAZE_WEIGHT', 0.25),
            head_movement_weight=self.config.get('HEAD_MOVEMENT_WEIGHT', 0.25),
            emotion_weight=self.config.get('EMOTION_WEIGHT', 0.20),
            response_time_weight=self.config.get('RESPONSE_TIME_WEIGHT', 0.30)
        )
        
        self.logger.info("Initialized Autism Screening Pipeline")
        self.device = get_device()
        self.logger.info(f"Using device: {self.device}")
    
    def analyze_video(
        self,
        video_path: str,
        child_name: str = "Child",
        output_dir: str = "outputs"
    ) -> Dict:
        """
        Complete video analysis
        
        Args:
            video_path: Path to input video
            child_name: Name of child (for report)
            output_dir: Directory for outputs
            
        Returns:
            Dictionary with all analysis results
        """
        start_time = time.time()
        
        self.logger.info(f"Starting analysis of: {video_path}")
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Load video
        cap, metadata = VideoProcessor.load_video(video_path)
        total_frames = metadata['total_frames']
        fps = metadata['fps']
        
        # Extract audio
        self.logger.info("Extracting audio...")
        audio = self.audio_processor.extract_audio_from_video(video_path)
        
        # Detect name calls
        name_call_times = []
        name_call_frames = []
        if audio is not None:
            self.logger.info("Detecting name calls...")
            name_call_times = self.audio_processor.detect_name_call_onsets(audio)
            
            synchronizer = AudioFrameSynchronizer(fps)
            name_call_frames = synchronizer.sync_audio_events_to_frames(
                name_call_times,
                metadata['duration']
            )
            self.logger.info(f"Detected {len(name_call_frames)} name call events")
        
        # Initialize storage for frame-by-frame analysis
        frame_results = []
        annotated_frames = []
        
        # Series for scoring
        gaze_responses = []
        yaw_series = []
        pitch_series = []
        emotion_series = []
        motion_series = []
        
        frame_count = 0
        
        self.logger.info("Processing frames...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames if configured
            frame_skip = self.config.get('FRAME_SKIP', 1)
            if frame_count % frame_skip != 0:
                frame_count += 1
                continue
            
            frame_num = frame_count
            processed_frame = frame.copy()
            
            # Face detection
            detections = self.face_detector.detect(frame)
            tracked_faces = self.face_tracker.update(detections)
            primary_face = get_primary_face_from_det(
                processed_frame, detections
            )
            
            frame_result = {
                'frame': frame_num,
                'timestamp': frame_num / fps,
                'has_face': primary_face is not None
            }
            
            if primary_face:
                # Get aligned face image
                face_image = FaceAlignmentUtility.align_face(processed_frame, primary_face)
                
                # Gaze estimation
                gaze_result = self.gaze_estimator.estimate_gaze(processed_frame)
                frame_result['gaze'] = gaze_result
                gaze_responses.append(gaze_result['looking_at_camera'])
                
                # Head pose estimation
                head_pose_result = self.head_pose_estimator.estimate_head_pose(processed_frame)
                frame_result['head_pose'] = head_pose_result
                yaw_series.append(head_pose_result['yaw'])
                pitch_series.append(head_pose_result['pitch'])
                
                head_movement_result = self.head_movement_detector.update(head_pose_result)
                frame_result['head_movement'] = head_movement_result
                
                # Emotion recognition
                emotion_result = self.emotion_recognizer.detect_emotion(face_image)
                frame_result['emotion'] = emotion_result
                emotion_series.append(emotion_result['emotion'])
                
                emotion_tracker_result = self.emotion_tracker.update(emotion_result)
                frame_result['emotion_tracking'] = emotion_tracker_result
                
                # Annotate frame
                processed_frame = self._draw_frame_annotations(
                    processed_frame,
                    primary_face,
                    gaze_result,
                    head_pose_result,
                    emotion_result,
                    frame_num in name_call_frames
                )
            
            frame_results.append(frame_result)
            annotated_frames.append(processed_frame)
            
            if (frame_count + 1) % 30 == 0:
                fps_processing = (frame_count + 1) / (time.time() - start_time)
                self.logger.info(
                    f"Processed {frame_count + 1}/{total_frames} frames "
                    f"({fps_processing:.1f} fps)"
                )
            
            frame_count += 1
        
        cap.release()
        
        self.logger.info("Frame processing complete. Computing metrics...")
        
        # Compute motion series
        if len(yaw_series) > 0:
            motion = self.response_time_detector.compute_motion_series(
                yaw_series, pitch_series, gaze_responses
            )
            motion_series = motion.tolist()
        
        # Detect response to name calls
        response_metrics = {}
        if len(name_call_frames) > 0 and len(motion_series) > 0:
            for call_frame in name_call_frames[:3]:  # Analyze first 3 calls
                response = self.response_time_detector.detect_response(
                    np.array(motion_series),
                    call_frame,
                    response_window=3.0
                )
                response_metrics[f'call_{call_frame}'] = response
        
        # Compute overall metrics
        emotion_change = len(set(emotion_series)) > 1
        avg_response_time = None
        
        if response_metrics:
            response_times = [
                r['response_time'] for r in response_metrics.values()
                if r['response_detected']
            ]
            if response_times:
                avg_response_time = np.mean(response_times)
        
        # Compute behavioral score
        scoring_metrics = {
            'gaze_responses': gaze_responses,
            'yaw_series': yaw_series,
            'emotion_change': emotion_change,
            'response_time': avg_response_time
        }
        
        attention_score, component_scores = self.scoring_system.compute_attention_score(
            scoring_metrics
        )
        
        # Generate comprehensive results
        results = {
            'metadata': metadata,
            'child_name': child_name,
            'timestamp': datetime.now().isoformat(),
            'total_frames_analyzed': len(frame_results),
            'processing_time': time.time() - start_time,
            
            # Gaze metrics
            'gaze_response': 'Yes' if np.mean(gaze_responses) > 0.5 else 'No',
            'gaze_percentage': np.mean(gaze_responses) * 100,
            
            # Head movement metrics
            'head_turn_detected': any(is_significant_turn(y) for y in yaw_series),
            'head_yaw_stats': {
                'mean': float(np.mean(yaw_series)),
                'std': float(np.std(yaw_series)),
                'max': float(np.max(np.abs(yaw_series)))
            },
            
            # Emotion metrics
            'emotion_change': emotion_change,
            'emotion_type': emotion_series[-1] if emotion_series else 'unknown',
            'emotion_distribution': dict(BehavioralAnalytics.get_emotion_distribution(emotion_series)),
            
            # Response time
            'response_time': float(avg_response_time) if avg_response_time else None,
            'response_detected': avg_response_time is not None,
            'response_metrics': response_metrics,
            
            # Scores
            'attention_score': float(attention_score),
            'response_interpretation': self.scoring_system.interpret_score(attention_score),
            **component_scores,
            
            # Other metrics
            'audio_events_detected': len(name_call_frames),
            'avg_confidence': float(np.mean([
                f.get('gaze', {}).get('confidence', 0) for f in frame_results
                if f['has_face']
            ])) if frame_results else 0.0,
            
            'frame_results': frame_results
        }
        
        # Save outputs
        self.logger.info("Saving outputs...")
        
        # Save annotated video
        video_output = f"{output_dir}/annotated_video.mp4"
        VideoProcessor.write_video(annotated_frames, video_output, fps)
        results['output_video'] = video_output
        
        # Save detailed report
        report_output = f"{output_dir}/analysis_report.txt"
        ReportGenerator.create_text_report(
            results,
            report_output,
            child_name,
            self.config.get('MEDICAL_DISCLAIMER', '')
        )
        results['report_file'] = report_output
        
        # Save JSON results
        json_output = f"{output_dir}/analysis_results.json"
        ReportGenerator.create_json_report(results, json_output)
        results['json_file'] = json_output
        
        self.logger.info(f"Analysis complete. Results saved to {output_dir}")
        
        return results
    
    def _draw_frame_annotations(
        self,
        frame: np.ndarray,
        face_det: Dict,
        gaze_result: Dict,
        head_pose_result: Dict,
        emotion_result: Dict,
        is_stimulus_frame: bool = False
    ) -> np.ndarray:
        """
        Annotate frame with all analysis results
        
        Args:
            frame: Input frame
            face_det: Face detection
            gaze_result: Gaze estimation result
            head_pose_result: Head pose result
            emotion_result: Emotion result
            is_stimulus_frame: Whether this is a name call frame
            
        Returns:
            Annotated frame
        """
        # Draw face bounding box
        color = (0, 255, 0)  # Green normal, red for stimulus
        if is_stimulus_frame:
            color = (0, 0, 255)
        
        frame = VideoProcessor.draw_bbox(
            frame,
            face_det['x'], face_det['y'], face_det['w'], face_det['h'],
            label=f"Face (conf: {face_det['confidence']:.2f})",
            color=color,
            thickness=2
        )
        
        # Draw gaze info
        if gaze_result['left_eye_center']:
            frame = GazeVisualization.draw_gaze_arrow(
                frame,
                gaze_result['left_eye_center'],
                gaze_result['gaze_direction'],
                color=(0, 255, 0)
            )
        
        frame = GazeVisualization.draw_eye_gaze_ratio(
            frame,
            gaze_result['left_gaze_ratio'],
            gaze_result['right_gaze_ratio'],
            pos=(10, 30)
        )
        
        # Draw head pose
        frame = HeadPoseVisualization.draw_head_pose_text(
            frame,
            head_pose_result['yaw'],
            head_pose_result['pitch'],
            head_pose_result['roll'],
            pos=(10, 60)
        )
        
        # Draw emotion
        frame = EmotionVisualization.draw_emotion_label(
            frame,
            emotion_result['emotion'],
            emotion_result['confidence'],
            pos=(10, 90)
        )
        
        # Mark stimulus frame
        if is_stimulus_frame:
            cv2.putText(frame, "*** NAME CALLED ***", (10, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        return frame
    
    def release(self):
        """Release all resources"""
        self.face_detector.release()
        self.gaze_estimator.release()
        self.head_pose_estimator.release()
        self.logger.info("Pipeline released")


def analyze(video_path: str, child_name: str = "Child", output_dir: str = "outputs") -> Dict:
    """
    Convenience function to run complete analysis
    
    Args:
        video_path: Path to input video
        child_name: Child's name
        output_dir: Output directory
        
    Returns:
        Analysis results dictionary
    """
    pipeline = AutismScreeningPipeline()
    results = pipeline.analyze_video(video_path, child_name, output_dir)
    pipeline.release()
    return results


# Helper function
def get_primary_face(frame: np.ndarray, detections: List[Dict]) -> Optional[Dict]:
    """Get largest face"""
    if not detections:
        return None
    return max(detections, key=lambda d: d['w'] * d['h'])
