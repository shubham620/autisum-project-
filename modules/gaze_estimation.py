"""
Gaze Estimation Module

Estimates where the child is looking using eye landmarks
Uses MediaPipe face landmarks to detect eye gaze direction
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict
import logging
import importlib

logger = logging.getLogger(__name__)

# Dynamically load MediaPipe solutions
def get_mediapipe_solutions():
    """Dynamically load MediaPipe solutions to avoid lazy-loading issues"""
    try:
        import mediapipe
        # Force load the solutions module
        solutions_module = importlib.import_module('mediapipe.solutions.face_mesh')
        return solutions_module
    except (ImportError, AttributeError) as e:
        logger.warning(f"MediaPipe face_mesh not available: {e}")
        return None


class GazeEstimator:
    """
    Estimate gaze direction from facial landmarks
    
    Concept:
    - Eye landmarks provide iris position relative to eye opening
    - Calculate normalized position of iris in eye
    - Estimate gaze direction vector
    - If iris center is > threshold towards camera: child looking at camera
    """
    
    def __init__(self):
        """Initialize MediaPipe face mesh for landmark detection"""
        face_mesh_solution = get_mediapipe_solutions()
        
        if face_mesh_solution:
            self.face_mesh = face_mesh_solution.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.use_mediapipe = True
        else:
            self.face_mesh = None
            self.use_mediapipe = False
        
        # Eye landmark indices (MediaPipe face_mesh)
        self.LEFT_EYE_INDICES = [33, 133, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145]
        self.RIGHT_EYE_INDICES = [362, 263, 387, 386, 385, 384, 398, 263, 385, 386, 387, 374]
        
        # Iris indices
        self.LEFT_IRIS_INDICES = [468, 469, 470, 471, 472]
        self.RIGHT_IRIS_INDICES = [473, 474, 475, 476, 477]
        
        logger.info("Initialized Gaze Estimator using MediaPipe FaceMesh")
    
    def estimate_gaze(self, frame: np.ndarray) -> Dict:
        """
        Estimate gaze direction
        
        Args:
            frame: BGR image
            
        Returns:
            Dictionary with gaze metrics:
            - 'looking_at_camera': Boolean
            - 'left_gaze_ratio': Float (0-1)
            - 'right_gaze_ratio': Float (0-1)
            - 'gaze_direction': String ('left', 'center', 'right')
            - 'confidence': Float
        """
        # Return default values if MediaPipe not available
        if not self.use_mediapipe or self.face_mesh is None:
            return {
                'looking_at_camera': False,
                'left_gaze_ratio': 0.5,
                'right_gaze_ratio': 0.5,
                'gaze_direction': 'unknown',
                'confidence': 0.0,
                'left_eye_center': None,
                'right_eye_center': None
            }
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        
        if not results.multi_face_landmarks:
            return {
                'looking_at_camera': False,
                'left_gaze_ratio': 0.5,
                'right_gaze_ratio': 0.5,
                'gaze_direction': 'unknown',
                'confidence': 0.0,
                'left_eye_center': None,
                'right_eye_center': None
            }
        
        landmarks = results.multi_face_landmarks[0].landmark
        h, w = frame.shape[:2]
        
        # Process left eye
        left_gaze_ratio, left_eye_center = self._process_eye(
            landmarks, self.LEFT_EYE_INDICES, self.LEFT_IRIS_INDICES, h, w
        )
        
        # Process right eye
        right_gaze_ratio, right_eye_center = self._process_eye(
            landmarks, self.RIGHT_EYE_INDICES, self.RIGHT_IRIS_INDICES, h, w
        )
        
        # Determine gaze direction
        avg_gaze_ratio = (left_gaze_ratio + right_gaze_ratio) / 2
        
        if avg_gaze_ratio < 0.35:
            gaze_direction = 'left'
        elif avg_gaze_ratio > 0.65:
            gaze_direction = 'right'
        else:
            gaze_direction = 'center'
        
        # Determine if looking at camera (center gaze)
        looking_at_camera = abs(avg_gaze_ratio - 0.5) < 0.15
        
        return {
            'looking_at_camera': looking_at_camera,
            'left_gaze_ratio': left_gaze_ratio,
            'right_gaze_ratio': right_gaze_ratio,
            'gaze_direction': gaze_direction,
            'confidence': max(left_gaze_ratio, right_gaze_ratio) * (1 - abs(avg_gaze_ratio - 0.5)),
            'left_eye_center': left_eye_center,
            'right_eye_center': right_eye_center,
            'avg_gaze_ratio': avg_gaze_ratio,
            'all_landmarks': landmarks
        }
    
    def _process_eye(
        self,
        landmarks,
        eye_indices: list,
        iris_indices: list,
        h: int,
        w: int
    ) -> Tuple[float, Tuple[int, int]]:
        """
        Process individual eye to get gaze ratio
        
        Gaze ratio = position of iris in eye opening
        0.0 = looking far left
        0.5 = looking center
        1.0 = looking far right
        """
        # Get eye corners
        eye_points = np.array([
            [landmarks[idx].x * w, landmarks[idx].y * h]
            for idx in eye_indices
        ])
        
        # Get iris center
        iris_points = np.array([
            [landmarks[idx].x * w, landmarks[idx].y * h]
            for idx in iris_indices
        ])
        
        iris_center = iris_points.mean(axis=0)
        
        # Get eye bounding box
        x_min = eye_points[:, 0].min()
        x_max = eye_points[:, 0].max()
        y_min = eye_points[:, 1].min()
        y_max = eye_points[:, 1].max()
        
        # Calculate gaze ratio
        gaze_ratio = (iris_center[0] - x_min) / (x_max - x_min) if x_max > x_min else 0.5
        gaze_ratio = np.clip(gaze_ratio, 0.0, 1.0)
        
        return gaze_ratio, tuple(iris_center.astype(int))
    
    def get_gaze_vector(self, landmarks) -> np.ndarray:
        """
        Calculate gaze vector from landmarks
        
        Returns:
            3D gaze direction vector
        """
        # Use iris center and head orientation to compute gaze
        # Simplified: use iris horizontal and vertical position
        
        left_iris = np.array([
            landmarks[self.LEFT_IRIS_INDICES[0]].x,
            landmarks[self.LEFT_IRIS_INDICES[0]].y
        ])
        
        right_iris = np.array([
            landmarks[self.RIGHT_IRIS_INDICES[0]].x,
            landmarks[self.RIGHT_IRIS_INDICES[0]].y
        ])
        
        gaze_center = (left_iris + right_iris) / 2
        
        # Normalize to [-1, 1]
        gaze_vector = (gaze_center - 0.5) * 2
        
        return np.array([gaze_vector[0], gaze_vector[1], 0])
    
    def release(self):
        """Release resources"""
        if self.face_mesh is not None:
            self.face_mesh.close()


class GazeVisualization:
    """Visualize gaze on frames"""
    
    @staticmethod
    def draw_gaze_arrow(
        frame: np.ndarray,
        eye_center: Tuple[int, int],
        gaze_direction: str,
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> np.ndarray:
        """
        Draw gaze direction arrow
        
        Args:
            frame: Input frame
            eye_center: Eye position
            gaze_direction: 'left', 'center', 'right'
            color: Arrow color
            
        Returns:
            Annotated frame
        """
        if eye_center is None:
            return frame
        
        # Direction vectors
        directions = {
            'left': (-80, 0),
            'center': (0, 0),
            'right': (80, 0)
        }
        
        end_point = (
            eye_center[0] + directions[gaze_direction][0],
            eye_center[1] + directions[gaze_direction][1]
        )
        
        cv2.arrowedLine(frame, eye_center, end_point, color, 3, tipLength=0.4)
        cv2.circle(frame, eye_center, 5, color, -1)
        
        return frame
    
    @staticmethod
    def draw_eye_gaze_ratio(
        frame: np.ndarray,
        left_ratio: float,
        right_ratio: float,
        pos: Tuple[int, int] = (10, 30)
    ) -> np.ndarray:
        """
        Draw gaze ratio indicator
        """
        avg_ratio = (left_ratio + right_ratio) / 2
        
        # Direction text
        if avg_ratio < 0.35:
            direction_text = "GAZE: LEFT"
        elif avg_ratio > 0.65:
            direction_text = "GAZE: RIGHT"
        else:
            direction_text = "GAZE: CENTER"
        
        cv2.putText(frame, direction_text, pos,
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Ratio bar
        bar_y = pos[1] + 30
        bar_x_min = pos[0]
        bar_width = 150
        bar_height = 15
        
        # Draw background
        cv2.rectangle(frame, (bar_x_min, bar_y),
                     (bar_x_min + bar_width, bar_y + bar_height),
                     (100, 100, 100), -1)
        
        # Draw ratio
        ratio_width = int(avg_ratio * bar_width)
        cv2.rectangle(frame, (bar_x_min, bar_y),
                     (bar_x_min + ratio_width, bar_y + bar_height),
                     (0, 255, 0), -1)
        
        return frame
