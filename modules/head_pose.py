"""
Head Pose Estimation Module

Estimates head rotation (yaw, pitch, roll) from face landmarks
Used to detect head turning toward sound/speaker
"""

import cv2
import numpy as np
from typing import Tuple, Dict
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
        logger.warning(f"MediaPipe face_mesh not available, using OpenCV fallback: {e}")
        return None


class HeadPoseEstimator:
    """
    Estimate head pose (yaw, pitch, roll) from facial landmarks
    
    Concept:
    - Use facial landmarks (nose, eyes, mouth corners)
    - Project 3D face model onto 2D image using solvePnP
    - Extract rotation angles (yaw, pitch, roll)
    - Detect if child turns head toward speaker
    """
    
    def __init__(self):
        """Initialize head pose estimator"""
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
        
        # Key landmarks for pose estimation
        self.LANDMARK_INDICES = [33, 263, 1, 61, 291, 199]  # Eyes, nose, mouth corners
        
        # 3D model points (generic human head - mm)
        self.model_points = np.array([
            (0, 0, 0),           # Nose
            (-30, -30, -50),     # Left eye
            (30, -30, -50),      # Right eye
            (-30, 30, -100),     # Left mouth
            (30, 30, -100),      # Right mouth
            (0, -33, -50),       # Chin
        ], dtype=np.float32)
        
        logger.info("Initialized Head Pose Estimator")
    
    def estimate_head_pose(self, frame: np.ndarray) -> Dict:
        """
        Estimate head pose
        
        Args:
            frame: BGR image
            
        Returns:
            Dictionary with pose metrics:
            - 'yaw': Float (degrees, positive = looking right)
            - 'pitch': Float (degrees, positive = looking down)
            - 'roll': Float (degrees)
            - 'head_turned': Boolean (turned significantly)
            - 'confidence': Float
        """
        if not self.use_mediapipe or self.face_mesh is None:
            # Return default values if MediaPipe not available
            return {
                'yaw': 0,
                'pitch': 0,
                'roll': 0,
                'head_turned': False,
                'confidence': 0.0,
                'rotation_vector': None,
                'translation_vector': None
            }
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        
        if not results.multi_face_landmarks:
            return {
                'yaw': 0,
                'pitch': 0,
                'roll': 0,
                'head_turned': False,
                'confidence': 0.0,
                'rotation_vector': None,
                'translation_vector': None
            }
        
        landmarks = results.multi_face_landmarks[0].landmark
        h, w = frame.shape[:2]
        
        # Get image points from landmarks
        image_points = np.array([
            [landmarks[1].x * w, landmarks[1].y * h],      # Nose
            [landmarks[33].x * w, landmarks[33].y * h],    # Left eye
            [landmarks[263].x * w, landmarks[263].y * h],  # Right eye
            [landmarks[61].x * w, landmarks[61].y * h],    # Left mouth
            [landmarks[291].x * w, landmarks[291].y * h],  # Right mouth
            [landmarks[199].x * w, landmarks[199].y * h],  # Chin
        ], dtype=np.float32)
        
        # Camera matrix (approximate)
        focal_length = w
        center = (w // 2, h // 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)
        
        dist_coeffs = np.zeros((4, 1))
        
        # Solve PnP
        try:
            success, rotation_vec, translation_vec = cv2.solvePnP(
                self.model_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                useExtrinsicGuess=False,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if success:
                # Convert rotation vector to rotation matrix
                rotation_mat, _ = cv2.Rodrigues(rotation_vec)
                
                # Extract yaw, pitch, roll
                yaw, pitch, roll = self._euler_angles_from_rotation_matrix(rotation_mat)
                
                # Detect head turning (>25 degrees yaw)
                head_turned = abs(yaw) > 25
                
                return {
                    'yaw': yaw,
                    'pitch': pitch,
                    'roll': roll,
                    'head_turned': head_turned,
                    'confidence': 0.95,
                    'rotation_vector': rotation_vec,
                    'translation_vector': translation_vec,
                    'rotation_matrix': rotation_mat
                }
        except Exception as e:
            logger.warning(f"Head pose estimation failed: {e}")
        
        return {
            'yaw': 0,
            'pitch': 0,
            'roll': 0,
            'head_turned': False,
            'confidence': 0.0,
            'rotation_vector': None,
            'translation_vector': None
        }
    
    @staticmethod
    def _euler_angles_from_rotation_matrix(rotation_matrix) -> Tuple[float, float, float]:
        """
        Extract yaw, pitch, roll from rotation matrix
        
        Returns:
            (yaw, pitch, roll) in degrees
        """
        # Using ZXY convention
        yaw = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0]) * 180 / np.pi
        pitch = -np.arcsin(rotation_matrix[2, 0]) * 180 / np.pi
        roll = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2]) * 180 / np.pi
        
        return yaw, pitch, roll
    
    def release(self):
        """Release resources"""
        if self.face_mesh is not None:
            self.face_mesh.close()


class HeadMovementDetector:
    """
    Detect head movements and turning behavior
    """
    
    def __init__(self, window_size: int = 5):
        """
        Initialize detector
        
        Args:
            window_size: Frames to analyze for movement
        """
        self.window_size = window_size
        self.yaw_history = []
        self.pitch_history = []
        self.roll_history = []
    
    def update(self, head_pose: Dict) -> Dict:
        """
        Update movement history
        
        Args:
            head_pose: Current head pose from estimator
            
        Returns:
            Dictionary with movement metrics
        """
        self.yaw_history.append(head_pose['yaw'])
        self.pitch_history.append(head_pose['pitch'])
        self.roll_history.append(head_pose['roll'])
        
        # Keep only last window_size frames
        if len(self.yaw_history) > self.window_size:
            self.yaw_history.pop(0)
            self.pitch_history.pop(0)
            self.roll_history.pop(0)
        
        # Calculate movement velocity
        if len(self.yaw_history) >= 2:
            yaw_velocity = abs(self.yaw_history[-1] - self.yaw_history[-2])
            pitch_velocity = abs(self.pitch_history[-1] - self.pitch_history[-2])
            roll_velocity = abs(self.roll_history[-1] - self.roll_history[-2])
        else:
            yaw_velocity = pitch_velocity = roll_velocity = 0
        
        # Average over window
        avg_yaw_movement = np.mean([abs(self.yaw_history[i] - self.yaw_history[0]) 
                                     for i in range(1, len(self.yaw_history))])
        
        return {
            'yaw_velocity': yaw_velocity,
            'pitch_velocity': pitch_velocity,
            'roll_velocity': roll_velocity,
            'avg_yaw_movement': avg_yaw_movement,
            'total_movement': yaw_velocity + pitch_velocity + roll_velocity,
            'is_moving': (yaw_velocity + pitch_velocity + roll_velocity) > 1.0
        }
    
    def reset(self):
        """Reset history"""
        self.yaw_history = []
        self.pitch_history = []
        self.roll_history = []


class HeadPoseVisualization:
    """Visualize head pose on frames"""
    
    @staticmethod
    def draw_head_pose_axes(
        frame: np.ndarray,
        rotation_vec: np.ndarray,
        translation_vec: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray = None,
        axis_length: float = 50
    ) -> np.ndarray:
        """
        Draw 3D axes on head (X=red, Y=green, Z=blue)
        
        Args:
            frame: Input frame
            rotation_vec: Rotation vector from solvePnP
            translation_vec: Translation vector from solvePnP
            camera_matrix: Camera intrinsics
            dist_coeffs: Distortion coefficients
            axis_length: Length of axes to draw
            
        Returns:
            Annotated frame
        """
        if rotation_vec is None or translation_vec is None:
            return frame
        
        axis_points = np.array([
            [0, 0, 0],
            [axis_length, 0, 0],
            [0, axis_length, 0],
            [0, 0, axis_length]
        ], dtype=np.float32)
        
        if dist_coeffs is None:
            dist_coeffs = np.zeros((4, 1))
        
        imgpts, _ = cv2.projectPoints(
            axis_points,
            rotation_vec,
            translation_vec,
            camera_matrix,
            dist_coeffs
        )
        
        imgpts = imgpts.astype(int)
        corner = tuple(imgpts[0].ravel())
        
        # Draw X axis (red)
        frame = cv2.line(frame, corner, tuple(imgpts[1].ravel()), (0, 0, 255), 3)
        
        # Draw Y axis (green)
        frame = cv2.line(frame, corner, tuple(imgpts[2].ravel()), (0, 255, 0), 3)
        
        # Draw Z axis (blue)
        frame = cv2.line(frame, corner, tuple(imgpts[3].ravel()), (255, 0, 0), 3)
        
        return frame
    
    @staticmethod
    def draw_head_pose_text(
        frame: np.ndarray,
        yaw: float,
        pitch: float,
        roll: float,
        pos: Tuple[int, int] = (10, 60)
    ) -> np.ndarray:
        """Draw head pose angles as text"""
        pose_text = f"Yaw: {yaw:.1f}° | Pitch: {pitch:.1f}° | Roll: {roll:.1f}°"
        cv2.putText(frame, pose_text, pos,
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return frame


def is_significant_turn(yaw: float, threshold: float = 25.0) -> bool:
    """Check if yaw represents significant head turn"""
    return abs(yaw) > threshold
