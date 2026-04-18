"""
Face Detection & Tracking Module

Uses OpenCV DNN for robust face detection across frames
More reliable than MediaPipe for this application
Alternative: RetinaFace, YOLO for other use cases
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict
import logging
import os

logger = logging.getLogger(__name__)


class FaceDetectorMediaPipe:
    """
    OpenCV DNN-based face detector (more stable than MediaPipe)
    
    Advantages:
    - Real-time performance (60+ fps)
    - Robust to lighting, angles
    - No version compatibility issues
    - Lightweight
    
    Disadvantage:
    - Slightly lower accuracy on extreme angles compared to MediaPipe
    """
    
    def __init__(self, confidence_threshold: float = 0.5):
        """
        Initialize face detector with auto-fallback
        
        Args:
            confidence_threshold: Minimum confidence for detection
        """
        self.confidence_threshold = confidence_threshold
        self.use_cascade = False
        self.net = None
        
        # Try to load DNN model if files exist
        proto_file = 'deploy.prototxt.txt'
        caffe_file = 'res10_300x300_ssd_iter_140000.caffemodel'
        
        if os.path.exists(proto_file) and os.path.exists(caffe_file):
            try:
                self.net = cv2.dnn.readNetFromCaffe(proto_file, caffe_file)
                if not self.net.empty():
                    self.use_cascade = False
                    logger.info("Using OpenCV DNN face detector")
                else:
                    raise ValueError("Network load failed")
            except Exception as e:
                logger.warning(f"Failed to load DNN model: {e}, using Haar Cascade")
                self.use_cascade = True
        else:
            logger.info("DNN model files not found, using Haar Cascade classifier")
            self.use_cascade = True
        
        # Always prepare cascade as fallback
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.cascade = cv2.CascadeClassifier(cascade_path)
        
        logger.info(f"Initialized Face Detection (threshold={confidence_threshold})")
    
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect faces in frame using OpenCV DNN
        
        Args:
            frame: BGR image
            
        Returns:
            List of face detections with coordinates and confidence
        """
        height, width, _ = frame.shape
        detections = []
        
        if self.use_cascade:
            # Use Haar Cascade fallback
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.cascade.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                detections.append({
                    'x': x,
                    'y': y,
                    'w': w,
                    'h': h,
                    'confidence': 0.8,  # Cascade doesn't provide confidence
                    'landmarks': None
                })
        else:
            # Use DNN detector
            blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                         [104.0, 177.0, 123.0], False, False)
            self.net.setInput(blob)
            detections_raw = self.net.forward()
            
            for i in range(detections_raw.shape[2]):
                confidence = detections_raw[0, 0, i, 2]
                
                if confidence > self.confidence_threshold:
                    box = detections_raw[0, 0, i, 3:7] * np.array([width, height, width, height])
                    (startX, startY, endX, endY) = box.astype("int")
                    
                    # Clamp to frame boundaries
                    startX = max(0, startX)
                    startY = max(0, startY)
                    endX = min(width, endX)
                    endY = min(height, endY)
                    
                    w = endX - startX
                    h = endY - startY
                    
                    detections.append({
                        'x': startX,
                        'y': startY,
                        'w': w,
                        'h': h,
                        'confidence': float(confidence),
                        'landmarks': None
                    })
        
        return detections
    
    def get_face_landmarks(self, frame: np.ndarray) -> Optional[List[Tuple[float, float]]]:
        """
        Get facial landmarks (eyes, nose, mouth)
        
        Args:
            frame: BGR image
            
        Returns:
            List of (x, y) normalized coordinates
        """
        # Note: OpenCV DNN doesn't provide landmarks directly
        # This would require additional processing or a different model
        return None
    
    def release(self):
        """Release resources"""
        # OpenCV DNN doesn't require explicit resource cleanup
        if self.net is not None and hasattr(self.net, 'close'):
            self.net.close()


class FaceTracker:
    """
    Track face across frames using centroid tracking
    
    Simple yet effective approach for single face tracking
    """
    
    def __init__(self, max_age: int = 30):
        """
        Initialize tracker
        
        Args:
            max_age: Frames to keep track alive without detection
        """
        self.max_age = max_age
        self.tracks = {}
        self.next_id = 1
    
    def update(self, detections: List[Dict]) -> Dict:
        """
        Update tracks with new detections
        
        Args:
            detections: List of face detections
            
        Returns:
            Dictionary of tracked faces with IDs
        """
        tracked_faces = {}
        
        if len(detections) == 0:
            # Age existing tracks
            self.tracks = {
                tid: (face, age + 1)
                for tid, (face, age) in self.tracks.items()
                if age + 1 <= self.max_age
            }
        else:
            # Match detections to existing tracks
            matched = set()
            
            for detection in detections:
                det_center = (detection['x'] + detection['w'] // 2, 
                             detection['y'] + detection['h'] // 2)
                
                best_match = None
                best_distance = float('inf')
                
                # Find closest existing track
                for tid, (face, age) in self.tracks.items():
                    if tid in matched:
                        continue
                    
                    face_center = (face['x'] + face['w'] // 2,
                                 face['y'] + face['h'] // 2)
                    
                    distance = np.sqrt((det_center[0] - face_center[0]) ** 2 +
                                    (det_center[1] - face_center[1]) ** 2)
                    
                    if distance < best_distance:
                        best_distance = distance
                        best_match = tid
                
                # Assign detection to best match or create new track
                if best_match is not None and best_distance < 100:
                    tracked_faces[best_match] = detection
                    matched.add(best_match)
                else:
                    tracked_faces[self.next_id] = detection
                    self.next_id += 1
            
            # Update tracks
            self.tracks = {
                tid: (face, 0) if tid in tracked_faces else (self.tracks[tid][0], self.tracks[tid][1] + 1)
                for tid in self.tracks
            }
            
            for tid, face in tracked_faces.items():
                self.tracks[tid] = (face, 0)
            
            # Remove old tracks
            self.tracks = {
                tid: track for tid, track in self.tracks.items()
                if track[1] <= self.max_age
            }
        
        return {tid: face for tid, (face, _) in self.tracks.items()}
    
    def get_primary_face(self, frame: np.ndarray, detections: List[Dict]) -> Optional[Dict]:
        """
        Select primary face (largest, most centered)
        
        Args:
            frame: Input frame
            detections: Face detections
            
        Returns:
            Primary face detection
        """
        if len(detections) == 0:
            return None
        
        if len(detections) == 1:
            return detections[0]
        
        # Sort by face size (area)
        height, width = frame.shape[:2]
        center_x, center_y = width // 2, height // 2
        
        def score_face(det):
            area = det['w'] * det['h']
            face_cx = det['x'] + det['w'] // 2
            face_cy = det['y'] + det['h'] // 2
            
            distance_to_center = np.sqrt((face_cx - center_x) ** 2 + 
                                        (face_cy - center_y) ** 2)
            
            # Prefer larger faces closer to center
            return area - 0.1 * distance_to_center
        
        return max(detections, key=score_face)


class FaceAlignmentUtility:
    """Utilities for face alignment and preprocessing"""
    
    @staticmethod
    def align_face(
        frame: np.ndarray,
        face_det: Dict,
        target_size: Tuple[int, int] = (224, 224)
    ) -> np.ndarray:
        """
        Extract and align face region
        
        Args:
            frame: Input image
            face_det: Face detection
            target_size: Output size
            
        Returns:
            Aligned face image
        """
        x, y, w, h = face_det['x'], face_det['y'], face_det['w'], face_det['h']
        
        # Add padding
        padding = 0.2
        pad_w = int(w * padding)
        pad_h = int(h * padding)
        
        x = max(0, x - pad_w)
        y = max(0, y - pad_h)
        w = min(frame.shape[1] - x, w + 2 * pad_w)
        h = min(frame.shape[0] - y, h + 2 * pad_h)
        
        face_image = frame[y:y+h, x:x+w]
        return cv2.resize(face_image, target_size, interpolation=cv2.INTER_LINEAR)
    
    @staticmethod
    def normalize_face(face_image: np.ndarray) -> np.ndarray:
        """Normalize face image for model input"""
        # Convert to float and scale to [-1, 1]
        return face_image.astype(np.float32) / 127.5 - 1.0


def get_primary_face_from_det(frame: np.ndarray, detections: List[Dict]) -> Optional[Dict]:
    """Get primary (largest) face from detections"""
    if not detections:
        return None
    return max(detections, key=lambda d: d['w'] * d['h'])
