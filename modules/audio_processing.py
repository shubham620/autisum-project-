"""
Audio Processing Module

Detects when child's name is called in audio and synchronizes with video frames
"""

import numpy as np
import librosa
import soundfile as sf
from typing import List, Tuple, Dict, Optional
import logging
from scipy import signal

logger = logging.getLogger(__name__)


class AudioProcessor:
    """
    Process audio to detect name calls
    
    Methods:
    1. Speech activity detection (VAD)
    2. Onset detection for name call timing
    3. Spectral analysis
    """
    
    def __init__(self, sample_rate: int = 16000):
        """
        Initialize audio processor
        
        Args:
            sample_rate: Audio sample rate (Hz)
        """
        self.sample_rate = sample_rate
        logger.info(f"Initialized Audio Processor (sample_rate={sample_rate})")
    
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            (audio_array, sample_rate)
        """
        try:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            logger.info(f"Loaded audio: {len(audio)} samples at {sr} Hz")
            return audio, sr
        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            return None, None
    
    def extract_audio_from_video(self, video_path: str) -> Optional[np.ndarray]:
        """
        Extract audio track from video file
        
        Args:
            video_path: Path to video file
            
        Returns:
            Audio array or None
        """
        try:
            import cv2
            cap = cv2.VideoCapture(video_path)
            
            # Note: OpenCV doesn't directly support audio extraction
            # Use ffmpeg instead
            import subprocess
            import tempfile
            
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                cmd = [
                    'ffmpeg', '-i', video_path,
                    '-q:a', '9',
                    '-n', tmp.name
                ]
                subprocess.run(cmd, capture_output=True)
                
                audio, sr = librosa.load(tmp.name, sr=self.sample_rate)
                logger.info(f"Extracted audio from video: {len(audio)} samples")
                return audio
        except Exception as e:
            logger.warning(f"Audio extraction failed: {e}")
            return None
    
    def detect_speech_activity(
        self,
        audio: np.ndarray,
        frame_length: float = 0.025,
        frame_shift: float = 0.010,
        threshold: float = 0.02
    ) -> List[bool]:
        """
        Detect frames with speech activity (Voice Activity Detection)
        
        Simple approach: energy-based VAD
        More advanced: Use pre-trained VAD models
        
        Args:
            audio: Audio array
            frame_length: Frame duration (seconds)
            frame_shift: Frame shift (seconds)
            threshold: Energy threshold
            
        Returns:
            List of boolean values (True = speech detected)
        """
        # Compute the Short-Time Fourier Transform
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)
        
        # Compute power spectrogram
        power = librosa.feature.melspectrogram(y=audio, sr=self.sample_rate)
        power_db = librosa.power_to_db(power, ref=np.max)
        
        # Simple threshold-based VAD
        vad = np.mean(power_db, axis=0) > threshold
        
        logger.info(f"Detected {np.sum(vad)} frames with speech activity")
        return vad.tolist()
    
    def detect_name_call_onsets(
        self,
        audio: np.ndarray,
        onset_threshold: float = 0.1,
        backtrack: bool = True
    ) -> List[float]:
        """
        Detect onset times when name is called
        
        Uses onset detection algorithm - identifies sudden increases in energy
        
        Args:
            audio: Audio array
            onset_threshold: Detection threshold
            backtrack: Backtrack to find true onset
            
        Returns:
            List of onset times (seconds)
        """
        # Compute onset strength
        onset_env = librosa.onset.onset_strength(y=audio, sr=self.sample_rate)
        
        # Normalize
        onset_env = (onset_env - np.min(onset_env)) / (np.max(onset_env) - np.min(onset_env) + 1e-8)
        
        # Find peaks (onsets)
        peaks, properties = signal.find_peaks(
            onset_env,
            height=onset_threshold,
            distance=int(0.5 * self.sample_rate / 512)  # At least 0.5s apart
        )
        
        # Convert frame indices to time
        onset_times = librosa.frames_to_time(peaks, sr=self.sample_rate)
        
        logger.info(f"Detected {len(onset_times)} onset events at times: {onset_times}")
        
        return onset_times.tolist()
    
    def detect_spectral_peaks(
        self,
        audio: np.ndarray,
        n_mfcc: int = 13
    ) -> Dict:
        """
        Extract spectral features
        
        Args:
            audio: Audio array
            n_mfcc: Number of MFCC coefficients
            
        Returns:
            Dictionary of spectral features
        """
        # MFCC features
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=n_mfcc)
        mfcc_mean = np.mean(mfcc, axis=1)
        
        # Spectral features
        centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)[0]
        bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=self.sample_rate)[0]
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        
        return {
            'mfcc_mean': mfcc_mean.tolist(),
            'spectral_centroid': centroid.mean(),
            'spectral_bandwidth': bandwidth.mean(),
            'zero_crossing_rate': zcr.mean()
        }


class NameCallDetector:
    """
    Detect specific name calls using audio features
    
    More advanced approaches:
    1. Use pre-trained speech recognition
    2. Train model on specific names
    3. Use correlation with reference audio
    """
    
    def __init__(self, reference_audio_path: Optional[str] = None):
        """
        Initialize name call detector
        
        Args:
            reference_audio_path: Path to reference audio of name call
        """
        self.reference_mfcc = None
        
        if reference_audio_path:
            self._load_reference(reference_audio_path)
    
    def _load_reference(self, reference_audio_path: str):
        """Load reference audio for comparison"""
        try:
            audio, sr = librosa.load(reference_audio_path, sr=16000)
            self.reference_mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sr,
                n_mfcc=13
            )
            logger.info("Loaded reference name call audio")
        except Exception as e:
            logger.warning(f"Failed to load reference audio: {e}")
    
    def detect_name_calls(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        threshold: float = 0.6
    ) -> List[Dict]:
        """
        Detect likely name call instances
        
        Args:
            audio: Audio array
            sample_rate: Sample rate
            threshold: Detection threshold
            
        Returns:
            List of detections with timing
        """
        # Compute MFCC
        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
        
        # Use dynamic programming or HMM for name detection
        # For now, use energy-based approach
        
        power = np.sqrt(np.sum(mfcc ** 2, axis=0))
        power = (power - np.mean(power)) / (np.std(power) + 1e-8)
        
        # Find peaks
        peaks, _ = signal.find_peaks(power, height=threshold)
        
        # Convert to time
        times = librosa.frames_to_time(peaks, sr=sample_rate)
        
        detections = [
            {
                'time': float(t),
                'frame': int(t * (30/1000)),  # Approximate frame
                'confidence': float(power[p])
            }
            for p, t in zip(peaks, times)
        ]
        
        return detections


class AudioFrameSynchronizer:
    """
    Synchronize audio events with video frames
    """
    
    def __init__(self, video_fps: float = 30.0):
        """
        Initialize synchronizer
        
        Args:
            video_fps: Video frame rate
        """
        self.video_fps = video_fps
    
    def time_to_frame(self, time_seconds: float) -> int:
        """Convert time (seconds) to frame number"""
        return int(time_seconds * self.video_fps)
    
    def frame_to_time(self, frame_num: int) -> float:
        """Convert frame number to time (seconds)"""
        return frame_num / self.video_fps
    
    def sync_audio_events_to_frames(
        self,
        audio_events: List[float],
        video_duration: float
    ) -> List[int]:
        """
        Map audio event times to video frames
        
        Args:
            audio_events: Event times in seconds
            video_duration: Total video duration
            
        Returns:
            List of frame numbers
        """
        frame_numbers = []
        
        for event_time in audio_events:
            if 0 <= event_time <= video_duration:
                frame_num = self.time_to_frame(event_time)
                frame_numbers.append(frame_num)
        
        return frame_numbers


class AudioVisualization:
    """Visualize audio data"""
    
    @staticmethod
    def plot_waveform(
        audio: np.ndarray,
        sample_rate: int = 16000,
        save_path: Optional[str] = None
    ):
        """
        Plot audio waveform
        
        Args:
            audio: Audio array
            sample_rate: Sample rate
            save_path: Optional save path
        """
        try:
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(12, 4))
            
            time = np.arange(len(audio)) / sample_rate
            ax.plot(time, audio, linewidth=0.5)
            
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Amplitude')
            ax.set_title('Audio Waveform')
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
            plt.close()
        except Exception as e:
            logger.warning(f"Failed to plot waveform: {e}")
    
    @staticmethod
    def plot_spectrogram(
        audio: np.ndarray,
        sample_rate: int = 16000,
        save_path: Optional[str] = None
    ):
        """
        Plot spectrogram
        
        Args:
            audio: Audio array
            sample_rate: Sample rate
            save_path: Optional save path
        """
        try:
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(12, 4))
            
            S = librosa.feature.melspectrogram(y=audio, sr=sample_rate)
            S_db = librosa.power_to_db(S, ref=np.max)
            
            img = librosa.display.specshow(
                S_db,
                sr=sample_rate,
                x_axis='time',
                y_axis='mel',
                ax=ax
            )
            
            ax.set_title('Spectrogram')
            fig.colorbar(img, ax=ax, format='%+2.0f dB')
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
            plt.close()
        except Exception as e:
            logger.warning(f"Failed to plot spectrogram: {e}")
