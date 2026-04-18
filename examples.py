"""
Sample usage script demonstrating the autism screening system
Run this to test the complete pipeline
"""

import os
import sys
from pathlib import Path
import json

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from main import AutismScreeningPipeline
from utils.visualization import BehavioralVisualization


def example_basic_usage():
    """Example 1: Basic usage"""
    print("=" * 60)
    print("EXAMPLE 1: Basic Analysis")
    print("=" * 60)
    
    pipeline = AutismScreeningPipeline()
    
    # Analyze a video
    results = pipeline.analyze_video(
        video_path="path/to/video.mp4",
        child_name="John Doe",
        output_dir="outputs/john_doe_analysis"
    )
    
    # Print summary
    print("\n📊 ANALYSIS SUMMARY")
    print(f"Attention Score: {results['attention_score']:.1f}/100")
    print(f"Response: {results['response_interpretation']}")
    print(f"Gaze Response: {results['gaze_response']}")
    print(f"Head Turn Detected: {results['head_turn_detected']}")
    print(f"Emotion Change: {results['emotion_change']}")
    print(f"Response Time: {results['response_time']:.2f}s")
    
    # Component scores
    print("\n🎯 COMPONENT SCORES")
    print(f"Gaze Score: {results['gaze_score']:.2f}")
    print(f"Head Movement Score: {results['head_movement_score']:.2f}")
    print(f"Emotion Score: {results['emotion_score']:.2f}")
    print(f"Response Time Score: {results['response_time_score']:.2f}")
    
    pipeline.release()


def example_custom_config():
    """Example 2: Custom configuration"""
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Custom Weights")
    print("=" * 60)
    
    from modules.scoring import BehavioralScoringSystem
    
    # Create scorer with custom weights
    scorer = BehavioralScoringSystem(
        gaze_weight=0.4,          # Emphasize gaze
        head_movement_weight=0.2,
        emotion_weight=0.1,
        response_time_weight=0.3
    )
    
    # Example metrics
    metrics = {
        'gaze_responses': [True, True, False, True, True],
        'yaw_series': [0, 5, -10, 2, 0],
        'emotion_change': True,
        'response_time': 1.5
    }
    
    score, components = scorer.compute_attention_score(metrics)
    interpretation = scorer.interpret_score(score)
    
    print(f"\nAttention Score: {score:.1f}/100")
    print(f"Interpretation: {interpretation}")
    print(f"Components: {components}")


def example_individual_modules():
    """Example 3: Use individual modules"""
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Individual Modules")
    print("=" * 60)
    
    import cv2
    from modules.face_detection import FaceDetectorMediaPipe
    from modules.gaze_estimation import GazeEstimator
    from modules.emotion_recognition import EmotionRecognizer
    
    # Initialize modules
    face_detector = FaceDetectorMediaPipe()
    gaze_estimator = GazeEstimator()
    emotion_recognizer = EmotionRecognizer()
    
    # Load a video
    cap = cv2.VideoCapture("path/to/video.mp4")
    frame_count = 0
    
    print("\nProcessing frames...")
    
    while frame_count < 30:  # Process first 30 frames
        ret, frame = cap.read()
        if not ret:
            break
        
        # Face detection
        detections = face_detector.detect(frame)
        
        if detections and frame_count % 10 == 0:
            # Get primary face
            face = max(detections, key=lambda d: d['w'] * d['h'])
            
            # Gaze estimation
            gaze = gaze_estimator.estimate_gaze(frame)
            
            # Emotion recognition on face region
            from modules.face_detection import FaceAlignmentUtility
            face_img = FaceAlignmentUtility.align_face(frame, face)
            emotion = emotion_recognizer.detect_emotion(face_img)
            
            print(f"\nFrame {frame_count}:")
            print(f"  Gaze: {gaze['gaze_direction']}")
            print(f"  Looking at camera: {gaze['looking_at_camera']}")
            print(f"  Emotion: {emotion['emotion']} ({emotion['confidence']:.2f})")
        
        frame_count += 1
    
    cap.release()
    
    # Cleanup
    face_detector.release()
    gaze_estimator.release()


def example_audio_analysis():
    """Example 4: Audio analysis"""
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Audio Analysis")
    print("=" * 60)
    
    from modules.audio_processing import AudioProcessor, AudioFrameSynchronizer
    
    processor = AudioProcessor(sample_rate=16000)
    
    # Load audio from video
    print("\nExtracting audio...")
    audio = processor.extract_audio_from_video("path/to/video.mp4")
    
    if audio is not None:
        # Detect name calls
        print("Detecting name calls...")
        call_times = processor.detect_name_call_onsets(audio)
        
        print(f"Name called at: {call_times}")
        
        # Convert to frame numbers (30 fps)
        syncer = AudioFrameSynchronizer(video_fps=30)
        frame_numbers = syncer.sync_audio_events_to_frames(call_times, 100)
        
        print(f"Corresponding frames: {frame_numbers}")


def example_create_visualizations():
    """Example 5: Create visualizations from results"""
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Create Visualizations")
    print("=" * 60)
    
    # Load previous results
    results_file = "outputs/analysis_results.json"
    
    if Path(results_file).exists():
        import json
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        # Create score breakdown visualization
        print("\nCreating score breakdown...")
        BehavioralVisualization.plot_attention_score_breakdown(
            results,
            results['attention_score'],
            "outputs/score_breakdown.png"
        )
        
        # Create emotion distribution visualization
        if results.get('emotion_distribution'):
            print("Creating emotion distribution...")
            BehavioralVisualization.plot_emotion_distribution(
                results['emotion_distribution'],
                "outputs/emotion_dist.png"
            )
        
        print("Visualizations created!")
    else:
        print(f"Results file not found: {results_file}")


def example_batch_processing():
    """Example 6: Process multiple videos"""
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Batch Processing")
    print("=" * 60)
    
    from pathlib import Path
    
    # Find all videos in a directory
    video_dir = Path("data/videos")
    
    if video_dir.exists():
        video_files = list(video_dir.glob("*.mp4")) + \
                     list(video_dir.glob("*.avi"))
        
        print(f"Found {len(video_files)} videos")
        
        pipeline = AutismScreeningPipeline()
        results_summary = {}
        
        for i, video_path in enumerate(video_files):
            print(f"\n[{i+1}/{len(video_files)}] Processing: {video_path.name}")
            
            try:
                results = pipeline.analyze_video(
                    str(video_path),
                    child_name=video_path.stem,
                    output_dir=f"outputs/{video_path.stem}"
                )
                
                results_summary[video_path.name] = {
                    'attention_score': results['attention_score'],
                    'response_interpretation': results['response_interpretation']
                }
            except Exception as e:
                print(f"  ❌ Error: {e}")
        
        pipeline.release()
        
        # Save summary
        with open("outputs/batch_results.json", 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print("\nBatch processing complete!")
    else:
        print(f"Video directory not found: {video_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Autism Screening System Examples")
    parser.add_argument(
        "--example",
        type=int,
        choices=[1, 2, 3, 4, 5, 6],
        default=1,
        help="Which example to run (1-6)"
    )
    
    args = parser.parse_args()
    
    examples = {
        1: example_basic_usage,
        2: example_custom_config,
        3: example_individual_modules,
        4: example_audio_analysis,
        5: example_create_visualizations,
        6: example_batch_processing
    }
    
    print("\n🧠 AUTISM SCREENING SYSTEM - EXAMPLES 🧠\n")
    
    try:
        examples[args.example]()
        print("\n✅ Example completed successfully!\n")
    except Exception as e:
        print(f"\n❌ Error: {e}\n")
        import traceback
        traceback.print_exc()
