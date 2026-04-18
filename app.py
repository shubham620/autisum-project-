"""
Streamlit Web Interface for Autism Screening System

User-friendly web application for video upload and analysis
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import tempfile
import json
from datetime import datetime

from main import AutismScreeningPipeline
from utils.visualization import BehavioralVisualization


# Page configuration
st.set_page_config(
    page_title="Autism Screening System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main Streamlit application"""
    
    # Header
    st.title("🧠 AI-Based Early Autism Screening System")
    st.markdown("### Multi-Modal Behavioral Response Analysis from Video")
    
    # Medical disclaimer
    st.warning("""
    ⚠️ **IMPORTANT DISCLAIMER**
    
    This system is **NOT** a medical diagnostic tool. It is an assistive screening 
    system designed to analyze behavioral responses from video.
    
    Diagnosis must be made by qualified healthcare professionals based on 
    comprehensive clinical assessment.
    """)
    
    # Sidebar
    with st.sidebar:
        st.header("📋 Configuration")
        
        # Child information
        child_name = st.text_input("Child's Name", value="Child", 
                                  help="Enter the child's name for the report")
        
        # Analysis parameters
        with st.expander("Advanced Settings", expanded=False):
            gaze_weight = st.slider("Gaze Weight", 0.0, 1.0, 0.25, step=0.05,
                                   help="Weight for gaze responsiveness component")
            head_weight = st.slider("Head Movement Weight", 0.0, 1.0, 0.25, step=0.05)
            emotion_weight = st.slider("Emotion Weight", 0.0, 1.0, 0.20, step=0.05)
            response_weight = st.slider("Response Time Weight", 0.0, 1.0, 0.30, step=0.05)
        
        st.divider()
        
        # Information
        st.markdown("**About This System**")
        st.info("""
        This system analyzes:
        - **Gaze**: Eye contact and visual attention
        - **Head Movement**: Response through head turning
        - **Emotion**: Facial expression changes
        - **Response Time**: Latency to stimulus
        
        All metrics are combined into a comprehensive 
        behavioral response score.
        """)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📹 Analysis", "📊 Results", "📈 Visualizations", "❓ Information"])
    
    with tab1:
        st.header("Video Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Upload Video")
            uploaded_file = st.file_uploader(
                "Choose a video file (MP4, AVI)",
                type=["mp4", "avi", "mov", "mkv"],
                help="Video should show child's face clearly"
            )
        
        with col2:
            st.subheader("Video Info")
            if uploaded_file:
                st.write(f"📁 **File**: {uploaded_file.name}")
                st.write(f"📊 **Size**: {uploaded_file.size / 1024 / 1024:.2f} MB")
        
        # Analysis button
        if uploaded_file:
            if st.button("🚀 Start Analysis", key="analyze_btn", use_container_width=True):
                
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    temp_video_path = tmp_file.name
                
                # Create output directory
                output_dir = "outputs"
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    # Initialize pipeline
                    status_text.write("🔄 Initializing analysis pipeline...")
                    pipeline = AutismScreeningPipeline()
                    
                    progress_bar.progress(10)
                    
                    # Run analysis
                    status_text.write("🎥 Processing video frames...")
                    results = pipeline.analyze_video(
                        temp_video_path, 
                        child_name=child_name,
                        output_dir=output_dir
                    )
                    
                    progress_bar.progress(100)
                    status_text.write("✅ Analysis complete!")
                    
                    pipeline.release()
                    
                    # Store results in session
                    st.session_state.results = results
                    st.session_state.output_dir = output_dir
                    
                    # Success message
                    st.success("Analysis completed successfully!", icon="✅")
                    
                    # Summary metrics
                    st.subheader("Quick Summary")
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Attention Score", 
                                f"{results['attention_score']:.1f}/100")
                    
                    with col2:
                        st.metric("Response", 
                                f"{results['response_interpretation']}")
                    
                    with col3:
                        st.metric("Gaze Response", 
                                f"{results['gaze_response']}")
                    
                    with col4:
                        st.metric("Head Turn Detected", 
                                f"{'Yes' if results['head_turn_detected'] else 'No'}")
                    
                except Exception as e:
                    st.error(f"❌ Analysis failed: {str(e)}")
                    import traceback
                    st.error(traceback.format_exc())
    
    with tab2:
        st.header("Detailed Results")
        
        if 'results' in st.session_state:
            results = st.session_state.results
            
            # Display results in organized sections
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Behavioral Metrics")
                
                metrics_data = {
                    "Gaze Response": results.get('gaze_response', 'N/A'),
                    "Head Turn Detected": results.get('head_turn_detected', False),
                    "Emotion Change": results.get('emotion_change', False),
                    "Emotion Type": results.get('emotion_type', 'N/A'),
                    "Response Time (s)": results.get('response_time', 'N/A'),
                    "Gaze Percentage": f"{results.get('gaze_percentage', 0):.1f}%"
                }
                
                for metric, value in metrics_data.items():
                    st.write(f"**{metric}**: {value}")
            
            with col2:
                st.subheader("🎯 Component Scores")
                
                scores_data = {
                    "Gaze Score": results.get('gaze_score', 0),
                    "Head Movement Score": results.get('head_movement_score', 0),
                    "Emotion Score": results.get('emotion_score', 0),
                    "Response Time Score": results.get('response_time_score', 0)
                }
                
                for score_name, score_value in scores_data.items():
                    st.write(f"**{score_name}**: {score_value:.2f}/1.0")
                    st.progress(score_value, text=f"{score_value*100:.0f}%")
            
            # Head movement details
            st.subheader("📐 Head Movement Analysis")
            head_stats = results.get('head_yaw_stats', {})
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Mean Yaw", f"{head_stats.get('mean', 0):.1f}°")
            col2.metric("Yaw Std Dev", f"{head_stats.get('std', 0):.1f}°")
            col3.metric("Max Yaw", f"{head_stats.get('max', 0):.1f}°")
            
            # Emotion distribution
            if results.get('emotion_distribution'):
                st.subheader("😊 Emotion Distribution")
                
                emotion_dist = results['emotion_distribution']
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    # Create simple visualization
                    emotions_list = list(emotion_dist.keys())
                    counts_list = list(emotion_dist.values())
                    
                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.barh(emotions_list, counts_list)
                    ax.set_xlabel('Frame Count')
                    st.pyplot(fig)
                
                with col2:
                    for emotion, count in emotion_dist.items():
                        st.write(f"**{emotion.capitalize()}**: {count} frames")
            
            # Download report
            st.subheader("📥 Download Report")
            
            output_dir = st.session_state.get('output_dir', 'outputs')
            
            # Read text report
            report_path = Path(output_dir) / "analysis_report.txt"
            if report_path.exists():
                with open(report_path, 'r') as f:
                    report_text = f.read()
                
                st.download_button(
                    label="📄 Download Text Report",
                    data=report_text,
                    file_name=f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            
            # Read JSON results
            json_path = Path(output_dir) / "analysis_results.json"
            if json_path.exists():
                with open(json_path, 'r') as f:
                    json_data = json.load(f)
                
                st.download_button(
                    label="📊 Download JSON Results",
                    data=json.dumps(json_data, indent=2),
                    file_name=f"analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                )
        
        else:
            st.info("Run an analysis first to see results here.")
    
    with tab3:
        st.header("Visualizations")
        
        if 'results' in st.session_state and 'output_dir' in st.session_state:
            results = st.session_state.results
            output_dir = st.session_state.output_dir
            
            # Score breakdown visualization
            st.subheader("Score Breakdown")
            
            import matplotlib.pyplot as plt
            
            components = {
                'Gaze': results.get('gaze_score', 0),
                'Head Mov.': results.get('head_movement_score', 0),
                'Emotion': results.get('emotion_score', 0),
                'Response Time': results.get('response_time_score', 0)
            }
            
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(components.keys(), components.values(), 
                  color=['#2ecc71', '#3498db', '#e74c3c', '#f39c12'], alpha=0.7)
            ax.set_ylabel('Score (0-1)')
            ax.set_title('Behavioral Component Scores')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3, axis='y')
            st.pyplot(fig)
            
            # Attention gauge
            st.subheader("Overall Attention Score")
            
            score = results.get('attention_score', 0)
            interpretation = results.get('response_interpretation', 'UNKNOWN')
            
            # Create gauge
            fig, ax = plt.subplots(figsize=(8, 4), subplot_kw=dict(projection='polar'))
            
            theta = np.linspace(0, np.pi, 100)
            score_angle = (score / 100) * np.pi
            
            ax.plot(theta, np.ones_like(theta), 'k-', linewidth=2)
            ax.fill_between(np.linspace(0, np.pi/3, 50), 0, 1, alpha=0.2, color='red')
            ax.fill_between(np.linspace(np.pi/3, 2*np.pi/3, 50), 0, 1, alpha=0.2, color='yellow')
            ax.fill_between(np.linspace(2*np.pi/3, np.pi, 50), 0, 1, alpha=0.2, color='green')
            
            ax.arrow(0, 0, score_angle, 1, head_width=0.1, head_length=0.1, 
                    fc='black', ec='black', linewidth=3)
            
            ax.set_theta_offset(0)
            ax.set_theta_direction(-1)
            ax.set_xticks([0, np.pi/3, 2*np.pi/3, np.pi])
            ax.set_xticklabels(['0', '33', '67', '100'])
            ax.set_title(f'Attention Score: {score:.1f}/100\n{interpretation}', 
                        fontsize=14, fontweight='bold', pad=20)
            ax.set_ylim(0, 1.2)
            ax.grid(True)
            
            st.pyplot(fig)
            
            # Video preview
            st.subheader("Annotated Video")
            
            video_path = Path(output_dir) / "annotated_video.mp4"
            if video_path.exists():
                # Check file size
                file_size_mb = video_path.stat().st_size / (1024 * 1024)
                
                if file_size_mb < 0.1:
                    st.warning(f"⚠️ Video file is very small ({file_size_mb:.2f} MB). The annotation process may have failed.")
                    st.info("Please check the logs for more details about the annotation process.")
                else:
                    try:
                        with open(video_path, 'rb') as video_file:
                            st.video(video_file)
                        st.success(f"✅ Video loaded successfully ({file_size_mb:.2f} MB)")
                    except Exception as e:
                        st.error(f"Failed to display video: {str(e)}")
            else:
                st.error("❌ Annotated video not found in outputs directory")
        
        else:
            st.info("Run an analysis first to see visualizations here.")
    
    with tab4:
        st.header("System Information")
        
        st.subheader("How It Works")
        st.markdown("""
        This system analyzes behavioral responses to auditory stimuli (name calling) 
        through multi-modal analysis:
        
        **1. Face Detection & Tracking**
        - Uses MediaPipe for robust face detection
        - Tracks faces across frames
        
        **2. Gaze Estimation**
        - Analyzes eye position and iris center
        - Determines if child is looking at camera
        
        **3. Head Pose Estimation**
        - Extracts rotation angles (yaw, pitch, roll)
        - Detects head turning behavior
        
        **4. Emotion Recognition**
        - Classifies facial expressions
        - Tracks emotion changes over time
        
        **5. Audio Analysis**
        - Detects when name is called
        - Synchronizes with video frames
        
        **6. Response Detection**
        - Calculates latency to reaction
        - Analyzes behavioral components
        
        **7. Scoring**
        - Combines all metrics into attention score
        - Provides interpretation (Low/Moderate/High)
        """)
        
        st.subheader("Dataset Recommendations")
        st.markdown("""
        For improved emotion detection, train on:
        - **FER2013**: 7 emotion categories, 35K images
        - **AffectNet**: 1.3M faces with annotations
        - **CelebA-HQ**: High-resolution face images
        
        For autism research datasets:
        - **ADOS-2**: Diagnostic schedule recordings
        - **LEAP**: Longitudinal dataset
        - **MovieLens**: Behavioral response data
        """)
        
        st.subheader("Limitations & Biases")
        st.warning("""
        - **Lighting**: Poor lighting reduces accuracy
        - **Face Angle**: Extreme angles may fail detection
        - **Multiple Faces**: System tracks primary face only
        - **Demographics**: Model may have demographic bias
        - **Culture**: Expression recognition may vary by culture
        - **Medical**: This is NOT a diagnostic tool
        """)


if __name__ == "__main__":
    main()
