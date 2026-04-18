"""
Visualization Module

Creates comprehensive visualizations for analysis results
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class BehavioralVisualization:
    """
    Create visualizations of behavioral analysis
    """
    
    @staticmethod
    def plot_response_timeline(
        frame_results: List[Dict],
        name_call_frames: List[int],
        output_path: Optional[str] = None,
        figsize: Tuple = (14, 8)
    ) -> None:
        """
        Plot timeline of behavioral responses
        
        Args:
            frame_results: List of frame analysis results
            name_call_frames: Frames where name was called
            output_path: Optional save path
            figsize: Figure size
        """
        if not frame_results:
            logger.warning("No frame results to plot")
            return
        
        fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)
        
        # Extract timeseries
        frames = [f['frame'] for f in frame_results]
        timestamps = [f['timestamp'] for f in frame_results]
        
        gaze = [f['gaze']['looking_at_camera'] if f.get('has_face') and f.get('gaze') else 0.5 
               for f in frame_results]
        yaw = [f['head_pose']['yaw'] if f.get('has_face') and f.get('head_pose') else 0 
              for f in frame_results]
        emotion_conf = [f['emotion']['confidence'] if f.get('has_face') and f.get('emotion') else 0
                       for f in frame_results]
        
        # Plot 1: Gaze over time
        axes[0].plot(timestamps, gaze, linewidth=2, label='Looking at Camera', color='green')
        axes[0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        axes[0].set_ylabel('Gaze\n(1=At Camera)')
        axes[0].set_ylim(0, 1)
        axes[0].legend(loc='upper right')
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Head Yaw over time
        axes[1].plot(timestamps, yaw, linewidth=2, label='Head Yaw', color='blue')
        axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        axes[1].axhline(y=25, color='red', linestyle=':', alpha=0.5, label='Turn Threshold')
        axes[1].axhline(y=-25, color='red', linestyle=':', alpha=0.5)
        axes[1].set_ylabel('Yaw (degrees)')
        axes[1].legend(loc='upper right')
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Emotion confidence
        axes[2].bar(timestamps, emotion_conf, width=np.diff(timestamps).mean(), 
                   label='Emotion Confidence', color='purple', alpha=0.7)
        axes[2].set_ylabel('Emotion\nConfidence')
        axes[2].set_ylim(0, 1)
        axes[2].legend(loc='upper right')
        axes[2].grid(True, alpha=0.3)
        
        # Plot 4: Stimulus markers
        axes[3].scatter([], [], color='red', s=100, label='Name Called')
        axes[3].set_ylim(-0.1, 1.1)
        axes[3].set_ylabel('Stimulus')
        axes[3].set_xlabel('Time (seconds)')
        
        # Mark stimulus frames
        for call_frame in name_call_frames:
            # Get timestamp for frame
            matching_frame = next((f for f in frame_results if f['frame'] == call_frame), None)
            if matching_frame:
                axes[3].axvline(x=matching_frame['timestamp'], color='red', 
                               linestyle='--', linewidth=2, alpha=0.7)
        
        axes[3].legend(loc='upper right')
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved behavioral timeline to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_attention_score_breakdown(
        component_scores: Dict[str, float],
        overall_score: float,
        output_path: Optional[str] = None
    ) -> None:
        """
        Plot breakdown of attention score components
        
        Args:
            component_scores: Dictionary of component scores
            overall_score: Overall attention score
            output_path: Optional save path
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Get component names and scores
        components = [
            ('Gaze', component_scores.get('gaze_score', 0)),
            ('Head Movement', component_scores.get('head_movement_score', 0)),
            ('Emotion', component_scores.get('emotion_score', 0)),
            ('Response Time', component_scores.get('response_time_score', 0))
        ]
        
        names, scores = zip(*components)
        colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
        
        # Bar chart
        bars = ax1.bar(names, scores, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        ax1.set_ylabel('Score (0-1)', fontsize=12)
        ax1.set_title('Behavioral Component Scores', fontsize=14, fontweight='bold')
        ax1.set_ylim(0, 1)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{score:.2f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Gauge chart for overall score
        ax2.remove()
        ax2 = fig.add_subplot(122, projection='polar')
        
        # Create gauge
        theta = np.linspace(0, np.pi, 100)
        r = np.ones(100)
        
        ax2.plot(theta, r, 'k-', linewidth=2)
        ax2.fill_between(theta, 0, r, alpha=0.25, color='lightgray')
        
        # Color zones
        low_zone = theta[theta <= np.pi/3]
        mod_zone = theta[(theta > np.pi/3) & (theta <= 2*np.pi/3)]
        high_zone = theta[theta > 2*np.pi/3]
        
        ax2.fill_between(low_zone, 0, 1, alpha=0.3, color='red', label='Low')
        ax2.fill_between(mod_zone, 0, 1, alpha=0.3, color='yellow', label='Moderate')
        ax2.fill_between(high_zone, 0, 1, alpha=0.3, color='green', label='High')
        
        # Needle for actual score
        score_angle = (overall_score / 100) * np.pi
        ax2.arrow(0, 0, score_angle, 1, head_width=0.1, head_length=0.1, 
                 fc='black', ec='black', linewidth=3)
        
        # Labels
        ax2.set_theta_offset(0)
        ax2.set_theta_direction(-1)
        ax2.set_xticks([0, np.pi/3, 2*np.pi/3, np.pi])
        ax2.set_xticklabels(['0', '33', '67', '100'])
        ax2.set_ylim(0, 1.3)
        ax2.set_title(f'Overall Attention Score\n{overall_score:.1f}/100', 
                     fontsize=14, fontweight='bold', pad=20)
        ax2.legend(loc='upper left', bbox_to_anchor=(0.85, 1.1))
        ax2.grid(True)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved score breakdown to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_emotion_distribution(
        emotion_data: Dict[str, int],
        output_path: Optional[str] = None
    ) -> None:
        """
        Plot emotion distribution over video
        
        Args:
            emotion_data: Dictionary mapping emotions to counts
            output_path: Optional save path
        """
        if not emotion_data:
            logger.warning("No emotion data to plot")
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        emotions = list(emotion_data.keys())
        counts = list(emotion_data.values())
        
        colors = {
            'happy': '#2ecc71',
            'sad': '#3498db',
            'angry': '#e74c3c',
            'fear': '#f39c12',
            'surprise': '#9b59b6',
            'disgust': '#1abc9c',
            'neutral': '#95a5a6'
        }
        
        bar_colors = [colors.get(e, '#34495e') for e in emotions]
        
        bars = ax.bar(emotions, counts, color=bar_colors, alpha=0.7, edgecolor='black', linewidth=2)
        
        ax.set_ylabel('Number of Frames', fontsize=12)
        ax.set_xlabel('Emotion', fontsize=12)
        ax.set_title('Emotion Distribution', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(count)}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved emotion distribution to {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_response_metrics_summary(
        results: Dict,
        output_path: Optional[str] = None
    ) -> None:
        """
        Create comprehensive summary visualization
        
        Args:
            results: Complete analysis results
            output_path: Optional save path
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Title
        fig.suptitle('Autism Screening Behavioral Analysis Summary', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        # Child info
        ax_info = fig.add_subplot(gs[0, :])
        ax_info.axis('off')
        info_text = f"""
        Child: {results.get('child_name', 'Unknown')} | Analysis Date: {results.get('timestamp', 'N/A')}
        Total Frames: {results.get('total_frames_analyzed', 0)} | Duration: {results.get('metadata', {}).get('duration', 0):.1f}s
        """
        ax_info.text(0.05, 0.5, info_text, fontsize=11, verticalalignment='center',
                    family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Attention Score Gauge
        ax_gauge = fig.add_subplot(gs[1, 0])
        score = results.get('attention_score', 0)
        colors_gauge = ['#e74c3c', '#f39c12', '#2ecc71']
        interpretation = results.get('response_interpretation', 'UNKNOWN')
        
        ax_gauge.barh(['Score'], [score/100], color='steelblue', alpha=0.7)
        ax_gauge.set_xlim(0, 1)
        ax_gauge.set_title(f'Attention Score\n{score:.1f}/100\n({interpretation})', fontweight='bold')
        ax_gauge.set_xticks([0, 0.33, 0.67, 1.0])
        ax_gauge.set_xticklabels(['0', '33', '67', '100'])
        ax_gauge.grid(True, alpha=0.3, axis='x')
        
        # Component Scores
        ax_comp = fig.add_subplot(gs[1, 1:])
        components = {
            'Gaze': results.get('gaze_score', 0),
            'Head\nMovement': results.get('head_movement_score', 0),
            'Emotion': results.get('emotion_score', 0),
            'Response\nTime': results.get('response_time_score', 0)
        }
        ax_comp.bar(components.keys(), components.values(), 
                   color=['#2ecc71', '#3498db', '#e74c3c', '#f39c12'], alpha=0.7, edgecolor='black')
        ax_comp.set_ylabel('Score (0-1)')
        ax_comp.set_title('Component Scores', fontweight='bold')
        ax_comp.set_ylim(0, 1)
        ax_comp.grid(True, alpha=0.3, axis='y')
        
        # Key Metrics
        ax_metrics = fig.add_subplot(gs[2, 0])
        ax_metrics.axis('off')
        metrics_text = f"""
        GAZE RESPONSE: {results.get('gaze_response', 'N/A')}
        HEAD TURN: {results.get('head_turn_detected', False)}
        EMOTION CHANGE: {results.get('emotion_change', False)}
        RESPONSE TIME: {results.get('response_time', 'N/A')}s
        """
        ax_metrics.text(0.05, 0.95, metrics_text, fontsize=10, verticalalignment='top',
                       family='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        # Emotion Distribution
        ax_emotion = fig.add_subplot(gs[2, 1:])
        emotions_dist = results.get('emotion_distribution', {})
        if emotions_dist:
            ax_emotion.pie(emotions_dist.values(), labels=emotions_dist.keys(), autopct='%1.1f%%',
                          colors=['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c', '#95a5a6'][:len(emotions_dist)])
            ax_emotion.set_title('Emotion Distribution', fontweight='bold')
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved summary visualization to {output_path}")
        plt.close()
