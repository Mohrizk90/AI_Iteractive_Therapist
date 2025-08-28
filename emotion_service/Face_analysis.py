import cv2
import numpy as np
import mediapipe as mp
from deepface import DeepFace
from datetime import datetime
from collections import deque, defaultdict
from scipy.spatial import distance
import json
from typing import Dict, List, Tuple, Optional, Any

class FaceAnalysisModule:
    def __init__(self, 
                 smoothing_window: int = 5,
                 ear_threshold: float = 0.21,
                 fps_target: int = 10,
                 head_nod_threshold: float = 0.03):
        """
        Initialize the Face Analysis Module.
        
        Args:
            smoothing_window: Number of frames for temporal smoothing
            ear_threshold: Eye Aspect Ratio threshold for drowsiness detection
            fps_target: Target frames per second for analysis
            head_nod_threshold: Threshold for head nod detection
        """
        # Constants
        self.EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        self.EAR_THRESHOLD = ear_threshold
        self.SMOOTHING_WINDOW = smoothing_window
        self.FPS_TARGET = fps_target
        self.HEAD_NOD_THRESHOLD = head_nod_threshold
        
        # MediaPipe Face Mesh initialization
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Buffers for temporal smoothing
        self.emotion_buffer = deque(maxlen=self.SMOOTHING_WINDOW)
        self.ear_buffer = deque(maxlen=30)  # 3 seconds at 10 FPS
        self.head_position_buffer = deque(maxlen=30)
        
        # Detection state
        self.eyes_closed_counter = 0
        self.head_nod_counter = 0
        self.last_nose_y = None
        
        # Session tracking
        self.session_metrics = {
            'session_start': None,
            'frame_count': 0,
            'emotions_detected': defaultdict(int),
            'avg_engagement': 0.0,
            'drowsiness_events': [],
            'analysis_history': []
        }
    
    def reset_session(self):
        """Reset session metrics and buffers for a new analysis session."""
        self.emotion_buffer.clear()
        self.ear_buffer.clear()
        self.head_position_buffer.clear()
        self.eyes_closed_counter = 0
        self.head_nod_counter = 0
        self.last_nose_y = None
        
        self.session_metrics = {
            'session_start': datetime.now(),
            'frame_count': 0,
            'emotions_detected': defaultdict(int),
            'avg_engagement': 0.0,
            'drowsiness_events': [],
            'analysis_history': []
        }
    
    def calculate_ear(self, landmarks, indices: List[int]) -> float:
        """
        Calculate Eye Aspect Ratio for blink detection.
        
        Args:
            landmarks: MediaPipe face landmarks
            indices: List of landmark indices for eye points
            
        Returns:
            float: Eye Aspect Ratio value
        """
        def get_landmark_coords(idx):
            return np.array([landmarks.landmark[idx].x, landmarks.landmark[idx].y])
        
        eye_points = [get_landmark_coords(i) for i in indices]
        
        # Calculate EAR using the standard formula
        A = distance.euclidean(eye_points[1], eye_points[5])
        B = distance.euclidean(eye_points[2], eye_points[4])
        C = distance.euclidean(eye_points[0], eye_points[3])
        
        ear = (A + B) / (2.0 * C) if C != 0 else 0
        return ear
    
    def detect_head_nod(self, landmarks) -> bool:
        """
        Detect head nodding through vertical nose tip displacement.
        
        Args:
            landmarks: MediaPipe face landmarks
            
        Returns:
            bool: True if head nod detected
        """
        nose_tip = landmarks.landmark[1]  # Nose tip landmark
        current_y = nose_tip.y
        
        if self.last_nose_y is not None:
            displacement = abs(current_y - self.last_nose_y)
            if displacement > self.HEAD_NOD_THRESHOLD:
                self.head_nod_counter += 1
                return True
        
        self.last_nose_y = current_y
        return False
    
    def enhance_image(self, image: np.ndarray, enhancement_factor: float = 1.2) -> np.ndarray:
        """
        Enhance image for better face detection in poor lighting conditions.
        
        Args:
            image: Input BGR image
            enhancement_factor: Enhancement multiplier
            
        Returns:
            np.ndarray: Enhanced image
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge and convert back
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Adjust brightness and contrast
        enhanced = cv2.convertScaleAbs(enhanced, alpha=enhancement_factor, beta=10)
        
        return enhanced
    
    def detect_emotion_deepface(self, face_roi: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """
        Detect emotion using DeepFace with temporal smoothing.
        
        Args:
            face_roi: Face region of interest image
            
        Returns:
            Tuple containing (dominant_emotion, confidence, all_emotion_scores)
        """
        try:
            # DeepFace analysis
            result = DeepFace.analyze(
                face_roi,
                actions=['emotion'],
                enforce_detection=False,
                silent=True
            )
            
            # Handle list results
            if isinstance(result, list):
                result = result[0]
            
            emotions = result['emotion']
            dominant_emotion = result['dominant_emotion']
            confidence = emotions[dominant_emotion] / 100.0
            
            # Apply temporal smoothing
            self.emotion_buffer.append({
                'emotion': dominant_emotion,
                'confidence': confidence,
                'all_emotions': emotions
            })
            
            # Calculate smoothed results
            if len(self.emotion_buffer) > 0:
                weights = np.linspace(0.5, 1.0, len(self.emotion_buffer))
                weighted_emotions = defaultdict(float)
                
                for i, entry in enumerate(self.emotion_buffer):
                    for emotion, score in entry['all_emotions'].items():
                        weighted_emotions[emotion] += score * weights[i]
                
                # Normalize
                total_weight = sum(weights) * 100
                for emotion in weighted_emotions:
                    weighted_emotions[emotion] /= total_weight
                
                # Get dominant after smoothing
                dominant = max(weighted_emotions.items(), key=lambda x: x[1])
                return dominant[0], dominant[1], dict(weighted_emotions)
            
            return dominant_emotion, confidence, emotions
            
        except Exception as e:
            return "neutral", 0.5, {"neutral": 50.0}
    
    def calculate_engagement(self, ear: float, emotion_confidence: float, head_stability: float) -> float:
        """
        Calculate engagement score from multiple factors.
        
        Args:
            ear: Eye Aspect Ratio
            emotion_confidence: Confidence of emotion detection
            head_stability: Head position stability measure
            
        Returns:
            float: Engagement score between 0 and 1
        """
        # Fixed blink score calculation
        if ear < self.EAR_THRESHOLD:  # Eyes closed or nearly closed
            blink_score = 0.1  # Very low engagement when drowsy
        elif ear > 0.35:  # Eyes wide open
            blink_score = 0.7  # Moderate engagement for very wide eyes
        else:  # Normal eye openness range
            # Map EAR from threshold to 0.35 to engagement 0.3 to 1.0
            normalized_ear = (ear - self.EAR_THRESHOLD) / (0.35 - self.EAR_THRESHOLD)
            blink_score = 0.3 + (normalized_ear * 0.7)
        
        emotion_score = emotion_confidence
        stability_score = head_stability
        
        # Weighted combination
        engagement = (
            0.4 * blink_score +
            0.3 * emotion_score +
            0.3 * stability_score
        )
        
        return max(0.0, min(1.0, engagement))
    
    def analyze_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Main frame analysis function.
        
        Args:
            frame: Input BGR image frame
            
        Returns:
            Dict containing analysis results:
            - emotion: Detected emotion string
            - confidence: Emotion detection confidence (0-1)
            - all_emotions: Dictionary of all emotion scores
            - engagement: Engagement score (0-1)
            - ear: Eye Aspect Ratio
            - drowsy: Boolean indicating drowsiness
            - head_nodding: Boolean indicating head nod
            - face_detected: Boolean indicating if face was found
            - quality: Detection quality ('good', 'moderate', 'poor')
            - timestamp: Analysis timestamp
        """
        # Initialize results
        results = {
            'emotion': 'neutral',
            'confidence': 0.0,
            'all_emotions': {},
            'engagement': 0.5,
            'ear': 0.0,
            'drowsy': False,
            'head_nodding': False,
            'face_detected': False,
            'quality': 'poor',
            'timestamp': datetime.now(),
            'landmarks_detected': 0
        }
        
        # Enhance image for better detection
        enhanced_frame = self.enhance_image(frame)
        rgb_frame = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB)
        
        # Face detection with MediaPipe
        face_results = self.face_mesh.process(rgb_frame)
        
        if face_results.multi_face_landmarks:
            results['face_detected'] = True
            landmarks = face_results.multi_face_landmarks[0]
            results['landmarks_detected'] = len(landmarks.landmark)
            
            # Extract face ROI for emotion detection
            h, w = frame.shape[:2]
            x_coords = [int(l.x * w) for l in landmarks.landmark]
            y_coords = [int(l.y * h) for l in landmarks.landmark]
            
            # Add padding to face region
            padding = 20
            x_min = max(0, min(x_coords) - padding)
            x_max = min(w, max(x_coords) + padding)
            y_min = max(0, min(y_coords) - padding)
            y_max = min(h, max(y_coords) + padding)
            
            if x_max - x_min > 50 and y_max - y_min > 50:
                face_roi = frame[y_min:y_max, x_min:x_max]
                
                # Emotion detection
                emotion, confidence, all_emotions = self.detect_emotion_deepface(face_roi)
                results['emotion'] = emotion
                results['confidence'] = confidence
                results['all_emotions'] = all_emotions
                
                # Eye analysis
                left_eye_indices = [33, 160, 158, 133, 153, 144]
                right_eye_indices = [362, 385, 387, 263, 373, 380]
                
                left_ear = self.calculate_ear(landmarks, left_eye_indices)
                right_ear = self.calculate_ear(landmarks, right_eye_indices)
                ear = (left_ear + right_ear) / 2.0
                results['ear'] = ear
                
                # Drowsiness detection
                if ear < self.EAR_THRESHOLD:
                    self.eyes_closed_counter += 1
                    if self.eyes_closed_counter >= 30:  # 3 seconds at 10 FPS
                        results['drowsy'] = True
                else:
                    self.eyes_closed_counter = 0
                
                # Head nod detection
                if self.detect_head_nod(landmarks):
                    results['head_nodding'] = True
                
                # Head stability calculation
                nose_tip = landmarks.landmark[1]
                self.head_position_buffer.append((nose_tip.x, nose_tip.y))
                
                head_stability = 1.0
                if len(self.head_position_buffer) > 5:
                    positions = np.array(self.head_position_buffer)
                    variance = np.var(positions, axis=0).sum()
                    head_stability = 1.0 / (1.0 + variance * 100)
                
                # Engagement calculation
                results['engagement'] = self.calculate_engagement(ear, confidence, head_stability)
                
                # Quality assessment
                if confidence > 0.6:
                    results['quality'] = 'good'
                elif confidence > 0.3:
                    results['quality'] = 'moderate'
                else:
                    results['quality'] = 'poor'
        
        # Update session metrics
        self._update_session_metrics(results)
        
        return results
    
    def _update_session_metrics(self, results: Dict[str, Any]):
        """Update internal session metrics."""
        if self.session_metrics['session_start'] is None:
            self.session_metrics['session_start'] = datetime.now()
        
        self.session_metrics['frame_count'] += 1
        self.session_metrics['emotions_detected'][results['emotion']] += 1
        
        if results['drowsy']:
            self.session_metrics['drowsiness_events'].append(results['timestamp'])
        
        # Update running average engagement
        if self.session_metrics['frame_count'] == 1:
            self.session_metrics['avg_engagement'] = results['engagement']
        else:
            # Running average
            prev_avg = self.session_metrics['avg_engagement']
            count = self.session_metrics['frame_count']
            self.session_metrics['avg_engagement'] = (prev_avg * (count - 1) + results['engagement']) / count
        
        # Store recent history (last 100 frames)
        self.session_metrics['analysis_history'].append({
            'timestamp': results['timestamp'],
            'emotion': results['emotion'],
            'engagement': results['engagement'],
            'quality': results['quality']
        })
        
        if len(self.session_metrics['analysis_history']) > 100:
            self.session_metrics['analysis_history'] = self.session_metrics['analysis_history'][-100:]
    
    def get_session_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive session summary.
        
        Returns:
            Dict containing session analytics and metrics
        """
        if self.session_metrics['session_start'] is None:
            return {'error': 'No session data available'}
        
        duration = datetime.now() - self.session_metrics['session_start']
        
        # Calculate emotion percentages
        total_detections = sum(self.session_metrics['emotions_detected'].values())
        emotion_percentages = {}
        if total_detections > 0:
            for emotion, count in self.session_metrics['emotions_detected'].items():
                emotion_percentages[emotion] = (count / total_detections) * 100
        
        # Dominant emotion
        dominant_emotion = max(self.session_metrics['emotions_detected'].items(), 
                             key=lambda x: x[1])[0] if total_detections > 0 else 'neutral'
        
        return {
            'session_duration_seconds': duration.total_seconds(),
            'frames_analyzed': self.session_metrics['frame_count'],
            'fps_average': self.session_metrics['frame_count'] / duration.total_seconds() if duration.total_seconds() > 0 else 0,
            'dominant_emotion': dominant_emotion,
            'emotion_distribution': emotion_percentages,
            'average_engagement': self.session_metrics['avg_engagement'],
            'drowsiness_events_count': len(self.session_metrics['drowsiness_events']),
            'session_start': self.session_metrics['session_start'].isoformat(),
            'analysis_complete': True
        }
    
    def export_session_data(self, filepath: str = None) -> str:
        """
        Export session data as JSON.
        
        Args:
            filepath: Optional filepath to save JSON data
            
        Returns:
            str: JSON string of session data
        """
        session_data = {
            'module_info': {
                'name': 'Face Analysis Module',
                'version': '1.0.0',
                'analysis_type': 'emotion_recognition_engagement_detection'
            },
            'session_summary': self.get_session_summary(),
            'detailed_history': [
                {
                    'timestamp': entry['timestamp'].isoformat(),
                    'emotion': entry['emotion'],
                    'engagement': round(entry['engagement'], 3),
                    'quality': entry['quality']
                }
                for entry in self.session_metrics['analysis_history']
            ]
        }
        
        json_string = json.dumps(session_data, indent=2, default=str)
        
        if filepath:
            with open(filepath, 'w') as f:
                f.write(json_string)
        
        return json_string
    
    def cleanup(self):
        """Clean up resources."""
        if hasattr(self, 'face_mesh'):
            self.face_mesh.close()

# Example usage and integration functions
class FaceAnalysisIntegration:
    """Helper class for easy integration with other applications."""
    
    def __init__(self):
        self.analyzer = FaceAnalysisModule()
        self.camera = None
    
    def start_camera_analysis(self, camera_index: int = 0):
        """Start real-time camera analysis."""
        self.camera = cv2.VideoCapture(camera_index)
        if not self.camera.isOpened():
            raise RuntimeError("Could not open camera")
        
        self.analyzer.reset_session()
        return True
    
    def analyze_camera_frame(self) -> Optional[Dict[str, Any]]:
        """Capture and analyze a single frame from camera."""
        if not self.camera or not self.camera.isOpened():
            return None
        
        ret, frame = self.camera.read()
        if not ret:
            return None
        
        return self.analyzer.analyze_frame(frame)
    
    def analyze_image_file(self, image_path: str) -> Dict[str, Any]:
        """Analyze a single image file."""
        frame = cv2.imread(image_path)
        if frame is None:
            return {'error': f'Could not load image: {image_path}'}
        
        return self.analyzer.analyze_frame(frame)
    
    def stop_analysis(self):
        """Stop analysis and cleanup."""
        if self.camera:
            self.camera.release()
            self.camera = None
        
        return self.analyzer.get_session_summary()
    
    def get_realtime_data(self) -> Dict[str, Any]:
        """Get current analysis data in a format suitable for APIs/webhooks."""
        result = self.analyze_camera_frame()
        if result is None:
            return {'error': 'No frame available'}
        
        return {
            'timestamp': result['timestamp'].isoformat(),
            'emotion': {
                'primary': result['emotion'],
                'confidence': round(result['confidence'], 3),
                'all_scores': {k: round(v/100, 3) for k, v in result['all_emotions'].items()}
            },
            'engagement': {
                'score': round(result['engagement'], 3),
                'level': 'high' if result['engagement'] > 0.7 else 'medium' if result['engagement'] > 0.4 else 'low'
            },
            'behavioral_indicators': {
                'drowsy': result['drowsy'],
                'head_nodding': result['head_nodding'],
                'eye_aspect_ratio': round(result['ear'], 3)
            },
            'detection_quality': result['quality'],
            'face_detected': result['face_detected']
        }

def main():
    """Example usage of the Face Analysis Module."""
    print("Face Analysis Module - Example Usage")
    
    # Initialize the integration helper
    integration = FaceAnalysisIntegration()
    
    try:
        # Start camera analysis
        integration.start_camera_analysis(0)
        print("Camera analysis started. Press 'q' to quit.")
        
        frame_count = 0
        while True:
            # Get real-time analysis data
            data = integration.get_realtime_data()
            
            if 'error' not in data:
                frame_count += 1
                print(f"Frame {frame_count}: Emotion={data['emotion']['primary']} "
                      f"({data['emotion']['confidence']:.2f}), "
                      f"Engagement={data['engagement']['score']:.2f}")
            
            # Simple exit condition (in real applications, use proper event handling)
            if frame_count > 100:  # Analyze 100 frames then exit
                break
        
        # Get session summary
        summary = integration.stop_analysis()
        print("\nSession Summary:")
        print(f"Duration: {summary['session_duration_seconds']:.1f} seconds")
        print(f"Frames analyzed: {summary['frames_analyzed']}")
        print(f"Dominant emotion: {summary['dominant_emotion']}")
        print(f"Average engagement: {summary['average_engagement']:.2f}")
        
    except KeyboardInterrupt:
        print("\nAnalysis stopped by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        integration.stop_analysis()

if __name__ == "__main__":
    main()