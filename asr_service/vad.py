"""
Optimized Voice Activity Detection (VAD) module using webrtcvad.
Optimized for low latency and high performance.
"""

import webrtcvad
import numpy as np
from typing import List, Tuple, Generator
import logging

logger = logging.getLogger(__name__)

class VADProcessor:
    """Optimized Voice Activity Detection processor for streaming audio."""
    
    def __init__(self, sample_rate: int = 16000, frame_duration_ms: int = 20, aggressiveness: int = 1):
        """
        Initialize optimized VAD processor.
        
        Args:
            sample_rate: Audio sample rate in Hz
            frame_duration_ms: Frame duration in milliseconds
            aggressiveness: VAD aggressiveness (0-3, higher = more aggressive)
        """
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.aggressiveness = aggressiveness
        
        # Calculate frame size in samples
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        
        # Initialize webrtcvad
        try:
            self.vad = webrtcvad.Vad(aggressiveness)
        except Exception as e:
            logger.error(f"Failed to initialize webrtcvad: {e}")
            raise
        
        # Optimized VAD state tracking
        self.silence_frames = 0
        self.speech_frames = 0
        self.is_speech = False
        
        # Optimized thresholds for faster response
        self.silence_threshold = int(200 / frame_duration_ms)  # Reduced from 300ms to 200ms
        self.speech_threshold = 1  # Reduced from 2 to 1 for faster start
        
    def process_frame(self, frame: bytes) -> bool:
        """
        Process a single audio frame and determine if it contains speech.
        Optimized for speed and reduced memory allocations.
        
        Args:
            frame: PCM audio frame as bytes
            
        Returns:
            True if frame contains speech, False otherwise
        """
        try:
            is_speech = self.vad.is_speech(frame, self.sample_rate)
            
            if is_speech:
                self.speech_frames += 1
                self.silence_frames = 0
                if not self.is_speech and self.speech_frames >= self.speech_threshold:
                    self.is_speech = True
            else:
                self.silence_frames += 1
                if self.is_speech and self.silence_frames >= self.silence_threshold:
                    self.is_speech = False
                    self.speech_frames = 0
                    
            return self.is_speech
            
        except Exception:
            return False
    
    def should_send_final(self) -> bool:
        """
        Check if we should send final transcription based on silence duration.
        
        Returns:
            True if final transcription should be sent
        """
        return self.is_speech and self.silence_frames >= self.silence_threshold
    
    def reset_state(self):
        """Reset VAD state for new utterance."""
        self.silence_frames = 0
        self.speech_frames = 0
        self.is_speech = False
    
    def get_frame_size(self) -> int:
        """Get the frame size in samples."""
        return self.frame_size
    
    def get_frame_duration_ms(self) -> int:
        """Get the frame duration in milliseconds."""
        return self.frame_duration_ms 