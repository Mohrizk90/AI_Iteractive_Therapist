"""
Whisper backend for batch transcription using faster-whisper.
Provides high-accuracy offline transcription.
"""

import logging
from typing import Dict, Optional, Tuple
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Lightweight resampling using linear interpolation to avoid librosa/numba deps."""
    try:
        if orig_sr == target_sr or len(audio) == 0:
            return audio.astype(np.float32, copy=False)
        duration_s = len(audio) / float(orig_sr)
        new_length = max(1, int(round(duration_s * target_sr)))
        old_indices = np.arange(len(audio), dtype=np.float64)
        new_indices = np.linspace(0.0, len(audio) - 1.0, num=new_length, dtype=np.float64)
        resampled = np.interp(new_indices, old_indices, audio.astype(np.float64))
        return resampled.astype(np.float32)
    except Exception:
        # On failure, return original audio to avoid crashing
        return audio.astype(np.float32, copy=False)


class WhisperBackend:
    """Whisper backend for batch transcription."""
    
    def __init__(self, model_size: str = "small.en", device: str = "auto", compute_type: str = "auto"):
        """
        Initialize Whisper backend.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
            device: Device to use ('auto', 'cpu', 'cuda')
            compute_type: Compute type ('auto', 'float16', 'int8')
        """
        self.model_size = model_size
        self.device = self._get_device(device)
        self.compute_type = self._get_compute_type(compute_type)
        self.model = None
        
        try:
            self._load_model()
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise
    
    def _get_device(self, device: str) -> str:
        """Determine the best available device."""
        if device == "auto":
            try:
                import torch
                if torch.cuda.is_available():
                    return "cuda"
                elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    return "cpu"  # MPS not supported by faster-whisper
                else:
                    return "cpu"
            except ImportError:
                return "cpu"
        return device
    
    def _get_compute_type(self, compute_type: str) -> str:
        """Determine the best compute type for the device."""
        if compute_type == "auto":
            if self.device == "cuda":
                return "float16"
            else:
                # On CPU, int8_float32 offers better accuracy than pure int8 with modest overhead
                return "int8_float32"
        return compute_type
    
    def _load_model(self):
        """Load the Whisper model."""
        try:
            logger.info(f"Loading Whisper model: {self.model_size} on {self.device} with {self.compute_type}")
            
            self.model = WhisperModel(
                model_size_or_path=self.model_size,
                device=self.device,
                compute_type=self.compute_type
            )
            
            logger.info("Successfully loaded Whisper model")
            
        except Exception as e:
            logger.error(f"Error loading Whisper model: {e}")
            raise
    
    def load_audio(self, audio_path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
        """
        Load and preprocess audio file.
        
        Args:
            audio_path: Path to audio file
            target_sr: Target sample rate
            
        Returns:
            Tuple of (audio_array, sample_rate)
        """
        try:
            # Prefer soundfile for loading
            audio, sr = sf.read(audio_path)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            # Resample if needed
            if sr != target_sr:
                audio = _resample_audio(audio, sr, target_sr)
                sr = target_sr
            # Normalize audio (avoid amplifying near-silence)
            max_abs = float(np.max(np.abs(audio))) if len(audio) else 0.0
            if max_abs > 1e-3:
                audio = (audio / max_abs).astype(np.float32, copy=False)
            else:
                audio = audio.astype(np.float32, copy=False)
            return audio, sr
        except Exception as e:
            logger.error(f"Error loading audio file {audio_path}: {e}")
            raise
    
    def transcribe_file(self, audio_path: str, 
                        vad_filter: bool = True, 
                        beam_size: int = 5,
                        language: Optional[str] = None) -> Dict:
        """
        Transcribe an audio file.
        
        Args:
            audio_path: Path to audio file
            vad_filter: Whether to apply VAD filtering
            beam_size: Beam size for decoding
            language: Language code (auto-detect if None)
            
        Returns:
            Dictionary with transcription results
        """
        try:
            start_time = time.time()
            
            # Load audio
            audio, sr = self.load_audio(audio_path)
            duration = len(audio) / sr if sr else 0.0
            
            logger.info(f"Transcribing {audio_path} (duration: {duration:.2f}s)")
            
            # Run transcription
            segments, info = self.model.transcribe(
                audio,
                beam_size=beam_size,
                vad_filter=vad_filter,
                language=language,
                temperature=[0.0, 0.2],
                condition_on_previous_text=False,
                no_speech_threshold=0.55,
                compression_ratio_threshold=2.2,
                log_prob_threshold=-0.5,
                best_of=5,
                no_repeat_ngram_size=4,
                repetition_penalty=1.15,
                length_penalty=0.0
            )
            
            # Process results
            transcript_text = ""
            segments_list = []
            
            for segment in segments:
                segment_data = {
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip(),
                    "words": []
                }
                
                # Add word-level timing if available
                if hasattr(segment, 'words') and segment.words:
                    for word in segment.words:
                        word_data = {
                            "start": word.start,
                            "end": word.end,
                            "word": word.word,
                            "probability": word.probability
                        }
                        segment_data["words"].append(word_data)
                
                segments_list.append(segment_data)
                transcript_text += segment.text + " "
            
            # Clean up transcript
            transcript_text = transcript_text.strip()
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            result = {
                "text": transcript_text,
                "segments": segments_list,
                "duration_s": duration,
                "processing_time_s": processing_time,
                "language": info.language if hasattr(info, 'language') else None,
                "language_probability": info.language_probability if hasattr(info, 'language_probability') else None
            }
            
            logger.info(f"Transcription completed in {processing_time:.2f}s")
            return result
            
        except Exception as e:
            logger.error(f"Error transcribing file {audio_path}: {e}")
            raise
    
    def transcribe_audio_data(self, audio_data: np.ndarray, 
                              sample_rate: int = 16000,
                              vad_filter: bool = True,
                              beam_size: int = 5,
                              language: Optional[str] = None,
                              is_partial: bool = False,
                              prompt: Optional[str] = None) -> Dict:
        """
        Transcribe audio data from memory.
        
        Args:
            audio_data: Audio data as numpy array
            sample_rate: Sample rate of the audio
            vad_filter: Whether to apply VAD filtering
            beam_size: Beam size for decoding
            language: Language code (auto-detect if None)
            is_partial: If True, tune decoding for partial streaming results
            
        Returns:
            Dictionary with transcription results
        """
        try:
            start_time = time.time()
            
            # Ensure audio is mono
            if audio_data.ndim > 1:
                audio_data = audio_data.mean(axis=1)
            
            # Resample if needed
            if sample_rate != 16000:
                audio_data = _resample_audio(audio_data, sample_rate, 16000)
                sample_rate = 16000
            
            # Normalize audio (avoid amplifying near-silence)
            max_abs = float(np.max(np.abs(audio_data))) if len(audio_data) else 0.0
            if max_abs > 1e-3:
                audio_data = (audio_data / max_abs).astype(np.float32, copy=False)
            else:
                audio_data = audio_data.astype(np.float32, copy=False)
            
            duration = len(audio_data) / sample_rate if sample_rate else 0.0
            
            logger.info(f"Transcribing audio data (duration: {duration:.2f}s, partial={is_partial})")
            
            # Decoding parameters
            if is_partial:
                temperature = 0.0
                condition_on_previous_text = False
                no_speech_threshold = 0.7
                best_of = 1
                effective_beam_size = 1
                max_new_tokens = 32
                no_repeat_ngram_size = 4
                repetition_penalty = 1.22
                length_penalty = 0.0
            else:
                temperature = [0.0, 0.2]
                condition_on_previous_text = False
                no_speech_threshold = 0.55
                best_of = 1
                effective_beam_size = beam_size
                max_new_tokens = None
                no_repeat_ngram_size = 4
                repetition_penalty = 1.10
                length_penalty = 0.0
            
            # Run transcription
            segments, info = self.model.transcribe(
                audio_data,
                beam_size=effective_beam_size,
                vad_filter=vad_filter,
                language=language,
                temperature=temperature,
                condition_on_previous_text=condition_on_previous_text,
                no_speech_threshold=no_speech_threshold,
                best_of=best_of,
                compression_ratio_threshold=2.2,
                log_prob_threshold=-0.5,
                initial_prompt=prompt,
                max_new_tokens=max_new_tokens,
                no_repeat_ngram_size=no_repeat_ngram_size,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty
            )
            
            # Process results (same as transcribe_file)
            transcript_text = ""
            segments_list = []
            
            for segment in segments:
                segment_text = segment.text.strip()
                segment_text = self._clean_repetitions(segment_text)
                segment_data = {
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment_text,
                    "words": []
                }
                
                if hasattr(segment, 'words') and segment.words:
                    for word in segment.words:
                        word_data = {
                            "start": word.start,
                            "end": word.end,
                            "word": word.word,
                            "probability": word.probability
                        }
                        segment_data["words"].append(word_data)
                
                segments_list.append(segment_data)
                if segment_text:
                    transcript_text += (" " if transcript_text else "") + segment_text
            
            processing_time = time.time() - start_time
            result = {
                "text": self._clean_repetitions(transcript_text),
                "segments": segments_list,
                "duration_s": duration,
                "processing_time_s": processing_time,
                "language": info.language if hasattr(info, 'language') else None,
                "language_probability": info.language_probability if hasattr(info, 'language_probability') else None
            }
            
            logger.info(f"Transcription completed in {processing_time:.2f}s")
            return result
        except Exception as e:
            logger.error(f"Error transcribing audio data: {e}")
            raise
    
    def _clean_repetitions(self, text: str) -> str:
        """Collapse simple repeated phrases and token stutters."""
        try:
            import re
            # Remove repeated short phrases like "Okay, this is- " and trailing dashes
            text = re.sub(r"(\b[\w,'-]+(?:\s+[\w,'-]+){0,3})(?:\s*[-–—]\s*)?\s*(?:\1\b){2,}", r"\1", text, flags=re.IGNORECASE)
            # Collapse immediate token repeats up to 3+ times: "is a test" xN
            text = re.sub(r"(\b\w+(?:\s+\w+){0,4})\s*(?:,?\s*\1\b){2,}", r"\1", text, flags=re.IGNORECASE)
            # Collapse single-word stutters: "this this this" -> "this"
            text = re.sub(r"\b(\w+)(?:\s+\1){2,}\b", r"\1", text, flags=re.IGNORECASE)
            # Normalize multiple spaces
            text = re.sub(r"\s{2,}", " ", text).strip()
            return text
        except Exception:
            return text

    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        return {
            "model_size": self.model_size,
            "device": self.device,
            "compute_type": self.compute_type,
            "sample_rate": 16000
        }

# Import time at the top level
import time 