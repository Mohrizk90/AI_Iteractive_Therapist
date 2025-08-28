"""
NeMo Conformer CTC streaming ASR backend using NVIDIA NeMo models.
"""

import logging
import numpy as np
from typing import Tuple, Dict, Any
import torch

logger = logging.getLogger(__name__)

try:
    import nemo.collections.asr as nemo_asr
    from omegaconf import OmegaConf
    NEMO_AVAILABLE = True
except ImportError as e:
    logger.warning(f"NeMo not available: {e}")
    NEMO_AVAILABLE = False


class ConformerBackend:
    """NeMo Conformer-CTC streaming ASR backend."""
    
    def __init__(self, model_name: str = "stt_en_quartznet15x5", device: str = "auto"):
        """
        Initialize NeMo Conformer backend.
        
        Args:
            model_name: NeMo model name (e.g., 'stt_en_conformer_ctc_small')
            device: Device to run on ('auto', 'cpu', 'cuda')
        """
        if not NEMO_AVAILABLE:
            raise ImportError("NeMo toolkit not available. Install with: pip install nemo-toolkit")
        
        self.model_name = model_name
        self.device = self._get_device(device)
        self.sample_rate = 16000
        self.model = None
        self.processor = None
        
        logger.info(f"Initializing NeMo Conformer backend: {model_name}")
        self._load_model()
        
    def _get_device(self, device: str) -> str:
        """Determine the device to use."""
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        return device
    
    def _normalize_device_string(self, device_str: str) -> str:
        """Normalize device string for comparison (e.g., 'cuda:0' -> 'cuda')."""
        if device_str.startswith("cuda"):
            return "cuda"
        return device_str
    
    def _ensure_tensor_device(self, tensor: torch.Tensor) -> torch.Tensor:
        """Ensure tensor is on the correct device."""
        if tensor.device != torch.device(self.device):
            tensor = tensor.to(self.device)
        return tensor
    
    def _force_device_consistency(self):
        """Force all model parameters and buffers to be on the same device."""
        try:
            if self.model is None:
                return
                
            # Move model to target device
            self.model = self.model.to(self.device)
            
            # Force all parameters to the target device
            for param in self.model.parameters():
                if param.device != torch.device(self.device):
                    param.data = param.data.to(self.device)
            
            # Force all buffers to the target device
            for buffer in self.model.buffers():
                if buffer.device != torch.device(self.device):
                    buffer.data = buffer.data.to(self.device)
            
            # Verify consistency using normalized device strings
            model_device = next(self.model.parameters()).device
            normalized_model_device = self._normalize_device_string(str(model_device))
            normalized_target_device = self._normalize_device_string(self.device)
            
            if normalized_model_device != normalized_target_device:
                logger.warning(f"Device consistency check failed. Expected {self.device}, got {model_device}")
                # Try one more time
                self.model = self.model.to(self.device)
                for param in self.model.parameters():
                    param.data = param.data.to(self.device)
                for buffer in self.model.buffers():
                    buffer.data = buffer.data.to(self.device)
            
            logger.info(f"Device consistency enforced. Model is on {self.device}")
            
        except Exception as e:
            logger.error(f"Error enforcing device consistency: {e}")
            raise
    
    def _load_model(self):
        """Load the NeMo Conformer model."""
        try:
            logger.info(f"Loading NeMo Conformer model: {self.model_name} on {self.device}")
            
            # Load the model from NeMo collection
            self.model = nemo_asr.models.EncDecCTCModel.from_pretrained(
                model_name=self.model_name,
                map_location=self.device
            )
            
            # Move to device and ensure consistency
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Force device consistency
            self._force_device_consistency()
            
            logger.info("Successfully loaded NeMo Conformer model")
            
        except Exception as e:
            logger.error(f"Error loading NeMo Conformer model: {e}")
            # Try fallback to a smaller model
            logger.info("Trying fallback model...")
            self._load_fallback_model()
    
    def _load_fallback_model(self):
        """Load a fallback NeMo model if the preferred one fails."""
        try:
            fallback_model = "stt_en_quartznet15x5"
            logger.info(f"Loading fallback model: {fallback_model} on {self.device}")
            
            self.model = nemo_asr.models.EncDecCTCModel.from_pretrained(
                model_name=fallback_model,
                map_location=self.device
            )
            
            # Move to device and ensure consistency
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Force device consistency
            self._force_device_consistency()
            
            # Update model name to reflect what was actually loaded
            self.model_name = fallback_model
            
            logger.info("Successfully loaded fallback NeMo Conformer model")
            
        except Exception as e:
            logger.error(f"Error loading fallback model: {e}")
            raise
    
    def preprocess_audio(self, audio_data: np.ndarray, target_sr: int = 16000) -> np.ndarray:
        """
        Preprocess audio for NeMo model.
        
        Args:
            audio_data: Input audio as numpy array
            target_sr: Target sample rate
            
        Returns:
            Preprocessed audio tensor
        """
        if len(audio_data) == 0:
            return np.array([])
        
        # Convert to float32 if needed
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        
        # Normalize audio (avoid division by zero)
        max_amplitude = np.max(np.abs(audio_data))
        if max_amplitude > 0:
            audio_data = audio_data / max_amplitude
        
        # Resample if needed (simple approach - in production use librosa.resample)
        if target_sr != self.sample_rate:
            # Simple decimation/interpolation for demo
            ratio = target_sr / self.sample_rate
            if ratio > 1:
                # Upsample
                audio_data = np.repeat(audio_data, int(ratio))
            else:
                # Downsample
                audio_data = audio_data[::int(1/ratio)]
        
        return audio_data
    
    def transcribe_chunk(self, audio_chunk: np.ndarray) -> Tuple[str, float]:
        """
        Transcribe a single audio chunk.
        
        Args:
            audio_chunk: Audio chunk as numpy array
            
        Returns:
            Tuple of (transcribed_text, confidence_score)
        """
        if not self.model or len(audio_chunk) == 0:
            return "", 0.0
        
        try:
            # Check device consistency before transcription
            self._check_device_consistency()
            
            # Preprocess audio
            processed_audio = self.preprocess_audio(audio_chunk)
            if len(processed_audio) == 0:
                return "", 0.0
            
            # Convert to tensor and ensure device consistency
            audio_tensor = torch.tensor(processed_audio, dtype=torch.float32, device=self.device).unsqueeze(0)
            input_length = torch.tensor([len(processed_audio)], dtype=torch.long, device=self.device)
            
            # Double-check device consistency
            audio_tensor = self._ensure_tensor_device(audio_tensor)
            input_length = self._ensure_tensor_device(input_length)
            
            # Verify all tensors are on the same device
            if audio_tensor.device != input_length.device:
                logger.error(f"Device mismatch: audio_tensor on {audio_tensor.device}, input_length on {input_length.device}")
                # Force both to same device
                audio_tensor = audio_tensor.to(self.device)
                input_length = input_length.to(self.device)
            
            # Get model prediction with device-consistent tensors
            with torch.no_grad():
                forward_out = self.model.forward(input_signal=audio_tensor, input_signal_length=input_length)
                logits = forward_out
                logits_length = None
                # Handle different logits formats and ensure lengths are captured
                if isinstance(forward_out, (tuple, list)):
                    if len(forward_out) >= 2:
                        logits, logits_length = forward_out[0], forward_out[1]
                    else:
                        logits = forward_out[0]
                # Ensure logits are on the correct device
                logits = self._ensure_tensor_device(logits)
                # Ensure lengths tensor is present and on correct device
                if logits_length is not None:
                    try:
                        logits_length = self._ensure_tensor_device(logits_length).to(dtype=torch.long)
                    except Exception:
                        logits_length = None
                if logits_length is None:
                    # Fallback: assume full time dimension as length
                    try:
                        time_len = logits.shape[1] if logits.ndim >= 2 else logits.shape[0]
                        logits_length = torch.tensor([int(time_len)], dtype=torch.long, device=self.device)
                    except Exception:
                        logits_length = None
                
                # Decode CTC output using proper NeMo API first
                try:
                    text = ""
                    if hasattr(self.model, 'decoding') and hasattr(self.model.decoding, 'ctc_decoder_predictions_tensor'):
                        decoded = (self.model.decoding.ctc_decoder_predictions_tensor(logits, logits_length)
                                   if logits_length is not None else
                                   self.model.decoding.ctc_decoder_predictions_tensor(logits))
                        text = self._extract_text_from_decoded(decoded)
                    elif hasattr(self.model, 'decoding') and hasattr(self.model.decoding, 'ctc_greedy_decode'):
                        decoded = (self.model.decoding.ctc_greedy_decode(logits, logits_length)
                                   if logits_length is not None else
                                   self.model.decoding.ctc_greedy_decode(logits))
                        text = self._extract_text_from_decoded(decoded)
                    else:
                        # Vocabulary-based greedy fallback
                        text = self._vocab_greedy_decode(logits)
                except Exception as decode_error:
                    logger.warning(f"Standard decoding failed: {decode_error}, using fallback")
                    # Fallback decoding
                    text = self._vocab_greedy_decode(logits)
                
                # Calculate confidence (simple approach)
                confidence = 0.8  # Placeholder - NeMo doesn't provide direct confidence scores
                
                return text, confidence
                
        except Exception as e:
            logger.error(f"Error in chunk transcription: {e}")
            return "", 0.0
    
    def transcribe_audio_data(self, audio_data: np.ndarray) -> Dict[str, Any]:
        """
        Transcribe full audio data.
        
        Args:
            audio_data: Full audio as numpy array
            
        Returns:
            Dictionary with transcription results
        """
        if not self.model or len(audio_data) == 0:
            return {"text": "", "confidence": 0.0}
        
        try:
            # Check device consistency before transcription
            self._check_device_consistency()
            
            # Preprocess audio
            processed_audio = self.preprocess_audio(audio_data)
            if len(processed_audio) == 0:
                return {"text": "", "confidence": 0.0}
            
            # Convert to tensor and ensure device consistency
            audio_tensor = torch.tensor(processed_audio, dtype=torch.float32, device=self.device).unsqueeze(0)
            input_length = torch.tensor([len(processed_audio)], dtype=torch.long, device=self.device)
            
            # Double-check device consistency
            audio_tensor = self._ensure_tensor_device(audio_tensor)
            input_length = self._ensure_tensor_device(input_length)
            
            # Verify all tensors are on the same device
            if audio_tensor.device != input_length.device:
                logger.error(f"Device mismatch: audio_tensor on {audio_tensor.device}, input_length on {input_length.device}")
                # Force both to same device
                audio_tensor = audio_tensor.to(self.device)
                input_length = input_length.to(self.device)
            
            # Get model prediction
            with torch.no_grad():
                forward_out = self.model.forward(input_signal=audio_tensor, input_signal_length=input_length)
                logits = forward_out
                logits_length = None
                # Handle different logits formats and capture lengths
                if isinstance(forward_out, (tuple, list)):
                    if len(forward_out) >= 2:
                        logits, logits_length = forward_out[0], forward_out[1]
                    else:
                        logits = forward_out[0]
                
                # Ensure logits are on the correct device
                logits = self._ensure_tensor_device(logits)
                # Ensure lengths tensor is present and on correct device
                if logits_length is not None:
                    try:
                        logits_length = self._ensure_tensor_device(logits_length).to(dtype=torch.long)
                    except Exception:
                        logits_length = None
                if logits_length is None:
                    # Fallback: infer time dimension
                    try:
                        time_len = logits.shape[1] if logits.ndim >= 2 else logits.shape[0]
                        logits_length = torch.tensor([int(time_len)], dtype=torch.long, device=self.device)
                    except Exception:
                        logits_length = None
                 
                # Decode CTC output using correct NeMo API
                try:
                    text = ""
                    if hasattr(self.model, 'decoding') and hasattr(self.model.decoding, 'ctc_decoder_predictions_tensor'):
                        decoded = (self.model.decoding.ctc_decoder_predictions_tensor(logits, logits_length)
                                   if logits_length is not None else
                                   self.model.decoding.ctc_decoder_predictions_tensor(logits))
                        text = self._extract_text_from_decoded(decoded)
                    elif hasattr(self.model, 'decoding') and hasattr(self.model.decoding, 'ctc_greedy_decode'):
                        decoded = (self.model.decoding.ctc_greedy_decode(logits, logits_length)
                                   if logits_length is not None else
                                   self.model.decoding.ctc_greedy_decode(logits))
                        text = self._extract_text_from_decoded(decoded)
                    else:
                        text = self._vocab_greedy_decode(logits)
                except Exception as decode_error:
                    logger.warning(f"Standard decoding failed: {decode_error}, using fallback")
                    text = self._vocab_greedy_decode(logits)
                
                # Calculate confidence (simple approach)
                confidence = 0.8  # Placeholder
                
                return {
                    "text": text,
                    "confidence": confidence,
                    "model": self.model_name,
                    "backend": "NeMo-Conformer"
                }
                
        except Exception as e:
            logger.error(f"Error in audio transcription: {e}")
            return {"text": "", "confidence": 0.0, "error": str(e)}
    
    def transcribe_streaming(self, audio_data: np.ndarray) -> Tuple[str, float]:
        """
        Streaming transcription interface for compatibility.
        
        Args:
            audio_data: Audio data as numpy array
            
        Returns:
            Tuple of (transcribed_text, confidence_score)
        """
        result = self.transcribe_audio_data(audio_data)
        return result.get("text", ""), result.get("confidence", 0.0)
    
    def _simple_ctc_decode(self, logits: torch.Tensor) -> str:
        """
        Simple CTC decoding fallback.
        
        Args:
            logits: Model logits output
            
        Returns:
            Decoded text
        """
        try:
            # Handle different logits formats and ensure they're on the correct device
            if isinstance(logits, tuple):
                # NeMo sometimes returns a tuple, take the first element
                logits = logits[0]
            
            # Ensure logits is a tensor and on the correct device
            if not isinstance(logits, torch.Tensor):
                logger.warning(f"Logits is not a tensor: {type(logits)}")
                return ""
                
            logits = self._ensure_tensor_device(logits)
            
            # Get the most likely token at each timestep
            probs = torch.softmax(logits, dim=-1)
            tokens = torch.argmax(probs, dim=-1)
            
            # Convert tokens to text (this is a simplified approach)
            # In practice, you'd use the model's vocabulary
            text = ""
            prev_token = -1
            
            for token in tokens[0]:
                if token != prev_token and token != 0:  # 0 is usually blank token
                    # Convert token to character (simplified)
                    if token < 26:
                        text += chr(ord('a') + token)
                    elif token < 52:
                        text += chr(ord('A') + token - 26)
                    else:
                        text += " "  # Space for other tokens
                prev_token = token
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Error in simple CTC decode: {e}")
            return ""
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            "model_name": self.model_name,
            "model_type": "NeMo-Conformer-CTC",
            "device": self.device,
            "sample_rate": self.sample_rate,
            "backend": "NeMo",
            "available": NEMO_AVAILABLE
        }
    
    def __del__(self):
        """Cleanup when object is destroyed."""
        if hasattr(self, 'model') and self.model is not None:
            del self.model 

    def _check_device_consistency(self):
        """Check and fix device consistency before transcription."""
        try:
            if self.model is None:
                return
                
            # Check if model is on the correct device using normalized strings
            model_device = next(self.model.parameters()).device
            normalized_model_device = self._normalize_device_string(str(model_device))
            normalized_target_device = self._normalize_device_string(self.device)
            
            if normalized_model_device != normalized_target_device:
                logger.warning(f"Device inconsistency detected before transcription. Expected {self.device}, got {model_device}")
                self._force_device_consistency()
                
        except Exception as e:
            logger.error(f"Error checking device consistency: {e}")
            # Try to recover
            try:
                self._force_device_consistency()
            except Exception as recovery_error:
                logger.error(f"Failed to recover device consistency: {recovery_error}")
                raise

    def _vocab_greedy_decode(self, logits: torch.Tensor) -> str:
        """Greedy CTC decode using model vocabulary as a robust fallback."""
        try:
            if isinstance(logits, tuple):
                logits = logits[0]
            logits = self._ensure_tensor_device(logits)
            tokens = torch.argmax(logits, dim=-1)[0].tolist()

            vocab = None
            try:
                if hasattr(self.model, 'decoder') and hasattr(self.model.decoder, 'vocabulary'):
                    vocab = list(self.model.decoder.vocabulary)
                elif hasattr(self.model, 'cfg') and hasattr(self.model.cfg, 'labels'):
                    vocab = list(self.model.cfg.labels)
            except Exception:
                vocab = None

            if not vocab:
                return self._simple_ctc_decode(logits)

            text_chars = []
            prev = None
            blank_id = 0
            try:
                if hasattr(self.model, 'blank_id'):
                    blank_id = int(self.model.blank_id)
            except Exception:
                blank_id = 0

            for t in tokens:
                if t == blank_id or t == prev:
                    prev = t
                    continue
                if 0 <= t < len(vocab):
                    text_chars.append(vocab[t])
                prev = t

            return ''.join(text_chars).strip()
        except Exception as e:
            logger.warning(f"Vocab greedy decode failed: {e}")
            return "" 

    def _extract_text_from_decoded(self, decoded: Any) -> str:
        """Extract text from various NeMo decoding return types (lists, tuples, Hypothesis)."""
        try:
            # Unwrap single-element tuples commonly returned by some APIs
            if isinstance(decoded, tuple) and len(decoded) == 1:
                decoded = decoded[0]

            # If it's a list/tuple, inspect the first element recursively
            if isinstance(decoded, (list, tuple)):
                if len(decoded) == 0:
                    return ""
                first = decoded[0]
                # If first itself is a list/tuple, recurse
                if isinstance(first, (list, tuple)):
                    return self._extract_text_from_decoded(first)
                # Hypothesis objects in NeMo often have .text
                if hasattr(first, 'text'):
                    return getattr(first, 'text') or ""
                # Direct string
                if isinstance(first, str):
                    return first
                # Tensor/ndarray/list of token ids
                if isinstance(first, torch.Tensor):
                    ids = first.detach().cpu().tolist()
                    return self._ids_to_text(ids)
                if isinstance(first, np.ndarray):
                    return self._ids_to_text(first.tolist())
                if isinstance(first, (int, np.integer)):
                    return self._ids_to_text([int(first)])
                if isinstance(first, list) and all(isinstance(x, (int, np.integer)) for x in first):
                    return self._ids_to_text([int(x) for x in first])
                # Fallback
                return str(first)

            # Hypothesis-like object directly
            if hasattr(decoded, 'text'):
                return getattr(decoded, 'text') or ""

            # Single tensor/array of ids
            if isinstance(decoded, torch.Tensor):
                return self._ids_to_text(decoded.detach().cpu().tolist())
            if isinstance(decoded, np.ndarray):
                return self._ids_to_text(decoded.tolist())

            # Fallback to string
            return str(decoded)
        except Exception:
            return ""

    def _ids_to_text(self, ids: Any) -> str:
        """Map token ids to text using model vocabulary if available."""
        try:
            if isinstance(ids, (list, tuple)) and len(ids) > 0 and isinstance(ids[0], (list, tuple)):
                ids = ids[0]
            vocab = None
            if hasattr(self.model, 'decoder') and hasattr(self.model.decoder, 'vocabulary'):
                vocab = list(self.model.decoder.vocabulary)
            elif hasattr(self.model, 'cfg') and hasattr(self.model.cfg, 'labels'):
                vocab = list(self.model.cfg.labels)
            if not vocab:
                return ""
            blank_id = 0
            try:
                if hasattr(self.model, 'blank_id'):
                    blank_id = int(self.model.blank_id)
            except Exception:
                blank_id = 0
            text_chars = []
            prev = None
            for t in ids:
                try:
                    t_int = int(t)
                except Exception:
                    continue
                if t_int == blank_id or t_int == prev:
                    prev = t_int
                    continue
                if 0 <= t_int < len(vocab):
                    text_chars.append(vocab[t_int])
                prev = t_int
            return ''.join(text_chars).strip()
        except Exception:
            return "" 