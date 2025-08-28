"""
Optimized FastAPI-based ASR service with streaming and batch modes.
Optimized for low latency and high performance.
"""

import asyncio
import json
import logging
import numpy as np
import struct
from typing import Optional, Dict, Any
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from .vad import VADProcessor
from .conformer_backend import ConformerBackend
from .whisper_backend import WhisperBackend

# Configure logging - reduced for performance
logging.basicConfig(
    level=logging.WARNING,  # Reduced from INFO to WARNING
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Use lifespan context manager for newer FastAPI versions
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for FastAPI."""
    await startup_event()
    yield

# Initialize FastAPI app
app = FastAPI(
    title="ASR Service",
    description="High-performance streaming and batch speech recognition service",
    version="2.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Global backend instances
vad_processor: Optional[VADProcessor] = None
conformer_backend: Optional[ConformerBackend] = None
whisper_backend: Optional[WhisperBackend] = None

# Pydantic models
class TranscriptionRequest(BaseModel):
    """Request model for batch transcription."""
    language: Optional[str] = None
    beam_size: int = 5
    vad_filter: bool = True

class TranscriptionResponse(BaseModel):
    """Response model for batch transcription."""
    text: str
    segments: list
    duration_s: float
    processing_time_s: float
    language: Optional[str] = None
    language_probability: Optional[float] = None

class StreamingMessage(BaseModel):
    """Message model for streaming responses."""
    type: str  # "partial" or "final"
    text: str
    timestamp: str

# WebSocket connection manager - optimized
class ConnectionManager:
    """Manages WebSocket connections."""
    
    def __init__(self):
        self.active_connections: list[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        """Accept a new WebSocket connection."""
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        """Remove a WebSocket connection."""
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
    
    async def send_personal_message(self, message: str, websocket: WebSocket):
        """Send a message to a specific WebSocket connection."""
        try:
            await websocket.send_text(message)
        except Exception:
            self.disconnect(websocket)

manager = ConnectionManager()

# Optimized audio processing utilities
def pcm_to_numpy(pcm_data: bytes, sample_rate: int = 16000) -> np.ndarray:
    """Convert PCM bytes to numpy array - optimized version."""
    try:
        if len(pcm_data) < 2:
            return np.array([], dtype=np.float32)
        
        # Ensure even number of bytes
        if len(pcm_data) % 2 != 0:
            pcm_data = pcm_data[:-1]
        
        # Convert PCM bytes to 16-bit integers - optimized
        pcm_int16 = struct.unpack(f'<{len(pcm_data)//2}h', pcm_data)
        # Convert to float32 and normalize - using numpy operations for speed
        audio = np.array(pcm_int16, dtype=np.float32) * (1.0 / 32768.0)
        return audio
    except Exception:
        return np.array([], dtype=np.float32)

# Initialize backends
async def startup_event():
    """Initialize ASR backends on startup."""
    global vad_processor, conformer_backend, whisper_backend
    
    try:
        logger.info("Initializing ASR backends...")
        
        # Initialize VAD processor with optimized settings
        vad_processor = VADProcessor(sample_rate=16000, frame_duration_ms=20, aggressiveness=1)
        
        # Initialize Conformer backend for streaming
        try:
            conformer_backend = ConformerBackend(device="auto")
        except Exception as e:
            logger.warning(f"Conformer backend failed to initialize: {e}")
            conformer_backend = None
        
        # Initialize Whisper backend for batch
        try:
            whisper_backend = WhisperBackend(model_size="small.en", device="auto")
        except Exception as e:
            logger.error(f"Whisper backend failed to initialize: {e}")
            raise
        
        # Warm-up to reduce first-decode latency
        try:
            _ = whisper_backend.transcribe_audio_data(
                audio_data=np.zeros(int(0.1 * 16000), dtype=np.float32),
                sample_rate=16000,
                vad_filter=False,
                is_partial=True,
                language="en",
                beam_size=1
            )
        except Exception:
            pass
        
        logger.info("All backends initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize backends: {e}")
        raise

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "vad_available": vad_processor is not None,
        "conformer_available": conformer_backend is not None,
        "whisper_available": whisper_backend is not None
    }

# Model info endpoint
@app.get("/models")
async def get_models():
    """Get information about loaded models."""
    models_info = {}
    
    if conformer_backend:
        models_info["conformer"] = conformer_backend.get_model_info()
    
    if whisper_backend:
        models_info["whisper"] = whisper_backend.get_model_info()
    
    return models_info

# Optimized streaming WebSocket endpoint
@app.websocket("/stream")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for streaming ASR with VAD-driven segmentation."""
    await manager.connect(websocket)
    try:
        # Optimized streaming state
        vad_frame_buffer = b''
        last_partial_time = 0.0
        partial_interval = 0.2  # Reduced from 0.25 for faster response
        ws_sample_rate = 16000
        frame_duration_ms = 20
        frame_size = int(ws_sample_rate * frame_duration_ms / 1000)
        bytes_per_sample = 2
        local_vad = VADProcessor(sample_rate=ws_sample_rate, frame_duration_ms=frame_duration_ms, aggressiveness=1)
        speech_active = False
        utterance_audio: list[np.ndarray] = []
        last_speech_time = None
        last_partial_text = ""

        while True:
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                manager.disconnect(websocket)
                break

            # Handle disconnect frames
            if message.get("type") in ("websocket.disconnect", "websocket.close"):
                manager.disconnect(websocket)
                break

            # Handle config messages
            if message.get("type") == "websocket.receive" and message.get("text") is not None:
                try:
                    payload = json.loads(message["text"]) or {}
                    if isinstance(payload, dict) and payload.get("type") == "config":
                        new_sr = int(payload.get("sampleRate", ws_sample_rate))
                        if new_sr in (8000, 16000, 32000, 48000) and new_sr != ws_sample_rate:
                            ws_sample_rate = new_sr
                            frame_size = int(ws_sample_rate * frame_duration_ms / 1000)
                            local_vad = VADProcessor(sample_rate=ws_sample_rate, frame_duration_ms=frame_duration_ms, aggressiveness=1)
                            vad_frame_buffer = b''
                            utterance_audio = []
                            speech_active = False
                            last_partial_time = 0.0
                            last_partial_text = ""
                            last_speech_time = None
                except Exception:
                    pass
                continue

            # Handle binary audio
            if message.get("type") == "websocket.receive" and message.get("bytes") is not None:
                data = message["bytes"]
            else:
                continue

            vad_frame_buffer += data
            
            while len(vad_frame_buffer) >= frame_size * bytes_per_sample:
                frame_bytes = vad_frame_buffer[:frame_size * bytes_per_sample]
                vad_frame_buffer = vad_frame_buffer[frame_size * bytes_per_sample:]

                is_speech = local_vad.process_frame(frame_bytes)
                frame_np = pcm_to_numpy(frame_bytes, sample_rate=ws_sample_rate)

                if is_speech:
                    if not speech_active:
                        speech_active = True
                        utterance_audio = []
                        last_partial_time = datetime.now().timestamp()
                    utterance_audio.append(frame_np)
                    last_speech_time = datetime.now().timestamp()

                    # Optimized partial results
                    total_audio_duration = (sum(len(x) for x in utterance_audio)) / ws_sample_rate
                    now_ts = datetime.now().timestamp()

                    if (now_ts - last_partial_time > partial_interval and total_audio_duration >= 0.15):  # Reduced from 0.2
                        audio_for_partial = np.concatenate(utterance_audio) if len(utterance_audio) > 1 else utterance_audio[0]
                        
                        if whisper_backend:
                            try:
                                result = whisper_backend.transcribe_audio_data(
                                    audio_data=audio_for_partial.astype(np.float32),
                                    sample_rate=ws_sample_rate,
                                    vad_filter=False,
                                    is_partial=True,
                                    language="en"
                                )
                                text_candidate = (result.get('text', '') if result else '').strip()
                                
                                # Optimized filtering
                                if (text_candidate and text_candidate != last_partial_text and
                                    any(c.isalpha() for c in text_candidate) and
                                    len(text_candidate.replace('.', '').strip()) >= 2 and  # Reduced from 3
                                    not text_candidate.lower().endswith((' the', ' um', ' uh'))):
                                    
                                    last_partial_text = text_candidate
                                    partial_message = StreamingMessage(
                                        type="partial",
                                        text=text_candidate,
                                        timestamp=datetime.now().isoformat()
                                    )
                                    await manager.send_personal_message(partial_message.json(), websocket)
                            except Exception:
                                pass
                        last_partial_time = now_ts
                else:
                    if speech_active:
                        speech_active = False
                        if len(utterance_audio) > 0:
                            audio_for_final = np.concatenate(utterance_audio) if len(utterance_audio) > 1 else utterance_audio[0]
                            total_audio_duration = len(audio_for_final) / ws_sample_rate
                            
                            if total_audio_duration >= 0.10 and whisper_backend:  # Reduced from 0.2
                                try:
                                    result = whisper_backend.transcribe_audio_data(
                                        audio_data=audio_for_final.astype(np.float32),
                                        sample_rate=ws_sample_rate,
                                        vad_filter=False,
                                        is_partial=False,
                                        language="en",
                                        beam_size=1  # fast finalization
                                    )
                                    text_out = (result.get('text', '') if result else '').strip()
                                    
                                    if not text_out and conformer_backend:
                                        c_text, _ = conformer_backend.transcribe_streaming(audio_for_final)
                                        text_out = c_text.strip()
                                    
                                    # Optimized filtering
                                    safe_text = text_out.strip()
                                    if safe_text.lower() in ("hello", "hey", "hi") or safe_text.lower().endswith((' the', ' the the')):
                                        safe_text = ""
                                    
                                    if safe_text:
                                        final_message = StreamingMessage(
                                            type="final",
                                            text=safe_text,
                                            timestamp=datetime.now().isoformat()
                                        )
                                        await manager.send_personal_message(final_message.json(), websocket)
                                except Exception:
                                    pass
                            utterance_audio = []
                            last_partial_time = 0.0
                            last_partial_text = ""

                # Optimized timeout handling
                if speech_active and last_speech_time is not None:
                    now_ts = datetime.now().timestamp()
                    if now_ts - last_speech_time > 0.8:  # Reduced from 1.5
                        speech_active = False
                        if len(utterance_audio) > 0:
                            audio_for_final = np.concatenate(utterance_audio) if len(utterance_audio) > 1 else utterance_audio[0]
                            total_audio_duration = len(audio_for_final) / ws_sample_rate
                            
                            if total_audio_duration >= 0.10 and whisper_backend:
                                try:
                                    result = whisper_backend.transcribe_audio_data(
                                        audio_data=audio_for_final.astype(np.float32),
                                        sample_rate=ws_sample_rate,
                                        vad_filter=False,
                                        is_partial=False,
                                        language="en",
                                        beam_size=1  # fast finalization
                                    )
                                    text_out = (result.get('text', '') if result else '').strip()
                                    
                                    if not text_out and conformer_backend:
                                        c_text, _ = conformer_backend.transcribe_streaming(audio_for_final)
                                        text_out = c_text.strip()
                                    
                                    safe_text = text_out.strip()
                                    if safe_text.lower() in ("hello", "hey", "hi") or safe_text.lower().endswith((' the', ' the the')):
                                        safe_text = ""
                                    
                                    if safe_text:
                                        final_message = StreamingMessage(
                                            type="final",
                                            text=safe_text,
                                            timestamp=datetime.now().isoformat()
                                        )
                                        await manager.send_personal_message(final_message.json(), websocket)
                                except Exception:
                                    pass
                        utterance_audio = []
                        last_partial_time = 0.0
                        last_partial_text = ""
                        last_speech_time = None

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"Error in WebSocket streaming: {e}")
        manager.disconnect(websocket)

# Serve the demo page
@app.get("/", response_class=HTMLResponse)
async def get_demo_page():
    """Serve the demo HTML page."""
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    static_path = os.path.join(project_root, "static", "index.html")
    
    try:
        with open(static_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(content="<h1>Demo page not found</h1><p>Please check if static/index.html exists.</p>", status_code=404)
    except Exception as e:
        return HTMLResponse(content=f"<h1>Error loading demo page</h1><p>{str(e)}</p>", status_code=500)

# Main entry point
if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # Disabled for production performance
        log_level="warning"  # Reduced logging for performance
    ) 