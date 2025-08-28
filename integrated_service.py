"""
Integrated ASR and Face Analysis Service
Combines real-time speech recognition with live face emotion analysis
"""

import asyncio
import json
import logging
import numpy as np
import struct
import cv2
import base64
from typing import Optional, Dict, Any
from datetime import datetime
import threading
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Import our modules
from asr_service.vad import VADProcessor
from asr_service.whisper_backend import WhisperBackend
from emotion_service.Face_analysis import FaceAnalysisModule

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Integrated ASR & Face Analysis Service",
    description="Real-time speech recognition with live face emotion analysis",
    version="1.0.0"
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

# Global instances
vad_processor: Optional[VADProcessor] = None
whisper_backend: Optional[WhisperBackend] = None
face_analyzer: Optional[FaceAnalysisModule] = None

# Pydantic models
class IntegratedMessage(BaseModel):
    """Message model for integrated responses."""
    type: str  # "asr_partial", "asr_final", "face_analysis", "combined"
    timestamp: str
    asr_data: Optional[Dict[str, Any]] = None
    face_data: Optional[Dict[str, Any]] = None
    combined_analysis: Optional[Dict[str, Any]] = None

class CameraFrame(BaseModel):
    """Model for camera frame data."""
    frame_data: str  # base64 encoded image
    timestamp: str

# WebSocket connection manager
class IntegratedConnectionManager:
    """Manages WebSocket connections for integrated service."""
    
    def __init__(self):
        self.active_connections: list[WebSocket] = []
        self.lock = asyncio.Lock()
    
    async def connect(self, websocket: WebSocket):
        """Accept a new WebSocket connection."""
        await websocket.accept()
        async with self.lock:
            self.active_connections.append(websocket)
        logger.info(f"New WebSocket connection. Total: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket):
        """Remove a WebSocket connection."""
        async def _disconnect():
            async with self.lock:
                if websocket in self.active_connections:
                    self.active_connections.remove(websocket)
            logger.info(f"WebSocket disconnected. Total: {len(self.active_connections)}")
        
        asyncio.create_task(_disconnect())
    
    async def broadcast_message(self, message: str):
        """Broadcast message to all active connections."""
        if not self.active_connections:
            return
        
        async with self.lock:
            connections = self.active_connections.copy()
        
        for connection in connections:
            try:
                await connection.send_text(message)
            except Exception as e:
                logger.warning(f"Failed to send message to connection: {e}")
                self.disconnect(connection)

manager = IntegratedConnectionManager()

# Audio processing utilities
def pcm_to_numpy(pcm_data: bytes, sample_rate: int = 16000) -> np.ndarray:
    """Convert PCM bytes to numpy array."""
    try:
        if len(pcm_data) < 2:
            return np.array([], dtype=np.float32)
        
        if len(pcm_data) % 2 != 0:
            pcm_data = pcm_data[:-1]
        
        pcm_int16 = struct.unpack(f'<{len(pcm_data)//2}h', pcm_data)
        audio = np.array(pcm_int16, dtype=np.float32) * (1.0 / 32768.0)
        return audio
    except Exception:
        return np.array([], dtype=np.float32)

# Face analysis thread
class FaceAnalysisThread:
    """Thread for continuous face analysis."""
    
    def __init__(self):
        self.running = False
        self.thread = None
        self.analyzer = None
        self.analysis_interval = 0.1  # 10 FPS
        self.frame_buffer = []
        self.frame_lock = threading.Lock()
        
    def start(self):
        """Start face analysis thread."""
        if self.running:
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._analysis_loop, daemon=True)
        self.thread.start()
        logger.info("Face analysis thread started")
    
    def stop(self):
        """Stop face analysis thread."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        logger.info("Face analysis thread stopped")
    
    def add_frame(self, frame_data: str):
        """Add a frame from frontend for analysis."""
        with self.frame_lock:
            # Keep only the latest frame to avoid buffer overflow
            self.frame_buffer = [frame_data]
    
    def _analysis_loop(self):
        """Main analysis loop."""
        try:
            self.analyzer = FaceAnalysisModule()
            self.analyzer.reset_session()
            
            while self.running:
                frame_data = None
                
                # Get latest frame if available
                with self.frame_lock:
                    if self.frame_buffer:
                        frame_data = self.frame_buffer.pop(0)
                
                if frame_data:
                    try:
                        # Convert base64 to OpenCV image
                        import base64
                        import cv2
                        import numpy as np
                        
                        # Remove data URL prefix if present
                        if frame_data.startswith('data:image'):
                            frame_data = frame_data.split(',')[1]
                        
                        # Decode base64 to bytes
                        frame_bytes = base64.b64decode(frame_data)
                        
                        # Convert to numpy array
                        frame_array = np.frombuffer(frame_bytes, dtype=np.uint8)
                        
                        # Decode image
                        frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)
                        
                        if frame is not None:
                            # Analyze frame
                            results = self.analyzer.analyze_frame(frame)
                            
                            # Create face analysis message
                            face_message = IntegratedMessage(
                                type="face_analysis",
                                timestamp=datetime.now().isoformat(),
                                face_data={
                                    'emotion': results['emotion'],
                                    'confidence': results['confidence'],
                                    'engagement': results['engagement'],
                                    'drowsy': results['drowsy'],
                                    'head_nodding': results['head_nodding'],
                                    'quality': results['quality'],
                                    'face_detected': results['face_detected']
                                }
                            )
                            
                            # Broadcast to all connections
                            asyncio.run(manager.broadcast_message(face_message.json()))
                    except Exception as e:
                        logger.error(f"Error processing frame: {e}")
                
                time.sleep(self.analysis_interval)
                
        except Exception as e:
            logger.error(f"Error in face analysis thread: {e}")
        finally:
            if self.analyzer:
                self.analyzer.cleanup()

# Global face analysis thread
face_thread = FaceAnalysisThread()

# Initialize backends
async def startup_event():
    """Initialize all backends on startup."""
    global vad_processor, whisper_backend
    
    try:
        logger.info("Initializing integrated service backends...")
        
        # Initialize VAD processor
        vad_processor = VADProcessor(sample_rate=16000, frame_duration_ms=20, aggressiveness=1)
        
        # Initialize Whisper backend
        try:
            whisper_backend = WhisperBackend(model_size="small.en", device="auto")
            logger.info("Whisper backend initialized successfully")
        except Exception as e:
            logger.error(f"Whisper backend failed to initialize: {e}")
            raise
        
        # Start face analysis thread
        face_thread.start()
        
        logger.info("All backends initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize backends: {e}")
        raise

async def shutdown_event():
    """Cleanup on shutdown."""
    face_thread.stop()
    logger.info("Service shutdown complete")

# Add lifespan context manager
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    await startup_event()
    yield
    await shutdown_event()

app.router.lifespan_context = lifespan

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "vad_available": vad_processor is not None,
        "whisper_available": whisper_backend is not None,
        "face_analysis_running": face_thread.running,
        "active_connections": len(manager.active_connections)
    }

# Integrated WebSocket endpoint
@app.websocket("/integrated")
async def integrated_websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for integrated ASR and face analysis."""
    await manager.connect(websocket)
    
    try:
        # ASR streaming state
        vad_frame_buffer = b''
        last_partial_time = 0.0
        partial_interval = 0.2
        ws_sample_rate = 16000
        frame_duration_ms = 20
        frame_size = int(ws_sample_rate * frame_duration_ms / 1000)
        bytes_per_sample = 2
        local_vad = VADProcessor(sample_rate=ws_sample_rate, frame_duration_ms=frame_duration_ms, aggressiveness=1)
        speech_active = False
        utterance_audio: list[np.ndarray] = []
        last_speech_time = None
        last_partial_text = ""
        
        # Send initial connection message
        welcome_msg = IntegratedMessage(
            type="system",
            timestamp=datetime.now().isoformat(),
            combined_analysis={
                "message": "Connected to integrated ASR & Face Analysis service",
                "status": "ready",
                "features": {
                    "asr": "enabled",
                    "face_analysis": "enabled",
                    "camera_feed": "enabled"
                }
            }
        )
        await websocket.send_text(welcome_msg.json())
        logger.info("Sent welcome message to new WebSocket connection")
        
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
                    if isinstance(payload, dict):
                        if payload.get("type") == "config":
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
                        elif payload.get("type") == "camera_frame":
                            # Send frame to face analysis thread
                            if face_thread and face_thread.running:
                                face_thread.add_frame(payload.get("frame_data", ""))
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
                    
                    # Partial results
                    total_audio_duration = (sum(len(x) for x in utterance_audio)) / ws_sample_rate
                    now_ts = datetime.now().timestamp()
                    
                    if (now_ts - last_partial_time > partial_interval and total_audio_duration >= 0.15):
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
                                
                                if (text_candidate and text_candidate != last_partial_text and
                                    any(c.isalpha() for c in text_candidate) and
                                    len(text_candidate.replace('.', '').strip()) >= 2):
                                    
                                    last_partial_text = text_candidate
                                    partial_message = IntegratedMessage(
                                        type="asr_partial",
                                        timestamp=datetime.now().isoformat(),
                                        asr_data={
                                            "text": text_candidate,
                                            "duration": total_audio_duration,
                                            "confidence": 0.8,
                                            "language": "en",
                                            "is_partial": True
                                        }
                                    )
                                    logger.info(f"Sending partial ASR: {text_candidate}")
                                    await websocket.send_text(partial_message.json())
                            except Exception:
                                pass
                        last_partial_time = now_ts
                else:
                    if speech_active:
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
                                        beam_size=1
                                    )
                                    text_out = (result.get('text', '') if result else '').strip()
                                    
                                    safe_text = text_out.strip()
                                    if safe_text.lower() in ("hello", "hey", "hi") or safe_text.lower().endswith((' the', ' the the')):
                                        safe_text = ""
                                    
                                    if safe_text:
                                        final_message = IntegratedMessage(
                                            type="asr_final",
                                            timestamp=datetime.now().isoformat(),
                                            asr_data={
                                                "text": safe_text,
                                                "duration": total_audio_duration,
                                                "confidence": 0.95,
                                                "language": "en",
                                                "is_partial": False
                                            }
                                        )
                                        logger.info(f"Sending final ASR: {safe_text}")
                                        await websocket.send_text(final_message.json())
                                except Exception:
                                    pass
                            utterance_audio = []
                            last_partial_time = 0.0
                            last_partial_text = ""
                
                # Timeout handling
                if speech_active and last_speech_time is not None:
                    now_ts = datetime.now().timestamp()
                    if now_ts - last_speech_time > 0.8:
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
                                        beam_size=1
                                    )
                                    text_out = (result.get('text', '') if result else '').strip()
                                    
                                    safe_text = text_out.strip()
                                    if safe_text.lower() in ("hello", "hey", "hi") or safe_text.lower().endswith((' the', ' the the')):
                                        safe_text = ""
                                    
                                    if safe_text:
                                        final_message = IntegratedMessage(
                                            type="asr_final",
                                            timestamp=datetime.now().isoformat(),
                                            asr_data={
                                                "text": safe_text,
                                                "duration": total_audio_duration,
                                                "confidence": 0.9,
                                                "language": "en",
                                                "is_partial": False,
                                                "reason": "timeout"
                                            }
                                        )
                                        logger.info(f"Sending timeout ASR: {safe_text}")
                                        await websocket.send_text(final_message.json())
                                except Exception:
                                    pass
                            utterance_audio = []
                            last_partial_time = 0.0
                            last_partial_text = ""
                            last_speech_time = None
    
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"Error in integrated WebSocket: {e}")
        manager.disconnect(websocket)

# Serve the integrated demo page
@app.get("/", response_class=HTMLResponse)
async def get_integrated_demo_page():
    """Serve the integrated demo HTML page."""
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    static_path = os.path.join(current_dir, "static", "integrated.html")
    
    try:
        with open(static_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(content="<h1>Integrated demo page not found</h1><p>Please check if static/integrated.html exists.</p>", status_code=404)
    except Exception as e:
        return HTMLResponse(content=f"<h1>Error loading demo page</h1><p>{str(e)}</p>", status_code=500)

# Main entry point
if __name__ == "__main__":
    uvicorn.run(
        "integrated_service:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    ) 