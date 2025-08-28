"""
Configuration file for the Integrated ASR & Face Analysis Service
Contains all configurable parameters and settings
"""

import os
from typing import Dict, Any

# Service Configuration
SERVICE_CONFIG = {
    "name": "Integrated ASR & Face Analysis Service",
    "version": "1.0.0",
    "description": "Real-time speech recognition with live face emotion analysis",
    "host": "0.0.0.0",
    "port": 8000,
    "debug": False,
    "reload": False
}

# WebSocket Configuration
WEBSOCKET_CONFIG = {
    "ping_interval": 15,  # seconds
    "ping_timeout": 10,   # seconds
    "max_message_size": 10 * 1024 * 1024,  # 10MB
    "max_connections": 100
}

# ASR Configuration
ASR_CONFIG = {
    "whisper_model": "small.en",  # tiny, base, small, medium, large
    "sample_rate": 16000,
    "frame_duration_ms": 20,
    "vad_aggressiveness": 1,  # 0-3
    "partial_interval": 0.2,  # seconds
    "min_audio_duration": 0.1,  # seconds
    "speech_timeout": 0.8,  # seconds
    "language": "en",
    "beam_size": 1
}

# Face Analysis Configuration
FACE_ANALYSIS_CONFIG = {
    "frame_rate": 10,  # FPS
    "resolution": {
        "width": 640,
        "height": 480
    },
    "analysis_interval": 0.1,  # seconds
    "quality_threshold": 0.6,
    "emotion_confidence_threshold": 0.5
}

# Camera Configuration
CAMERA_CONFIG = {
    "device_id": 0,  # Default camera
    "facing_mode": "user",  # user, environment
    "auto_focus": True,
    "exposure_mode": "auto"
}

# Audio Configuration
AUDIO_CONFIG = {
    "channels": 1,  # mono
    "bit_depth": 16,
    "buffer_size": 2048,
    "noise_reduction": True
}

# Performance Configuration
PERFORMANCE_CONFIG = {
    "max_workers": 1,  # Single worker for WebSocket compatibility
    "loop": "asyncio",
    "http": "httptools",
    "ws": "websockets",
    "log_level": "info",
    "access_log": True
}

# Logging Configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": None,  # Set to file path for file logging
    "max_size": 10 * 1024 * 1024,  # 10MB
    "backup_count": 5
}

# Security Configuration
SECURITY_CONFIG = {
    "cors_origins": ["*"],  # Configure for production
    "cors_credentials": True,
    "cors_methods": ["*"],
    "cors_headers": ["*"]
}

# Model Configuration
MODEL_CONFIG = {
    "whisper": {
        "model_size": "small.en",
        "device": "auto",  # auto, cpu, cuda
        "compute_type": "float16",
        "download_root": None
    },
    "face_analysis": {
        "detection_model": "mediapipe",
        "emotion_model": "deepface",
        "confidence_threshold": 0.7
    }
}

# Environment-specific overrides
def get_config() -> Dict[str, Any]:
    """Get configuration with environment variable overrides."""
    config = {
        "service": SERVICE_CONFIG.copy(),
        "websocket": WEBSOCKET_CONFIG.copy(),
        "asr": ASR_CONFIG.copy(),
        "face_analysis": FACE_ANALYSIS_CONFIG.copy(),
        "camera": CAMERA_CONFIG.copy(),
        "audio": AUDIO_CONFIG.copy(),
        "performance": PERFORMANCE_CONFIG.copy(),
        "logging": LOGGING_CONFIG.copy(),
        "security": SECURITY_CONFIG.copy(),
        "models": MODEL_CONFIG.copy()
    }
    
    # Environment variable overrides
    if os.getenv("INTEGRATED_PORT"):
        config["service"]["port"] = int(os.getenv("INTEGRATED_PORT"))
    
    if os.getenv("INTEGRATED_HOST"):
        config["service"]["host"] = os.getenv("INTEGRATED_HOST")
    
    if os.getenv("WHISPER_MODEL"):
        config["models"]["whisper"]["model_size"] = os.getenv("WHISPER_MODEL")
    
    if os.getenv("WHISPER_DEVICE"):
        config["models"]["whisper"]["device"] = os.getenv("WHISPER_DEVICE")
    
    if os.getenv("VAD_AGGRESSIVENESS"):
        config["asr"]["vad_aggressiveness"] = int(os.getenv("VAD_AGGRESSIVENESS"))
    
    if os.getenv("FACE_ANALYSIS_FPS"):
        config["face_analysis"]["frame_rate"] = int(os.getenv("FACE_ANALYSIS_FPS"))
    
    if os.getenv("LOG_LEVEL"):
        config["logging"]["level"] = os.getenv("LOG_LEVEL")
    
    return config

# Export configuration
config = get_config()

# Convenience functions
def get_service_config() -> Dict[str, Any]:
    """Get service configuration."""
    return config["service"]

def get_asr_config() -> Dict[str, Any]:
    """Get ASR configuration."""
    return config["asr"]

def get_face_analysis_config() -> Dict[str, Any]:
    """Get face analysis configuration."""
    return config["face_analysis"]

def get_camera_config() -> Dict[str, Any]:
    """Get camera configuration."""
    return config["camera"]

def get_websocket_config() -> Dict[str, Any]:
    """Get WebSocket configuration."""
    return config["websocket"]

def get_model_config() -> Dict[str, Any]:
    """Get model configuration."""
    return config["models"] 