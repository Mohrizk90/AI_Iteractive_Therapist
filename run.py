#!/usr/bin/env python3
"""
Optimized startup script for the ASR Service.
Launches with performance optimizations for production use.
"""

import uvicorn
import os

if __name__ == "__main__":
    # Performance optimizations
    os.environ["PYTHONOPTIMIZE"] = "1"  # Enable Python optimizations
    
    # Launch service with optimized settings
    uvicorn.run(
        "asr_service.app:app",
        host="0.0.0.0",
        port=8000,
        workers=1,  # Single worker for WebSocket compatibility
        loop="asyncio",
        http="httptools",  # Faster HTTP parser
        ws="websockets",   # WebSocket support
        log_level="warning",  # Reduced logging for performance
        access_log=False,   # Disable access logs for performance
        reload=False,       # Disable reload for production
        server_header=False, # Disable server header
        date_header=False,   # Disable date header
    ) 