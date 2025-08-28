#!/usr/bin/env python3
"""
Integrated ASR & Face Analysis Service Startup Script
Launches the combined service with both modules working together.
"""

import uvicorn
import os

if __name__ == "__main__":
    # Performance optimizations
    os.environ["PYTHONOPTIMIZE"] = "1"  # Enable Python optimizations
    
    print("🚀 Starting Integrated ASR & Face Analysis Service...")
    print("📡 WebSocket endpoint: ws://localhost:8000/integrated")
    print("🌐 Web UI: http://localhost:8000")
    print("📊 Health check: http://localhost:8000/health")
    print("\nPress Ctrl+C to stop the service")
    
    # Launch integrated service with optimized settings
    uvicorn.run(
        "integrated_service:app",
        host="0.0.0.0",
        port=8000,
        workers=1,  # Single worker for WebSocket compatibility
        loop="asyncio",
        http="httptools",  # Faster HTTP parser
        ws="websockets",   # WebSocket support
        log_level="info",  # Info level for development
        access_log=True,   # Enable access logs for debugging
        reload=False,       # Disable reload for production
        server_header=False, # Disable server header
        date_header=False,   # Disable date header
    ) 