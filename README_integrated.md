# 🎤🎭 Integrated ASR & Face Analysis Service

A powerful real-time service that combines speech recognition with live face emotion analysis, providing a comprehensive AI-powered user experience.

## 🚀 Features

- **🎤 Real-time Speech Recognition**: Powered by Whisper models with VAD
- **📷 Live Face Analysis**: Emotion detection, engagement tracking, drowsiness detection
- **🌐 Modern Web Interface**: Responsive design with real-time data streaming
- **⚡ WebSocket Communication**: Low-latency bidirectional communication
- **🔧 Modular Architecture**: Separate services working together seamlessly

## 🏗️ Architecture

### Service Components
- **ASR Service**: Handles speech recognition using Whisper models
- **Face Analysis Service**: Processes camera frames for emotion detection
- **Integrated WebSocket**: Manages real-time communication
- **Web Interface**: Modern UI for user interaction

### Data Flow
1. **Frontend** captures camera feed and microphone audio
2. **WebSocket** streams data to backend services
3. **Backend** processes audio and video frames
4. **Results** are streamed back to frontend in real-time

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements_integrated.txt
```

### 2. Start the Service
```bash
python run_integrated.py
```

### 3. Open the Web Interface
Navigate to `http://localhost:8000` in your browser

## 📊 API Endpoints

### WebSocket Endpoint
- **URL**: `/integrated`
- **Protocol**: WebSocket
- **Purpose**: Real-time bidirectional communication

### HTTP Endpoints
- **GET** `/` - Main web interface
- **GET** `/health` - Service health check
- **GET** `/static/*` - Static assets

## 🔌 WebSocket Message Types

### From Frontend to Backend
```json
{
  "type": "config",
  "sampleRate": 16000
}
```

```json
{
  "type": "camera_frame",
  "frame_data": "base64_encoded_image",
  "timestamp": 1234567890
}
```

### From Backend to Frontend
```json
{
  "type": "asr_partial",
  "timestamp": "2024-01-01T12:00:00",
  "asr_data": {
    "text": "Hello world",
    "duration": 1.5,
    "confidence": 0.8,
    "language": "en",
    "is_partial": true
  }
}
```

```json
{
  "type": "asr_final",
  "timestamp": "2024-01-01T12:00:00",
  "asr_data": {
    "text": "Hello world",
    "duration": 1.5,
    "confidence": 0.95,
    "language": "en",
    "is_partial": false
  }
}
```

```json
{
  "type": "face_analysis",
  "timestamp": "2024-01-01T12:00:00",
  "face_data": {
    "emotion": "happy",
    "confidence": 0.85,
    "engagement": 0.9,
    "drowsy": false,
    "quality": "good"
  }
}
```

## 🎨 Web Interface Features

### Camera Controls
- **Start Camera**: Begin video capture and analysis
- **Stop Camera**: Pause video feed and analysis
- **Live Feed**: Real-time camera display

### Speech Recognition
- **Microphone Button**: Click to start/stop recording
- **Real-time Transcript**: Live speech-to-text display
- **Audio Visualization**: Waveform and level indicators

### Face Analysis Display
- **Emotion Detection**: Real-time emotion recognition
- **Engagement Tracking**: User engagement metrics
- **Quality Metrics**: Analysis confidence and quality

### Live Data Stream
- **JSON Display**: Real-time message streaming
- **Message Types**: ASR, face analysis, and system messages
- **Timestamps**: Precise timing information

## ⚙️ Configuration

### Service Settings
- **Port**: 8000 (configurable in `run_integrated.py`)
- **Camera Resolution**: 640x480 (configurable)
- **Frame Rate**: 10 FPS for analysis
- **Audio Sample Rate**: 16kHz (configurable)

### Model Settings
- **Whisper Model**: `small.en` (configurable)
- **VAD Aggressiveness**: Level 1 (configurable)
- **Face Analysis**: Real-time processing

## 🔍 Troubleshooting

### Common Issues

#### Camera Not Working
- Check browser camera permissions
- Ensure no other application is using the camera
- Verify camera drivers are installed

#### Microphone Issues
- Grant microphone permissions in browser
- Check audio device settings
- Verify microphone is not muted

#### WebSocket Connection
- Check if service is running on correct port
- Verify firewall settings
- Check browser console for errors

#### Face Analysis Not Working
- Ensure camera is started
- Check if face is visible in camera
- Verify lighting conditions

### Debug Mode
Enable detailed logging by modifying log levels in the service:
```python
logging.basicConfig(level=logging.DEBUG)
```

## 📈 Performance

### Metrics
- **ASR Latency**: <500ms for final results
- **Face Analysis**: 10 FPS processing
- **WebSocket Latency**: <50ms round-trip
- **Memory Usage**: Optimized for production

### Optimization Tips
- Use appropriate Whisper model size
- Adjust VAD aggressiveness based on environment
- Monitor system resources during operation

## 🧪 Testing

### Manual Testing
1. Start the service
2. Open web interface
3. Test camera functionality
4. Test microphone recording
5. Verify real-time updates

### Automated Testing
Run the integration tests:
```bash
python test_integration.py
```

## 🔧 Development

### Adding New Features
1. Extend the `IntegratedMessage` model
2. Add new message types to WebSocket handler
3. Update frontend to handle new messages
4. Add appropriate error handling

### Code Structure
- **`integrated_service.py`**: Main service logic
- **`static/integrated.html`**: Web interface
- **`run_integrated.py`**: Service launcher
- **`requirements_integrated.txt`**: Dependencies

## 📚 Dependencies

### Core Dependencies
- **FastAPI**: Web framework
- **OpenCV**: Computer vision
- **Whisper**: Speech recognition
- **NumPy**: Numerical computing
- **WebSockets**: Real-time communication

### Service Dependencies
- **ASR Service**: Whisper backend, VAD processor
- **Face Analysis**: OpenCV, face detection models

## 🚀 Deployment

### Production Deployment
1. Install production dependencies
2. Configure environment variables
3. Use production WSGI server
4. Set up reverse proxy if needed

### Docker Deployment
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements_integrated.txt .
RUN pip install -r requirements_integrated.txt
COPY . .
EXPOSE 8000
CMD ["python", "run_integrated.py"]
```

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the main README.md
3. Open an issue on GitHub

---

**🎉 Enjoy using the Integrated ASR & Face Analysis Service!** 