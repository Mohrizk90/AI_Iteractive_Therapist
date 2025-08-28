# 🎤🎭 AI-Based ASR & Face Analysis System

A comprehensive real-time speech recognition and face emotion analysis system built with Python, combining multiple AI modules for an integrated user experience.

## 🚀 Features

- **Real-time Speech Recognition (ASR)**: Powered by Whisper models with Voice Activity Detection
- **Live Face Analysis**: Emotion detection, engagement tracking, and drowsiness detection
- **Integrated Web Interface**: Modern, responsive UI with real-time data streaming
- **WebSocket Communication**: Low-latency bidirectional communication
- **Modular Architecture**: Separate services that can work independently or together

## 📁 Project Structure

```
AI-Based_(ASR_module)/
├── 📁 asr_service/           # Speech Recognition Module
│   ├── app.py                # ASR service main application
│   ├── whisper_backend.py    # Whisper model integration
│   ├── conformer_backend.py  # Conformer model integration
│   └── vad.py               # Voice Activity Detection
├── 📁 emotion_service/       # Face Analysis Module
│   └── Face_analysis.py     # Face emotion detection
├── 📁 static/               # Web Interface Assets
│   ├── index.html           # ASR-only interface
│   └── integrated.html      # Combined ASR + Face Analysis interface
├── 🔧 integrated_service.py  # Main integrated service
├── 🚀 run_integrated.py     # Integrated service launcher
├── 🚀 run.py                # ASR-only service launcher
├── 📋 requirements.txt      # ASR service dependencies
├── 📋 requirements_integrated.txt  # Integrated service dependencies
├── 📖 README.md             # This file (main documentation)
├── 📖 README_integrated.md  # Integrated service documentation
└── 🧪 test_integration.py   # Integration tests
```

## 🎯 Quick Start

### Option 1: Integrated Service (Recommended)
```bash
# Install dependencies
pip install -r requirements_integrated.txt

# Start the integrated service
python run_integrated.py

# Open browser to http://localhost:8000
```

### Option 2: ASR Only Service
```bash
# Install dependencies
pip install -r requirements.txt

# Start ASR service
python run.py

# Open browser to http://localhost:8000
```

## 🔧 Configuration

- **Port**: Default 8000 (configurable in run scripts)
- **Models**: Whisper models (tiny, base, small, medium, large)
- **Audio**: 16kHz sample rate, 20ms frame duration
- **Camera**: 640x480 resolution, 10 FPS analysis

## 📊 API Endpoints

- **WebSocket**: `/integrated` - Real-time communication
- **Health Check**: `/health` - Service status
- **Web UI**: `/` - Main interface

## 🛠️ Dependencies

### Core Dependencies
- **FastAPI**: Modern web framework
- **OpenCV**: Computer vision and camera handling
- **Whisper**: Speech recognition models
- **NumPy**: Numerical computing
- **WebSockets**: Real-time communication

### Service-Specific Dependencies
- **ASR Service**: `requirements.txt`
- **Integrated Service**: `requirements_integrated.txt`

## 🎨 Web Interface

### ASR Interface (`index.html`)
- Real-time speech recognition
- Audio waveform visualization
- Transcript display
- Microphone controls

### Integrated Interface (`integrated.html`)
- Combined ASR + Face Analysis
- Live camera feed
- Real-time emotion detection
- Engagement metrics
- JSON data streaming

## 🔍 Troubleshooting

### Common Issues
1. **Camera Access**: Ensure camera permissions are granted
2. **Microphone Access**: Check browser microphone permissions
3. **Model Loading**: Verify Whisper models are downloaded
4. **Port Conflicts**: Change port in run scripts if needed

### Debug Mode
Enable detailed logging by modifying log levels in the run scripts.

## 📈 Performance

- **ASR Latency**: <500ms for final results
- **Face Analysis**: 10 FPS processing
- **WebSocket**: Real-time bidirectional communication
- **Memory Usage**: Optimized for production use

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the service-specific README files
3. Open an issue on GitHub

---

**🎉 Enjoy using the AI-Based ASR & Face Analysis System!** 