# 📁 Project Structure Overview

This document provides a detailed overview of the AI-Based ASR & Face Analysis System project structure.

## 🏗️ Directory Layout

```
AI-Based_(ASR_module)/
├── 📁 asr_service/                    # Speech Recognition Module
│   ├── __init__.py                    # Package initialization
│   ├── app.py                        # ASR service main application
│   ├── whisper_backend.py            # Whisper model integration
│   ├── conformer_backend.py          # Conformer model integration
│   └── vad.py                        # Voice Activity Detection
│
├── 📁 emotion_service/                # Face Analysis Module
│   └── Face_analysis.py              # Face emotion detection
│
├── 📁 static/                         # Web Interface Assets
│   ├── index.html                    # ASR-only interface
│   └── integrated.html               # Combined ASR + Face Analysis interface
│
├── 🔧 integrated_service.py           # Main integrated service
├── 🚀 run_integrated.py              # Integrated service launcher
├── 🚀 run.py                         # ASR-only service launcher
├── ⚙️  config_integrated.py           # Configuration management
├── 📦 setup.py                       # Package setup and installation
├── 🛠️  Makefile                      # Project management commands
├── 📋 requirements.txt                # ASR service dependencies
├── 📋 requirements_integrated.txt     # Integrated service dependencies
├── 📖 README.md                      # Main project documentation
├── 📖 README_integrated.md           # Integrated service documentation
├── 📖 PROJECT_STRUCTURE.md           # This file
├── 🧪 test_integration.py            # Integration tests
└── 📝 .gitignore                     # Git ignore patterns
```

## 🎯 Module Descriptions

### ASR Service (`asr_service/`)
The speech recognition module provides real-time audio transcription using advanced AI models.

- **`app.py`**: FastAPI application for ASR-only service
- **`whisper_backend.py`**: OpenAI Whisper model integration
- **`conformer_backend.py`**: NeMo Conformer model integration
- **`vad.py`**: Voice Activity Detection for streaming audio

### Emotion Service (`emotion_service/`)
The face analysis module processes camera feeds to detect emotions and engagement.

- **`Face_analysis.py`**: Face detection, emotion recognition, and engagement tracking

### Web Interface (`static/`)
Modern, responsive web interfaces for user interaction.

- **`index.html`**: ASR-only interface with microphone controls
- **`integrated.html`**: Combined interface with camera and microphone

### Core Services
- **`integrated_service.py`**: Main service combining ASR and face analysis
- **`run_integrated.py`**: Production-ready service launcher
- **`run.py`**: ASR-only service launcher

### Configuration & Setup
- **`config_integrated.py`**: Centralized configuration management
- **`setup.py`**: Package installation and distribution
- **`Makefile`**: Project management and automation
- **`requirements*.txt`**: Python dependencies

## 🔄 Data Flow

```
User Input (Camera + Microphone)
           ↓
   Web Interface (HTML/JS)
           ↓
   WebSocket Connection
           ↓
   Integrated Service
           ↓
   ┌─────────────┬─────────────┐
   │   ASR       │   Face      │
   │  Service    │  Analysis   │
   │             │             │
   └─────────────┴─────────────┘
           ↓
   Real-time Results
           ↓
   Web Interface Display
```

## 🚀 Quick Navigation

### Start Services
- **Integrated Service**: `python run_integrated.py` or `make run-integrated`
- **ASR Only**: `python run.py` or `make run-asr-only`

### Development
- **Install Dependencies**: `make install-dev`
- **Run Tests**: `make test`
- **Code Quality**: `make lint format`
- **Clean Up**: `make clean`

### Configuration
- **View Config**: `make config`
- **Service Status**: `make status`
- **Health Check**: `make health`

## 📊 File Sizes & Dependencies

### Core Files
- **`integrated_service.py`**: ~22KB - Main service logic
- **`static/integrated.html`**: ~100KB - Web interface
- **`config_integrated.py`**: ~4KB - Configuration

### Dependencies
- **Production**: `requirements_integrated.txt` (~30 packages)
- **Development**: Additional dev tools and testing frameworks
- **GPU**: Optional CUDA acceleration packages

## 🔧 Customization Points

### Service Configuration
- **Port**: Modify `config_integrated.py` or set environment variables
- **Models**: Change Whisper model size in configuration
- **Performance**: Adjust VAD and frame processing parameters

### Web Interface
- **Styling**: Modify CSS in HTML files
- **Functionality**: Update JavaScript functions
- **Layout**: Adjust HTML structure

### Backend Services
- **ASR**: Add new speech recognition models
- **Face Analysis**: Integrate different emotion detection algorithms
- **Communication**: Extend WebSocket message types

## 📈 Performance Considerations

### Resource Usage
- **Memory**: ~500MB-2GB depending on models
- **CPU**: Moderate usage for real-time processing
- **GPU**: Optional acceleration for faster inference

### Scalability
- **Single Instance**: Optimized for single-user scenarios
- **Multi-User**: Requires load balancing and resource management
- **Production**: Consider containerization and orchestration

## 🛡️ Security & Privacy

### Data Handling
- **Audio**: Processed in memory, not stored
- **Video**: Frames processed for analysis, not saved
- **Network**: WebSocket over HTTP/HTTPS

### Access Control
- **CORS**: Configurable origins
- **Authentication**: Not implemented (add as needed)
- **Rate Limiting**: Basic protection in place

## 🔍 Troubleshooting

### Common Issues
1. **Port Conflicts**: Change port in configuration
2. **Model Loading**: Check model downloads and paths
3. **Camera Access**: Verify permissions and device availability
4. **Audio Issues**: Check microphone permissions and device settings

### Debug Mode
- Enable detailed logging in configuration
- Check browser console for frontend errors
- Monitor service logs for backend issues

## 📚 Documentation

### User Guides
- **`README.md`**: Main project overview and quick start
- **`README_integrated.md`**: Detailed integrated service documentation

### Developer Guides
- **`PROJECT_STRUCTURE.md`**: This file - project organization
- **Code Comments**: Inline documentation in source files
- **API Documentation**: FastAPI auto-generated docs

## 🤝 Contributing

### Development Workflow
1. **Setup**: `make setup`
2. **Development**: `make dev`
3. **Testing**: `make test`
4. **Quality**: `make lint format`

### Code Standards
- **Python**: PEP 8 compliance
- **JavaScript**: ES6+ standards
- **HTML/CSS**: Modern web standards
- **Documentation**: Clear and comprehensive

---

**🎉 This structure provides a solid foundation for AI-powered real-time analysis systems!** 