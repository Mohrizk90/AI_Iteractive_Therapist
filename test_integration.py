#!/usr/bin/env python3
"""
Test script for the integrated ASR & Face Analysis service.
Tests the basic functionality of both modules.
"""

import sys
import os
import asyncio
import json
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test if all required modules can be imported."""
    print("🔍 Testing module imports...")
    
    try:
        from asr_service.vad import VADProcessor
        print("✅ VAD module imported successfully")
    except ImportError as e:
        print(f"❌ VAD module import failed: {e}")
        return False
    
    try:
        from asr_service.whisper_backend import WhisperBackend
        print("✅ Whisper backend imported successfully")
    except ImportError as e:
        print(f"❌ Whisper backend import failed: {e}")
        return False
    
    try:
        from emotion_service.Face_analysis import FaceAnalysisModule
        print("✅ Face analysis module imported successfully")
    except ImportError as e:
        print(f"❌ Face analysis module import failed: {e}")
        return False
    
    return True

def test_vad():
    """Test VAD functionality."""
    print("\n🔍 Testing VAD functionality...")
    
    try:
        from asr_service.vad import VADProcessor
        
        # Create VAD processor
        vad = VADProcessor(sample_rate=16000, frame_duration_ms=20, aggressiveness=1)
        
        # Test with dummy audio data (silence)
        dummy_audio = b'\x00\x00' * 1600  # 100ms of silence at 16kHz
        
        # Process frame
        result = vad.process_frame(dummy_audio)
        
        print(f"✅ VAD test completed. Result: {result}")
        return True
        
    except Exception as e:
        print(f"❌ VAD test failed: {e}")
        return False

def test_face_analysis():
    """Test face analysis functionality."""
    print("\n🔍 Testing face analysis functionality...")
    
    try:
        from emotion_service.Face_analysis import FaceAnalysisModule
        
        # Create face analyzer
        analyzer = FaceAnalysisModule()
        
        # Test session reset
        analyzer.reset_session()
        print("✅ Face analyzer created and session reset")
        
        # Test session summary
        summary = analyzer.get_session_summary()
        print(f"✅ Session summary generated: {summary.get('frames_analyzed', 0)} frames")
        
        # Cleanup
        analyzer.cleanup()
        print("✅ Face analyzer cleanup completed")
        
        return True
        
    except Exception as e:
        print(f"❌ Face analysis test failed: {e}")
        return False

def test_whisper_backend():
    """Test Whisper backend functionality."""
    print("\n🔍 Testing Whisper backend...")
    
    try:
        from asr_service.whisper_backend import WhisperBackend
        import numpy as np
        
        # Create Whisper backend
        print("⚠️  Initializing Whisper backend (this may take a moment)...")
        whisper = WhisperBackend(model_size="tiny.en", device="auto")
        
        # Test with dummy audio
        dummy_audio = np.zeros(int(0.1 * 16000), dtype=np.float32)  # 100ms of silence
        
        # Test transcription
        result = whisper.transcribe_audio_data(
            audio_data=dummy_audio,
            sample_rate=16000,
            vad_filter=False,
            is_partial=True,
            language="en"
        )
        
        print(f"✅ Whisper test completed. Result: {result}")
        return True
        
    except Exception as e:
        print(f"❌ Whisper test failed: {e}")
        return False

def test_integrated_service():
    """Test the integrated service structure."""
    print("\n🔍 Testing integrated service structure...")
    
    try:
        # Test if the service file exists and can be imported
        if os.path.exists("integrated_service.py"):
            print("✅ Integrated service file exists")
            
            # Try to import (this will test the structure)
            import importlib.util
            spec = importlib.util.spec_from_file_location("integrated_service", "integrated_service.py")
            module = importlib.util.module_from_spec(spec)
            
            # Check if required classes exist
            if hasattr(module, 'IntegratedConnectionManager'):
                print("✅ IntegratedConnectionManager class found")
            else:
                print("❌ IntegratedConnectionManager class not found")
                return False
                
            if hasattr(module, 'FaceAnalysisThread'):
                print("✅ FaceAnalysisThread class found")
            else:
                print("❌ FaceAnalysisThread class not found")
                return False
                
            return True
        else:
            print("❌ Integrated service file not found")
            return False
            
    except Exception as e:
        print(f"❌ Integrated service test failed: {e}")
        return False

def test_web_interface():
    """Test if the web interface files exist."""
    print("\n🔍 Testing web interface files...")
    
    try:
        # Check if integrated HTML exists
        if os.path.exists("static/integrated.html"):
            print("✅ Integrated HTML interface exists")
        else:
            print("❌ Integrated HTML interface not found")
            return False
        
        # Check if run script exists
        if os.path.exists("run_integrated.py"):
            print("✅ Integrated run script exists")
        else:
            print("❌ Integrated run script not found")
            return False
        
        # Check if requirements exist
        if os.path.exists("requirements_integrated.txt"):
            print("✅ Integrated requirements file exists")
        else:
            print("❌ Integrated requirements file not found")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Web interface test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 Starting Integration Tests for ASR & Face Analysis Service")
    print("=" * 60)
    
    tests = [
        ("Module Imports", test_imports),
        ("VAD Functionality", test_vad),
        ("Face Analysis", test_face_analysis),
        ("Whisper Backend", test_whisper_backend),
        ("Integrated Service", test_integrated_service),
        ("Web Interface", test_web_interface)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Print summary
    print("\n" + "=" * 60)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 Overall Result: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The integrated service is ready to use.")
        print("\n🚀 To start the service, run:")
        print("   python run_integrated.py")
        print("\n🌐 Then open your browser to: http://localhost:8000")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        print("\n💡 Common solutions:")
        print("   - Install missing dependencies: pip install -r requirements_integrated.txt")
        print("   - Check if all required files exist")
        print("   - Ensure proper Python environment")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 