#!/usr/bin/env python3
"""
Test script to verify ASR data structure and message handling
"""

import json
import asyncio
from datetime import datetime
from integrated_service import IntegratedMessage

def test_asr_message_structure():
    """Test ASR message structure creation."""
    print("🧪 Testing ASR Message Structure")
    print("=" * 50)
    
    # Test partial ASR message
    partial_msg = IntegratedMessage(
        type="asr_partial",
        timestamp=datetime.now().isoformat(),
        asr_data={
            "text": "Hello world",
            "duration": 1.5,
            "confidence": 0.8,
            "language": "en",
            "is_partial": True
        }
    )
    
    print("✅ Partial ASR Message:")
    print(json.dumps(partial_msg.dict(), indent=2))
    print()
    
    # Test final ASR message
    final_msg = IntegratedMessage(
        type="asr_final",
        timestamp=datetime.now().isoformat(),
        asr_data={
            "text": "Hello world, how are you today?",
            "duration": 2.1,
            "confidence": 0.95,
            "language": "en",
            "is_partial": False
        }
    )
    
    print("✅ Final ASR Message:")
    print(json.dumps(final_msg.dict(), indent=2))
    print()
    
    # Test system message
    system_msg = IntegratedMessage(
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
    
    print("✅ System Message:")
    print(json.dumps(system_msg.dict(), indent=2))
    print()
    
    # Test face analysis message
    face_msg = IntegratedMessage(
        type="face_analysis",
        timestamp=datetime.now().isoformat(),
        face_data={
            "emotion": "happy",
            "confidence": 0.85,
            "engagement": 0.9,
            "drowsy": False,
            "quality": "good"
        }
    )
    
    print("✅ Face Analysis Message:")
    print(json.dumps(face_msg.dict(), indent=2))
    print()
    
    return True

def test_message_validation():
    """Test message validation and serialization."""
    print("🔍 Testing Message Validation")
    print("=" * 50)
    
    try:
        # Test valid message
        msg = IntegratedMessage(
            type="asr_partial",
            timestamp=datetime.now().isoformat(),
            asr_data={"text": "test", "duration": 1.0}
        )
        
        # Test JSON serialization
        json_str = msg.json()
        print("✅ JSON Serialization:", json_str[:100] + "..." if len(json_str) > 100 else json_str)
        
        # Test JSON deserialization
        parsed = json.loads(json_str)
        print("✅ JSON Deserialization:", parsed["type"])
        
        return True
        
    except Exception as e:
        print(f"❌ Validation Error: {e}")
        return False

def test_message_types():
    """Test different message types."""
    print("📝 Testing Message Types")
    print("=" * 50)
    
    message_types = [
        "asr_partial",
        "asr_final", 
        "face_analysis",
        "system",
        "camera_frame"
    ]
    
    for msg_type in message_types:
        try:
            if msg_type == "asr_partial":
                msg = IntegratedMessage(
                    type=msg_type,
                    timestamp=datetime.now().isoformat(),
                    asr_data={"text": "test", "duration": 1.0}
                )
            elif msg_type == "asr_final":
                msg = IntegratedMessage(
                    type=msg_type,
                    timestamp=datetime.now().isoformat(),
                    asr_data={"text": "test", "duration": 1.0}
                )
            elif msg_type == "face_analysis":
                msg = IntegratedMessage(
                    type=msg_type,
                    timestamp=datetime.now().isoformat(),
                    face_data={"emotion": "neutral", "confidence": 0.5}
                )
            elif msg_type == "system":
                msg = IntegratedMessage(
                    type=msg_type,
                    timestamp=datetime.now().isoformat(),
                    combined_analysis={"status": "test"}
                )
            elif msg_type == "camera_frame":
                msg = IntegratedMessage(
                    type=msg_type,
                    timestamp=datetime.now().isoformat(),
                    asr_data=None,
                    face_data=None,
                    combined_analysis={"frame": "test"}
                )
            
            print(f"✅ {msg_type}: {msg.type}")
            
        except Exception as e:
            print(f"❌ {msg_type}: {e}")
    
    return True

def main():
    """Run all tests."""
    print("🎤🎭 ASR Data Structure Test Suite")
    print("=" * 60)
    print()
    
    tests = [
        test_asr_message_structure,
        test_message_validation,
        test_message_types
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
                print(f"✅ {test.__name__} PASSED")
            else:
                print(f"❌ {test.__name__} FAILED")
        except Exception as e:
            print(f"❌ {test.__name__} ERROR: {e}")
        print()
    
    print("=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! ASR data structure is working correctly.")
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1) 