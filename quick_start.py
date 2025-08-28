#!/usr/bin/env python3
"""
Quick Start Script for Integrated ASR & Face Analysis Service
This script helps you get the service running quickly with minimal setup.
"""

import os
import sys
import subprocess
import time
import webbrowser
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required. Current version:", sys.version)
        return False
    print(f"✅ Python version: {sys.version}")
    return True

def check_dependencies():
    """Check if required dependencies are installed."""
    print("\n🔍 Checking dependencies...")
    
    required_packages = [
        'fastapi', 'uvicorn', 'torch', 'opencv-python', 
        'mediapipe', 'deepface', 'numpy'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - Missing")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("💡 Install them with: pip install -r requirements_integrated.txt")
        return False
    
    return True

def install_dependencies():
    """Install missing dependencies."""
    print("\n📦 Installing dependencies...")
    
    try:
        # Check if requirements file exists
        if not os.path.exists("requirements_integrated.txt"):
            print("❌ requirements_integrated.txt not found")
            return False
        
        # Install dependencies
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements_integrated.txt"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Dependencies installed successfully")
            return True
        else:
            print(f"❌ Failed to install dependencies: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Error installing dependencies: {e}")
        return False

def check_files():
    """Check if all required files exist."""
    print("\n🔍 Checking project files...")
    
    required_files = [
        "integrated_service.py",
        "run_integrated.py", 
        "static/integrated.html",
        "asr_service/",
        "emotion_service/"
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} - Missing")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n⚠️  Missing files: {', '.join(missing_files)}")
        return False
    
    return True

def start_service():
    """Start the integrated service."""
    print("\n🚀 Starting Integrated Service...")
    
    try:
        # Start the service in background
        process = subprocess.Popen([
            sys.executable, "run_integrated.py"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        # Wait a bit for service to start
        print("⏳ Waiting for service to start...")
        time.sleep(5)
        
        # Check if process is still running
        if process.poll() is None:
            print("✅ Service started successfully!")
            print(f"🌐 Web UI: http://localhost:8000")
            print(f"📡 WebSocket: ws://localhost:8000/integrated")
            print(f"📊 Health: http://localhost:8000/health")
            
            # Try to open browser
            try:
                webbrowser.open("http://localhost:8000")
                print("🌐 Browser opened automatically")
            except:
                print("💡 Please open your browser to: http://localhost:8000")
            
            print("\n💡 Press Ctrl+C to stop the service")
            
            # Keep the script running
            try:
                process.wait()
            except KeyboardInterrupt:
                print("\n🛑 Stopping service...")
                process.terminate()
                process.wait()
                print("✅ Service stopped")
            
            return True
        else:
            stdout, stderr = process.communicate()
            print(f"❌ Service failed to start: {stderr.decode()}")
            return False
            
    except Exception as e:
        print(f"❌ Error starting service: {e}")
        return False

def run_tests():
    """Run integration tests."""
    print("\n🧪 Running integration tests...")
    
    try:
        if os.path.exists("test_integration.py"):
            result = subprocess.run([
                sys.executable, "test_integration.py"
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                print("✅ All tests passed!")
                return True
            else:
                print(f"⚠️  Some tests failed: {result.stderr}")
                return False
        else:
            print("⚠️  Test file not found, skipping tests")
            return True
            
    except Exception as e:
        print(f"❌ Error running tests: {e}")
        return False

def main():
    """Main quick start function."""
    print("🚀 Quick Start for Integrated ASR & Face Analysis Service")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Check project files
    if not check_files():
        print("\n❌ Project files are missing. Please ensure you're in the correct directory.")
        return False
    
    # Check dependencies
    if not check_dependencies():
        print("\n💡 Installing missing dependencies...")
        if not install_dependencies():
            print("❌ Failed to install dependencies. Please install manually.")
            return False
    
    # Run tests (optional)
    print("\n💡 Would you like to run integration tests? (y/n): ", end="")
    try:
        response = input().lower().strip()
        if response in ['y', 'yes']:
            run_tests()
    except KeyboardInterrupt:
        print("\n⏭️  Skipping tests...")
    
    # Start service
    print("\n🎯 Ready to start the service!")
    print("💡 Press Enter to start, or Ctrl+C to exit: ", end="")
    
    try:
        input()
        return start_service()
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        return False

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        sys.exit(0) 