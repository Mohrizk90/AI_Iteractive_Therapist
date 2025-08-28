"""
Setup script for AI-Based ASR & Face Analysis System
"""

from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements files
def read_requirements(filename):
    with open(filename, "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="ai-asr-face-analysis",
    version="1.0.0",
    author="AI Development Team",
    author_email="dev@example.com",
    description="Real-time speech recognition with live face emotion analysis",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/ai-asr-face-analysis",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
        "Topic :: Multimedia :: Video",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements("requirements_integrated.txt"),
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-asyncio>=0.18.0",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.800",
        ],
        "gpu": [
            "torch>=1.9.0",
            "torchvision>=0.10.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "ai-asr-face=run_integrated:main",
            "ai-asr-only=run:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.html", "*.css", "*.js", "*.txt", "*.md"],
    },
    keywords=[
        "speech-recognition",
        "face-analysis",
        "emotion-detection",
        "asr",
        "whisper",
        "opencv",
        "fastapi",
        "websocket",
        "real-time",
        "ai",
        "machine-learning",
    ],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/ai-asr-face-analysis/issues",
        "Source": "https://github.com/yourusername/ai-asr-face-analysis",
        "Documentation": "https://github.com/yourusername/ai-asr-face-analysis#readme",
    },
) 