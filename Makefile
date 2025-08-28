# Makefile for AI-Based ASR & Face Analysis System

.PHONY: help install install-dev install-gpu clean test run run-integrated run-asr-only lint format docs

# Default target
help:
	@echo "🎤🎭 AI-Based ASR & Face Analysis System"
	@echo "=========================================="
	@echo ""
	@echo "Available commands:"
	@echo "  install         - Install production dependencies"
	@echo "  install-dev     - Install development dependencies"
	@echo "  install-gpu     - Install GPU acceleration dependencies"
	@echo "  clean           - Clean up cache and temporary files"
	@echo "  test            - Run tests"
	@echo "  run             - Start ASR-only service"
	@echo "  run-integrated  - Start integrated service (recommended)"
	@echo "  run-asr-only    - Start ASR-only service"
	@echo "  lint            - Run code linting"
	@echo "  format          - Format code with black"
	@echo "  docs            - Generate documentation"
	@echo "  setup           - Initial project setup"
	@echo ""

# Installation targets
install:
	@echo "📦 Installing production dependencies..."
	pip install -r requirements_integrated.txt

install-dev:
	@echo "🔧 Installing development dependencies..."
	pip install -e ".[dev]"

install-gpu:
	@echo "🚀 Installing GPU acceleration dependencies..."
	pip install -e ".[gpu]"

# Cleanup
clean:
	@echo "🧹 Cleaning up..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type f -name ".coverage" -delete
	find . -type d -name "htmlcov" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +

# Testing
test:
	@echo "🧪 Running tests..."
	python -m pytest test_integration.py -v

# Service targets
run:
	@echo "🎤 Starting ASR-only service..."
	python run.py

run-integrated:
	@echo "🎤🎭 Starting integrated service..."
	python run_integrated.py

run-asr-only:
	@echo "🎤 Starting ASR-only service..."
	python run.py

# Code quality
lint:
	@echo "🔍 Running code linting..."
	flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
	flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics

format:
	@echo "✨ Formatting code..."
	black . --line-length=127

# Documentation
docs:
	@echo "📚 Generating documentation..."
	@echo "Documentation is available in README.md and README_integrated.md"

# Initial setup
setup:
	@echo "🚀 Setting up AI-Based ASR & Face Analysis System..."
	@echo "1. Installing dependencies..."
	$(MAKE) install
	@echo "2. Setting up development environment..."
	$(MAKE) install-dev
	@echo "3. Running tests..."
	$(MAKE) test
	@echo "✅ Setup complete! Run 'make run-integrated' to start the service."

# Development workflow
dev: clean install-dev format lint test
	@echo "🔧 Development environment ready!"

# Production deployment
prod: clean install
	@echo "🚀 Production environment ready!"

# Health check
health:
	@echo "🏥 Checking service health..."
	@if curl -s http://localhost:8000/health > /dev/null; then \
		echo "✅ Service is healthy"; \
	else \
		echo "❌ Service is not responding"; \
	fi

# Show service status
status:
	@echo "📊 Service Status:"
	@echo "Port 8000:"
	@if curl -s http://localhost:8000/health > /dev/null; then \
		echo "  ✅ Integrated Service: Running"; \
	else \
		echo "  ❌ Integrated Service: Not running"; \
	fi

# Show configuration
config:
	@echo "⚙️  Current Configuration:"
	@python -c "from config_integrated import config; import json; print(json.dumps(config, indent=2))"

# Show help for specific target
%:
	@echo "Target '$@' not found. Run 'make help' for available commands." 