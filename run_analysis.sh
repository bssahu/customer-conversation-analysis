#!/bin/bash

# Customer Conversation Analysis Runner Script

set -e

echo "🚀 Starting Customer Conversation Analysis Pipeline"
echo "=================================================="

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed or not in PATH"
    exit 1
fi

# Check Python version
PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
REQUIRED_VERSION="3.8"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    echo "❌ Python $REQUIRED_VERSION+ is required, found $PYTHON_VERSION"
    exit 1
fi

echo "✅ Python $PYTHON_VERSION detected"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r requirements.txt

# Check if Qdrant is running
echo "🔍 Checking Qdrant status..."
if ! curl -s http://localhost:6333/health &> /dev/null; then
    echo "⚠️  Qdrant is not running. Starting it with Docker..."
    
    if ! command -v docker-compose &> /dev/null; then
        echo "❌ docker-compose is not installed. Please install Docker and Docker Compose first."
        echo "   Then run: docker-compose up -d qdrant"
        exit 1
    fi
    
    # Start Qdrant
    cd docker
    docker-compose up -d qdrant
    cd ..
    
    echo "⏳ Waiting for Qdrant to start..."
    sleep 10
    
    # Check again
    if ! curl -s http://localhost:6333/health &> /dev/null; then
        echo "❌ Failed to start Qdrant. Please check Docker logs."
        exit 1
    fi
fi

echo "✅ Qdrant is running"

# Run the analysis pipeline
echo "🔬 Running conversation analysis pipeline..."
python src/main.py --full-pipeline

echo ""
echo "🎉 Analysis completed successfully!"
echo "📊 Check the 'reports/' directory for generated reports"
echo "🌐 Open the HTML report in your browser to view results"

