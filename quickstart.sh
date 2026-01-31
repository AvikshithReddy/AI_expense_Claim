#!/bin/bash

# ============================================================================
# QUICK START GUIDE: Industry-Grade Receipt Processing System
# ============================================================================

echo "🚀 Receipt Processing System - Quick Start Guide"
echo "=================================================="
echo ""

# Check if we have a venv
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Create with:"
    echo "   python3 -m venv .venv"
    echo "   source .venv/bin/activate"
    echo "   pip install -r requirements.txt"
    exit 1
fi

echo "✓ Virtual environment detected"
echo ""

# ============================================================================
# STEP 1: Install Dependencies
# ============================================================================

echo "📦 STEP 1: Installing dependencies..."
echo "---"

# Activate venv (non-interactive)
source .venv/bin/activate

# Install requirements
pip install -r requirements.txt --quiet

if [ $? -eq 0 ]; then
    echo "✓ Dependencies installed"
else
    echo "❌ Failed to install dependencies"
    exit 1
fi

echo ""

# ============================================================================
# STEP 2: Initialize Database
# ============================================================================

echo "🗄️ STEP 2: Initialize database..."
echo "---"

python init_db.py

if [ $? -eq 0 ]; then
    echo "✓ Database initialized"
else
    echo "❌ Failed to initialize database"
    exit 1
fi

echo ""

# ============================================================================
# STEP 3: Start the API Server
# ============================================================================

echo "🚀 STEP 3: Starting API server..."
echo "---"
echo ""
echo "Server starting on: http://localhost:8000"
echo "API Docs:         http://localhost:8000/api/docs"
echo "Redoc:            http://localhost:8000/api/redoc"
echo ""
echo "Press Ctrl+C to stop"
echo ""

# Start the server
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
