#!/bin/bash
echo "🚀 Setting up Azure AI RAG Demo Project..."

# Check Python
echo "🐍 Checking Python..."
python3 --version

# Create venv if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate venv
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r requirements.txt

# Verify setup
echo "🧪 Verifying setup..."
python -c "from backend.app.main import app; print('✅ FastAPI: OK')"
python -c "from backend.app.rag_engine import RAGEngine; print('✅ RAG Engine: OK')"
python -c "import torch; print('✅ PyTorch: OK')"

echo ""
echo "🎉 Setup complete! You can now:"
echo "1. Start server: uvicorn backend.app.main:app --reload --port 8000"
echo "2. Test API: python test_api.py"
echo "3. Visit docs: http://localhost:8000/docs"
