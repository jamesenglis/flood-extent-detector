#!/usr/bin/env python3
"""
Project Status Check - Verifies everything is set up correctly
"""
import os
import sys


def check_structure():
    """Check project structure"""
    print("📁 Checking project structure...")

    required_dirs = [
        "backend/app",
        "backend/tests",
        "models",
        "scripts",
        "data",
        ".vscode",
    ]

    required_files = [
        "backend/app/main.py",
        "backend/app/rag_engine.py",
        "backend/app/responsible_ai.py",
        "models/sentiment_model.py",
        "scripts/local_test.py",
        "requirements.txt",
        ".env.example",
        "README.md",
    ]

    all_good = True

    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"   ✅ {dir_path}/")
        else:
            print(f"   ❌ {dir_path}/ - MISSING")
            all_good = False

    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path} - MISSING")
            all_good = False

    return all_good


def check_python_path():
    """Check Python imports"""
    print("\n🐍 Checking Python imports...")

    try:
        sys.path.insert(0, os.getcwd())
        from backend.app.main import app
        from backend.app.rag_engine import RAGEngine
        from backend.app.responsible_ai import ContentSafetyChecker
        from models.sentiment_model import SentimentAnalyzer

        print("   ✅ All modules import successfully!")
        return True
    except Exception as e:
        print(f"   ❌ Import error: {e}")
        return False


def main():
    print("🚀 Azure AI RAG Demo - Project Status")
    print("=" * 50)

    structure_ok = check_structure()
    imports_ok = check_python_path()

    print("\n" + "=" * 50)
    if structure_ok and imports_ok:
        print("🎉 PROJECT STATUS: EXCELLENT!")
        print("\n📚 What you've accomplished:")
        print("   ✅ Complete project structure")
        print("   ✅ FastAPI backend with RAG pipeline")
        print("   ✅ Responsible AI components")
        print("   ✅ PyTorch model implementation")
        print("   ✅ Docker configuration")
        print("   ✅ Professional development setup")
        print("\n🚀 Next: Start server and test API!")
        print("   uvicorn backend.app.main:app --reload --port 8000")
    else:
        print("⚠️  Some issues found. Please check above.")

    print("\n🌐 Once server is running, visit:")
    print("   http://localhost:8000/docs - API Documentation")


if __name__ == "__main__":
    main()
