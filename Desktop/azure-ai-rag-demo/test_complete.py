#!/usr/bin/env python3
"""
Complete test to verify the entire project structure
"""
import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_imports():
    """Test that all modules can be imported"""
    print("🧪 Testing module imports...")

    try:
        # Test backend imports
        from backend.app.main import app

        print("✅ FastAPI app imports successfully!")

        from backend.app.rag_engine import RAGEngine

        print("✅ RAGEngine imports successfully!")

        from backend.app.responsible_ai import ContentSafetyChecker

        print("✅ ContentSafetyChecker imports successfully!")

        from models.sentiment_model import SentimentAnalyzer

        print("✅ SentimentAnalyzer imports successfully!")

        return True

    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False


def test_functionality():
    """Test basic functionality"""
    print("\n🧪 Testing functionality...")

    try:
        from backend.app.rag_engine import RAGEngine
        from backend.app.responsible_ai import ContentSafetyChecker
        from models.sentiment_model import SentimentAnalyzer

        # Test RAG engine
        rag = RAGEngine()
        result = rag.query("test question")
        print(f"✅ RAG query works: {result['answer'][:50]}...")

        # Test safety checker
        safety = ContentSafetyChecker()
        safety_result = safety.validate_text("hello world")
        print(f"✅ Safety check works: {safety_result}")

        # Test sentiment analyzer
        sentiment = SentimentAnalyzer()
        sentiment_result = sentiment.analyze("This is great!")
        print(f"✅ Sentiment analysis works: {sentiment_result}")

        return True

    except Exception as e:
        print(f"❌ Functionality test failed: {e}")
        return False


def test_api():
    """Test API endpoints"""
    print("\n🧪 Testing API endpoints (make sure server is running)...")

    try:
        import requests

        # Test health endpoint
        response = requests.get("http://localhost:8000/health")
        if response.status_code == 200:
            print("✅ Health endpoint works!")
        else:
            print(f"❌ Health endpoint failed: {response.status_code}")

        # Test query endpoint
        response = requests.post(
            "http://localhost:8000/query", json={"question": "What is AI?"}
        )
        if response.status_code == 200:
            print("✅ Query endpoint works!")
        else:
            print(f"❌ Query endpoint failed: {response.status_code}")

        return True

    except Exception as e:
        print(f"❌ API test failed (is server running?): {e}")
        return False


if __name__ == "__main__":
    print("🚀 Running complete project verification...\n")

    imports_ok = test_imports()
    functionality_ok = test_functionality()
    api_ok = test_api()

    print(f"\n{'='*50}")
    if imports_ok and functionality_ok:
        print("🎉 SUCCESS: Project structure is correct!")
        print("📚 Your Azure AI RAG Demo is ready for development!")
        print("\nNext steps:")
        print("1. Get Azure free credits: https://azure.microsoft.com/free")
        print("2. Set up Azure OpenAI service")
        print("3. Implement full RAG pipeline with real documents")
        print("4. Deploy to Azure")
    else:
        print("❌ Some tests failed. Check the errors above.")
    print(f"{'='*50}")
