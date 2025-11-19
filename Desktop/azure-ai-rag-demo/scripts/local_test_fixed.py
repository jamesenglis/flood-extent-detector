#!/usr/bin/env python3
"""
Local testing script for the RAG pipeline - FIXED VERSION
"""
import logging
import os
import sys

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_rag_pipeline():
    """Test the RAG pipeline with sample questions"""
    print("🧪 Testing RAG Pipeline...")

    try:
        # Import after fixing the path
        from backend.app.rag_engine import RAGEngine
        from backend.app.responsible_ai import ContentSafetyChecker

        # Initialize components
        rag_engine = RAGEngine()
        safety_checker = ContentSafetyChecker()

        # Test questions
        test_questions = [
            "What is RAG?",
            "What are Azure AI services?",
            "How does this system work?",
        ]

        for question in test_questions:
            print(f"\n📝 Question: {question}")

            # Test safety check
            safety_result = safety_checker.validate_text(question)
            print(f"🔒 Safety Check: {'PASS' if safety_result['is_safe'] else 'FAIL'}")

            if safety_result["is_safe"]:
                # Test RAG query
                result = rag_engine.query(question)
                print(f"🤖 Answer: {result['answer']}")
                print(f"📚 Sources: {len(result.get('sources', []))}")
            else:
                print("🚫 Question blocked by content safety")

        print("\n✅ RAG pipeline test completed!")

    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback

        traceback.print_exc()
        return False

    return True


if __name__ == "__main__":
    test_rag_pipeline()
