import logging
import os
from typing import Dict

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class RAGEngine:
    def __init__(self, data_directory: str = "./data"):
        self.data_directory = data_directory
        logger.info("RAG Engine initialized in demo mode")

    def query(self, question: str, k: int = 3) -> Dict:
        """Demo RAG query - will be fully implemented later"""
        return {
            "answer": f"This is a demo response to: '{question}'. In the full implementation, this would use Azure OpenAI and document retrieval.",
            "sources": [{"source": "demo", "page": 1}],
            "context_used": 1,
        }

    def add_document(self, file_path: str):
        """Demo document addition"""
        logger.info(f"Demo: Would add document {file_path}")
        return True
