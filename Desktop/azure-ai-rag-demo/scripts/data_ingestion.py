#!/usr/bin/env python3
"""
Data ingestion script for processing documents
"""
import logging
import os
import sys
from pathlib import Path

# Add backend to path
sys.path.append(str(Path(__file__).parent.parent / "backend"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Main data ingestion function"""
    data_dir = "./data"

    # Create data directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)

    # Check if we have any documents
    pdf_files = list(Path(data_dir).glob("*.pdf"))

    if not pdf_files:
        logger.warning(f"No PDF files found in {data_dir}")
        logger.info("The system will work in demo mode without documents")
        return

    logger.info(f"Found {len(pdf_files)} PDF files for processing")
    logger.info("Data ingestion completed - ready for RAG implementation")


if __name__ == "__main__":
    main()
