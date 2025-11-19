# Azure AI RAG Demo

A professional implementation of a Retrieval Augmented Generation (RAG) system using Azure AI services.

## Features

- **RAG Pipeline**: Document Q&A with retrieval augmented generation
- **Azure OpenAI Integration**: GPT-3.5 and embeddings
- **Responsible AI**: Content safety checks
- **PyTorch Model**: Custom sentiment analysis
- **FastAPI Backend**: High-performance API
- **Docker Ready**: Containerized deployment

## Quick Start

1. Install dependencies:
\`\`\`bash
pip install -r requirements.txt
\`\`\`

2. Run the application:
\`\`\`bash
uvicorn backend.app.main:app --reload --port 8000
\`\`\`

3. Test the API:
\`\`\`bash
python scripts/local_test.py
\`\`\`

Visit http://localhost:8000/docs for API documentation.
