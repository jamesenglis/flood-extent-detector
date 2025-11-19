import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Azure AI RAG Demo API",
    description="Document Q&A with RAG Pipeline and Responsible AI",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list
    safety_checked: bool
    sentiment: str = None


class FeedbackRequest(BaseModel):
    feedback: str
    rating: int


@app.get("/")
async def root():
    return {
        "message": "Azure AI RAG Demo API",
        "status": "healthy",
        "endpoints": ["/query", "/feedback", "/health"],
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "Azure AI RAG API"}


@app.post("/query", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """
    Main RAG endpoint - Ask questions about your documents
    """
    try:
        logger.info(f"Received question: {request.question}")

        # For now, we'll return a demo response
        return QueryResponse(
            answer="This is a demo response. The RAG engine will be implemented next.",
            sources=[{"source": "demo", "page": 1}],
            safety_checked=True,
            sentiment="neutral",
        )

    except Exception as e:
        logger.error(f"Error processing question: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """
    Submit feedback and analyze sentiment
    """
    try:
        return {
            "status": "feedback_received",
            "sentiment": "positive",
            "rating": request.rating,
            "message": "Thank you for your feedback!",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
