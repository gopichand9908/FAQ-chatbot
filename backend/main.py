import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional

from pydantic import BaseModel, Field

from backend.rag import answer_question, get_analytics, save_chat_history


app = FastAPI(title="RAG FAQ Chatbot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    """Request body for the chat endpoint."""

    question: str = Field(..., min_length=1)
    history: List[dict] = Field(default_factory=list)


class Source(BaseModel):
    """Source FAQ returned with a generated answer."""

    faq_id: str
    question: str
    answer: str
    similarity_score: Optional[float] = None


class ChatResponse(BaseModel):
    """Response body returned by the chat endpoint."""

    answer: str
    confidence_score: float = 0.0
    sources: List[Source] = Field(default_factory=list)


@app.get("/health")
def health_check():
    """Return a simple service health response."""
    return {"status": "ok"}


@app.get("/analytics")
def analytics():
    """Return chatbot analytics for the Streamlit dashboard."""
    return get_analytics()


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Answer a user question using retrieved FAQ context and Ollama."""
    try:
        result = answer_question(request.question, history=request.history)
        save_chat_history(
            request.question,
            result["answer"],
            result.get("confidence_score", 0.0),
        )
        return result
    except requests.exceptions.ConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama. Start Ollama and run: ollama pull qwen2.5:3b",
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise HTTPException(
            status_code=504,
            detail="Ollama request timed out. Try again or use a smaller prompt/model.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Chat service error: {str(exc)}",
        ) from exc
