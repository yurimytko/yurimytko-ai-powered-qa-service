from fastapi import FastAPI

from app.api.routers import rag


app = FastAPI(title="AI-powered Q&A")

app.include_router(rag.router, tags=["RAG"])


@app.get("/health")
def read_health():
    return {"status": "ok"}

