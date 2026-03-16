from fastapi import APIRouter, Depends, HTTPException

from app.models.schemas import DocumentInput, AskRequest, AskResponse
from app.services.rag_service import RAGService
from app.core.dependencies import get_rag_service


router = APIRouter()


@router.post("/documents")
async def ingest_documents(
    payload: DocumentInput,
    service: RAGService = Depends(get_rag_service),
):
    await service.ingest_documents(payload.documents)
    return {"message": "Documents ingested successfully"}


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    payload: AskRequest,
    service: RAGService = Depends(get_rag_service),
):
    try:
        result = await service.ask_question(payload.question)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="LLM service unavailable",
        )

