from app.services.rag_service import RAGService


rag_service_instance = RAGService()


def get_rag_service() -> RAGService:
    return rag_service_instance

