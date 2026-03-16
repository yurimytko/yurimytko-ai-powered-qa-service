from pydantic import BaseModel, ConfigDict


class DocumentInput(BaseModel):
    documents: list[str]


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answer": "This is a concise answer to your question.",
                "sources": [
                    "Document 1: Intro to AI",
                    "Document 3: Advanced Q&A Systems",
                ],
            }
        }
    )

